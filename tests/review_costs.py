"""Offline protocol benchmark. Run from repository root with python tests/review_costs.py."""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from agentic_fake import FakeAgenticClient
from evoagent.config import Settings
from evoagent.context_manager import estimate_tokens
from evoagent.evaluation_harness import one_to_one_match
from evoagent.harness import ReviewHarness
from evoagent.service import ReviewService


def samples():
    def change(path, line):
        return f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-old\n+{line}\n"

    header = "--- a/demo.py\n+++ b/demo.py\n@@ -0,0 +1,2048 @@\n"
    large = header + ("+#" + "a" * 509 + "\n") * 2047 + "+#" + "a" * (509 - len(header)) + "\n"
    return {
        "docs": change("docs/intro.md", "Welcome to the guide."),
        "ordinary": change("totals.py", "subtotal = price * quantity"),
        "sensitive": change("payments.py", "amount = calculate_total(order)"),
        "candidate": change("a.py", "eval(data)"),
        "medium": "".join(change(f"file{i}.py", "value = '" + "a" * 3000 + "'") for i in range(4)),
        "large": large,
    }


class EstimatedClient(FakeAgenticClient):
    def __init__(self):
        self.phases = Counter()
        self.paired_worker_inputs = 0
        self.lock = Lock()

    def complete_json(self, role, system, user, ledger=None, max_tokens=None):
        task = json.loads(json.loads(user)["task"])
        result = super().complete_json(role, system, user, None, max_tokens)
        with self.lock:
            self.phases[task.get("phase") or role] += 1
            if role in ("security", "correctness-reliability"):
                code = json.dumps([task.get("diff"), task.get("joint_review")])
                if "return cents / 100" in code and "return total(cents) / 100" in code:
                    self.paired_worker_inputs += 1
        ledger.record_model(role, self.provider, self.model, {
            "input_tokens": estimate_tokens(system) + estimate_tokens(user),
            "output_tokens": estimate_tokens(json.dumps(result, ensure_ascii=False)),
        }, 1)
        return result


def linked_diff():
    padding = "x" * 700
    diff = ("--- a/price.py\n+++ b/price.py\n@@ -0,0 +1,3 @@\n+def total(cents):\n"
            f"+    # {padding}\n+    return cents / 100\n"
            "--- a/ui.py\n+++ b/ui.py\n@@ -0,0 +1,3 @@\n+def show(cents):\n"
            f"+    # {padding}\n+    return total(cents) / 100\n")
    return diff


def measure_linked():
    return measure(linked_diff(), linked=True)


def measure(diff, linked=False):
    with tempfile.TemporaryDirectory() as directory:
        settings = Settings(
            host="127.0.0.1", port=8080, db_path=str(Path(directory, "sample.db")),
            max_diff_bytes=1048576, max_steps=8, timeout_seconds=120,
            llm_base_url="", llm_api_key="", llm_model="", github_webhook_secret="",
            github_token="", auto_post_review=False, agent_token_budget=24000,
            review_task_token_budget=64000, skills_dir=str(ROOT / "skills"),
            **({"context_diff_token_budget": 512} if linked else {}),
        )
        service = ReviewService(settings)
        try:
            service.chat_client = EstimatedClient()
            result = service.create_review("org/repo", diff)
            detail = service.batch_review.details(service.store.get(result["task_id"]), True)
            report = detail.get("report") or detail["partial_report"]
            meter, coverage = detail["budget"], detail["coverage"]
            return {
                "state": result["state"], "calls": meter["calls"], "tokens": meter["reported_tokens"],
                "input": meter["input_tokens"], "output": meter["output_tokens"],
                "completed": coverage["completed"], "batches": coverage["total"],
                "findings": [f["rule_id"] for f in report["findings"]],
                "phases": dict(service.chat_client.phases),
                **({"paired_worker_inputs": service.chat_client.paired_worker_inputs} if linked else {}),
            }
        finally:
            service.queue.close()


def replay(cases):
    """Offline regression of scanner, routing and release gates, not model reasoning."""
    results = {}
    with tempfile.TemporaryDirectory() as directory:
        service = ReviewService(Settings(
            host="127.0.0.1", port=8080, db_path=str(Path(directory, "paired.db")),
            max_diff_bytes=1048576, max_steps=8, timeout_seconds=120, memory_enabled=False,
            llm_base_url="", llm_api_key="", llm_model="", github_webhook_secret="",
            github_token="", auto_post_review=False, agent_token_budget=24000,
            review_task_token_budget=64000, skills_dir=str(ROOT / "skills"),
        ))
        try:
            for case in cases:
                service.chat_client = EstimatedClient()
                result = service.create_review("offline/" + case["id"], case["diff"])
                if result["state"] != "SUCCESS":
                    raise RuntimeError(f"{case['id']}: {result['state']}")
                report = ReviewHarness._report_from_dict(result["report"])
                expected = [f for f in case["expected_findings"] if f.get("should_comment", True)]
                matches = one_to_one_match(expected, report.findings)
                results[case["id"]] = {
                    "split": case["split"], "calls": report.execution["llm_calls"],
                    "tokens": report.execution["total_tokens"], "tp": len(matches),
                    "fp": len(report.findings) - len(matches), "fn": len(expected) - len(matches),
                    "locations": sorted([f.path, f.line, f.rule_id] for f in report.findings),
                }
        finally:
            service.queue.close()
    return results


if __name__ == "__main__":
    if sys.argv[1:] == ["--linked"]:
        output = measure_linked()
    elif sys.argv[1:] == ["--corpus"]:
        with (ROOT / "evaluation_data/pr_diff_100.jsonl").open(encoding="utf-8") as handle:
            output = replay([json.loads(line) for line in handle if line.strip()])
    else:
        output = {k: measure(v) for k, v in samples().items()}
    print(json.dumps(output, indent=2, sort_keys=True))
