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
        self.lock = Lock()

    def complete_json(self, role, system, user, ledger=None, max_tokens=None):
        task = json.loads(json.loads(user)["task"])
        result = super().complete_json(role, system, user, None, max_tokens)
        with self.lock:
            self.phases[task.get("phase") or role] += 1
        ledger.record_model(role, self.provider, self.model, {
            "input_tokens": estimate_tokens(system) + estimate_tokens(user),
            "output_tokens": estimate_tokens(json.dumps(result, ensure_ascii=False)),
        }, 1)
        return result


def measure(diff):
    with tempfile.TemporaryDirectory() as directory:
        settings = Settings(
            host="127.0.0.1", port=8080, db_path=str(Path(directory, "sample.db")),
            max_diff_bytes=1048576, max_steps=8, timeout_seconds=120,
            llm_base_url="", llm_api_key="", llm_model="", github_webhook_secret="",
            github_token="", auto_post_review=False, agent_token_budget=24000,
            review_task_token_budget=64000, skills_dir=str(ROOT / "skills"),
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
            }
        finally:
            service.queue.close()


if __name__ == "__main__":
    print(json.dumps({k: measure(v) for k, v in samples().items()}, indent=2, sort_keys=True))
