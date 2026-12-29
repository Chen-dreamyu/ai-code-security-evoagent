import json
import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Barrier, current_thread

from agentic_fake import FakeAgenticClient, enable_agentic_service
from evoagent.batch_review import BatchReview, ReviewConflict
from evoagent.config import Settings
from evoagent.evolution import EvolutionEngine
from evoagent.models import Finding, Severity
from evoagent.review_batches import parse_changes, plan_batches, token_bound
from evoagent.service import ReviewService


DIFF = "--- a/a.py\n+++ b/a.py\n@@ -5 +5 @@\n-old_value\n+new_value\n"


class ReviewBatchTests(unittest.TestCase):
    def test_batch_size_respects_the_smallest_budget(self):
        from evoagent.review_batches import batch_token_limit
        for tiny in range(4):
            limits = [24000, 24000, 24000, 24000]
            limits[tiny] = 1400
            self.assertLessEqual(batch_token_limit(*limits), 1400)
        self.assertGreater(batch_token_limit(12000, 20000, 32768, 24000), 5000)
        self.assertLess(batch_token_limit(12000, 20000, 32768, 8000),
                        batch_token_limit(12000, 20000, 32768, 24000))

    def test_large_lines_and_deletions_are_preserved(self):
        old = "old_" * 1000
        new = "ä中x" * 2000
        diff = (f"--- a/previous name.txt\n+++ b/new name.txt\n@@ -10 +28 @@\n-{old}\n+{new}\n"
                "--- a/removed.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-removed content\n"
                "diff --git a/picture.png b/picture.png\nBinary files a/picture.png and b/picture.png differ\n")
        batches, excluded = plan_batches(diff, 410)
        changed = [item for batch in batches for item in parse_changes(batch["diff"])[0]]
        self.assertTrue(all(token_bound(batch["diff"]) <= 410 for batch in batches))
        self.assertEqual(old, "".join(item.text for item in changed if item.side == "-" and item.line == 10))
        self.assertEqual(new, "".join(item.text for item in changed if item.side == "+" and item.line == 28))
        self.assertEqual(["removed content"], [item.text for item in changed if item.old_path == "removed.txt"])
        self.assertEqual([{"path": "picture.png", "kind": "binary"}], excluded)

    def test_inconsistent_hunk_cannot_be_marked_covered(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            plan_batches("--- a/a\n+++ b/a\n@@ -1,2 +1,2 @@\n-old\n+new\n", 410)

    def test_adaptive_split_preserves_original_long_line_offsets(self):
        content = "0123456789" * 1000
        batches, _ = plan_batches(f"--- a/a\n+++ b/a\n@@ -2,0 +3 @@\n+{content}\n", 800)
        plan = {"batches": batches}
        parent = batches[1]
        original_offset = parent["ranges"][0]["offset"]
        self.assertGreater(original_offset, 0)
        last_id = max(batch["id"] for batch in batches)
        self.assertTrue(BatchReview._split_batch(plan, 1))
        children = [batch for batch in plan["batches"] if batch["id"] > last_id]
        self.assertEqual(original_offset, children[0]["ranges"][0]["offset"])
        self.assertEqual(parse_changes(parent["diff"])[0][0].text, "".join(
            row.text for batch in children for row in parse_changes(batch["diff"])[0]
        ))


TWO_FILES = "".join(
    f"--- a/file{i}.txt\n+++ b/file{i}.txt\n@@ -1 +1 @@\n-old\n+{'abcde' * 600}\n"
    for i in range(2)
)


class TwoBatchClient(FakeAgenticClient):
    """The second file needs a different Skill and deeper review."""

    def complete_json(self, role, system, user, ledger=None, max_tokens=None):
        task = json.loads(json.loads(user)["task"])
        action = super().complete_json(role, system, user, ledger, max_tokens)
        if task.get("phase") == "delegate":
            second = "file1.txt" in task["changed_files"]
            action["risk_level"] = "high" if second else "low"
            for assignment in action["delegations"]:
                assignment["skills"] = ["performance-review" if second else "code-quality"]
        return action


class BatchedServiceTests(unittest.TestCase):
    def test_cross_file_contract_is_visible_to_workers_and_blind_critic(self):
        seen, critics = [], []
        padding = "x" * 700
        diff = ("--- a/price.py\n+++ b/price.py\n@@ -0,0 +1,3 @@\n+def total(cents):\n"
                f"+    # {padding}\n+    return cents / 100\n"
                "--- a/ui.py\n+++ b/ui.py\n@@ -0,0 +1,3 @@\n+def show(cents):\n"
                f"+    # {padding}\n+    return total(cents) / 100\n")

        class Client(FakeAgenticClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                task = json.loads(json.loads(user)["task"])
                action = super().complete_json(role, system, user, ledger, max_tokens)
                if role == "critic":
                    critics.append(task)
                if role == "correctness-reliability":
                    seen.append(task)
                    if "ui.py" in task["changed_files"] and "return cents / 100" in json.dumps(task.get("joint_review")):
                        action["findings"] = [{
                            "rule_id": "COR-INVARIANT", "severity": "medium", "path": path, "line": 3,
                            "title": "Repeated conversion", "explanation": "Both functions divide by 100",
                            "evidence": "return total(cents) / 100",
                        } for path in ("ui.py", "price.py")]
                return action

        service = self.create_service(context_diff_token_budget=512)
        service.chat_client = Client()
        result = service.create_review("org/repo", diff)
        self.assertEqual("SUCCESS", result["state"])
        self.assertEqual(2, len(seen))
        self.assertIn("return total(cents) / 100", json.dumps(seen[0].get("joint_review")))
        self.assertNotIn("task_memory", seen[0]["change_overview"])
        self.assertIn("task_memory", seen[1]["change_overview"])
        self.assertEqual(["ui.py"], [f["path"] for f in result["report"]["findings"]])
        self.assertEqual(1, len(critics))
        self.assertNotIn("task_memory", critics[0]["change_overview"])
        self.assertIn("return cents / 100", json.dumps(critics[0]["joint_review"]))
    def setUp(self):
        handle, self.path = tempfile.mkstemp(suffix=".db")
        os.close(handle)
        self.settings = Settings(
            host="127.0.0.1", port=8080, db_path=self.path, max_diff_bytes=100000,
            max_steps=8, timeout_seconds=10, llm_base_url="", llm_api_key="", llm_model="",
            github_webhook_secret="", github_token="", auto_post_review=False,
        )

    def tearDown(self):
        if hasattr(self, "service"):
            self.service.queue.close()
        os.unlink(self.path)

    def create_service(self, **options):
        self.service = enable_agentic_service(ReviewService(replace(self.settings, **options)))
        return self.service

    def test_high_risk_worker_respects_empty_skill_and_disjoint_permissions(self):
        catalogs = {}

        class Client(FakeAgenticClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                managed = json.loads(user)
                task = json.loads(managed["task"])
                action = super().complete_json(role, system, user, ledger, max_tokens)
                if task.get("phase") == "delegate":
                    action["risk_level"] = "high"
                    for assignment in action["delegations"]:
                        assignment["skills"] = [
                            "no-tools" if assignment["worker"] == "security" else "lead-only"
                        ]
                if role in ("security", "correctness-reliability"):
                    catalogs[role] = [tool["name"] for tool in managed["available_tools"]]
                return action

        with tempfile.TemporaryDirectory() as root:
            for name, allowed in (("no-tools", "[]"), ("lead-only", "[list_repository]")):
                package = Path(root, name)
                package.mkdir()
                (package / "SKILL.md").write_text(
                    f"---\nname: {name}\ndescription: Test\nallowed-tools: {allowed}\n---\nReview.",
                    encoding="utf-8",
                )
                (package / "notes.txt").write_text("Test resource", encoding="utf-8")
            service = self.create_service(skills_dir=root)
            service.chat_client = Client()
            result = service.create_review("org/repo", DIFF)
        self.assertEqual({"security": [], "correctness-reliability": []}, catalogs)
        self.assertEqual(catalogs, {
            c["name"]: c["tool_permissions"]
            for c in result["report"]["components"] if c["name"] in catalogs
        })

    def test_later_batch_risk_and_skill_reach_report_and_feedback(self):
        service = self.create_service()
        service.chat_client = TwoBatchClient()
        result = service.create_review("org/repo", TWO_FILES)
        collab = result["report"]["collaboration"]
        self.assertEqual(["low", "high"], [b["risk_level"] for b in collab["batches"]])
        self.assertEqual("high", collab["risk_level"])
        self.assertEqual(["code-quality", "performance-review"], collab["agent_skills"])
        components = {c["name"]: c for c in result["report"]["components"]}
        self.assertIn("read_file", components["security"]["tool_permissions"])
        self.assertNotIn("git_context", components["security"]["tool_permissions"])
        feedback = service.record_feedback(
            result["task_id"], "accepted", None, "Reviewed", skill_name="performance-review",
        )
        self.assertTrue(feedback["recorded"])
        with self.assertRaisesRegex(ValueError, "not used"):
            service.record_feedback(result["task_id"], "accepted", None, "", skill_name="test-quality")

    def test_rejected_findings_and_gate_totals_recalled_across_batches(self):
        class Client(TwoBatchClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                action = super().complete_json(role, system, user, ledger, max_tokens)
                if role == "correctness-reliability":
                    task = json.loads(json.loads(user)["task"])
                    action["findings"] = [{
                        "rule_id": "QUALITY-UNFINISHED", "severity": "high",
                        "path": task["changed_files"][0], "line": 1, "evidence": "abcde",
                        "title": "Unsupported finding", "explanation": "No strong evidence.",
                        "fix": "Check the change", "test": "Check the output",
                    }]
                return action

        service = self.create_service()
        service.chat_client = Client()
        result = service.create_review("org/repo", TWO_FILES)
        self.assertEqual([], result["report"]["findings"])
        episodes = service.memory.recall("default", "org/repo", "", task_id=result["task_id"])
        summary, = [m["metadata"]["summary"] for m in episodes if m["kind"] == "task_summary"]
        self.assertEqual(["file0.txt", "file1.txt"], [r["path"] for r in summary["rejected_findings"]])
        self.assertEqual(2, summary["gate_checks"]["rejected"])
        self.assertEqual(2, summary["gate_checks"]["evidence"]["rejected"])
        self.assertEqual(0, summary["gate_checks"]["accepted"])
        rejected = [m for m in episodes if m["kind"] == "finding_rejected"]
        self.assertEqual(2, len(rejected))
        self.assertTrue(all("evidence gate" in m["content"] for m in rejected))
        self.assertFalse(any(m["kind"] == "finding_approved" for m in episodes))

    def test_partial_report_counts_unfinished_batch_once_even_after_resume(self):
        class Client(FakeAgenticClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                ledger.record_model(role, self.provider, self.model,
                                    {"input_tokens": 900, "output_tokens": 100, "cost": 0.01}, 1)
                return super().complete_json(role, system, user, None, max_tokens)

        service = self.create_service(review_task_token_budget=10800)
        service.chat_client = Client()
        result = service.create_review("org/repo", TWO_FILES)
        task_id = result["task_id"]
        paused = service.batch_review.details(service.store.get(task_id), True)
        self.assertEqual("PAUSED_BUDGET", paused["state"])
        self.assertEqual(1, paused["coverage"]["completed"])
        usage = paused["partial_report"]["execution"]
        calls = paused["budget"]["calls"]
        self.assertGreater(calls, 4)  # overview + first batch + part of the second
        self.assertEqual(calls, usage["llm_calls"])
        self.assertEqual(calls, len(usage["model_call_log"]))
        self.assertEqual(calls * 900, usage["input_tokens"])
        self.assertEqual(calls * 100, usage["output_tokens"])
        self.assertEqual(calls * 1000, usage["total_tokens"])
        self.assertAlmostEqual(calls * 0.01, usage["cost_usd"])
        self.assertEqual(4, usage["completed_scope"]["llm_calls"])
        self.assertEqual("unknown", paused["partial_report"]["risk"])

        service.resume_task(task_id, "default", 64000)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            task = service.store.get(task_id)
            if task["state"] in {"FAILED", "SUCCESS"}:
                break
            time.sleep(.03)
        self.assertEqual("SUCCESS", task["state"])
        final = task["report"]["execution"]
        self.assertEqual(7, final["llm_calls"])
        self.assertEqual(7, len(final["model_call_log"]))
        self.assertEqual(7000, final["total_tokens"])
        self.assertEqual(7000, final["budget"]["charged_tokens"])

    def test_document_candidate_escalates_and_explicit_skills_disable_shortcut(self):
        diff = "--- a/docs/help.md\n+++ b/docs/help.md\n@@ -1 +1 @@\n-old\n+Welcome\n"
        service = self.create_service()

        class Client(FakeAgenticClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                action = super().complete_json(role, system, user, ledger, max_tokens)
                if role == "correctness-reliability":
                    action["findings"] = [{
                        "rule_id": "QUALITY-UNFINISHED", "severity": "low", "path": "docs/help.md",
                        "line": 1, "evidence": "Welcome", "title": "Placeholder", "explanation": "Review copy",
                    }]
                return action

        service.chat_client = Client()
        result = service.create_review("org/repo", diff)
        collab = result["report"]["collaboration"]
        self.assertEqual("escalated", collab["strategy"])
        self.assertIn("security", collab["roles"])
        self.assertIn("critic", collab["roles"])
        self.assertEqual(1, len(collab["critic_decisions"]))
        service.chat_client = FakeAgenticClient()
        forced = service.create_review("org/repo", diff, enabled_skills=["code-quality"])
        self.assertEqual("multi", forced["report"]["collaboration"]["strategy"])
        self.assertIn("lead", forced["report"]["collaboration"]["roles"])

    def test_parallel_workers_overlap_and_settle_independent_usage(self):
        rendezvous = Barrier(2, timeout=3)
        reservations = []
        service = self.create_service()

        class Client(FakeAgenticClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                if role in ("security", "correctness-reliability"):
                    rendezvous.wait()
                    reservations.append(json.loads(json.loads(user)["task"])["change_overview"]["batch_id"])
                    rendezvous.wait()
                amount = {"security": 700, "correctness-reliability": 400}.get(role, 100)
                ledger.record_model(role, self.provider, self.model, {"input_tokens": amount}, 1)
                return super().complete_json(role, system, user, None, max_tokens)

        service.chat_client = Client()
        result = service.create_review("org/repo", DIFF)
        usage = result["report"]["execution"]
        self.assertEqual([1, 1], reservations)
        self.assertEqual(1200, usage["total_tokens"])
        self.assertEqual(1200, usage["budget"]["charged_tokens"])
        self.assertEqual(0, usage["budget"]["reserved_tokens"])
        self.assertEqual(0, usage["budget"]["pending_calls"])
        self.assertEqual(3, len(usage["model_call_log"]))

    def test_tight_budget_serializes_in_assignment_order(self):
        service = self.create_service(review_task_token_budget=6200)
        workers = []

        class Client(FakeAgenticClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                if role in ("security", "correctness-reliability"):
                    workers.append((role, current_thread()))
                return super().complete_json(role, system, user, ledger, max_tokens)

        service.chat_client = Client()
        result = service.create_review("org/repo", DIFF)
        self.assertEqual("SUCCESS", result["state"])
        self.assertEqual(["security", "correctness-reliability"], [role for role, _ in workers])
        self.assertIs(workers[0][1], workers[1][1])

    def test_failed_parallel_worker_settles_without_losing_completed_sibling(self):
        service = self.create_service()
        rendezvous = Barrier(2, timeout=3)
        calls = []

        class Client(FakeAgenticClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                calls.append(role)
                if role in ("security", "correctness-reliability") and calls.count(role) == 1:
                    rendezvous.wait()
                    if role == "security":
                        ledger.record_model(role, self.provider, self.model, {}, 1, False, "offline")
                        raise RuntimeError("offline")
                return super().complete_json(role, system, user, ledger, max_tokens)

        service.chat_client = Client()
        with self.assertRaisesRegex(RuntimeError, "offline"):
            service.create_review("org/repo", DIFF, pull_request=72)
        task_id = service.store.list_tasks(tenant_id="default")[0]["id"]
        detail = service.batch_review.details(service.store.get(task_id), True)
        self.assertEqual(0, detail["budget"]["pending_calls"])
        self.assertEqual(0, detail["budget"]["reserved_tokens"])
        self.assertEqual(1, detail["budget"]["failed_model_calls"])
        self.assertGreater(detail["budget"]["charged_tokens"], detail["budget"]["reported_tokens"])
        service.resume_task(task_id, "default")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            task = service.store.get(task_id)
            if task["state"] in {"FAILED", "SUCCESS"}:
                break
            time.sleep(.03)
        self.assertEqual("SUCCESS", task["state"])
        self.assertEqual(1, calls.count("correctness-reliability"))
        self.assertEqual(2, calls.count("security"))

    def test_pressure_reduces_first_output_without_omitting_work(self):
        limits = []

        class Client(FakeAgenticClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                if role == "security":
                    limits.append(max_tokens)
                return super().complete_json(role, system, user, ledger, max_tokens)

        service = self.create_service(review_task_token_budget=15000)
        service.chat_client = Client()
        result = service.create_review("org/repo", TWO_FILES)
        batches = result["report"]["execution"]["coverage"]["batches"]
        self.assertEqual(2, len(batches))
        self.assertLess(limits[0], limits[1])
        self.assertEqual(limits, [b["allocation"]["first_output_cap"] for b in batches])

    def test_unreported_usage_only_consumes_reserved_budget(self):
        class Client(FakeAgenticClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                ledger.record_model(role, self.provider, self.model, {}, 1)
                return super().complete_json(role, system, user, None, max_tokens)

        service = self.create_service()
        service.chat_client = Client()
        result = service.create_review("org/repo", DIFF)
        execution = result["report"]["execution"]
        self.assertGreater(execution["budget"]["charged_tokens"], 0)
        self.assertEqual(0, execution["total_tokens"])
        self.assertEqual(0, execution["unlogged_calls"])
        self.assertEqual(3, execution["llm_calls"])

    def test_budget_pause_resumes_only_unfinished_and_confirmation_is_idempotent(self):
        service = self.create_service(review_task_token_budget=6200)
        calls = []

        class Client(FakeAgenticClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                task = json.loads(json.loads(user)["task"])
                calls.append((role, task.get("phase"), task.get("change_overview", {}).get("batch_id")))
                ledger.record_model(role, self.provider, self.model, {"input_tokens": 250, "output_tokens": 50}, 1)
                return super().complete_json(role, system, user, None, max_tokens=max_tokens)

        service.chat_client = Client()
        diff = "".join(f"--- a/file{i}.txt\n+++ b/file{i}.txt\n@@ -1 +1 @@\n-old\n+{'abcde' * 600}\n" for i in range(12))
        result = service.create_review("org/repo", diff)
        task_id = result["task_id"]
        self.assertEqual("PAUSED_BUDGET", result["state"])
        paused = service.batch_review.details(service.store.get(task_id), True)
        complete_ids = [b["id"] for b in paused["coverage"]["batches"] if b["status"] == "completed"]
        self.assertTrue(complete_ids)
        self.assertLess(len(complete_ids), paused["coverage"]["total"])
        self.assertFalse(paused["partial_report"]["execution"]["coverage"]["complete"])
        with self.assertRaises(ReviewConflict):
            service.accept_review(task_id, "default", "reviewer", "wrong-revision")
        before_resume = len(calls)
        service.resume_task(task_id, "default", 40000)
        deadline = time.monotonic() + 10
        task = service.store.get(task_id)
        while task["state"] not in {"FAILED", "SUCCESS"} and time.monotonic() < deadline:
            time.sleep(.03)
            task = service.store.get(task_id)
        self.assertEqual("SUCCESS", task["state"], task["error"])
        self.assertTrue(task["report"]["execution"]["coverage"]["complete"])
        self.assertFalse(set(complete_ids) & {bid for _, _, bid in calls[before_resume:]})
        self.assertFalse(any(phase == "overview" for _, phase, _ in calls[before_resume:]))
        detail = service.batch_review.details(task, True)
        accepted = service.accept_review(task_id, "default", "reviewer", detail["report_revision"])
        self.assertEqual(accepted, service.accept_review(task_id, "default", "second", detail["report_revision"]))
        self.assertEqual("reviewer", accepted["actor"])
        with self.assertRaisesRegex(ValueError, "not found"):
            service.accept_review(task_id, "other", "second", detail["report_revision"])

    def test_invalid_action_is_corrected_once_without_changing_coverage(self):
        service = self.create_service()
        corrections = []

        class Client(FakeAgenticClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                task = json.loads(json.loads(user)["task"])
                if task.get("phase") == "delegate":
                    corrections.append(system)
                    if len(corrections) == 1:
                        ledger.record_model(role, self.provider, self.model, {"input_tokens": 80, "output_tokens": 10}, 1)
                        return {"delegations": []}
                return super().complete_json(role, system, user, ledger, max_tokens=max_tokens)

        service.chat_client = Client()
        result = service.create_review("org/repo", DIFF)
        self.assertEqual(2, len(corrections))
        self.assertIn("required complete JSON object", corrections[1])
        self.assertTrue(result["report"]["execution"]["coverage"]["complete"])

    def test_prompt_passes_evaluation_without_activating_and_rejected_cannot_publish(self):
        service = self.create_service()
        store = service.store
        # Isolate the evaluation policy from the built-in examples.
        with store._connect() as connection:
            connection.execute("DELETE FROM evaluation_cases")
        store.save_evaluation_case("positive", "validation", DIFF, [{"path": "a.py", "line": 5}], "test")
        store.save_evaluation_case("clean", "holdout", DIFF.replace("new_value", "other_value"), [], "test")

        class CandidateReviewer:
            def __init__(self, prompt):
                self.prompt = prompt

            def review(self, diff, parsed):
                if "candidate" in self.prompt and "+new_value" in diff:
                    return [Finding("QUALITY-UNFINISHED", Severity.MEDIUM, "issue", "explanation", "a.py", 5,
                                    "new_value", "fix", "test")]
                return []

        service.evolution = EvolutionEngine(store, CandidateReviewer, min_cases=1, min_holdout_cases=1,
                                            max_cases=2, seed_defaults=False)
        job = service.queue_evolution("prompt", "llm-review", "default", "admin", {
            "prompt": "candidate: Review the diff and return JSON with severity, fix and test.",
        })
        deadline = time.monotonic() + 5
        running = service.evolution_job(job["job_id"], "default")
        while running["state"] in {"PENDING", "EXECUTING"} and time.monotonic() < deadline:
            time.sleep(.03)
            running = service.evolution_job(job["job_id"], "default")
        self.assertEqual("SUCCESS", running["state"], running["error"])
        self.assertEqual("ready", running["result"]["decision"])
        self.assertIsNone(service.evolution_job(job["job_id"], "other"))
        self.assertIsNone(store.get_active_skill_version("llm-review"))
        version = running["result"]["version"]["version"]
        rejected = store.save_skill_version("llm-review", "untested candidate", 1)
        with self.assertRaises(ReviewConflict):
            service.publish_version("prompt", "llm-review", rejected["version"], "default", "admin")
        service.publish_version("prompt", "llm-review", version, "default", "admin", canary_percent=10)
        self.assertIsNone(store.get_active_skill_version("llm-review"))
        service.publish_version("prompt", "llm-review", version, "default", "admin")
        self.assertEqual(version, store.get_active_skill_version("llm-review")["version"])
        self.assertEqual("stopped", store.get_deployment("default", "llm-review")["status"])
