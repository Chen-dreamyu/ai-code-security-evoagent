"""Risk scoring and Lead integration, using local fixtures only."""
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agentic_fake import FakeAgenticClient, enable_agentic_service
from evoagent.agentic_core import AgenticReviewer
from evoagent.batch_review import TaskBudgetPaused
from evoagent.config import Settings
from evoagent.risk_evaluator import RiskEvaluator
from evoagent.review_batches import parse_batch
from evoagent.service import ReviewService


DIFF = "--- a/view.py\n+++ b/view.py\n@@ -5 +8 @@\n-old_value\n+new_value\n"


def decision(scores=(1, 1, 1, 1)):
    names = ("business_sensitivity", "change_criticality", "blast_radius", "impact_severity")
    return {
        "risk_domains": ["compatibility"],
        "risk_assessment": {name: {"score": n, "reason": "Changed return value"}
                            for name, n in zip(names, scores)},
        "evidence": [{"file": "view.py", "line": 8, "line_side": "new"}],
        "missing_context": [],
    }


def evaluate(data, diff=DIFF, **kwargs):
    return RiskEvaluator.evaluate(data, parse_batch(diff), **kwargs)


class LeadRiskTests(unittest.TestCase):
    def test_boundaries_and_conflicting_model_labels(self):
        for scores, level in [
            ((0, 0, 0, 0), "low"), ((1, 1, 0, 1), "low"),
            ((1, 1, 1, 1), "normal"), ((2, 2, 1, 2), "normal"),
            ((2, 2, 2, 2), "high"), ((3, 3, 3, 3), "high"),
        ]:
            with self.subTest(scores=scores):
                data = decision(scores)
                data.update(risk_level="low" if level == "high" else "high", total=12)
                result = evaluate(data)
                self.assertEqual(sum(scores), result["total"])
                self.assertEqual(level, result["level"])
                self.assertEqual("scored", result["status"])

    def test_unknown_radius_is_not_zero_and_severe_uncertainty_escalates(self):
        data = decision((0, 1, None, 1))
        data["missing_context"] = ["Callers outside this batch"]
        result = evaluate(data)
        self.assertIsNone(result["total"])
        self.assertEqual([2, 5], result["score_range"])
        self.assertEqual("normal", result["level"])
        severe = decision((1, 1, 1, 3))
        severe["missing_context"] = ["Caller transaction boundary"]
        self.assertEqual("high", evaluate(severe)["level"])
        data["risk_assessment"]["impact_severity"]["score"] = 3
        self.assertIn("severe_missing_context", evaluate(data)["overrides"])
        self.assertEqual("high", evaluate(data)["level"])
        data["risk_assessment"]["impact_severity"]["score"] = 2
        data["risk_assessment"]["business_sensitivity"]["score"] = 2
        self.assertEqual("high", evaluate(data)["level"])  # [5,8]

    def test_invalid_data_cannot_claim_a_low_score(self):
        for invalid in [True, "2", -1, 4, 1.5, None, {}, []]:
            with self.subTest(invalid=invalid):
                data = decision((invalid, 0, 0, 0))
                data["risk_level"] = "low"
                result = evaluate(data)
                self.assertEqual("invalid", result["status"])
                self.assertEqual("normal", result["level"])
                self.assertIsNone(result["total"])
        for patch in [{"risk_assessment": {}}, {"risk_domains": ["invented"]},
                      {"evidence": []}, {"missing_context": "none"}]:
            self.assertEqual("invalid", evaluate({**decision(), **patch})["status"])
        data = decision()
        data["risk_assessment"]["blast_radius"]["reason"] = " "
        self.assertEqual("invalid", evaluate(data)["status"])

    def test_citations_must_be_changed_lines_on_the_correct_side(self):
        data = decision()
        for fields in [{"line": 5}, {"file": "other.py"}, {"line": True},
                       {"line_side": "old"}, {"line_side": []}]:
            ref = {**data["evidence"][0], **fields}
            self.assertEqual("invalid", evaluate({**data, "evidence": [ref]})["status"])
        data["evidence"] = [{"file": "before.py", "line": 5, "line_side": "old"}]
        result = evaluate(data, DIFF.replace("a/view.py", "a/before.py"))
        self.assertEqual("scored", result["status"])

    def test_high_overrides_are_additive_and_survive_invalid_data(self):
        result = evaluate({"risk_assessment": "invalid"}, policy={"risk": "high"},
                          escalated=True, scanner_high=True)
        self.assertEqual("high", result["level"])
        self.assertEqual({"planned_high", "probe_escalated", "scanner_high"}, set(result["overrides"]))
        data = decision((1, 0, 0, 0))
        for old, new, reason in [
            ("authorize(user)", "pass", "authorization_removed"),
            ("if not user.is_admin:", "pass", "authorization_removed"),
            ("@Transactional", "pass", "transaction_removed"),
            ("with lock:", "pass", "lock_removed"),
            ("if tenant_id == current:", "pass", "tenant_filter_removed"),
            ("pass", 'allowed_tools = ["*"]', "tool_permissions_expanded"),
            ("pass", 'allowed_tools = ["read", "*"]', "tool_permissions_expanded"),
        ]:
            with self.subTest(reason=reason):
                result = evaluate(data, DIFF.replace("old_value", old).replace("new_value", new))
                self.assertEqual("high", result["level"])
                self.assertIn(reason, result["overrides"])
                self.assertEqual(1, result["total"])

    def test_adding_a_guard_is_not_a_removal(self):
        for added in ("@Transactional", "with lock:", "authorize(user)", "if tenant_id == current:"):
            result = evaluate(decision(), DIFF.replace("new_value", added))
            self.assertEqual([], result["overrides"])
        self.assertEqual("invalid", evaluate({"evidence": [], "risk_level": "low"})["status"])

    def test_legacy_labels_are_identifiable(self):
        self.assertEqual("legacy", evaluate({"risk_level": "low"})["status"])
        self.assertEqual("high", evaluate({"risk_level": "high"})["level"])
        self.assertEqual("normal", evaluate({})["level"])
        self.assertEqual("high", evaluate({"risk_level": "low"}, scanner_high=True)["level"])


class ScoredClient(FakeAgenticClient):
    def __init__(self):
        self.scores = (2, 2, 2, 2)
        self.requests = []

    def complete_json(self, role, system, user, ledger=None, max_tokens=None):
        managed = json.loads(user)
        task = json.loads(managed["task"])
        self.requests.append((role, task, system, managed["available_tools"]))
        action = super().complete_json(role, system, user, ledger, max_tokens)
        if task.get("phase") == "delegate":
            action.update(decision(self.scores), risk_level="low", total=99)
        return action


class LeadRiskFlowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        settings = Settings(
            host="127.0.0.1", port=8080, db_path=str(Path(tmp.name, "test.db")),
            max_diff_bytes=100000, max_steps=8, timeout_seconds=10,
            llm_base_url="", llm_api_key="", llm_model="", github_webhook_secret="",
            github_token="", auto_post_review=False, context_diff_token_budget=512,
        )
        self.service = enable_agentic_service(ReviewService(settings))
        self.addCleanup(self.service.queue.close)
        self.client = ScoredClient()
        self.service.chat_client = self.client

    def test_score_controls_tools_and_assessment_without_an_extra_scoring_call(self):
        for scores, level in [((2, 2, 1, 2), "normal"), ((2, 2, 2, 2), "high")]:
            with self.subTest(level=level):
                self.client.scores = scores
                self.client.requests.clear()
                result = self.service.create_review("org/repo", DIFF)
                collab = result["report"]["collaboration"]
                self.assertEqual(level, collab["risk_level"])
                self.assertEqual(level, collab["lead"]["delegation"]["risk_level"])
                self.assertNotIn("total", collab["lead"]["delegation"])
                self.assertEqual(sum(scores), collab["risk_assessment"]["total"])
                phases = [t["phase"] for r, t, _, _ in self.client.requests if r == "lead"]
                self.assertEqual(["delegate", "assess-workers"] if level == "high" else ["delegate"], phases)
                for role, task, system, tools in self.client.requests:
                    self.assertEqual(task.get("phase") == "delegate", "business_sensitivity" in system)
                    if role in ("security", "correctness-reliability"):
                        self.assertEqual(level == "high", bool(tools))

    def test_budget_pause_after_delegate_reuses_the_persisted_assessment(self):
        with patch.object(AgenticReviewer, "_run_pending_assignments",
                          side_effect=TaskBudgetPaused("test pause after delegation")):
            paused = self.service.create_review("org/repo", DIFF)
        self.assertEqual("PAUSED_BUDGET", paused["state"])
        task_id = paused["task_id"]
        saved = self.service.store.load_checkpoints(task_id)
        session = next(v["state"]["session"] for k, v in saved.items() if k.endswith(":agentic-lead-session"))
        self.assertEqual("delegated", session["phase"])
        self.assertEqual(8, session["risk_assessment"]["total"])
        self.client.scores = (0, 0, 0, 0)
        with patch.object(RiskEvaluator, "evaluate", side_effect=AssertionError("rescored")):
            self.service.resume_task(task_id, "default", 10000)
            deadline = time.monotonic() + 10
            task = self.service.store.get(task_id)
            while task["state"] not in ("SUCCESS", "FAILED") and time.monotonic() < deadline:
                time.sleep(.03)
                task = self.service.store.get(task_id)
        self.assertEqual("SUCCESS", task["state"], task.get("error"))
        collab = task["report"]["collaboration"]
        self.assertEqual(session["risk_assessment"], collab["risk_assessment"])
        self.assertEqual(1, sum(t.get("phase") == "delegate" for _, t, _, _ in self.client.requests))

    def test_fast_path_skips_lead_and_does_not_invent_scores(self):
        diff = "--- a/docs/intro.md\n+++ b/docs/intro.md\n@@ -1 +1 @@\n-old\n+Welcome\n"
        collab = self.service.create_review("org/repo", diff)["report"]["collaboration"]
        self.assertEqual(["correctness-reliability"], [r for r, *_ in self.client.requests])
        self.assertNotIn("risk_assessment", collab)

    def test_linked_batches_have_separate_assessments_and_no_other_batch_code_in_lead(self):
        from review_costs import linked_diff

        class LinkedClient(ScoredClient):
            def complete_json(self, role, system, user, ledger=None, max_tokens=None):
                task = json.loads(json.loads(user)["task"])
                action = super().complete_json(role, system, user, ledger, max_tokens)
                if task.get("phase") == "delegate":
                    path, = task["changed_files"]
                    action.update(decision((1, 1, 2, 1) if path == "ui.py" else (2, 2, 2, 2)))
                    action["evidence"] = [{"file": path, "line": 3, "line_side": "new"}]
                return action

        client = LinkedClient()
        self.service.chat_client = client
        report = self.service.create_review("org/repo", linked_diff())["report"]
        batches = report["collaboration"]["batches"]
        self.assertEqual([5, 8], sorted(b["risk_assessment"]["total"] for b in batches))
        self.assertEqual("high", report["collaboration"]["risk_level"])
        for _, task, _, _ in client.requests:
            if task.get("phase") == "delegate":
                overview = task["change_overview"]
                self.assertNotIn("joint_review", task)
                self.assertNotIn("task_memory", overview)
                link = overview["heuristic_call_links"][0]
                self.assertNotIn("partial_added_lines", link)
                self.assertEqual({"show", "total"}, {link["current"]["name"], link["other"]["name"]})
