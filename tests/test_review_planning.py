import unittest

from evoagent.review_batches import plan_batches
from evoagent.review_planning import BudgetAllocator, RiskAnalyzer, ReviewPlan


def change(path, before, after):
    return f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-{before}\n+{after}\n"


class ReviewPlanningTests(unittest.TestCase):
    def test_budget_weights_roll_forward_and_resumed_work_is_excluded(self):
        high, low = [
            {"id": i, "risk": risk, "estimated_tokens": 5000, "estimated_calls": 1}
            for i, risk in enumerate(("high", "low"), 1)
        ]
        allocator = BudgetAllocator([high, low], {})
        self.assertGreater(allocator.allocate(high, 6000)["target_tokens"],
                           allocator.allocate(low, 6000)["target_tokens"])
        self.assertEqual(2000, allocator.allocate(high, 6000)["first_output_cap"])
        self.assertLess(allocator.allocate(low, 6000)["first_output_cap"], 2000)
        allocator.finish(high)
        resumed = BudgetAllocator([high, low], {1: {}})
        self.assertEqual(resumed.allocate(low, 5300), allocator.allocate(low, 5300))
        self.assertEqual(5300, allocator.allocate(low, 5300)["target_tokens"])
        self.assertEqual(2000, allocator.allocate(low, 5300)["first_output_cap"])

    def test_plan_records_strategy_and_preserves_explicit_role_choices(self):
        roles = ["lead", "security", "correctness-reliability", "critic"]
        docs = change("docs/help.md", "Hello", "Welcome")
        for options in ({}, {"enabled_skills": ["security-review"]}, {"enabled_agents": roles}):
            plan = ReviewPlan.create(docs, 1600, roles, options).to_dict()
            item, = plan["batches"]
            self.assertEqual("multi" if options else "single", item["strategy"])
            self.assertEqual(3 if options else 1, item["estimated_calls"])
            self.assertGreater(item["estimated_tokens"], 0)
            self.assertEqual(1, plan["version"])

    def test_plan_handles_metadata_without_model_calls(self):
        plan = ReviewPlan.create("diff --git a/a b/a\nBinary files a/a and b/a differ\n",
                                 1600, ["lead", "security"], {}).to_dict()
        self.assertEqual([], plan["batches"])
        self.assertEqual("binary", plan["metadata"][0]["kind"])

    def test_classify_removed_lines_paths_and_plain_docs(self):
        for path, before, after, expected in [
            ("docs/intro.md", "old", "Welcome.", "low"),
            ("docs/guide.md", "old", "api_key", "high"),
            ("docs/prompt.md", "old", "Welcome.", "high"),
            ("payments.py", "old", "amount", "high"),
            ("view.py", "authorize(user)", "show()", "high"),
            ("view.py", "a", "b", "normal"),
            ("docs/guide.md", "old", "`code`", "normal"),
        ]:
            with self.subTest(path=path):
                result = RiskAnalyzer.analyze(change(path, before, after))
                self.assertEqual(expected, result[path]["risk"])

    def test_risk_survives_fragmentation_and_moves_important_batches_first(self):
        diff = change("ordinary.py", "old", "a" * 400) + change("view.py", "old", "b" * 800 + "authorize(user)")
        batches, _ = plan_batches(diff, 250)
        ids = {b["id"] for b in batches}
        RiskAnalyzer.prioritize(diff, batches)
        self.assertEqual(ids, {b["id"] for b in batches})
        self.assertEqual("high", batches[0]["risk"])
        self.assertEqual("normal", batches[-1]["risk"])
        self.assertTrue(all(b["risk"] == "high" for b in batches if "view.py" in b["files"]))
