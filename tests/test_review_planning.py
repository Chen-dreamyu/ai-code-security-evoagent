import unittest

from evoagent.review_batches import plan_batches
from evoagent.review_planning import RiskAnalyzer


def change(path, before, after):
    return f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-{before}\n+{after}\n"


class ReviewPlanningTests(unittest.TestCase):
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
