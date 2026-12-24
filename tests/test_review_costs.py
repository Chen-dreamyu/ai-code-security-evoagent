import unittest

from compare_review_costs import compare
from review_costs import measure, samples, replay


class ReviewCostTests(unittest.TestCase):
    def test_score_replays_per_case_without_sharing_memory(self):
        case = {"id": "example", "split": "validation", "diff": samples()["candidate"],
                "expected_findings": [{"rule_id": "SEC-EVAL", "path": "a.py", "start_line": 1,
                                       "end_line": 1, "severity": "critical", "cwe": "CWE-95"}]}
        rows = replay([case, dict(case, id="clean", diff=samples()["docs"], expected_findings=[])])
        self.assertEqual(1, rows["example"]["tp"])
        self.assertEqual(0, rows["clean"]["fp"])
        self.assertEqual(1, rows["clean"]["calls"])
        self.assertEqual(2, compare(rows, rows)["after"]["all"]["exact"])
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            compare(rows, {})

    def test_plain_document_uses_one_worker_and_sensitive_code_keeps_assessment(self):
        docs = measure(samples()["docs"])
        self.assertEqual({"correctness-reliability": 1}, docs["phases"])
        self.assertEqual(1, docs["completed"])
        sensitive = measure(samples()["sensitive"])
        self.assertEqual(1, sensitive["phases"]["assess-workers"])
        self.assertEqual(1, sensitive["phases"]["security"])

    def test_roomy_role_budget_packs_four_files_without_truncation(self):
        row = measure(samples()["medium"])
        self.assertEqual("SUCCESS", row["state"])
        self.assertEqual(1, row["batches"])
        self.assertEqual(3, row["calls"])

    def test_empty_candidates_skip_two_votes_but_keep_real_findings(self):
        ordinary = measure(samples()["ordinary"])
        self.assertEqual(3, ordinary["calls"])
        self.assertNotIn("critic", ordinary["phases"])
        self.assertNotIn("finalize", ordinary["phases"])
        candidate = measure(samples()["candidate"])
        self.assertEqual(["SEC-EVAL"], candidate["findings"])
        self.assertEqual(1, candidate["phases"]["critic"])
        self.assertEqual(1, candidate["phases"]["finalize"])

    def test_synthetic_workload_and_meter(self):
        cases = samples()
        self.assertEqual(1048576, len(cases["large"].encode()))
        row = measure(cases["ordinary"])
        self.assertEqual("SUCCESS", row["state"])
        self.assertGreater(row["input"], 0)
        self.assertGreater(row["output"], 0)
        self.assertEqual(row["input"] + row["output"], row["tokens"])
        self.assertEqual(sum(row["phases"].values()), row["calls"])
        self.assertEqual(row["batches"], row["completed"])
