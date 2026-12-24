import unittest

from review_costs import measure, samples


class ReviewCostTests(unittest.TestCase):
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
