import json
import unittest

from evoagent.agentic_core import BoundedRole
from evoagent.context_manager import ContextManager
from evoagent.runtime import AgentTool, ToolRegistry
from evoagent.telemetry import ExecutionLedger


class EvidenceTests(unittest.TestCase):
    def test_input_limit_trims_joint_review_before_splitting_diff(self):
        from evoagent.batch_review import MeteredClient

        context = ContextManager(input_token_budget=1024)
        meter = dict.fromkeys(("charged_tokens", "reserved_tokens", "reported_tokens", "calls",
                               "input_tokens", "output_tokens", "cost_usd", "failed_model_calls"), 0)
        seen = []

        class Client:
            def complete_json(self, role, system, user, ledger, max_tokens):
                seen.append(json.loads(json.loads(user)["task"]))
                ledger.record_model(role, "fake", "fake", {"input_tokens": 100}, 1)
                return {"action": "final", "findings": []}

        client = MeteredClient(Client(), context, {}, meter, 8000, lambda m: None, lambda: False)
        request = {"task": json.dumps({"diff": "current", "joint_review": {"pairs": ["x" * 3500]}})}
        client.complete_role("security", "", json.dumps(request), ExecutionLedger("agentic"), 500, 8000, False)
        self.assertEqual([{"diff": "current"}], seen)
        self.assertEqual(0, meter["reserved_tokens"])

    def test_pinned_id_survives_summary_and_fetches_original_slice_once(self):
        requests, reads = [], []

        class Client:
            def complete_json(self, role, system, user, ledger, max_tokens):
                requests.append(json.loads(user))
                if len(requests) == 1:
                    return {"action": "tool", "tool": "read_file"}
                if len(requests) == 2:
                    return {"action": "tool", "tool": "recall_evidence",
                            "arguments": {"evidence_id": "read_file:1", "offset": 5000}}
                return {"action": "final"}

        def read():
            reads.append(1)
            return {"evidence_id": "read_file:1", "output": {"content": "x"*5000 + "original-tail" + "y"*5000}}

        registry = ToolRegistry([AgentTool("read_file", "", {}, read)])
        role = BoundedRole("security", "", Client(), 8000, 60, 3,
                           ContextManager(observation_token_budget=350))
        result = role.run("{}", registry, ExecutionLedger("agentic"))
        self.assertNotIn("pinned_evidence", requests[0])
        self.assertIn("read_file:1", json.dumps(requests[1]["pinned_evidence"]))
        self.assertNotIn("original-tail", json.dumps(requests[1]["observations"]))
        self.assertIn("original-tail", json.dumps(requests[2]["observations"]))
        self.assertEqual([1], reads)
        self.assertEqual(["read_file"], registry.names())
        self.assertEqual(10013, len(result["_observations"][0]["result"]["output"]["content"]))

    def test_recall_is_local_and_cannot_mint_evidence(self):
        from evoagent.evidence import recall_registry

        def item(i):
            return {"ok": True, "tool": "changed_line", "step": i,
                    "result": {"evidence_id": str(i), "output": {"found": True, "content": "value"}}}
        registry, pins = recall_registry([item(1), item(2), item(3)])
        self.assertEqual(2, len(pins))
        self.assertNotIn("evidence_id", registry.invoke("recall_evidence", {"evidence_id": "1"}))
        with self.assertRaises(ValueError):
            registry.invoke("recall_evidence", {"evidence_id": "other-role"})
        self.assertEqual([], recall_registry([])[0].names())
        self.assertFalse(recall_registry([{**item(1), "ok": False}])[1])
