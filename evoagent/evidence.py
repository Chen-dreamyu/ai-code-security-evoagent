"""Read only previously authorized observations from the current role invocation."""
import json

from .runtime import AgentTool, ToolRegistry


def recall_registry(observations):
    records = {}
    priority = {"changed_line": 3, "read_file": 2, "symbol": 1}
    for item in reversed(observations):
        result = item.get("result")
        if not item.get("ok") or not isinstance(result, dict) or item["tool"] == "recall_evidence":
            continue
        key, output = result.get("evidence_id"), result.get("output")
        if not isinstance(key, str) or not key or len(key) > 128 or output is None:
            continue
        if isinstance(output, dict) and output.get("found") is False:
            continue
        records.setdefault(key, (item["tool"], output))
    if not records:
        return ToolRegistry(), []

    def recall(evidence_id, offset=0):
        if evidence_id not in records:
            raise ValueError("Unknown evidence in this role invocation")
        _, output = records[evidence_id]
        content = output.get("content") if isinstance(output, dict) else None
        text = content if isinstance(content, str) else json.dumps(output, ensure_ascii=False, default=str)
        return {"output": {"source_id": evidence_id, "offset": offset, "length": len(text),
                           "untrusted_excerpt": text[offset:offset + 320]}}

    ranked = sorted(records, key=lambda key: -priority.get(records[key][0], 0))
    pins = [{"evidence_id": key, "tool": records[key][0]} for key in ranked[:2]]
    registry = ToolRegistry([AgentTool(
        "recall_evidence", "Read 320 characters of previous untrusted content or JSON by ID and character offset.",
        {"type": "object", "properties": {"evidence_id": {"type": "string"},
                                         "offset": {"type": "integer", "minimum": 0}},
         "required": ["evidence_id"], "additionalProperties": False}, recall,
    )])
    return registry, pins
