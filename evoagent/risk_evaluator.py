"""Lead triage only. A high score selects review depth, never confirms a defect."""

from .review_planning import RiskAnalyzer


DIMENSIONS = {
    "business_sensitivity": "non-business / ordinary / core data or orders / funds, identity or agent permissions",
    "change_criticality": "cosmetic / local tweak / behavior change / weakened safeguard",
    "blast_radius": "no runtime effect / local / cross-function or file / shared API or modules",
    "impact_severity": "none / minor reversible / feature failure / loss, exposure or irreversible damage",
}
DOMAINS = ("security", "data_consistency", "concurrency", "distributed_reliability",
           "compatibility", "infrastructure")

# Only delegate pays for the rubric. The model never chooses thresholds or overrides.
RISK_PROMPT = """
In the delegate final JSON include the following top-level fields alongside delegations.
Assess the most consequential change in this batch consistently across all four dimensions.
risk_domains: array using only """ + ", ".join(DOMAINS) + """ (empty allowed).
risk_assessment: object with ALL four keys below, each {"score":0,"reason":"brief change-specific basis"}.
Use integer 0/1/2/3 respectively for each row:
""" + "\n".join(f"{key}: {scale}" for key, scale in DIMENSIONS.items()) + """
Only blast_radius may use null when unknown. Call links are heuristic. Absent hints do not prove isolation.
Use the effect of this edit, not the file name alone, for impact_severity.
missing_context: array of missing facts needed to assess this risk (empty if none).
evidence: 1-4 actual changed lines supporting the assessment, e.g.
[{"file":"src/a.py","line":12,"line_side":"new"}]. Use old path and old line for deletions.
Do not return a total or risk_level. The runtime determines review depth.
"""


class RiskEvaluator:
    """Validate Lead output and combine it with independent, monotonic high-risk rules."""

    @staticmethod
    def _validate(decision, parsed):
        assessment = decision.get("risk_assessment")
        if not isinstance(assessment, dict) or set(assessment) != set(DIMENSIONS):
            raise ValueError("dimensions")
        clean = {}
        for name in DIMENSIONS:
            item = assessment[name]
            if not isinstance(item, dict) or "score" not in item:
                raise ValueError(name)
            score, reason = item["score"], item.get("reason")
            if not (name == "blast_radius" and score is None):
                if type(score) is not int or not 0 <= score <= 3:
                    raise ValueError(name)
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(name + ".reason")
            clean[name] = {"score": score, "reason": reason.strip()[:240]}

        domains = decision.get("risk_domains")
        if not isinstance(domains, list) or len(domains) > len(DOMAINS) or any(d not in DOMAINS for d in domains):
            raise ValueError("risk_domains")
        missing = decision.get("missing_context")
        if not isinstance(missing, list) or any(not isinstance(m, str) or not m.strip() for m in missing):
            raise ValueError("missing_context")
        evidence = decision.get("evidence")
        if not isinstance(evidence, list) or not 1 <= len(evidence) <= 4:
            raise ValueError("evidence")
        # Check file, side and line together. Renames and deletions use the old path.
        refs = []
        for ref in evidence:
            if not isinstance(ref, dict):
                raise ValueError("evidence")
            path, line, side = ref.get("file"), ref.get("line"), ref.get("line_side")
            if type(line) is not int or line < 1 or side not in ("old", "new"):
                raise ValueError("evidence")
            rows = parsed.removed_lines if side == "old" else parsed.added_lines
            if not any(row.path == path and row.line == line for row in rows):
                raise ValueError("evidence")
            refs.append({"file": path, "line": line, "line_side": side})
        return {"dimensions": clean, "domains": list(dict.fromkeys(domains)), "evidence": refs,
                "missing_context": [m.strip()[:200] for m in missing[:6]]}

    @classmethod
    def evaluate(cls, decision, parsed, *, policy=None, escalated=False, scanner_high=False):
        overrides = []
        if (policy or {}).get("risk") == "high":
            overrides.append("planned_high")
        if escalated:
            overrides.append("probe_escalated")
        if scanner_high:
            overrides.append("scanner_high")
        overrides.extend(RiskAnalyzer.protection_changes(parsed))

        result = {"version": 1, "total": None, "overrides": overrides}
        legacy = str(decision.get("risk_level", "")).strip().lower()
        has_rubric = any(k in decision for k in ("risk_assessment", "missing_context", "evidence", "risk_domains"))
        if not has_rubric and legacy in ("low", "normal", "high"):
            # Old clients may only know the label protocol.
            result.update(status="legacy", level=legacy)
        else:
            try:
                result.update(cls._validate(decision, parsed))
            except ValueError as error:
                result.update(status="invalid", invalid_field=str(error),
                              level="high" if legacy == "high" else "normal")
            else:
                scores = {key: item["score"] for key, item in result["dimensions"].items()}
                known = sum(value for value in scores.values() if value is not None)
                unknown = scores["blast_radius"] is None
                upper = known + 3 if unknown else known
                # Unknown reach gets a range, never a fictitious zero or a light review.
                if unknown:
                    result.update(status="partial", score_range=[known, upper])
                else:
                    result.update(status="scored", total=known)
                if upper >= 8:
                    result["level"] = "high"
                elif unknown or known >= 4:
                    result["level"] = "normal"
                else:
                    result["level"] = "low"
                if scores["impact_severity"] == 3 and (unknown or result["missing_context"]):
                    overrides.append("severe_missing_context")

        if overrides:
            result["level"] = "high"
        return result
