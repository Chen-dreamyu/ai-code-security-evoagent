"""Local review planning. Risk signals select depth, never assert a defect."""
import re
from collections import defaultdict

from .context_manager import RISK_SIGNALS
from .review_batches import parse_changes


RANK = {"low": 0, "normal": 1, "high": 2}


class RiskAnalyzer:
    sensitive = re.compile(
        r"auth|payment|checkout|transfer|refund|transaction|billing|migration|prompt|"
        r"system.message|tool.call|credential|\.github/|\.env\b|skill\.md|agents\.md|"
        r"ignore previous|ignore all|override instruction|指令|提示词|支付|转账|鉴权|权限"
    )
    prose = re.compile(r"[\w\s.,!?，。！？、：；（）-]*")

    @classmethod
    def analyze(cls, diff):
        # Inspect both sides before long lines are split. Only plain docs qualify for single review.
        by_file = defaultdict(list)
        rows, metadata = parse_changes(diff)
        for row in rows:
            if row.side != " ":
                by_file[row.path].append(row)
        result = {}
        for path, changes in by_file.items():
            names = {p.lower() for row in changes for p in (row.old_path, row.new_path) if p != "/dev/null"}
            content = "\n".join(row.text for row in changes)
            text = ("\n".join(sorted(names)) + "\n" + content.lower())
            signals = {name for name, _, needles in RISK_SIGNALS if any(n in text for n in needles)}
            if cls.sensitive.search(text):
                signals.add("sensitive-domain")
            risk = "normal"
            if signals & {"dynamic-execution", "secrets", "authorization", "injection",
                          "sensitive-domain", "concurrency", "dependencies"}:
                risk = "high"
            elif (not signals and not metadata and len(names) == 1 and len(content) <= 2000
                  and path.lower().startswith("docs/") and path.lower().endswith((".txt", ".md", ".rst"))
                  and cls.prose.fullmatch(content)):
                risk = "low"
            result[path] = {"risk": risk, "risk_signals": sorted(signals)}
        return result

    @classmethod
    def prioritize(cls, diff, batches):
        risks = cls.analyze(diff)
        for batch in batches:
            items = [risks[path] for path in batch["files"]]
            batch["risk"] = max((item["risk"] for item in items), key=RANK.get)
            batch["risk_signals"] = sorted({s for item in items for s in item["risk_signals"]})
        # Stable within a risk tier, including any existing structural prioritization.
        batches.sort(key=lambda batch: -RANK[batch["risk"]])
