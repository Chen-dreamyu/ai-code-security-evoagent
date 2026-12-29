"""Local review planning. Risk signals select depth, never assert a defect."""
import re
from collections import defaultdict
from dataclasses import dataclass, field

from .context_manager import RISK_SIGNALS
from .code_context import SemanticLayout, SymbolIndex
from .review_batches import parse_changes, plan_batches, token_bound


RANK = {"low": 0, "normal": 1, "high": 2}


class RiskAnalyzer:
    sensitive = re.compile(
        r"auth|payment|checkout|transfer|refund|transaction|billing|migration|prompt|"
        r"system.message|tool.call|credential|\.github/|\.env\b|skill\.md|agents\.md|"
        r"ignore previous|ignore all|override instruction|指令|提示词|支付|转账|鉴权|权限"
    )
    prose = re.compile(r"[\w\s.,!?，。！？、：；（）-]*")

    # Conservative signals on removed guards, not proof that an equivalent guard is absent.
    removed_guards = {
        "authorization_removed": re.compile(
            r"^(?:@(?:PreAuthorize|Secured)\b|(?:if\s+)?(?:not\s+)?(?:authorize|check_permission|require_auth)\s*\("
            r"|if\b[^:\n]{0,120}\bis_admin\b)", re.I),
        "transaction_removed": re.compile(
            r"^(?:@Transactional\b|@?transaction\.atomic\b|with\s+transaction\.atomic\b|begin\s+transaction\b)", re.I),
        "lock_removed": re.compile(
            r"^(?:(?:async\s+)?with\s+[\w.]*lock\b|synchronized\s*\(|[\w.]+\.(?:lock|acquire)\s*\()", re.I),
        "tenant_filter_removed": re.compile(
            r"^(?:if|where|and)\b[^\n]{0,240}\btenant_?id\s*(?:==?|!=|<>)", re.I),
    }
    wildcard_tools = re.compile(
        r"""^["']?allowed[_-]tools["']?\s*[:=]\s*(?:\[[^\]\n]{0,240})?["']\*["']""", re.I)

    @classmethod
    def protection_changes(cls, parsed):
        signals = set()
        for row in parsed.removed_lines:
            text = row.content.lstrip()
            for name, pattern in cls.removed_guards.items():
                if pattern.search(text):
                    signals.add(name)
        if any(cls.wildcard_tools.search(row.content.lstrip()) for row in parsed.added_lines):
            signals.add("tool_permissions_expanded")
        return sorted(signals)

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


@dataclass
class ReviewPlan:
    """A versioned, serializable plan. Existing in-flight plans keep their original batches."""
    batches: list
    metadata: list
    links: list = field(default_factory=list)

    @classmethod
    def create(cls, diff, limit, roles, options, *, symbols=None):
        root = options.get("repository_root", "")
        layout = SemanticLayout(symbols or SymbolIndex.build(diff, root))
        batches, metadata = plan_batches(diff, limit, root, layout)
        RiskAnalyzer.prioritize(diff, batches)
        default_roles = {"lead", "security", "correctness-reliability", "critic"}
        automatic = (not options.get("enabled_agents") and not options.get("enabled_skills")
                     and set(roles) == default_roles)
        workers = [r for r in ("security", "correctness-reliability") if r in roles]
        for batch in batches:
            single = automatic and batch["risk"] == "low"
            batch["strategy"] = "single" if single else "multi"
            batch["workers"] = ["correctness-reliability"] if single else workers
            # Common-case forecast based on offline prompt overhead. High-risk estimates
            # include assessment and one voting group. Tools/retries can add calls.
            calls = 1 if single else 1 + len(workers)
            if batch["risk"] == "high":
                calls += 2 + int("critic" in roles)
            batch["estimated_calls"] = calls
            cls.estimate_tokens(batch)
        return cls(batches, metadata, layout.links)

    @staticmethod
    def estimate_tokens(batch):
        batch["estimated_tokens"] = batch["estimated_calls"] * (3000 + token_bound(batch["diff"]))

    def to_dict(self):
        return {"version": 1, "batches": self.batches, "metadata": self.metadata,
                **({"links": self.links} if self.links else {})}


class BudgetAllocator:
    """Soft output targets. Only the task meter can authorize an actual reservation."""
    def __init__(self, batches, done):
        pending = [b for b in batches if b["id"] not in done]
        self.forecast = sum(b.get("estimated_tokens", 0) for b in pending)
        self.weight = sum(self._weight(b) for b in pending)

    @staticmethod
    def _weight(batch):
        return batch.get("estimated_tokens", 0) * (1 + RANK.get(batch.get("risk"), 1))

    def finish(self, batch):
        self.forecast -= batch.get("estimated_tokens", 0)
        self.weight -= self._weight(batch)

    def allocate(self, batch, remaining):
        if not self.weight:
            return {}  # Legacy review plan.
        target = max(0, remaining) * self._weight(batch) // self.weight
        cap = 2000
        if remaining < self.forecast and batch["risk"] != "high":
            # Keep enough space for a structured answer. Never trim the Diff or drop a batch.
            floor = 512 if batch["risk"] == "low" else 1024
            cap = min(cap, max(floor, 2000 * target // batch["estimated_tokens"]))
        return {"batch_id": batch["id"], "pending_estimate": self.forecast,
                "target_tokens": target, "first_output_cap": cap}
