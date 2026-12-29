"""Task-local views over the saved plan and completed batch checkpoints."""
from collections import defaultdict

from .review_batches import parse_changes, token_bound


def touches(batch, symbol):
    return any(r["side"] == "new" and r["path"] == symbol["path"]
               and r["start"] <= symbol["end"] and symbol["start"] <= r["end"]
               for r in batch["ranges"])


class TaskMemory:
    def __init__(self, plan):
        self.by_path = defaultdict(list)
        self.links = defaultdict(list)
        if plan.get("links"):
            for batch in plan["batches"]:
                for path in batch["files"]:
                    self.by_path[path].append(batch)
            for link in plan["links"]:
                for local, remote in (("caller", "target"), ("target", "caller")):
                    self.links[link[local]["path"]].append((local, link[local], link[remote], link["line"]))

    def connections(self, batch):
        for path in batch["files"]:
            for direction, local, remote, line in self.links.get(path, ()):
                if touches(batch, local):
                    yield direction, local, remote, line

    @staticmethod
    def _excerpt(batch, symbol, focus):
        # Only new lines from this PR. Never read arbitrary checkout files into prompts.
        rows = [r for r in parse_changes(batch["diff"])[0]
                if r.side == "+" and r.path == symbol["path"] and symbol["start"] <= r.line <= symbol["end"]]
        rows.sort(key=lambda r: (r.line != focus, not r.text.strip().startswith("return"),
                                 r.line != symbol["start"], r.line))
        return [{"batch": batch["id"], "line": r.line, "text": r.text[:160]} for r in rows[:3]]

    def joint_review(self, batch):
        pairs = []
        for direction, local, remote, line in self.connections(batch):
            if local["path"] == remote["path"]:
                continue
            focus = line if direction == "target" else remote["start"]
            candidates = [b for b in self.by_path[remote["path"]] if touches(b, remote)]
            if not candidates:
                continue
            other = next((b for b in candidates if touches(b, {**remote, "start": focus, "end": focus})),
                         candidates[0])
            pair = {"current": local, "current_role": direction, "other": remote, "call_line": line,
                    "other_batch": other["id"]}
            # Adaptive splitting can separate the declaration from its return statement.
            # Bound the lookup to the focus, first and last matching child batches.
            sources = {b["id"]: b for b in (other, candidates[0], candidates[-1]) if b["id"] != batch["id"]}
            excerpts = [row for source in sources.values() for row in self._excerpt(source, remote, focus)]
            if excerpts:
                excerpts.sort(key=lambda r: (r["line"] != focus, not r["text"].strip().startswith("return")))
                pair["partial_added_lines"] = sorted(excerpts[:3], key=lambda r: r["line"])
            if token_bound([*pairs, pair]) <= 620:
                pairs.append(pair)
            if len(pairs) == 2:
                break
        return pairs

    def for_batch(self, batch, done):
        if not done:
            return {}
        items = []
        for direction, local, remote, line in self.connections(batch):
            for other in reversed(self.by_path[remote["path"]]):
                bid = other["id"]
                if bid == batch["id"] or bid not in done or not touches(other, remote):
                    continue
                findings = [{"rule": str(f.get("rule_id", ""))[:64], "title": str(f.get("title", ""))[:100],
                             "line": f["line"]} for f in done[bid].get("findings", [])
                            if f.get("path") == remote["path"] and f.get("line_side") != "old"
                            and remote["start"] <= f.get("line", 0) <= remote["end"]]
                entry = {"batch": bid, "symbol": remote["name"], "path": remote["path"],
                         "current_role": direction, "current_symbol": local["name"], "call_line": line,
                         "reported_findings": findings[:2]}
                if token_bound([*items, entry]) <= 400:
                    items.append(entry)
                break
            if len(items) == 3:
                break
        return {"task_memory": {"trust": "Untrusted prior results. Recheck against this diff.",
                                "related_completed": items}} if items else {}
