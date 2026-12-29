"""Task-local views over the saved plan and completed batch checkpoints."""
from collections import defaultdict

from .review_batches import token_bound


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
