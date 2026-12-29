"""Bounded syntax facts. Never import or execute repository code."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby, islice
from functools import lru_cache
from importlib import import_module
from pathlib import Path, PurePosixPath

from tree_sitter import Language, Parser

from .review_batches import parse_changes

LANGUAGES = {".py": "python", ".java": "java", ".go": "go"}
MAX_FILE = 256 * 1024
DECLARATIONS = {
    "class_definition", "function_definition", "method_declaration", "function_declaration",
    "class_declaration", "constructor_declaration", "interface_declaration", "enum_declaration",
    "record_declaration", "type_spec",
}


@dataclass(frozen=True)
class Symbol:
    path: str
    name: str
    kind: str
    start: int
    end: int
    column: int = 0


@dataclass(frozen=True)
class Site:
    owner: Symbol
    name: str
    qualifier: str
    line: int
    call: bool


@dataclass(frozen=True)
class Syntax:
    symbols: tuple = ()
    partial: bool = False
    sites: tuple = ()


def _site(node, owner, offset):
    """Only simple identifier reads and named calls, never matches inside text."""
    parent = node.parent
    if parent.child_by_field_name("name") == node and parent.type != "method_invocation":
        return None
    qualifier = ""
    if parent.type == "method_invocation" and parent.child_by_field_name("name") == node:
        obj = parent.child_by_field_name("object")
        qualifier = obj.text.decode() if obj and obj.type == "identifier" else ""
        call = True
    else:
        expr = node
        if parent.type in ("attribute", "selector_expression"):
            if parent.named_children[-1] != node:
                return None
            expr = parent
            qualifier = parent.named_children[0].text.decode() if parent.named_children[0].type == "identifier" else ""
        call = (expr.parent.type in ("call", "call_expression")
                and expr.parent.child_by_field_name("function") == expr)
        if not call and parent.type not in ("argument_list", "return_statement", "expression_list"):
            return None
    return Site(owner, node.text.decode(), qualifier[:128], offset + node.start_point.row + 1, call)


@lru_cache(maxsize=3)
def _grammar(language):
    return Language(import_module("tree_sitter_" + language).language())


def _receiver(node):
    receiver = node.child_by_field_name("receiver")
    if not receiver or not receiver.named_children:
        return ""
    owner = receiver.named_children[0].child_by_field_name("type")
    if owner is None:
        return ""
    return owner.text.decode().lstrip("*").partition("[")[0]


def parse_source(path, source, offset=0):
    language = LANGUAGES.get(PurePosixPath(path).suffix)
    data = source.encode()
    if not language or len(data) > MAX_FILE:
        return Syntax(partial=True)
    root = Parser(_grammar(language)).parse(data).root_node
    symbols = []
    sites = []
    stack = [(root, None)]
    while stack:
        node, owner = stack.pop()
        if node.type in DECLARATIONS:
            name = node.child_by_field_name("name")
            if name and not name.is_missing:
                scope = owner.name if owner else ""
                scope = ".".join(filter(None, [scope, _receiver(node), name.text.decode()]))
                if len(scope) > 256 or len(symbols) >= 1024:
                    return Syntax(tuple(symbols), True, tuple(sites))
                owner = Symbol(path, scope, node.type, node.start_point.row + offset + 1,
                               node.end_point.row + offset + 1, node.start_point.column)
                symbols.append(owner)
        elif owner and node.type in ("identifier", "field_identifier") and node.end_byte - node.start_byte <= 256:
            site = _site(node, owner, offset)
            if site and len(sites) < 2048:
                sites.append(site)
        stack.extend((child, owner) for child in reversed(node.named_children))
    return Syntax(tuple(symbols), root.has_error or len(sites) >= 2048, tuple(sites))


class SymbolIndex:
    """One planning run. Source text and trees are discarded after extraction."""
    def __init__(self):
        self.by_file = defaultdict(list)
        self.by_name = defaultdict(list)
        self.sites = []
        self.incoming = defaultdict(list)
        self.partial = set()
        self.truncated = False

    def at(self, path, line):
        return next((s for s in reversed(self.by_file.get(path, ())) if s.start <= line <= s.end), None)

    def lookup(self, name):
        return tuple(self.by_name.get(name, ()))

    def references(self, symbol):
        return tuple(self.incoming.get(symbol, ()))

    def callers(self, symbol):
        return tuple(site for site in self.references(symbol) if site.call)

    def describe(self, name):
        targets = [s for s in self.lookup(name.split(".")[-1]) if "." not in name or s.name == name]
        selected = set(targets[:100])
        callers, callees, references = [], [], []
        for target, sites in self.incoming.items():
            for site in sites:
                if target in selected:
                    items = callers if site.call else references
                    if len(items) < 100:
                        items.append({"path": site.owner.path, "line": site.line, "symbol": site.owner.name})
                if site.call and site.owner in selected and len(callees) < 100:
                    callees.append({"path": site.owner.path, "line": site.line, "symbol": target.name,
                                    "target_path": target.path, "target_line": target.start})
        return {"symbol": name, "resolution": "heuristic", "partial": bool(self.partial or self.truncated),
                "definitions": [{"path": s.path, "line": s.start, "end": s.end, "kind": s.kind, "name": s.name}
                                for s in targets[:100]],
                "callers": callers, "callees": callees, "references": references}

    def _resolve(self):
        # These are candidate edges, not compiler-verified dispatch.
        for site in self.sites:
            choices = self.by_name.get(site.name, ())
            if not choices or len(choices) > 32:
                continue
            ext = PurePosixPath(site.owner.path).suffix
            choices = [s for s in choices if s.path.endswith(ext)]
            if site.qualifier and site.qualifier not in ("self", "this", "cls"):
                matches = [s for s in choices if site.qualifier in
                           (s.name.rpartition(".")[0], PurePosixPath(s.path).stem,
                            PurePosixPath(s.path).parent.name)]
                choices = matches or (choices if ext == ".go" else [])
            else:
                local = [s for s in choices if s.path == site.owner.path]
                scoped = [s for s in local if s.name.rpartition(".")[0] == site.owner.name.rpartition(".")[0]]
                choices = scoped or local or choices
            if len(choices) == 1:
                self.incoming[choices[0]].append(site)
        self.sites.clear()
        return self

    @staticmethod
    def _checkout(suite, path, rows):
        if not suite.repository_available or ":" in path or "\\" in path or path.startswith("/"):
            return None
        try:
            file = Path(suite._safe_path(path))
            if not file.is_file() or file.stat().st_size > MAX_FILE:
                return None
            with file.open("rb") as stream:
                source = stream.read(MAX_FILE + 1).decode("utf-8")
        except (OSError, ValueError):
            return None
        lines = source.split("\n")
        if all(1 <= r.line <= len(lines) and lines[r.line - 1].rstrip("\r") == r.text.rstrip("\r")
               for r in rows):
            return source
        return None

    @classmethod
    def build(cls, diff, root=""):
        from .repository_tools import RepositoryToolSuite

        index = cls()
        changed, excluded = defaultdict(list), set()
        for row in (parse_changes(diff)[0] if diff else ()):
            excluded.add(row.old_path)
            if row.side != "-" and PurePosixPath(row.new_path).suffix in LANGUAGES:
                changed[row.new_path].append(row)
        if not changed and not root:
            return index
        suite = RepositoryToolSuite(root, "", None)
        extra = sorted(p for p in suite._files() if p not in excluded and p not in changed
                       and PurePosixPath(p).suffix in LANGUAGES)
        paths = [*changed, *extra]
        index.truncated = len(paths) > 150
        remaining, fragments = 4 * 1024 * 1024, 512
        for path in islice(paths, 150):
            rows = changed.get(path, [])
            source = cls._checkout(suite, path, rows)
            if source is None:
                index.partial.add(path)
                groups = (list(g) for _, g in groupby(rows, key=lambda r: r.hunk))
                chunks = (("\n".join(r.text for r in group), group[0].line - 1) for group in groups)
            else:
                chunks = [(source, 0)]
            for body, offset in chunks:
                remaining -= len(body.encode())
                fragments -= 1
                if remaining < 0 or fragments < 0:
                    index.truncated = True
                    return index._resolve()
                parsed = parse_source(path, body, offset)
                index.sites.extend(parsed.sites)
                if parsed.partial:
                    index.partial.add(path)
                for symbol in parsed.symbols:
                    index.by_file[path].append(symbol)
                    index.by_name[symbol.name.split(".")[-1]].append(symbol)
        return index._resolve()


@dataclass(frozen=True)
class Edge:
    caller: Symbol
    target: Symbol
    line: int


class DependencyGraph:
    """Directed call sites with a bounded bidirectional impact query."""
    def __init__(self, index):
        self.edges = []
        self.neighbors = defaultdict(dict)
        for target, sites in index.incoming.items():
            for site in sites:
                if not site.call or site.owner == target:
                    continue
                self.edges.append(Edge(site.owner, target, site.line))
                self.neighbors[site.owner][target] = None
                self.neighbors[target][site.owner] = None

    def related(self, symbol, hops=1, limit=8):
        seen, frontier, result = {symbol}, [symbol], []
        for _ in range(min(3, hops)):
            following = []
            for current in frontier:
                for other in self.neighbors.get(current, ()):
                    if other in seen:
                        continue
                    if len(result) >= min(limit, 32):
                        return result
                    following.append(other)
                    seen.add(other)
                    result.append(other)
            frontier = following
        return result


class SemanticLayout:
    """Prefer adjacent related hunks. Only compact, changed-symbol links are checkpointed."""
    def __init__(self, index):
        self.index = index
        self.graph = DependencyGraph(index)
        self.links = []
        self.starts = {(s.path, s.start) for symbols in index.by_file.values() for s in symbols}

    def ordered(self, groups):
        from collections import deque

        by_id = {group[0].hunk: group for group in groups}
        hunks = defaultdict(dict)
        for key, rows in by_id.items():
            for row in rows:
                if row.side == "+":
                    symbol = self.index.at(row.path, row.line)
                    if symbol:
                        hunks[symbol][key] = None
        adjacent = defaultdict(dict)
        for edge in self.graph.edges:
            if edge.caller not in hunks or edge.target not in hunks:
                continue
            # Join through a representative hunk to avoid a Cartesian product.
            left, right = next(iter(hunks[edge.caller])), next(iter(hunks[edge.target]))
            adjacent[left][right] = adjacent[right][left] = None
            self.links.append({"caller": self._location(edge.caller), "target": self._location(edge.target),
                               "line": edge.line, "resolution": "heuristic"})
            if len(self.links) >= 256:
                break
        for ids in hunks.values():
            first = next(iter(ids))
            for key in ids:
                if first != key:
                    adjacent[first][key] = adjacent[key][first] = None
        seen = set()
        for key in by_id:
            if key in seen:
                continue
            queue = deque([key])
            seen.add(key)
            while queue:
                current = queue.popleft()
                yield by_id[current]
                for other in adjacent[current]:
                    if other not in seen:
                        seen.add(other)
                        queue.append(other)

    def _location(self, symbol):
        return {"path": symbol.path, "name": symbol.name, "start": symbol.start, "end": symbol.end,
                "partial": symbol.path in self.index.partial or self.index.truncated}
