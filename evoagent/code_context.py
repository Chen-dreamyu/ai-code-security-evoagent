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


@dataclass(frozen=True)
class Syntax:
    symbols: tuple = ()
    partial: bool = False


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
    stack = [(root, "")]
    while stack:
        node, scope = stack.pop()
        if node.type in DECLARATIONS:
            name = node.child_by_field_name("name")
            if name and not name.is_missing:
                scope = ".".join(filter(None, [scope, _receiver(node), name.text.decode()]))
                if len(scope) > 256 or len(symbols) >= 1024:
                    return Syntax(tuple(symbols), True)
                symbols.append(Symbol(path, scope, node.type, node.start_point.row + offset + 1,
                                      node.end_point.row + offset + 1))
        stack.extend((child, scope) for child in reversed(node.named_children))
    return Syntax(tuple(symbols), root.has_error)


class SymbolIndex:
    """One planning run. Source text and trees are discarded after extraction."""
    def __init__(self):
        self.by_file = defaultdict(list)
        self.by_name = defaultdict(list)
        self.partial = set()
        self.truncated = False

    def at(self, path, line):
        return next((s for s in reversed(self.by_file.get(path, ())) if s.start <= line <= s.end), None)

    def lookup(self, name):
        return tuple(self.by_name.get(name, ()))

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
        for row in parse_changes(diff)[0]:
            excluded.add(row.old_path)
            if row.side != "-" and PurePosixPath(row.new_path).suffix in LANGUAGES:
                changed[row.new_path].append(row)
        if not changed:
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
                    return index
                parsed = parse_source(path, body, offset)
                if parsed.partial:
                    index.partial.add(path)
                for symbol in parsed.symbols:
                    index.by_file[path].append(symbol)
                    index.by_name[symbol.name.split(".")[-1]].append(symbol)
        return index
