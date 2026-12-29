"""Bounded syntax facts. Never import or execute repository code."""
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import PurePosixPath

from tree_sitter import Language, Parser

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
