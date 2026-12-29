import tempfile
import unittest
from pathlib import Path

from evoagent.code_context import SymbolIndex, parse_source


def added(path, body, start=1):
    lines = body.splitlines()
    return (f"--- a/{path}\n+++ b/{path}\n@@ -0,0 +{start},{len(lines)} @@\n"
            + "".join("+" + line + "\n" for line in lines))


class CodeContextTests(unittest.TestCase):
    def test_index_uses_matching_checkout_or_new_side_with_original_line_numbers(self):
        diff = added("x.py", "    def total(self):\n        return 3", 2)
        with tempfile.TemporaryDirectory() as root:
            file = Path(root, "x.py")
            file.write_text("class Order:\n    def total(self):\n        return 3")
            Path(root, "Y.java").write_text("class Y { int count() {return 1;} }")
            index = SymbolIndex.build(diff, root)
            self.assertEqual("Order.total", index.at("x.py", 3).name)
            self.assertEqual("Y.count", index.lookup("count")[0].name)
            file.write_text("def outdated(): pass")
            for location in (root, ""):
                index = SymbolIndex.build(diff, location)
                self.assertIn("x.py", index.partial)
                self.assertEqual(2, index.at("x.py", 3).start)
                self.assertFalse(index.lookup("outdated"))

    def test_index_never_reads_outside_root_or_deleted_files(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent, "repo")
            root.mkdir()
            Path(parent, "outside.py").write_text("def outside(): pass\nx = 1")
            Path(root, "gone.py").write_text("def gone(): pass")
            diff = added("../outside.py", "x = 1", 2) + "--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-def gone(): pass\n"
            index = SymbolIndex.build(diff, str(root))
            self.assertFalse(index.lookup("outside") or index.lookup("gone"))
    def test_declarations_have_scopes_and_one_based_lines(self):
        cases = [
            ("x.py", "class 订单:\n    def total(self):\n        return 3", "订单.total", 2, 3),
            ("X.java", "class X {\n X() {}\n int total() { return 3; }\n}", "X.total", 3, 3),
            ("x.go", "package x\ntype X struct{}\nfunc (x *X) Total() int { return 3 }", "X.Total", 3, 3),
        ]
        for path, body, name, start, end in cases:
            with self.subTest(path=path):
                parsed = parse_source(path, body)
                self.assertFalse(parsed.partial)
                self.assertEqual((name, start, end), (parsed.symbols[-1].name,
                                 parsed.symbols[-1].start, parsed.symbols[-1].end))

    def test_partial_and_unsupported_inputs(self):
        self.assertTrue(parse_source("x.py", "def broken(").partial)
        self.assertFalse(parse_source("x.txt", "def f(): pass").symbols)
        self.assertTrue(parse_source("x.py", "a" * 300000).partial)
