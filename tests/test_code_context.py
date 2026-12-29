import unittest

from evoagent.code_context import parse_source


class CodeContextTests(unittest.TestCase):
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
