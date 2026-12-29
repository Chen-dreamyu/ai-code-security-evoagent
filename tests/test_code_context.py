import tempfile
import unittest
from pathlib import Path

from evoagent.code_context import SymbolIndex, parse_source


def added(path, body, start=1):
    lines = body.splitlines()
    return (f"--- a/{path}\n+++ b/{path}\n@@ -0,0 +{start},{len(lines)} @@\n"
            + "".join("+" + line + "\n" for line in lines))


class CodeContextTests(unittest.TestCase):
    def test_joint_review_reuses_code_already_in_the_same_batch(self):
        from evoagent.review_planning import ReviewPlan
        from evoagent.task_memory import TaskMemory
        from review_costs import linked_diff

        plan = ReviewPlan.create(linked_diff(), 1100, [], {}).to_dict()
        batch, = plan["batches"]
        pairs = TaskMemory(plan).joint_review(batch)
        self.assertTrue(pairs)
        self.assertFalse(any("partial_added_lines" in pair for pair in pairs))

    def test_related_batches_rebind_after_dynamic_split(self):
        from evoagent.batch_review import BatchReview
        from evoagent.review_planning import ReviewPlan
        from evoagent.task_memory import TaskMemory
        from review_costs import linked_diff

        plan = ReviewPlan.create(linked_diff(), 1100, [], {}).to_dict()
        self.assertEqual(1, len(plan["batches"]))
        self.assertTrue(BatchReview._split_batch(plan, 0))
        children = plan["batches"]
        self.assertNotIn(1, [b["id"] for b in children])
        second = children[-1]
        first = next(b for b in children if "return cents / 100" in b["diff"])
        memory = TaskMemory(plan)
        pair, = memory.joint_review(second)
        self.assertTrue(any(r["batch"] == first["id"] and "return cents / 100" in r["text"]
                            for r in pair["partial_added_lines"]))
        related = memory.for_batch(second, {first["id"]: {"findings": []}})
        self.assertEqual(first["id"], related["task_memory"]["related_completed"][0]["batch"])

    def test_java_and_go_link_across_files(self):
        from evoagent.review_planning import ReviewPlan

        for diff in [
            added("A.java", "class A { int render(){return B.total();} }")
            + added("B.java", "class B { static int total(){return 42;} }"),
            added("a.go", "package shop\nfunc Render() int {return Total()}")
            + added("b.go", "package shop\nfunc Total() int {return 42}"),
        ]:
            plan = ReviewPlan.create(diff, 1024, [], {}).to_dict()
            link, = plan["links"]
            self.assertNotEqual(link["caller"]["path"], link["target"]["path"])

    def test_linked_cost_probe_counts_worker_inputs_with_both_functions(self):
        from review_costs import measure_linked

        result = measure_linked()
        self.assertEqual("SUCCESS", result["state"])
        self.assertEqual(2, result["completed"])
        self.assertEqual(4, result["paired_worker_inputs"])
        self.assertEqual(7, result["calls"])

    def test_symbol_tool_queries_the_multilingual_index_as_hints_only(self):
        from evoagent.gates import FindingGate
        from evoagent.repository_tools import RepositoryToolSuite

        diff = (added("Price.java", "class Price { static int total(){return 42;} }")
                + added("UI.java", "class UI { int render(){return Price.total();} }")
                + added("x.go", "package x\nfunc Total() int {return 42}"))
        suite = RepositoryToolSuite("", diff, None)
        tools = suite.registry("security", {"symbol"})
        result = tools.invoke("symbol", {"name": "Price.total"})
        self.assertNotIn(result["tool"], FindingGate.STRONG_EVIDENCE_TOOLS)
        self.assertEqual("UI.java", result["output"]["callers"][0]["path"])
        self.assertEqual("Price.total", suite.symbol("render")["output"]["callees"][0]["symbol"])
        self.assertEqual("x.go", suite.symbol("Total")["output"]["definitions"][0]["path"])
        self.assertFalse(suite.registry("security", set()).names())

    def test_task_memory_rebuilds_from_completed_linked_batches_only(self):
        import json
        from evoagent.review_planning import ReviewPlan
        from evoagent.task_memory import TaskMemory

        diff = (added("ui.py", "def show(): return total()") + added("z.py", "def other(): return 0")
                + added("cost.py", "def total(): return 100"))
        plan = ReviewPlan.create(diff, 100, [], {}).to_dict()
        first, second, third = plan["batches"]
        memory = TaskMemory(plan)
        self.assertEqual({}, memory.for_batch(second, {}))
        done = {first["id"]: {"findings": [{"path": "ui.py", "line": 1, "title": "units", "evidence": "raw"}]}}
        view = memory.for_batch(second, done)
        self.assertIn("units", json.dumps(view))
        self.assertNotIn("raw", json.dumps(view))
        self.assertEqual({}, memory.for_batch(third, done))
        self.assertEqual(view, TaskMemory(json.loads(json.dumps(plan))).for_batch(second, done))
        self.assertEqual({}, TaskMemory({"batches": [first]}).for_batch(first, done))

    def test_plan_packs_linked_hunks_before_unrelated_code_without_losing_lines(self):
        from evoagent.review_planning import ReviewPlan
        from evoagent.review_batches import parse_changes, token_bound

        diff = (added("ui.py", "def show(): return total()") + added("z.py", "def other(): return 0")
                + added("cost.py", "def total(): return 100"))
        plan = ReviewPlan.create(diff, 153, [], {}).to_dict()
        self.assertEqual(["ui.py", "cost.py"], plan["batches"][0]["files"])
        self.assertEqual([1, 3], [r["hunk"] for r in plan["batches"][0]["ranges"]])
        self.assertEqual("total", plan["links"][0]["target"]["name"])
        actual = []
        for batch in plan["batches"]:
            self.assertLessEqual(token_bound(batch["diff"]), 153)
            actual.extend(r.text for r in parse_changes(batch["diff"])[0])
        self.assertCountEqual(actual, [r.text for r in parse_changes(diff)[0]])

    def test_oversize_hunk_breaks_before_next_function_if_possible(self):
        from evoagent.review_planning import ReviewPlan

        body = "def first():\n    return '" + "a"*120 + "'\ndef second():\n    return '" + "b"*120 + "'"
        plan = ReviewPlan.create(added("code.py", body), 130, [], {})
        self.assertEqual([(1, 2), (3, 4)], [(r["start"], r["end"]) for b in plan.batches for r in b["ranges"]])

    def test_graph_traverses_both_directions_without_revisiting_cycles(self):
        from evoagent.code_context import DependencyGraph

        index = SymbolIndex.build(added("prices.py", "def a(): return b()\ndef b(): return a() + c()\ndef c(): return 1"))
        graph = DependencyGraph(index)
        a, b, c = (index.lookup(name)[0] for name in "abc")
        self.assertEqual([b], graph.related(a))
        self.assertEqual([b, c], graph.related(a, hops=2))
        self.assertEqual([b], graph.related(c, hops=2, limit=1))
        self.assertEqual([("a", "b", 1), ("b", "a", 2), ("b", "c", 2)],
                         sorted((e.caller.name, e.target.name, e.line) for e in graph.edges))

    def test_resolves_call_sites_and_distinguishes_bare_references(self):
        for path, source, name in [
            ("x.py", "def total(): return 1\ndef render(): return total()", "total"),
            ("X.java", "class X {int total(){return 1;} int show(){return total();}}", "total"),
            ("x.go", "package x\nfunc Total() int { return 1 }\nfunc Show() int { return Total() }", "Total"),
        ]:
            index = SymbolIndex.build(added(path, source))
            target, = index.lookup(name)
            call, = index.callers(target)
            self.assertEqual(path, call.owner.path)
            self.assertEqual(len(source.splitlines()), call.line)
        source = "def total(): pass\ndef use():\n    # total()\n    text='total()'\n    return map(total, [])"
        index = SymbolIndex.build(added("x.py", source))
        target, = index.lookup("total")
        self.assertFalse(index.callers(target))
        self.assertEqual([5], [s.line for s in index.references(target)])

    def test_resolves_module_qualifier_but_skips_ambiguous_calls(self):
        diff = added("a.py", "def total(): pass") + added("b.py", "def total(): pass")
        index = SymbolIndex.build(diff + added("c.py", "def use():\n    total()\n    a.total()"))
        a, b = index.lookup("total")
        self.assertEqual([3], [call.line for call in index.callers(a)])
        self.assertFalse(index.callers(b))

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
