"""Planning with backtracking: guarded fallbacks, acute angles of lines and planes, projection of a line."""
import unittest

from app.construction import ConstructionError, Constraint, Node, Plan, run
from app.construction_examples import node, point
from app.goal_examples import EXAMPLES, goal
from app.goal_planner import METHODS, Problem, solve


def line(name, a, b):
    return node(name, "line", (a, b))


def outputs(givens, goals):
    result = solve(Problem.model_validate({"givens": givens, "goals": goals}))
    return {k: v["exact"] for k, v in result["result"]["outputs"].items()}, result


class ExampleTests(unittest.TestCase):
    def test_examples_give_exact_values(self):
        expected = {"parallel-lines-distance": {"d": "5"}, "line-plane-distance": {"d": "4"},
                    "line-line-angle": {"phi": "45"}, "plane-plane-angle": {"phi": "45"},
                    "line-projection": {"l": [["0", "0", "0"], ["4", "3", "0"]]}}
        for name, values in expected.items():
            with self.subTest(example=name):
                result = solve(EXAMPLES[name][1])
                self.assertEqual({k: v["exact"] for k, v in result["result"]["outputs"].items()}, values)


class BacktrackingTests(unittest.TestCase):
    def test_general_method_first_fallback_only_after_its_failure(self):
        result = solve(EXAMPLES["parallel-lines-distance"][1])
        tracking = result["result"]["scene"]["planning"]["backtracking"]
        self.assertEqual(tracking["plans_tried"], 2)
        self.assertIn("не єдиний", tracking["rejected"][0])
        self.assertEqual(result["plan"]["constraints"], [{"kind": "parallel", "args": ["AB", "CD"]}])
        self.assertTrue(any(item.get("requires") == ["parallel(AB, CD)"] for item in result["trace"]))

    def test_skew_lines_never_take_the_parallel_fallback(self):
        # From a point of one skew line to the other is longer than the true distance: it must not be used.
        values, result = outputs([point("A", 0, 0, 0), point("B", 1, 0, 0), point("C", 0, 0, 5), point("D", 0, 1, 5),
                                  line("l", "A", "B"), line("m", "C", "D")], [goal("d", "distance", "l", "m")])
        self.assertEqual(values, {"d": "5"})
        self.assertEqual(result["result"]["scene"]["planning"]["backtracking"]["plans_tried"], 1)
        self.assertEqual(result["plan"]["constraints"], [])

    def test_crossing_lines_name_every_refused_method(self):
        with self.assertRaisesRegex(ConstructionError, "Спосіб 1: Прямі перетинаються.*Спосіб 2: l і m не паралельні"):
            outputs([point("A", 0, 0, 0), point("B", 1, 0, 0), point("C", 0, 1, 0),
                     line("l", "A", "B"), line("m", "A", "C")], [goal("d", "distance", "l", "m")])

    def test_line_across_a_plane_has_no_distance(self):
        givens = [point("O", 0, 0, 0), point("C", 0, 3, 4), point("D", 1, 3, 5), node("N", "vector", values=("0", "0", "1")),
                  line("m", "C", "D"), node("p", "plane_normal", ("O", "N"))]
        with self.assertRaisesRegex(ConstructionError, r"intersection\(m, p\)"):
            outputs(givens, [goal("d", "distance", "m", "p")])

    def test_line_across_a_plane_projects_to_a_point(self):
        givens = [point("O", 0, 0, 0), point("C", 2, 3, 4), point("D", 2, 3, 9), node("N", "vector", values=("0", "0", "1")),
                  line("m", "C", "D"), node("p", "plane_normal", ("O", "N"))]
        with self.assertRaisesRegex(ConstructionError, "вироджується в точку"):
            outputs(givens, [goal("l", "projection", "m", "p")])

    def test_every_fallback_is_guarded_or_cannot_be_wrong(self):
        # Several methods for one signature: all but the first carry an exact precondition.
        seen = {}
        for method in METHODS:
            key = (method.relation, method.types)
            if key in seen:
                with self.subTest(method=key):
                    self.assertTrue(method.requires)
            seen.setdefault(key, method)


class AngleTests(unittest.TestCase):
    def test_line_angles_are_acute_whatever_the_orientation(self):
        for d in ((-1, 1, 0), (1, -1, 0), (1, 1, 0), (-1, -1, 0)):
            with self.subTest(direction=d):
                values, _ = outputs([point("A", 0, 0, 0), point("B", 1, 0, 0), point("C", 0, 0, 5), point("D", *d[:2], 5),
                                     line("l", "A", "B"), line("m", "C", "D")], [goal("a", "angle", "l", "m")])
                self.assertEqual(values, {"a": "45"})

    def test_plane_angle_ignores_the_sense_of_the_normals(self):
        for m in (("0", "1", "1"), ("0", "-1", "-1")):
            with self.subTest(normal=m):
                values, _ = outputs([point("O", 0, 0, 0), node("N", "vector", values=("0", "0", "1")),
                                     node("M", "vector", values=m), node("p", "plane_normal", ("O", "N")),
                                     node("q", "plane_normal", ("O", "M"))], [goal("a", "angle", "p", "q")])
                self.assertEqual(values, {"a": "45"})


class ParallelConstraintTests(unittest.TestCase):
    def plan(self, a, b, kinds):
        nodes = [Node(id="A", op="point", args=[], values=["0", "0", "0"]), Node(id="B", op="point", args=[], values=["1", "0", "0"]),
                 Node(id="C", op="point", args=[], values=["0", "1", "0"]), Node(id="D", op="point", args=[], values=list(b)),
                 Node(id="E", op="point", args=[], values=list(a))]
        nodes += kinds
        return nodes

    def test_parallel_checks_exactly(self):
        base = [Node(id="A", op="point", args=[], values=["0", "0", "0"]), Node(id="B", op="point", args=[], values=["1", "0", "0"]),
                Node(id="C", op="point", args=[], values=["0", "1", "0"]), Node(id="D", op="point", args=[], values=["0", "0", "1"]),
                Node(id="E", op="point", args=[], values=["2", "0", "1"]), Node(id="F", op="point", args=[], values=["2", "1", "1"]),
                Node(id="l", op="line", args=["A", "B"], values=[]), Node(id="m", op="line", args=["D", "E"], values=[]),
                Node(id="n", op="line", args=["E", "F"], values=[]), Node(id="p", op="plane", args=["A", "B", "C"], values=[])]
        ok = Plan(scheme="first-angle", nodes=base, outputs=["l"],
                  constraints=[Constraint(kind="parallel", args=["l", "m"]), Constraint(kind="parallel", args=["n", "p"])])
        run(ok)
        with self.assertRaisesRegex(ConstructionError, "не паралельні"):
            run(Plan(scheme="first-angle", nodes=base, outputs=["l"], constraints=[Constraint(kind="parallel", args=["l", "n"])]))


if __name__ == "__main__":
    unittest.main()
