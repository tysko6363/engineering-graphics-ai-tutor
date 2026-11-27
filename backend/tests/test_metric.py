"""Metric goals between lines and planes: exact values, independent residuals, named refusals."""
import unittest

from sympy import ImmutableMatrix, Rational, atan, deg, sqrt

from app.construction import ConstructionError
from app.construction_examples import node, point
from app.exact_curves import common_perpendicular, line_plane_angle, plane_perpendicular, verify
from app.goal_examples import EXAMPLES, goal
from app.goal_planner import Problem, solve


def vector(*values):
    return ImmutableMatrix([Rational(v) for v in values])


def outputs(givens, goals):
    result = solve(Problem.model_validate({"givens": givens, "goals": goals}))
    return {name: item["exact"] for name, item in result["result"]["outputs"].items()}, result


def line(name, a, b):
    return node(name, "line", (a, b))


class CommonPerpendicularTests(unittest.TestCase):
    def test_the_perpendicular_meets_both_lines_at_right_angles(self):
        first, second = (vector(0, 0, 0), vector(1, 0, 0)), (vector(0, 3, 4), vector(1, 1, 0))
        start, end = common_perpendicular(first, second)
        self.assertTrue(verify("common_perpendicular", [first, second], (start, end)))
        gap = end - start
        self.assertEqual((gap.dot(first[1]), gap.dot(second[1])), (0, 0))
        self.assertEqual(gap.dot(gap), 16)

    def test_a_general_pair_matches_the_textbook_formula(self):
        first, second = (vector(1, 2, 3), vector(2, -1, 1)), (vector(-4, 0, 5), vector(1, 3, -2))
        start, end = common_perpendicular(first, second)
        normal = first[1].cross(second[1])
        expected = abs((second[0] - first[0]).dot(normal)) / sqrt(normal.dot(normal))
        self.assertEqual(sqrt((end - start).dot(end - start)) - expected, 0)

    def test_parallel_and_intersecting_lines_are_refused_with_the_right_goal(self):
        with self.assertRaisesRegex(ValueError, "distance\\(point, line\\)"):
            common_perpendicular((vector(0, 0, 0), vector(1, 0, 0)), (vector(0, 3, 0), vector(2, 0, 0)))
        with self.assertRaisesRegex(ValueError, "intersection"):
            common_perpendicular((vector(0, 0, 0), vector(1, 0, 0)), (vector(0, 3, 0), vector(0, 1, 0)))

    def test_a_tampered_segment_fails_the_residual_check(self):
        first, second = (vector(0, 0, 0), vector(1, 0, 0)), (vector(0, 3, 4), vector(0, 1, 0))
        start, end = common_perpendicular(first, second)
        self.assertFalse(verify("common_perpendicular", [first, second], (start, end + vector(1, 0, 0))))


class PlanePerpendicularTests(unittest.TestCase):
    def test_parallel_planes_with_different_normal_lengths(self):
        first, second = (vector(0, 0, 0), vector(1, 2, 2)), (vector(9, 0, 0), vector(-2, -4, -4))
        start, end = plane_perpendicular(first, second)
        self.assertTrue(verify("plane_perpendicular", [first, second], (start, end)))
        self.assertEqual((end - start).dot(end - start), 9)

    def test_intersecting_and_coincident_planes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "не паралельні"):
            plane_perpendicular((vector(0, 0, 0), vector(0, 0, 1)), (vector(0, 0, 0), vector(0, 1, 1)))
        with self.assertRaisesRegex(ValueError, "збігаються"):
            plane_perpendicular((vector(0, 0, 0), vector(0, 0, 1)), (vector(5, 5, 0), vector(0, 0, 3)))


class LinePlaneAngleTests(unittest.TestCase):
    def test_exact_values(self):
        horizontal = (vector(0, 0, 0), vector(0, 0, 1))
        cases = {(1, 1, 0): 0, (0, 1, 1): 45, (0, 0, -5): 90, (1, 0, 2): deg(atan(2))}
        for direction, expected in cases.items():
            with self.subTest(direction=direction):
                self.assertLess(abs((line_plane_angle((vector(0, 0, 0), vector(*direction)), horizontal) - expected).evalf(30)), 1e-25)

    def test_the_angle_ignores_the_sense_of_the_line_and_of_the_normal(self):
        plane = (vector(0, 0, 0), vector(1, 2, 2))
        values = {line_plane_angle((vector(0, 0, 0), vector(*d)), (plane[0], plane[1] * s))
                  for d in ((3, 0, 4), (-3, 0, -4)) for s in (1, -1)}
        self.assertEqual(len(values), 1)


class PlannerTests(unittest.TestCase):
    def test_the_three_examples_solve_from_givens_and_goals_alone(self):
        expected = {"skew-lines-distance": {"D1": "4"}, "parallel-planes-distance": {"D": "3"},
                    "line-plane-angle": {"alpha": "0", "beta": "45"}}
        for name, values in expected.items():
            with self.subTest(example=name):
                result = solve(EXAMPLES[name][1])
                self.assertEqual({k: v["exact"] for k, v in result["result"]["outputs"].items()}, values)

    def test_the_distance_between_lines_expands_into_a_visible_perpendicular(self):
        result = solve(EXAMPLES["skew-lines-distance"][1])
        self.assertEqual([item["method"] for item in result["trace"]][:2],
                         ["common_perpendicular", "segment_length"])
        final = result["result"]["scene"]["steps"][-1]
        self.assertTrue(any(stroke["role"] == "result" for view in final["views"] for stroke in view["strokes"]))

    def test_the_angle_relation_accepts_plane_then_line(self):
        values, _ = outputs([point("A", 0, 0, 0), point("C", 0, 1, 1), node("N", "vector", values=("0", "0", "1")),
                             line("AC", "A", "C"), node("H", "plane_normal", ("A", "N"))],
                            [goal("a", "angle", "H", "AC")])
        self.assertEqual(values, {"a": "45"})

    def test_degenerate_pairs_surface_the_engine_refusal(self):
        # Parallel lines used to be refused; backtracking now measures from a point of one to the other.
        givens = [point("A", 0, 0, 0), point("B", 10, 0, 0), point("C", 0, 3, 0), point("D", 10, 3, 0),
                  line("AB", "A", "B"), line("CD", "C", "D")]
        self.assertEqual(outputs(givens, [goal("d", "distance", "AB", "CD")])[0], {"d": "3"})
        crossing = [point("A", 0, 0, 0), point("B", 10, 0, 0), point("C", 0, 3, 0),
                    line("AB", "A", "B"), line("AC", "A", "C")]
        with self.assertRaisesRegex(ConstructionError, "перетинаються"):
            outputs(crossing, [goal("d", "distance", "AB", "AC")])


if __name__ == "__main__":
    unittest.main()
