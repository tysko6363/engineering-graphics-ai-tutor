"""Planes by conditions, points at a distance, solids of revolution as bodies, composite tolerances,
unequal chamfers and assembly sections."""
import unittest
from fractions import Fraction
from importlib.util import find_spec

import numpy as np
from pydantic import TypeAdapter

from app.constraints import PlaneCondition, points_at_distance, rational_root, solve_plane
from app.dimensions import tolerance_frame
from app.geometry import FRONT, TOP
from app.geometry_tasks import GeometryTask, geometry_result
from app.revolution import Cut, Solid, intersect, outline_strokes
from app.revolved import Revolved, RevolvedSurface
from app.surface_tasks import SurfaceSpec, solve_surface

GEOMETRY = TypeAdapter(GeometryTask)
SURFACES = TypeAdapter(SurfaceSpec)
CAD = find_spec("cadquery") is not None


def F(*values):
    return tuple(Fraction(v) for v in values)


def xyz(x, y, z):
    return {"x": x, "y": y, "z": z}


class PlaneByConditionsTests(unittest.TestCase):
    A = F(10, 10, 10)

    def test_parallel_to_a_line_and_perpendicular_to_a_plane(self):
        solution = solve_plane(self.A, [PlaneCondition("parallel-line", F(0, 0, 0), F(1, 0, 0)),
                                        PlaneCondition("perpendicular-plane", normal=F(0, 1, 0))])
        self.assertEqual(solution.normal, F(0, 0, 1))
        self.assertEqual(solution.offset, 10)
        self.assertTrue(all(c["passed"] for c in solution.checks))

    def test_containing_a_line_fixes_the_plane_alone(self):
        solution = solve_plane(self.A, [PlaneCondition("contains-line", F(0, 0, 0), F(0, 0, 5))])
        self.assertEqual(solution.normal, F(1, -1, 0))

    def test_perpendicular_to_a_line_fixes_it_too(self):
        solution = solve_plane(self.A, [PlaneCondition("perpendicular-line", F(0, 0, 0), F(2, 4, 6))])
        self.assertEqual((solution.normal, solution.offset), (F(1, 2, 3), 60))

    def test_dependent_and_contradictory(self):
        with self.assertRaisesRegex(ValueError, "пучок"):
            solve_plane(self.A, [PlaneCondition("parallel-line", F(0, 0, 0), F(1, 0, 0))])
        with self.assertRaisesRegex(ValueError, "суперечливі"):
            solve_plane(self.A, [PlaneCondition("contains-line", F(0, 0, 0), F(0, 0, 5)),
                                 PlaneCondition("parallel-line", F(0, 0, 0), F(1, 0, 0))])


class DistanceTests(unittest.TestCase):
    def test_a_3_4_5_triangle_gives_rational_points(self):
        points, exact, _, _ = points_at_distance(F(0, 0, 0), F(1, 0, 0), Fraction(5), centre=F(0, 3, 0))
        self.assertTrue(exact)
        self.assertEqual(points, [(-4.0, 0.0, 0.0), (4.0, 0.0, 0.0)])

    def test_an_irrational_answer_says_so_and_stays_exact(self):
        # t² + (t − 3)² = 25 on (t, t, 0): t² − 3t − 8 = 0, t = (3 ± √41)/2, written with the root.
        points, rational, _, closed = points_at_distance(F(0, 0, 0), F(1, 1, 0), Fraction(5), centre=F(0, 3, 0))
        self.assertFalse(rational)
        self.assertEqual(closed[0][:2], ["3/2 - sqrt(41)/2"] * 2)
        for p in points:
            self.assertAlmostEqual(float(np.linalg.norm(np.array(p) - [0, 3, 0])), 5, places=12)

    def test_from_a_plane(self):
        points, exact, _, _ = points_at_distance(F(0, 0, 0), F(0, 0, 1), Fraction(2), plane=(F(0, 0, 1), Fraction(10)))
        self.assertTrue(exact)
        self.assertEqual(sorted(p[2] for p in points), [8.0, 12.0])

    def test_too_far_is_refused(self):
        with self.assertRaisesRegex(ValueError, "немає"):
            points_at_distance(F(0, 0, 0), F(1, 0, 0), Fraction(2), centre=F(0, 3, 0))

    def test_rational_root(self):
        self.assertEqual(rational_root(Fraction(9, 4)), Fraction(3, 2))
        self.assertIsNone(rational_root(Fraction(2)))

    def test_the_task_checks_the_distance(self):
        result = geometry_result(GEOMETRY.validate_python({
            "kind": "points-at-distance", "p": xyz(0, 0, 0), "q": xyz(1, 0, 1), "distance": 3,
            "plane": {"origin": xyz(0, 0, 10), "normal": xyz(0, 1, 1)}}))
        self.assertTrue(result["checks"][0]["passed"])
        self.assertEqual(len(result["scene"]["points"]), 2)


class RevolvedTests(unittest.TestCase):
    VASE = Revolved.make((0, 0, 0), (0, 0, 1), [(0, 0), (20, 0), (10, 30), (25, 60), (0, 60)])

    def test_signed_distance(self):
        d = self.VASE.distance(np.array([[0, 0, 30], [10, 0, 30], [40, 0, 30], [0, 0, -5]]))
        self.assertLess(d[0], 0)
        self.assertAlmostEqual(abs(d[1]), 0, places=9)
        self.assertGreater(d[2], 0)
        self.assertAlmostEqual(d[3], 5, places=9)

    def test_a_level_plane_cuts_the_parallel_of_the_meridian(self):
        curves, residuals = intersect(self.VASE, Cut(np.array([0.0, 0, 45]), np.array([0.0, 0, 1])))
        radius = 10 + (45 - 30) / 30 * 15
        self.assertTrue(curves)
        for curve in curves:
            for p in curve.points:
                self.assertAlmostEqual(float(np.hypot(p[0], p[1])), radius, places=7)
        self.assertLess(max(residuals), 1e-9)

    def test_every_point_against_a_cylinder_lies_on_both(self):
        curves, residuals = intersect(self.VASE, Solid.cylinder((-50, 0, 40), (50, 0, 40), 8))
        self.assertEqual(len(curves), 2)
        self.assertLess(max(residuals), 1e-9)

    def test_outline_in_front_spans_the_widest_parallel(self):
        strokes = outline_strokes(self.VASE, FRONT)
        xs = [p.x for s in strokes for p in s["points"]]
        self.assertAlmostEqual(max(xs) - min(xs), 50, places=6)
        top = outline_strokes(self.VASE, TOP)
        self.assertTrue(any(s["hidden"] for s in top))  # the r = 20 rim is under the r = 25 lip

    def test_a_line_meets_it_where_the_distance_changes_sign(self):
        roots = RevolvedSurface(self.VASE).line_roots(np.array([-100.0, 0, 45]), np.array([1.0, 0, 0]))
        self.assertEqual(len(roots), 2)
        self.assertAlmostEqual(roots[0] + roots[1], 200, places=6)

    def test_a_sphere_gets_the_level_plane_lesson(self):
        result = solve_surface(SURFACES.validate_python({"kind": "bodies", "first": {
            "kind": "revolution", "base": xyz(0, 0, 0), "axis": xyz(1, 0, 2),
            "profile": [[0, 0], [20, 0], [10, 30], [25, 60], [0, 60]]},
            "second": {"kind": "sphere", "center": xyz(10, 0, 30), "radius": 18}}))
        # A level plane cuts a sphere along a circle, so the lesson is built and checked against the trace.
        self.assertEqual(result["scene"]["method"]["kind"], "parallels")
        self.assertTrue(result["checks"][0]["passed"])

    def test_bad_meridians_are_refused(self):
        with self.assertRaisesRegex(ValueError, "від'ємним"):
            Revolved.make((0, 0, 0), (0, 0, 1), [(-1, 0), (5, 5)])
        with self.assertRaisesRegex(ValueError, "на осі"):
            Revolved.make((0, 0, 0), (0, 0, 1), [(0, 0), (0, 5)])


class FrameTests(unittest.TestCase):
    def test_a_datum_system_and_a_modifier_get_their_cells(self):
        parts = tolerance_frame((0, 0), (1, 0), "position", "⌀0,1", None, lambda t, s: len(t) * s * .6,
                                datums=["A", "B", "C"], modifier="M")
        self.assertEqual([p.label[0] for p in parts], ["⌀0,1", "M", "A", "B", "C"])


@unittest.skipUnless(CAD, "CadQuery є необов'язковим extra backend[cad].")
class PartTests(unittest.TestCase):
    def test_position_with_a_datum_system_and_mmc(self):
        from app.cad_engine import CadSpec, solve_cad, toleranced_demo
        spec = toleranced_demo().model_dump()
        spec["annotations"] = spec["annotations"][:2] + [
            {"kind": "datum", "label": "C", "at": {"x": -30, "y": 0, "z": 4}},
            {"kind": "form-tolerance", "characteristic": "position", "value": 0.1, "at": {"x": 24.5, "y": -12, "z": 4},
             "datums": ["A", "C"], "modifier": "M", "view": "top"}]
        result = solve_cad(CadSpec.model_validate(spec))
        note = next(n for n in result["scene"]["annotations"] if n["kind"] == "form_tolerance")
        self.assertEqual((note["value"], note["datums"], note["modifier"]), ("⌀0,1", ["A", "C"], "M"))
        bad = dict(spec)
        bad["annotations"] = spec["annotations"][:2] + [
            {"kind": "form-tolerance", "characteristic": "parallelism", "value": 0.02, "at": {"x": 0, "y": 9, "z": 26},
             "datum": "A", "modifier": "M"}]
        with self.assertRaisesRegex(ValueError, "елемента з розміром"):
            solve_cad(CadSpec.model_validate(bad))

    def test_unequal_chamfer(self):
        from app.cad_engine import CadSpec, finished_demo, solve_cad
        spec = finished_demo().model_dump()
        spec["features"][2]["size2"] = 5
        result = solve_cad(CadSpec.model_validate(spec))
        texts = sorted(n["text"] for n in result["scene"]["annotations"] if n["kind"] == "leader_note")
        self.assertEqual(texts, ["3×5", "R6"])

    def test_assembly_section_hatches_each_part_its_own_way(self):
        from app.cad_engine import PATTERNS, CadSpec, assembly_demo, solve_cad
        spec = {**assembly_demo().model_dump(), "section_y": 0}
        result = solve_cad(CadSpec.model_validate(spec))
        section = next(v for v in result["scene"]["steps"][-1]["views"] if v["id"] == "section")
        directions = set()
        for stroke in section["strokes"]:
            if stroke["role"] == "hatch" and len(stroke["points"]) == 2:
                a, b = stroke["points"]
                directions.add(round(float(np.degrees(np.arctan2(b["y"] - a["y"], b["x"] - a["x"]))) % 180))
        self.assertGreaterEqual(len(directions), 2)
        self.assertEqual(PATTERNS[0][0] + 90, PATTERNS[1][0])


if __name__ == "__main__":
    unittest.main()
