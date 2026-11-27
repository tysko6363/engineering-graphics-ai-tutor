"""A torus is quartic; its sections are checked against closed forms, not against the tracer."""
import unittest
from math import hypot, sqrt

import numpy as np
from pydantic import TypeAdapter, ValidationError

from app.geometry import FRONT, TOP
from app.revolution import Cut, Solid, intersect, outline_strokes
from app.surface_tasks import SurfaceSpec, solve_surface
from app.torus import Torus, TorusSurface, plane_levels

SURFACES = TypeAdapter(SurfaceSpec)
RING = Torus.ring((0, 0, 0), (0, 0, 1), 40, 15)
TORUS = {"kind": "torus", "center": {"x": 0, "y": 0, "z": 0}, "axis": {"x": 0, "y": 0, "z": 1},
         "major": 40, "minor": 15}


def cut(origin, normal):
    normal = np.asarray(normal, dtype=float)
    return Cut(np.asarray(origin, dtype=float), normal / np.linalg.norm(normal))


def bodies(first, second):
    return solve_surface(SURFACES.validate_python({"kind": "bodies", "first": first, "second": second}))


class SectionTests(unittest.TestCase):
    def test_a_level_plane_cuts_two_parallels(self):
        curves, residuals = intersect(RING, cut((0, 0, 5), (0, 0, 1)))
        self.assertEqual(len(curves), 2)
        expected = sorted((40 - sqrt(200), 40 + sqrt(200)))
        for curve, radius in zip(sorted(curves, key=lambda c: hypot(*c.points[0][:2])), expected):
            self.assertTrue(curve.closed)
            for point in curve.points:
                self.assertAlmostEqual(hypot(point[0], point[1]), radius, places=9)
                self.assertAlmostEqual(point[2], 5, places=9)
        self.assertLess(max(residuals), 1e-9)

    def test_a_plane_through_the_axis_cuts_two_meridian_circles(self):
        curves, _ = intersect(RING, cut((0, 0, 0), (1, 0, 0)))
        self.assertEqual(len(curves), 2)
        for curve in curves:
            centre = np.array([0, 40 if curve.points[0][1] > 0 else -40, 0])
            for point in curve.points:
                self.assertAlmostEqual(float(np.linalg.norm(point - centre)), 15, places=9)

    def test_the_bitangent_plane_gives_villarceau_circles_of_radius_R(self):
        # A plane through the centre touching the tube twice cuts two circles of radius R centred
        # ±r from the centre. They cross where the plane touches, so the traced loops may switch
        # between them there: each point is checked against either circle.
        slope = 15 / sqrt(40 ** 2 - 15 ** 2)
        curves, _ = intersect(RING, cut((0, 0, 0), (-slope, 0, 1)))
        self.assertTrue(curves)
        centres = (np.array([0., 15, 0]), np.array([0., -15, 0]))
        for curve in curves:
            for point in curve.points:
                gap = min(abs(float(np.linalg.norm(point - c)) - 40) for c in centres)
                self.assertLess(gap, 1e-6)

    def test_a_plane_missing_the_torus_gives_nothing(self):
        curves, _ = intersect(RING, cut((0, 0, 20), (0, 0, 1)))
        self.assertEqual(curves, [])


class BodyTests(unittest.TestCase):
    def test_every_point_against_a_cylinder_lies_on_both_surfaces(self):
        cylinder = Solid.cylinder((-60, 0, 0), (60, 0, 0), 10)
        curves, residuals = intersect(RING, cylinder)
        self.assertEqual(len(curves), 4)
        self.assertLess(max(residuals), 1e-9)
        for curve in curves:
            for point in curve.points:
                self.assertLess(RING.residual(point), 1e-9)
                self.assertAlmostEqual(hypot(point[1], point[2]), 10, places=9)

    def test_a_concentric_sphere_cuts_parallels(self):
        torus = Torus.ring((0, 0, 0), (1, 0, 2), 40, 15)
        curves, _ = intersect(torus, Solid.sphere((0, 0, 0), 30))
        self.assertEqual(len(curves), 2)
        for curve in curves:
            # On |p| = 30 the tube gives ρ² + h² = 900 with (ρ − 40)² + h² = 225, so ρ = 2275/80.
            heights = [float(np.asarray(p) @ torus.axis) for p in curve.points]
            self.assertLess(max(heights) - min(heights), 1e-9)
            self.assertAlmostEqual(abs(heights[0]), sqrt(900 - (2275 / 80) ** 2), places=9)

    def test_a_line_meets_the_torus_four_times(self):
        roots = TorusSurface(RING).line_roots(np.array([-100., 0, 0]), np.array([1., 0, 0]))
        self.assertEqual(sorted(round(-100 + r, 9) for r in roots), [-55, -25, 25, 55])


class OutlineTests(unittest.TestCase):
    def test_seen_along_its_axis_the_outline_is_two_circles(self):
        strokes = outline_strokes(RING, TOP)
        radii = sorted({round(hypot(p.x, p.y), 6) for s in strokes for p in s["points"]})
        self.assertEqual((radii[0], radii[-1]), (25, 55))
        self.assertFalse(any(s["hidden"] for s in strokes))

    def test_seen_side_on_the_inner_meridian_halves_are_hidden(self):
        strokes = outline_strokes(RING, FRONT)
        self.assertTrue(any(s["hidden"] for s in strokes))
        xs = [p.x for s in strokes for p in s["points"]]
        self.assertAlmostEqual(max(xs), 55, places=6)
        self.assertAlmostEqual(min(xs), -55, places=6)

    def test_material_hides_and_the_hole_does_not(self):
        sight = np.array([0., 0, 1])  # from the point towards the viewer above
        self.assertTrue(RING.occludes((40, 0, -30), sight))
        self.assertFalse(RING.occludes((0, 0, -30), sight))
        self.assertFalse(RING.occludes((40, 0, 30), sight))


class LessonTests(unittest.TestCase):
    def test_level_planes_cut_parallels_whose_points_lie_on_the_section(self):
        plane = cut((0, 0, 0), (0, 1, 2))
        for level in plane_levels(RING, plane):
            for point in level["points"]:
                self.assertLess(RING.residual(point), 1e-9)
                self.assertLess(abs(plane.value(point)), 1e-9)

    def test_the_section_lesson_agrees_with_the_traced_curve(self):
        result = bodies(TORUS, {"kind": "plane", "origin": {"x": 0, "y": 0, "z": 0},
                                "normal": {"x": 0, "y": 1, "z": 2}})
        self.assertEqual(result["scene"]["method"]["kind"], "parallels")
        agreement = next(c for c in result["checks"] if c["kind"] == "auxiliary_agreement")
        self.assertEqual(agreement["method"], "parallels")
        self.assertGreater(agreement["points"], 10)
        self.assertLess(agreement["max_gap_to_traced_curve_mm"], 0.05)

    def test_a_sphere_is_taught_by_level_planes(self):
        # Level planes cut any sphere along circles: the torus takes the lesson of a solid of revolution.
        result = bodies(TORUS, {"kind": "sphere", "center": {"x": 40, "y": 0, "z": 10}, "radius": 12})
        self.assertEqual(result["scene"]["method"]["kind"], "parallels")
        agreement = next(c for c in result["checks"] if c["kind"] == "auxiliary_agreement")
        self.assertLess(agreement["max_surface_residual_mm"], 1e-6)

    def test_a_body_pair_says_it_was_traced_not_constructed(self):
        # A skew cylinder: level planes cut it along ellipses and its axis misses the torus axis.
        result = bodies(TORUS, {"kind": "cylinder", "start": {"x": -60, "y": 35, "z": -3},
                                "end": {"x": 60, "y": 30, "z": 6}, "radius": 6})
        self.assertEqual(result["scene"]["method"]["kind"], "net")
        self.assertIn("не будується", " ".join(s["explanation"] for s in result["scene"]["steps"]))

    def test_a_named_auxiliary_method_is_refused_for_a_torus(self):
        with self.assertRaisesRegex(Exception, "method=auto"):
            solve_surface(SURFACES.validate_python({
                "kind": "bodies", "first": TORUS, "method": "concentric-spheres",
                "second": {"kind": "sphere", "center": {"x": 0, "y": 0, "z": 0}, "radius": 30}}))


class InputTests(unittest.TestCase):
    def test_a_torus_needs_positive_radii(self):
        with self.assertRaisesRegex(ValueError, "додатними"):
            Torus.ring((0, 0, 0), (0, 0, 1), 10, 0)


SPINDLE = Torus.ring((0, 0, 0), (0, 0, 1), 10, 15)


class ClosedTorusTests(unittest.TestCase):
    """r ≥ R: the tube crosses the axis; the inner lemon is material, not surface."""

    def test_the_equator_plane_cuts_only_the_outer_parallel(self):
        curves, residuals = intersect(SPINDLE, cut((0, 0, 0), (0, 0, 1)))
        radii = {round(hypot(p[0], p[1]), 6) for c in curves for p in c.points}
        self.assertEqual(radii, {25.0})
        self.assertLess(max(residuals), 1e-9)
        self.assertEqual(SPINDLE.parallels_at(0), [25])

    def test_a_plane_through_the_axis_keeps_only_the_outer_arcs(self):
        curves, residuals = intersect(SPINDLE, cut((0, 0, 0), (0, 1, 0)))
        points = [p for c in curves for p in c.points]
        self.assertTrue(points)
        self.assertLess(max(residuals), 1e-9)
        for x, y, z in points:
            # On the circle about (±10, 0) on the far side of the axis from the other: never inside the lemon.
            self.assertAlmostEqual(hypot(abs(x) - 10, z), 15, places=6)
            self.assertGreaterEqual(abs(x), -1e-9)
        # Each arc stops within a cell of the net short of the cusps on the axis, z = ±√(15² − 10²).
        x, _, z = min(points, key=lambda p: abs(p[0]))
        self.assertLess(abs(x), 1)
        self.assertLess(abs(abs(z) - sqrt(125)), 0.6)

    def test_seen_along_the_axis_the_outline_is_one_circle(self):
        strokes = outline_strokes(SPINDLE, TOP)
        radii = {round(hypot(p.x, p.y), 6) for s in strokes for p in s["points"]}
        self.assertEqual(radii, {25.0})

    def test_a_line_through_the_lemon_meets_the_surface_twice(self):
        roots = TorusSurface(SPINDLE).line_roots(
            np.array([0.0, 0.0, -40.0]), np.array([0.0, 0.0, 1.0]))
        self.assertEqual([round(t, 6) for t in roots], [round(40 - sqrt(125), 6), round(40 + sqrt(125), 6)])

    def test_the_lesson_uses_the_one_parallel_left(self):
        levels = plane_levels(SPINDLE, cut((5, 0, 0), (1, 0, 0)))
        for level in levels:
            self.assertTrue(all(radius > 0 for radius in level["radii"]))
            for point in level["points"]:
                self.assertLess(SPINDLE.residual(point), 1e-9)

    def test_horn_and_spindle_bodies_solve(self):
        for minor in (10, 15):
            out = bodies({**TORUS, "major": 10, "minor": minor},
                         {"kind": "plane", "origin": {"x": 4, "y": 0, "z": 0}, "normal": {"x": 1, "y": 0, "z": 0.3}})
            self.assertTrue(all(c.get("passed", True) for c in out["checks"]))

    def test_unknown_fields_are_rejected(self):
        with self.assertRaises(ValidationError):
            SURFACES.validate_python({"kind": "bodies", "first": {**TORUS, "tube": 3},
                                      "second": {"kind": "plane", "origin": TORUS["center"],
                                                 "normal": {"x": 0, "y": 0, "z": 1}}})


if __name__ == "__main__":
    unittest.main()


class TangencyTests(unittest.TestCase):
    """A touch has no sign change, so marching squares alone would lose it."""
    torus = Torus.ring((0, 0, 0), (0, 0, 1), 40, 15)

    def test_a_sphere_touching_the_outer_equator_gives_one_point(self):
        curves = intersect(self.torus, Solid.sphere((65, 0, 0), 10))[0]
        self.assertEqual([len(c.points) for c in curves], [1])
        self.assertLess(np.linalg.norm(np.asarray(curves[0].points[0]) - (55, 0, 0)), 1e-6)

    def test_a_cylinder_lying_on_the_torus_touches_it_twice(self):
        curves = intersect(self.torus, Solid.cylinder((-80, 0, 25), (80, 0, 25), 10))[0]
        points = sorted(float(c.points[0][0]) for c in curves)
        self.assertEqual(len(points), 2)
        self.assertTrue(np.allclose(points, (-40, 40), atol=1e-6))

    def test_an_inscribed_sphere_touches_along_a_circle(self):
        curves = intersect(self.torus, Solid.sphere((0, 0, 0), 25))[0]
        self.assertEqual(len(curves), 1)
        self.assertTrue(curves[0].closed)
        radii = [hypot(p[0], p[1]) for p in curves[0].points]
        self.assertLess(max(abs(r - 25) for r in radii), 1e-6)

    def test_the_lesson_agrees_with_a_touch(self):
        result = solve_surface(SURFACES.validate_python({
            "kind": "bodies", "first": {"kind": "torus", "center": {"x": 0, "y": 0, "z": 0},
                                        "axis": {"x": 0, "y": 0, "z": 1}, "major": 40, "minor": 15},
            "second": {"kind": "sphere", "center": {"x": 65, "y": 0, "z": 0}, "radius": 10}}))
        self.assertEqual(result["outputs"]["isolated_count"]["exact"], 1)
        self.assertTrue(next(c for c in result["checks"] if c["kind"] == "auxiliary_agreement")["passed"])
