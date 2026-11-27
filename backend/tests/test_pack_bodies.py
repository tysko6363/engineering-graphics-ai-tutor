"""Oblique solids, angles and profile sides, tangent planes by condition, general surfaces of revolution."""
import unittest
from importlib.util import find_spec
from math import hypot

import numpy as np
from fastapi import HTTPException
from pydantic import TypeAdapter

from app.dimensions import angular
from app.geometry import FRONT, Point3, Vector3
from app.geometry_tasks import GeometryTask, geometry_result
from app.meridian import Meridian, section
from app.oblique import Oblique
from app.revolution import Cut, Solid, intersect, outline_strokes
from app.surface_tasks import SurfaceSpec, solve_surface
from app.tangent import (Surface, condition_check, contacts_parallel, contacts_through_line,
                         contacts_through_point, tangent_plane)

GEOMETRY = TypeAdapter(GeometryTask)
SURFACES = TypeAdapter(SurfaceSpec)


def xyz(x, y, z):
    return {"x": x, "y": y, "z": z}


def cut(origin, normal):
    normal = np.asarray(normal, dtype=float)
    return Cut(np.asarray(origin, dtype=float), normal / np.linalg.norm(normal))


class ObliqueTests(unittest.TestCase):
    CYL = Oblique.make("cylinder", (0, 0, 0), (-30, 0, 60), 20)
    CONE = Oblique.make("cone", (0, 0, 0), (-35, 10, 70), 25)

    def test_a_level_plane_cuts_a_circle_of_the_base_radius_on_the_slanted_axis(self):
        curves, _ = intersect(self.CYL, cut((0, 0, 30), (0, 0, 1)))
        self.assertEqual(len(curves), 1)
        centre = np.array([-15, 0, 30])
        for p in curves[0].points:
            self.assertAlmostEqual(float(np.linalg.norm(p - centre)), 20, places=9)

    def test_a_level_plane_cuts_a_cone_in_a_shrinking_circle(self):
        curves, _ = intersect(self.CONE, cut((0, 0, 35), (0, 0, 1)))
        centre = np.array([-17.5, 5, 35])
        for p in curves[0].points:
            self.assertAlmostEqual(float(np.linalg.norm(p - centre)), 12.5, places=9)

    def test_every_traced_point_lies_on_both_surfaces(self):
        curves, residuals = intersect(self.CONE, Solid.cylinder((-40, 0, 20), (40, 0, 20), 8))
        self.assertTrue(curves)
        self.assertLess(max(residuals), 1e-9)

    def test_the_front_outline_is_a_parallelogram(self):
        strokes = outline_strokes(self.CYL, FRONT)
        xs = [p.x for s in strokes for p in s["points"]]
        self.assertAlmostEqual(max(xs) - min(xs), 70, places=6)  # 40 of base plus the 30 mm lean

    def test_material_hides_and_air_does_not(self):
        sight = np.array([0.0, 1.0, 0.0])
        self.assertTrue(self.CYL.occludes((-15, -40, 30), sight))
        self.assertFalse(self.CYL.occludes((20, -40, 50), sight))

    def test_a_right_body_or_a_flat_one_is_refused(self):
        with self.assertRaisesRegex(ValueError, "прямий"):
            Oblique.make("cone", (0, 0, 0), (0, 0, 50), 10)
        with self.assertRaisesRegex(ValueError, "іншій висоті"):
            Oblique.make("cylinder", (0, 0, 0), (10, 0, 0), 10)

    def test_the_lesson_uses_generators(self):
        result = solve_surface(SURFACES.validate_python({
            "kind": "bodies", "first": {"kind": "oblique-cylinder", "base": xyz(0, 0, 0), "top": xyz(-30, 0, 60),
                                        "radius": 20},
            "second": {"kind": "plane", "origin": xyz(0, 0, 30), "normal": xyz(0.4, 0, 1)}}))
        self.assertEqual(result["scene"]["method"]["kind"], "generators")
        with self.assertRaisesRegex(ValueError, "method=auto"):
            solve_surface(SURFACES.validate_python({
                "kind": "bodies", "method": "auxiliary-planes",
                "first": {"kind": "oblique-cone", "base": xyz(0, 0, 0), "apex": xyz(-35, 10, 70), "radius": 25},
                "second": {"kind": "sphere", "center": xyz(0, 0, 20), "radius": 20}}))


class AngularTests(unittest.TestCase):
    def width(self, text, size):
        return len(text) * size * 0.6

    def test_the_arc_sweeps_the_given_angle_about_the_vertex(self):
        dimension = angular((0, 0), (10, 0), (0, -10), 90, self.width, radius=8)
        arc = dimension.lines[0].points
        self.assertTrue(all(abs(hypot(*p) - 8) < 1e-9 for p in arc))
        self.assertEqual(dimension.text, "90°")

    def test_a_reflex_angle_goes_the_long_way(self):
        dimension = angular((0, 0), (10, 0), (0, -10), 270, self.width, radius=8)
        arc = dimension.lines[0].points
        self.assertTrue(any(p[0] < -7 for p in arc))

    @unittest.skipUnless(find_spec("cadquery"), "CadQuery є необов'язковим extra backend[cad].")
    def test_angles_and_sides_are_checked_on_the_part(self):
        from app.cad_engine import CadSpec, angled_demo, solve_cad
        result = solve_cad(angled_demo())
        notes = result["scene"]["annotations"]
        angle = next(n for n in notes if n["kind"] == "angle")
        self.assertAlmostEqual(angle["value"], 135, places=9)
        sides = sorted(round(n["value"], 6) for n in notes if n["kind"] == "linear")
        self.assertEqual(sides, [16.0, 21.213203, 25.0])
        spec = angled_demo().model_dump()
        spec["annotations"] = [{"kind": "angle", "feature": "plate", "vertex": 9}]
        with self.assertRaisesRegex(ValueError, "поза ним"):
            solve_cad(CadSpec.model_validate(spec))


class TangentConditionTests(unittest.TestCase):
    SPHERE = Surface("sphere", Point3(0, 0, 40), 30)
    CONE = Surface("cone", Point3(0, 0, 0), 30, 60)
    CYLINDER = Surface("cylinder", Point3(0, 0, 0), 25, 50)

    def test_two_planes_through_a_line_missing_the_sphere(self):
        a, b = Point3(-60, 50, 40), Point3(60, 50, 60)
        contacts = contacts_through_line(self.SPHERE, a, b)
        self.assertEqual(len(contacts), 2)
        for point in contacts:
            plane = tangent_plane(self.SPHERE, point)
            self.assertTrue(all(c["passed"] for c in plane.checks))
            self.assertTrue(condition_check(plane, "through-line", (a, b))["passed"])

    def test_a_line_through_the_sphere_has_no_tangent_plane(self):
        with self.assertRaisesRegex(ValueError, "перетинає сферу"):
            contacts_through_line(self.SPHERE, Point3(-60, 0, 40), Point3(60, 0, 40))

    def test_parallel_planes_touch_at_a_diameter(self):
        first, second = contacts_parallel(self.SPHERE, Vector3(1, 1, 1))
        self.assertAlmostEqual(hypot(first.x - second.x, first.y - second.y, first.z - second.z), 60, places=9)

    def test_through_a_point_cone_planes_contain_the_apex(self):
        for point in contacts_through_point(self.CONE, Point3(50, 20, 20)):
            plane = tangent_plane(self.CONE, point)
            self.assertTrue(condition_check(plane, "through-point", Point3(50, 20, 20))["passed"])
            self.assertAlmostEqual(plane.normal.dot(point.to(self.CONE.apex)), 0, places=9)

    def test_through_a_point_cylinder_planes_are_vertical(self):
        contacts = contacts_through_point(self.CYLINDER, Point3(50, 20, 20))
        self.assertEqual(len(contacts), 2)
        for point in contacts:
            self.assertAlmostEqual(tangent_plane(self.CYLINDER, point).normal.z, 0, places=12)

    def test_a_point_inside_is_refused(self):
        with self.assertRaisesRegex(ValueError, "всередині"):
            contacts_through_point(self.CYLINDER, Point3(5, 5, 10))

    def test_the_task_returns_every_plane_and_its_condition_check(self):
        result = geometry_result(GEOMETRY.validate_python({
            "kind": "tangent-plane-condition", "solid": "sphere", "origin": xyz(0, 0, 40), "radius": 30,
            "condition": "through-line", "a": xyz(-60, 50, 40), "b": xyz(60, 50, 60)}))
        self.assertEqual(len(result["scene"]["tangent_planes"]), 2)
        self.assertEqual(sum(c["name"] == "condition_contains" for c in result["checks"]), 2)
        self.assertTrue(all(c["passed"] for c in result["checks"]))

    def test_a_sphere_through_one_point_is_underdetermined(self):
        with self.assertRaises(HTTPException) as caught:
            geometry_result(GEOMETRY.validate_python({
                "kind": "tangent-plane-condition", "solid": "sphere", "origin": xyz(0, 0, 0), "radius": 5,
                "condition": "through-point", "a": xyz(20, 0, 0)}))
        self.assertIn("безліч", caught.exception.detail)


class MeridianTests(unittest.TestCase):
    VASE = Meridian((0, 0), ((0, 0), (20, 0), (10, 30), (25, 60), (0, 60)))

    def test_a_cylinder_profile_cut_by_a_vertical_plane_gives_its_rectangle(self):
        body = Meridian((0, 0), ((0, 0), (10, 0), (10, 20), (0, 20)))
        (curve,) = section(body, (1, 0, 0), 6)
        ys = [p[1] for p in curve.points]
        self.assertAlmostEqual(max(ys), 8, places=9)  # √(10² − 6²)
        self.assertTrue(curve.closed)

    def test_points_lie_on_the_meridian_and_the_plane(self):
        for normal, offset in (((1, 0, 0), 5), ((0, 1, 2), 60), ((1, 0, 1), 40)):
            for curve in section(self.VASE, normal, offset):
                for p in curve.points:
                    self.assertLess(self.VASE.residual(Point3(*map(float, p))), 1e-9)
                    self.assertLess(abs(float(np.dot(normal, p)) - offset) / np.linalg.norm(normal), 1e-9)

    def test_a_level_plane_cuts_a_parallel(self):
        (curve,) = section(self.VASE, (0, 0, 1), 30)
        self.assertTrue(all(abs(hypot(p[0], p[1]) - 10) < 1e-9 for p in curve.points))

    def test_the_task_outlines_the_meridian(self):
        result = geometry_result(GEOMETRY.validate_python({
            "kind": "revolution-section", "profile": [[0, 0], [20, 0], [10, 30], [25, 60], [0, 60]],
            "plane": {"origin": xyz(5, 0, 0), "normal": xyz(1, 0, 0.6)}}))
        front = next(v for v in result["scene"]["steps"][-1]["views"] if v["id"] == "front")
        xs = [p.x for s in front["strokes"] if s["role"] == "given" for p in s["points"]]
        self.assertAlmostEqual(max(xs) - min(xs), 50, places=9)
        self.assertTrue(all(c["passed"] for c in result["checks"]))

    def test_section_visibility_follows_the_material(self):
        from app.geometry import TOP, sight
        from app.meridian import hidden_at
        body = Meridian((0, 0), ((0, 0), (20, 0), (10, 30), (25, 60), (0, 60)))
        front, top = tuple(sight(FRONT)), tuple(sight(TOP))
        # The waist faces the viewer on its near side and away on the far side.
        self.assertFalse(hidden_at(body, (0, 15, 15), front))
        self.assertTrue(hidden_at(body, (0, -15, 15), front))
        # A face seen edge-on is its own outline, not hidden by itself; from above the top disk hides the waist.
        self.assertFalse(hidden_at(body, (5, 10, 0), front))
        self.assertTrue(hidden_at(body, (15, 0, 15), top))
        self.assertFalse(hidden_at(body, (5, 0, 60), top))
        # A ray grazing the outline of the bulge does not hide.
        self.assertFalse(hidden_at(body, (-25, 0, 60 - 1e-9), front))
        result = geometry_result(GEOMETRY.validate_python({
            "kind": "revolution-section", "profile": [[0, 0], [20, 0], [10, 30], [25, 60], [0, 60]],
            "plane": {"origin": xyz(5, 0, 20), "normal": xyz(1, 0, 0.6)}}))
        views = {v["id"]: v for v in result["scene"]["steps"][-1]["views"]}
        plan = [s for s in views["top"]["strokes"] if s["role"] == "result"]
        # In plan only the chord on the top disk shows; everything below it is hidden by the disk.
        self.assertTrue(all(abs(p.y) < 25 for s in plan if not s.get("hidden") for p in s["points"]))
        self.assertTrue([s for s in plan if s.get("hidden")] and [s for s in plan if not s.get("hidden")])
        # Symmetric about y = 0: in front the visible and hidden halves carry the same curve length.
        def length(strokes):
            return sum(hypot(b.x - a.x, b.y - a.y) for s in strokes for a, b in zip(s["points"], s["points"][1:]))
        front_strokes = [s for s in views["front"]["strokes"] if s["role"] == "result"]
        check = next(c for c in result["checks"] if c["name"] == "section_visibility")
        self.assertGreater(check["hidden_length_mm"]["front"], 0)
        self.assertTrue(all(c["passed"] for c in result["checks"]))
        self.assertGreater(length([s for s in front_strokes if not s.get("hidden")]), 0)

    def test_level_planes_cut_a_polyhedron_along_a_polygon(self):
        spec = TypeAdapter(SurfaceSpec).validate_python({"kind": "bodies", "first": {
            "kind": "revolution", "base": xyz(0, 0, 0), "axis": xyz(0, 0, 1),
            "profile": [[0, 0], [20, 0], [10, 30], [25, 60], [0, 60]]}, "second": {
            "kind": "pyramid", "base": [xyz(-40, -10, 5), xyz(40, -10, 5), xyz(0, 25, 5)], "apex": xyz(0, 0, 70)}})
        result = solve_surface(spec)
        agreement = next(c for c in result["checks"] if c["kind"] == "auxiliary_agreement")
        self.assertEqual(agreement["method"], "parallels")
        self.assertGreater(agreement["points"], 8)
        self.assertTrue(any("многокутнику" in step["explanation"] for step in result["scene"]["steps"]))

    def test_a_negative_radius_is_refused(self):
        with self.assertRaises(Exception):
            GEOMETRY.validate_python({"kind": "revolution-section", "profile": [[-1, 0], [5, 5]],
                                      "plane": {"origin": xyz(0, 0, 0), "normal": xyz(1, 0, 0)}})


if __name__ == "__main__":
    unittest.main()
