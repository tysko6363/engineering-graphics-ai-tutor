"""One tracer for every pair of revolution solids must reproduce the special families and the formulas."""
import unittest
from math import sqrt

import numpy as np
from pydantic import TypeAdapter

from app.geometry import FRONT, ISOMETRIC, TOP, Vector3, replace_plane
from app.revolution import Cut, Solid, intersect, outline_strokes, silhouette
from app.round_solids import RoundBody, outline, outline_strokes as round_outline
from app.geometry import Point3
from app.surface_intersection import PerpendicularCylinderIntersection
from app.surface_tasks import SurfaceSpec, control_task, solve_surface, sphere_control

SURFACES = TypeAdapter(SurfaceSpec)


def near_polyline(point, curves):
    best = float("inf")
    for curve in curves:
        for a, b in zip(curve.points, curve.points[1:]):
            d = b - a
            t = np.clip((point - a) @ d / max(d @ d, 1e-30), 0, 1)
            best = min(best, float(np.linalg.norm(point - a - t * d)))
    return best


def body(kind, **fields):
    return {"kind": kind, **{k: dict(zip("xyz", v)) if isinstance(v, tuple) else v for k, v in fields.items()}}


def bodies(first, second, **extra):
    return solve_surface(SURFACES.validate_python({"kind": "bodies", "first": first, "second": second, **extra}))


class SpecialFamiliesTests(unittest.TestCase):
    """The general tracer is not a new approximation: it reproduces the dedicated solvers."""

    def test_perpendicular_cylinders_match_the_dedicated_solver(self):
        task = control_task()
        reference = PerpendicularCylinderIntersection(task.first.geometry(), task.second.geometry()).curves()
        curves, residuals = intersect(Solid.cylinder((0, 0, 0), (0, 0, 100), 30),
                                      Solid.cylinder((-40, 0, 50), (40, 0, 50), 20), caps=False)
        self.assertEqual([c.closed for c in curves], [c.closed for c in reference])
        self.assertLess(max(residuals), 1e-9)
        self.assertLess(max(near_polyline(p, curves) for c in reference for p in c.points[::5]), 1e-3)

    def test_sphere_and_cylinder_match_the_dedicated_solver(self):
        reference = solve_surface(sphere_control())["scene"]["result"]["curves"]
        curves, residuals = intersect(Solid.sphere((0, 0, 0), 45), Solid.cylinder((-50, 0, 0), (50, 0, 0), 30))
        self.assertEqual(len(curves), len(reference))
        self.assertLess(max(residuals), 1e-9)
        points = [np.array(tuple(p)) for c in reference for p in c["points"][::7]]
        self.assertLess(max(near_polyline(p, curves) for p in points), 1e-3)


class ClosedFormTests(unittest.TestCase):
    def test_coaxial_cone_and_cylinder_meet_in_the_circle_the_formula_gives(self):
        curves, _ = intersect(Solid.cone((0, 0, 0), (0, 0, 100), 40), Solid.cylinder((0, 0, -10), (0, 0, 90), 10),
                              caps=False)
        (curve,) = curves
        self.assertTrue(curve.closed)
        for p in curve.points:
            self.assertAlmostEqual(p[2], 100 * (1 - 10 / 40), places=8)
            self.assertAlmostEqual(float(np.hypot(p[0], p[1])), 10, places=8)

    def test_two_spheres_meet_in_their_radical_circle(self):
        (curve,), _ = intersect(Solid.sphere((0, 0, 0), 30), Solid.sphere((40, 0, 0), 25))
        x = (30 ** 2 - 25 ** 2 + 40 ** 2) / 80
        for p in curve.points:
            self.assertAlmostEqual(p[0], x, places=9)
            self.assertAlmostEqual(float(np.hypot(p[1], p[2])), sqrt(900 - x * x), places=9)

    def test_a_tilted_cylinder_cut_level_gives_the_textbook_ellipse(self):
        axis = np.array([30, 0, 80.]) / np.linalg.norm([30, 0, 80])
        (curve,), _ = intersect(Solid.cylinder((0, 0, 0), (30, 0, 80), 20), Cut(np.array([0, 0, 40.]), np.array([0, 0, 1.])))
        center = np.array([15, 0, 40.])
        distances = [float(np.linalg.norm(p - center)) for p in curve.points]
        self.assertAlmostEqual(min(distances), 20, places=3)
        self.assertAlmostEqual(max(distances), 20 / axis[2], places=3)

    def test_a_plane_parallel_to_a_generator_gives_a_parabola_closed_by_a_base_chord(self):
        # Generator from (40,0,0) to the apex (0,0,100) has direction (-2,0,5); the plane contains it, shifted.
        cone = Solid.cone((0, 0, 0), (0, 0, 100), 40)
        plane = Cut(np.array([20, 0, 0.]), np.array([5, 0, 2.]) / sqrt(29))
        with_caps, _ = intersect(cone, plane, caps=True)
        lateral, _ = intersect(cone, plane, caps=False)
        self.assertEqual([c.closed for c in with_caps], [True])
        self.assertEqual([c.closed for c in lateral], [False])


class CapTests(unittest.TestCase):
    def test_a_cylinder_through_a_cone_base_meets_it_only_there(self):
        cone, cylinder = Solid.cone((0, 0, 0), (0, 0, 100), 40), Solid.cylinder((0, 0, -20), (0, 0, 20), 10)
        (curve,), _ = intersect(cone, cylinder, caps=True)
        self.assertTrue(curve.closed)
        self.assertLess(max(abs(p[2]) for p in curve.points), 1e-9)
        self.assertEqual(intersect(cone, cylinder, caps=False)[0], [])

    def test_a_section_through_an_end_disk_closes_with_its_chord(self):
        (curve,), residuals = intersect(Solid.cylinder((0, 0, 0), (0, 0, 50), 20),
                                        Cut(np.array([40, 0, 0.]), np.array([1, 0, 1.]) / sqrt(2)))
        self.assertTrue(curve.closed)
        self.assertLess(max(residuals), 1e-9)
        self.assertTrue(any(abs(p[2] - 50) < 1e-9 for p in curve.points))


class OutlineTests(unittest.TestCase):
    def normal_of(self, solid, point):
        along, _ = solid.coordinates(point)
        radial = point - solid.base - along * solid.axis
        radial /= np.linalg.norm(radial)
        if solid.kind == "cylinder":
            return radial
        return solid.height * radial + solid.radius * solid.axis

    def test_outline_generators_are_tangent_to_the_sight(self):
        ray = np.array([1., 2., -2.]) / 3
        for solid in (Solid.cylinder((0, 0, 0), (10, 5, 60), 15), Solid.cone((0, 0, 0), (10, 5, 60), 15)):
            generators = [path for path, closed in silhouette(solid, ray) if not closed]
            self.assertEqual(len(generators), 2)
            for path in generators:
                self.assertAlmostEqual(float(self.normal_of(solid, path[0]) @ ray), 0, places=9)

    def test_a_cone_seen_from_above_its_apex_has_only_its_base(self):
        solid = Solid.cone((0, 0, 0), (0, 0, 100), 40)
        self.assertEqual([closed for _, closed in silhouette(solid, (0.05, 0, 1))], [True])

    def test_the_isometric_cylinder_outline_is_2r_wide_across_its_axis(self):
        solid = Solid.cylinder((0, 0, 0), (0, 0, 60), 15)
        strokes = outline_strokes(solid, ISOMETRIC)
        axis = ISOMETRIC.project(Point3(0, 0, 1))
        across = np.array([-axis.y, axis.x]) / np.hypot(axis.x, axis.y)
        values = [float(np.array([p.x, p.y]) @ across) for s in strokes for p in s["points"]]
        self.assertAlmostEqual(max(values) - min(values), 30, places=3)
        self.assertTrue(any(s["hidden"] for s in strokes) and any(not s["hidden"] for s in strokes))

    def test_a_point_seen_down_its_own_generator_is_not_hidden_by_its_own_surface(self):
        cylinder = Solid.cylinder((0, 0, 0), (0, 0, 50), 20)
        self.assertFalse(cylinder.occludes(np.array([20., 0, 0]), np.array([0, 0, 1.])))
        self.assertTrue(Solid.sphere((0, 0, 10), 5).occludes(np.array([0., 0, 0]), np.array([0, 0, 1.])))


class RoundBodyViewTests(unittest.TestCase):
    def test_classical_views_keep_the_single_exact_contour(self):
        cylinder = RoundBody("cylinder", Point3(0, 0, 0), 5, 10)
        for view in (FRONT, TOP):
            (stroke,) = round_outline(cylinder, view)
            self.assertEqual(stroke["points"], [view.project(p) for p in outline(cylinder, view).points])

    def test_an_auxiliary_view_hinged_on_the_elevation_is_not_mistaken_for_the_plan(self):
        # Its paper down vector is horizontal like the plan's, but it does not look down the axis.
        view = replace_plane(FRONT, Vector3(3, 0, 4))
        strokes = round_outline(RoundBody("cylinder", Point3(0, 0, 0), 5, 10), view)
        self.assertGreater(len(strokes), 1)
        self.assertTrue(any(s["hidden"] for s in strokes))


class BodiesTaskTests(unittest.TestCase):
    def test_any_pair_with_any_axes_is_traced_and_checked(self):
        cases = [
            (body("cone", base=(0, 0, 0), apex=(0, 0, 120), radius=50),
             body("cylinder", start=(-80, 0, 40), end=(80, 0, 40), radius=15), 2),
            (body("cone", base=(0, 0, 0), apex=(0, 0, 100), radius=40),
             body("cone", base=(-70, 10, 40), apex=(60, 10, 50), radius=25), 1),
            (body("cylinder", start=(0, 0, 0), end=(10, 20, 90), radius=25),
             body("cylinder", start=(-60, 0, 40), end=(60, 30, 30), radius=12), 2),
            (body("sphere", center=(0, 0, 0), radius=30), body("cone", base=(0, 0, -50), apex=(10, 5, 60), radius=20), 2),
        ]
        for first, second, count in cases:
            with self.subTest(first=first["kind"], second=second["kind"]):
                result = bodies(first, second)
                self.assertEqual(result["outputs"]["curve_count"]["exact"], count)
                check = result["checks"][0]
                self.assertLess(max(check["max_first_residual_mm"], check["max_second_residual_mm"]), 1e-8)

    def test_the_lesson_marks_generator_hits_on_both_surfaces(self):
        result = bodies(body("cone", base=(0, 0, 0), apex=(0, 0, 120), radius=50),
                        body("cylinder", start=(-80, 0, 40), end=(80, 0, 40), radius=15))
        cone, cylinder = Solid.cone((0, 0, 0), (0, 0, 120), 50), Solid.cylinder((-80, 0, 40), (80, 0, 40), 15)
        front = next(v for v in result["scene"]["steps"][2]["views"] if v["id"] == "front")
        hits = [m for m in front["marks"] if m["label"].startswith("P")]
        self.assertTrue(hits)
        # Marks are drawn, so read them back: −x on paper is x, −z is z; the plan supplies y.
        plan = {m["label"]: m["at"] for v in result["scene"]["steps"][2]["views"] if v["id"] == "top"
                for m in v["marks"]}
        for mark in hits:
            point = np.array([-mark["at"].x, plan[mark["label"]].y, -mark["at"].y])
            self.assertLess(max(cone.residual(point), cylinder.residual(point)), 1e-8)
        front = result["scene"]["steps"][-1]["views"][0]
        self.assertTrue(any(s["role"] == "result" and s["hidden"] for s in front["strokes"]))

    def test_isometry_is_available_for_the_bodies(self):
        result = bodies(body("cylinder", start=(0, 0, 0), end=(0, 0, 60), radius=20),
                        body("plane", origin=(0, 0, 30), normal=(1, 0, 2)), axonometry="isometric")
        self.assertIn("isometric", [v["id"] for v in result["scene"]["steps"][-1]["views"]])

    def test_two_planes_are_refused_with_the_right_route(self):
        with self.assertRaisesRegex(ValueError, "intersection"):
            bodies(body("plane", origin=(0, 0, 0), normal=(0, 0, 1)), body("plane", origin=(0, 0, 0), normal=(1, 0, 0)))

    def test_the_older_surface_forms_still_validate_as_before(self):
        self.assertEqual(type(SURFACES.validate_python(control_task().model_dump())).__name__, "SurfaceTask")


if __name__ == "__main__":
    unittest.main()
