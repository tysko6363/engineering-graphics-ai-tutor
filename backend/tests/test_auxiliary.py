"""Auxiliary planes and concentric spheres: the family follows from rules and agrees with the tracer."""
import re
import unittest

import numpy as np
from pydantic import TypeAdapter

from app.auxiliary import apex, construct, families
from app.revolution import Solid, intersect
from app.surface_tasks import SurfaceSpec, solve_surface

SURFACES = TypeAdapter(SurfaceSpec)
LEVEL_CONE = Solid.cone((0, 0, 0), (0, 0, 120), 50)
LEVEL_CYLINDER = Solid.cylinder((-80, 0, 40), (80, 0, 40), 15)
MEETING_CYLINDER = Solid.cylinder((-60, 0, 10), (60, 0, 70), 12)
PAIRS = {
    "cone and level cylinder": (LEVEL_CONE, LEVEL_CYLINDER),
    "cones with skew axes": (Solid.cone((0, 0, 0), (0, 0, 100), 40), Solid.cone((-70, 10, 40), (60, 10, 50), 25)),
    "cylinders with skew axes": (Solid.cylinder((0, 0, 0), (10, 20, 90), 25),
                                 Solid.cylinder((-60, 0, 40), (60, 30, 30), 12)),
    "cone and cylinder, axes meet": (Solid.cone((0, 0, 0), (0, 0, 100), 40), MEETING_CYLINDER),
    "cone and cylinder, general": (Solid.cone((0, 0, 0), (0, 0, 100), 40),
                                   Solid.cylinder((-60, 8, 30), (60, -4, 45), 10)),
    "sphere and tilted cone": (Solid.sphere((0, 0, 0), 30), Solid.cone((0, 0, -50), (10, 5, 60), 20)),
    "two spheres": (Solid.sphere((0, 0, 0), 30), Solid.sphere((40, 0, 0), 25)),
}


def as_task(solid):
    if solid.kind == "sphere":
        return {"kind": "sphere", "center": dict(zip("xyz", map(float, solid.base))), "radius": solid.radius}
    end = solid.base + solid.height * solid.axis
    names = ("start", "end") if solid.kind == "cylinder" else ("base", "apex")
    return {"kind": solid.kind, names[0]: dict(zip("xyz", map(float, solid.base))),
            names[1]: dict(zip("xyz", map(float, end))), "radius": solid.radius}


def lesson(first, second, method="auto"):
    return solve_surface(SURFACES.validate_python({"kind": "bodies", "first": as_task(first),
                                                   "second": as_task(second), "method": method}))


class FamilyRuleTests(unittest.TestCase):
    def test_every_pair_has_a_family_cutting_both_bodies_simply(self):
        for name, (a, b) in PAIRS.items():
            with self.subTest(pair=name):
                self.assertTrue(families(a, b))

    def test_parallel_axes_with_a_level_cylinder_take_level_planes(self):
        family = families(LEVEL_CONE, LEVEL_CYLINDER)[0]
        self.assertEqual(family.kind, "parallel")
        self.assertAlmostEqual(abs(family.direction[2]), 1, places=12)
        self.assertIn("площини рівня", family.reason)

    def test_two_cones_take_the_pencil_through_both_apexes(self):
        a, b = PAIRS["cones with skew axes"]
        family = families(a, b)[0]
        self.assertEqual(family.kind, "pencil")
        for point in (apex(a), apex(b)):
            offset = point - family.origin
            self.assertLess(np.linalg.norm(np.cross(offset, family.direction)), 1e-9)

    def test_meeting_axes_take_concentric_spheres_about_their_common_point(self):
        family = families(*PAIRS["cone and cylinder, axes meet"])[0]
        self.assertEqual(family.kind, "spheres")
        # The cone's axis is x = y = 0; the cylinder's passes through it at z = 40.
        np.testing.assert_allclose(family.origin, (0, 0, 40), atol=1e-9)


class AgreementTests(unittest.TestCase):
    """Two independent methods, one curve."""

    def test_points_of_every_family_lie_on_both_surfaces_and_on_the_traced_curve(self):
        for name, (a, b) in PAIRS.items():
            curves, _ = intersect(a, b, caps=False)
            tolerance = 1e-6 * max(a.scale, b.scale)
            for family in families(a, b):
                with self.subTest(pair=name, family=family.kind):
                    levels = construct(a, b, family, curves, lambda p: max(a.residual(p), b.residual(p)), tolerance)
                    points = [p for level in levels for p in level["points"]]
                    self.assertTrue(points)
                    self.assertLess(max(max(a.residual(p), b.residual(p)) for p in points), 1e-9)

    def test_the_lesson_reports_the_agreement_it_checked(self):
        for name, (a, b) in PAIRS.items():
            with self.subTest(pair=name):
                check = next(c for c in lesson(a, b)["checks"] if c["kind"] == "auxiliary_agreement")
                self.assertTrue(check["passed"])
                self.assertLess(check["max_gap_to_traced_curve_mm"], 0.005 * max(a.scale, b.scale))

    def test_extreme_levels_give_the_extreme_points(self):
        check = lesson(LEVEL_CONE, LEVEL_CYLINDER)
        points = [m["at"] for v in check["scene"]["steps"][-1]["views"] if v["id"] == "front" for m in v["marks"]]
        heights = [-p.y for p in points]
        self.assertAlmostEqual(max(heights), 55, places=6)
        self.assertAlmostEqual(min(heights), 25, places=6)


class LessonTests(unittest.TestCase):
    def test_points_are_numbered_in_pairs_as_on_paper(self):
        scene = lesson(LEVEL_CONE, LEVEL_CYLINDER)["scene"]
        labels = {m["label"] for frame in scene["steps"] for v in frame["views"] for m in v["marks"]
                  if m["role"] == "result"}
        self.assertTrue(labels)
        self.assertTrue(all(re.fullmatch(r"P\d{2}[AB]", label) for label in labels))

    def test_level_planes_show_as_traces_only_where_they_are_projecting(self):
        scene = lesson(LEVEL_CONE, LEVEL_CYLINDER)["scene"]
        before = scene["steps"][-2]["views"]
        construction = {v["id"]: [s for s in v["strokes"] if s["role"] == "construction"] for v in before}
        # On the elevation a horizontal plane is a straight trace: every point of it has one height.
        flats = [s for s in construction["front"] if len({round(p.y, 6) for p in s["points"]}) == 1
                 and len(s["points"]) >= 4]
        self.assertTrue(flats)
        self.assertFalse([s for s in construction["top"] if len(s["points"]) == 5 and s.get("closed")])

    def test_spheres_are_drawn_only_on_the_view_parallel_to_both_axes(self):
        scene = lesson(PAIRS["cone and cylinder, axes meet"][0], MEETING_CYLINDER)["scene"]
        before = {v["id"]: v for v in scene["steps"][-2]["views"]}
        self.assertTrue([s for s in before["front"]["strokes"] if s["role"] == "construction"])
        for name in ("top", "right"):
            self.assertFalse([s for s in before[name]["strokes"] if s["role"] == "construction"])
            self.assertTrue(before[name]["marks"])
        self.assertEqual(scene["method"]["kind"], "spheres")

    def test_the_requested_method_is_used_or_refused_by_name(self):
        self.assertEqual(lesson(*PAIRS["cone and cylinder, axes meet"], method="auxiliary-planes")
                         ["scene"]["method"]["kind"], "pencil")
        with self.assertRaisesRegex(ValueError, "осі якого перетинаються|осі яких перетинаються"):
            lesson(*PAIRS["cones with skew axes"], method="concentric-spheres")
        with self.assertRaisesRegex(ValueError, "Для перерізу площиною"):
            solve_surface(SURFACES.validate_python({
                "kind": "bodies", "first": as_task(LEVEL_CONE), "method": "auxiliary-planes",
                "second": {"kind": "plane", "origin": {"x": 0, "y": 0, "z": 30}, "normal": {"x": 1, "y": 0, "z": 2}}}))

    def test_generators_remain_available_on_request(self):
        scene = lesson(LEVEL_CONE, LEVEL_CYLINDER, method="generators")["scene"]
        self.assertEqual(scene["method"]["kind"], "generators")


if __name__ == "__main__":
    unittest.main()
