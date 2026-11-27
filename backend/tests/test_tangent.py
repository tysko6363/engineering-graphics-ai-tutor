"""A tangent plane is checked on the plane itself: distance to the centre, the axis, the apex."""
import unittest
from math import hypot, sqrt

from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

from app.drawing_sheet import SheetOptions, build_sheet
from app.geometry import Point3
from app.geometry_tasks import GeometryTask, geometry_result
from app.tangent import Surface, locate, tangent_plane

GEOMETRY = TypeAdapter(GeometryTask)
ORIGIN = {"x": 0, "y": 0, "z": 0}
SPHERE = Surface("sphere", Point3(0, 0, 40), 30)
CONE = Surface("cone", Point3(0, 0, 0), 30, 60)
CYLINDER = Surface("cylinder", Point3(0, 0, 0), 25, 50)


def solve(**spec):
    return geometry_result(GEOMETRY.validate_python({"kind": "tangent-plane", **spec}))


class LocateTests(unittest.TestCase):
    def test_the_missing_depth_is_found_on_the_parallel(self):
        point = locate(SPHERE, {"x": 10, "y": None, "z": 55}, "min")
        self.assertAlmostEqual(point.y, -sqrt(900 - 100 - 225), places=12)
        self.assertAlmostEqual(locate(SPHERE, {"x": 10, "y": None, "z": 55}, "max").y, sqrt(575), places=12)

    def test_two_candidates_without_a_side_are_a_question_not_a_guess(self):
        with self.assertRaisesRegex(ValueError, "дві точки поверхні.*side"):
            locate(SPHERE, {"x": 10, "y": None, "z": 55}, None)

    def test_a_single_candidate_needs_no_side(self):
        # x = 30 at the equator touches the outline: one point.
        point = locate(SPHERE, {"x": 30, "y": None, "z": 40}, None)
        self.assertEqual((point.x, point.y, point.z), (30, 0, 40))

    def test_the_height_on_a_cone_follows_from_the_plan(self):
        point = locate(CONE, {"x": 10, "y": -8, "z": None}, None)
        self.assertAlmostEqual(point.z, 60 * (1 - hypot(10, 8) / 30), places=12)

    def test_a_cylinder_hides_the_height_of_its_generator(self):
        with self.assertRaisesRegex(ValueError, "Задайте z"):
            locate(CYLINDER, {"x": 15, "y": 20, "z": None}, None)

    def test_a_full_point_off_the_surface_is_refused(self):
        with self.assertRaisesRegex(ValueError, "не лежить на поверхні"):
            locate(SPHERE, {"x": 0, "y": 0, "z": 0}, None)

    def test_the_apex_of_a_cone_has_no_tangent_plane(self):
        with self.assertRaisesRegex(ValueError, "вершині конуса"):
            locate(CONE, {"x": 0, "y": 0, "z": None}, None)

    def test_at_most_one_coordinate_may_be_missing(self):
        with self.assertRaisesRegex(ValueError, "дві координати"):
            locate(SPHERE, {"x": 10, "y": None, "z": None}, "min")

    def test_a_projection_outside_the_outline_has_no_point(self):
        with self.assertRaisesRegex(ValueError, "не перетинає"):
            locate(CYLINDER, {"x": 40, "y": None, "z": 10}, "min")


class PlaneTests(unittest.TestCase):
    def test_sphere_plane_is_at_the_radius_from_the_centre(self):
        point = locate(SPHERE, {"x": 10, "y": None, "z": 55}, "min")
        plane = tangent_plane(SPHERE, point)
        radius = point.to(SPHERE.origin)
        self.assertAlmostEqual(abs(plane.normal.dot(radius)), 30, places=9)
        self.assertEqual([name for name, _ in plane.lines], ["h", "f"])
        h, f = (d for _, d in plane.lines)
        self.assertAlmostEqual(h.z, 0, places=12)  # a horizontal line
        self.assertAlmostEqual(f.y, 0, places=12)  # a frontal line
        self.assertTrue(all(check["passed"] for check in plane.checks))

    def test_cylinder_plane_contains_the_generator(self):
        point = Point3(15, -20, 30)
        plane = tangent_plane(CYLINDER, point)
        self.assertEqual([name for name, _ in plane.lines], ["h", "l"])
        self.assertAlmostEqual(plane.normal.z, 0, places=12)
        self.assertEqual(plane.equation(), "0.6·x − 0.8·y = 25")

    def test_cone_plane_passes_through_the_apex(self):
        point = locate(CONE, {"x": 10, "y": -8, "z": None}, None)
        plane = tangent_plane(CONE, point)
        self.assertAlmostEqual(plane.normal.dot(point.to(CONE.apex)), 0, places=9)
        self.assertTrue(all(check["passed"] for check in plane.checks))

    def test_the_pole_of_a_sphere_has_a_horizontal_plane(self):
        plane = tangent_plane(SPHERE, Point3(0, 0, 70))
        self.assertAlmostEqual(abs(plane.normal.z), 1, places=12)
        self.assertEqual(plane.equation(), "1·z = 70")


class SceneTests(unittest.TestCase):
    def test_the_scene_reports_the_plane_and_its_checks(self):
        result = solve(solid="sphere", origin={"x": 0, "y": 0, "z": 40}, radius=30,
                       point={"x": 10, "z": 55}, side="min")
        names = {check["name"] for check in result["checks"]}
        self.assertEqual(names, {"point_on_surface", "lines_span_plane", "tangent_distance"})
        self.assertIn("equation", result["scene"]["tangent_plane"])
        self.assertEqual(result["outputs"]["geometry"]["kind"], "tangent-plane")

    def test_plane_lines_do_not_stretch_the_overall_dimensions(self):
        result = solve(solid="sphere", origin={"x": 0, "y": 0, "z": 40}, radius=30,
                       point={"x": 10, "z": 55}, side="min")
        sheet = build_sheet(result["scene"], SheetOptions(format="A3", scale="1:1"))
        values = {label.text for label in sheet.labels}
        self.assertIn("60", values)
        self.assertFalse(any(text.startswith("64") for text in values))

    def test_the_generator_runs_from_base_to_apex(self):
        result = solve(solid="cone", origin=ORIGIN, radius=30, height=60, point={"x": 10, "y": -8})
        front = next(v for v in result["scene"]["steps"][-1]["views"] if v["id"] == "front")
        planes = [s for s in front["strokes"] if s["role"] == "plane"]
        self.assertEqual(len(planes), 2)
        generator = planes[1]["points"]
        self.assertAlmostEqual(generator[1].y, -60, places=9)  # the apex, paper y is -z
        self.assertAlmostEqual(generator[0].y, 0, places=9)

    def test_an_ambiguous_projection_is_answered_with_a_question(self):
        with self.assertRaises(HTTPException) as caught:
            solve(solid="sphere", origin=ORIGIN, radius=30, point={"x": 10, "z": 5})
        self.assertEqual(caught.exception.status_code, 422)
        self.assertIn("side", caught.exception.detail)

    def test_unknown_fields_are_rejected(self):
        with self.assertRaises(ValidationError):
            GEOMETRY.validate_python({"kind": "tangent-plane", "solid": "sphere", "origin": ORIGIN,
                                      "radius": 5, "point": {"x": 1, "z": 0, "w": 3}})


if __name__ == "__main__":
    unittest.main()
