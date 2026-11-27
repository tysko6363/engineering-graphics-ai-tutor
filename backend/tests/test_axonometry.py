"""Isometry must be a true projection, placed on the sheet, and refused where it would be wrong."""
import unittest
from math import hypot, isclose

import httpx
from pydantic import TypeAdapter, ValidationError

from app.drawing_sheet import VIEWS, SheetOptions, build_sheet, pair
from app.drawing_sheet_api import export_sheet
from app.geometry import ISOMETRIC, Point3, Vector3
from app.geometry_tasks import GeometryTask, geometry_result
from app.main import app
from app.round_solids import RoundBody, outline

GEOMETRY = TypeAdapter(GeometryTask)
SQUARE = [{"x": 0, "y": 0, "z": 0}, {"x": 6, "y": 0, "z": 0}, {"x": 6, "y": 4, "z": 0}, {"x": 0, "y": 4, "z": 0}]
PRISM = {"kind": "poly-section", "vertices": SQUARE, "height": 8, "operation": "projection"}


def scene(**extra):
    return geometry_result(GEOMETRY.validate_python({**PRISM, **extra}))["scene"]


def flat(point):
    at = ISOMETRIC.project(point)
    return at.x, at.y


class ProjectorTests(unittest.TestCase):
    def test_axes_are_equally_foreshortened(self):
        lengths = [hypot(*flat(Point3(*axis))) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
        for length in lengths:
            self.assertAlmostEqual(length, (2 / 3) ** .5, places=12)
        self.assertAlmostEqual(min(lengths), max(lengths), places=12)

    def test_basis_is_orthonormal_so_the_projection_is_orthographic(self):
        for vector in (ISOMETRIC.right, ISOMETRIC.down):
            self.assertAlmostEqual(vector.dot(vector), 1, places=12)
        self.assertAlmostEqual(ISOMETRIC.right.dot(ISOMETRIC.down), 0, places=12)

    def test_vertical_axis_points_up_on_paper_as_in_the_frontal_view(self):
        self.assertLess(flat(Point3(0, 0, 10))[1], 0)

    def test_origin_stays_at_the_origin(self):
        self.assertEqual(flat(Point3(0, 0, 0)), (0, 0))


class RoundOutlineRefusalTests(unittest.TestCase):
    def test_sphere_keeps_its_circular_outline_in_any_direction(self):
        path = outline(RoundBody("sphere", Point3(0, 0, 0), 5), ISOMETRIC)
        for point in path.points:
            self.assertAlmostEqual(hypot(*flat(point)), 5, places=9)

    def test_cylinder_and_cone_refuse_an_oblique_direction_instead_of_faking_it(self):
        for kind in ("cylinder", "cone"):
            with self.subTest(solid=kind), self.assertRaisesRegex(ValueError, "еліптичні дуги"):
                outline(RoundBody(kind, Point3(0, 0, 0), 5, 10), ISOMETRIC)

    def test_the_three_orthographic_directions_still_work(self):
        from app.geometry import FRONT, RIGHT, TOP
        for view in (FRONT, TOP, RIGHT):
            for kind in ("cylinder", "cone"):
                with self.subTest(solid=kind, view=view):
                    self.assertTrue(outline(RoundBody(kind, Point3(0, 0, 0), 5, 10), view).points)

    def test_a_tilted_axis_direction_is_rejected_even_when_nearly_vertical(self):
        nearly = type(ISOMETRIC)(Vector3(-1, 0, 0), Vector3(0, 0.01, -0.99995))
        with self.assertRaises(ValueError):
            outline(RoundBody("cylinder", Point3(0, 0, 0), 5, 10), nearly)


class SceneTests(unittest.TestCase):
    def test_existing_scenes_keep_exactly_three_views(self):
        self.assertEqual([view["id"] for view in scene()["steps"][-1]["views"]], ["front", "top", "right"])

    def test_requesting_isometry_appends_a_fourth_view(self):
        views = [view["id"] for view in scene(axonometry="isometric")["steps"][-1]["views"]]
        self.assertEqual(views, ["front", "top", "right", "isometric"])

    def test_every_frame_carries_the_isometric_view(self):
        for frame in scene(axonometry="isometric")["steps"]:
            self.assertIn("isometric", [view["id"] for view in frame["views"]])

    def test_isometric_extent_equals_the_projector_applied_to_the_model(self):
        final = scene(axonometry="isometric")["steps"][-1]
        isometric = next(v for v in final["views"] if v["id"] == "isometric")
        self.assertTrue(isometric["strokes"])
        drawn = [pair(p) for stroke in isometric["strokes"] for p in stroke["points"]]
        expected = [flat(Point3(v["x"], v["y"], z)) for v in SQUARE for z in (0, 8)]
        for axis in (0, 1):
            self.assertAlmostEqual(min(p[axis] for p in drawn), min(p[axis] for p in expected), places=9)
            self.assertAlmostEqual(max(p[axis] for p in drawn), max(p[axis] for p in expected), places=9)
        # The frontal view of this prism collapses depth; isometry must not.
        front = next(v for v in final["views"] if v["id"] == "front")
        abscissas = lambda view: {round(pair(p)[0], 6) for s in view["strokes"] for p in s["points"]}
        self.assertGreater(len(abscissas(isometric)), len(abscissas(front)))

    def test_hidden_edges_are_still_classified_in_the_isometric_view(self):
        final = scene(axonometry="isometric")["steps"][-1]
        isometric = next(v for v in final["views"] if v["id"] == "isometric")
        self.assertIn(True, [stroke.get("hidden", False) for stroke in isometric["strokes"]])

    def test_an_unknown_axonometry_is_rejected_by_the_schema(self):
        with self.assertRaises(ValidationError):
            GEOMETRY.validate_python({**PRISM, "axonometry": "cabinet"})


class SheetTests(unittest.TestCase):
    def test_placement_registry_assigns_each_view_a_cell(self):
        for name, place in VIEWS.items():
            with self.subTest(view=name):
                self.assertIn(place.column, ("main", "side"))
                self.assertIn(place.row, ("main", "top"))
                self.assertTrue(place.title)

    def test_isometry_takes_the_free_cell_next_to_the_three_views(self):
        drawing = build_sheet(scene(axonometry="isometric"),
                              SheetOptions(format="A3", scale="1:1",
                                           views=["front", "top", "right", "isometric"]))
        placed = {line.view for line in drawing.lines if line.view}
        self.assertEqual(placed, {"front", "top", "right", "isometric"})
        self.assertIn("Ізометрія", [label.text for label in drawing.labels])

    def test_isometry_does_not_disturb_the_classic_three_view_layout(self):
        plain = build_sheet(scene(), SheetOptions(format="A3", scale="1:1"))
        with_iso = build_sheet(scene(axonometry="isometric"),
                               SheetOptions(format="A3", scale="1:1", views=["front", "top", "right"]))
        reference = [(line.view, line.points) for line in plain.lines if line.view]
        actual = [(line.view, line.points) for line in with_iso.lines if line.view]
        self.assertEqual(actual, reference)

    def test_two_unaligned_views_cannot_share_the_same_cell(self):
        self.assertEqual((VIEWS["section"].column, VIEWS["section"].row),
                         (VIEWS["isometric"].column, VIEWS["isometric"].row))
        data = scene(axonometry="isometric")
        for view in data["steps"][-1]["views"]:
            if view["id"] == "isometric":
                data["steps"][-1]["views"].append({**view, "id": "section"})
                break
        with self.assertRaisesRegex(ValueError, "те саме місце"):
            build_sheet(data, SheetOptions(format="A3", scale="1:1",
                                           views=["front", "isometric", "section"]))

    def test_isometric_labels_carry_no_projection_subscript(self):
        self.assertEqual(VIEWS["isometric"].subscript, "")
        self.assertEqual(VIEWS["front"].subscript, "₂")

    def test_the_sheet_exports_with_an_isometric_view(self):
        exported = export_sheet(scene(axonometry="isometric"),
                                SheetOptions(format="A3", scale="1:1",
                                             views=["front", "top", "right", "isometric"]))
        self.assertIn("<svg", exported["svg"])
        self.assertTrue(exported["pdf"].startswith("JVBER"))


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_isometry_is_reachable_through_the_geometry_api(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/geometry/solve", json={**PRISM, "axonometry": "isometric"})
            self.assertEqual(response.status_code, 200, response.text)
            views = [v["id"] for v in response.json()["steps"][-1]["views"]]
            self.assertIn("isometric", views)
            # A round body in isometry used to be refused; it now gets its end ellipse and
            # tangent generators, with the far half of the base dashed.
            cone = await client.post("/api/geometry/solve", json={
                "kind": "round-section", "solid": "cone", "origin": {"x": 0, "y": 0, "z": 0},
                "radius": 5, "height": 10, "operation": "projection", "axonometry": "isometric"})
            self.assertEqual(cone.status_code, 200, cone.text)
            drawn = next(v for v in cone.json()["steps"][-1]["views"] if v["id"] == "isometric")
            given = [s for s in drawn["strokes"] if s["role"] == "given"]
            self.assertTrue(any(s.get("hidden") for s in given))
            self.assertTrue(any(not s.get("hidden") for s in given))


if __name__ == "__main__":
    unittest.main()
