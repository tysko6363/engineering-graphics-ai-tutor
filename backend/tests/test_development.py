"""A development is only useful if its lengths are the true ones."""
import unittest
from math import atan2, cos, hypot, pi, sin, sqrt

import httpx
from pydantic import TypeAdapter

from app.development import BUILDERS, cone, cylinder, prism, pyramid, round_cut
from app.drawing_sheet import VIEWS, SheetOptions, build_sheet, pair
from app.drawing_sheet_api import export_sheet
from app.geometry import Point2, Point3
from app.geometry_tasks import GeometryTask, geometry_result
from app.main import app

GEOMETRY = TypeAdapter(GeometryTask)
SQUARE_3D = (Point3(0, 0, 0), Point3(6, 0, 0), Point3(6, 4, 0), Point3(0, 4, 0))
APEX = Point3(3, 2, 9)
U_SHAPE_3D = tuple(Point3(x, y, 0) for x, y in
                   ((0, 0), (5, 0), (5, 5), (4, 5), (4, 1), (1, 1), (1, 5), (0, 5)))
SQUARE = [{"x": p.x, "y": p.y, "z": p.z} for p in SQUARE_3D]


def scene(**spec):
    return geometry_result(GEOMETRY.validate_python(spec))["scene"]


def span(points):
    return max(p.x for p in points) - min(p.x for p in points)


class PrismTests(unittest.TestCase):
    def test_the_rectangle_width_is_the_base_perimeter(self):
        flat = prism(SQUARE_3D, 8)
        rectangle = flat.outline[0]
        self.assertAlmostEqual(span(rectangle), 20, places=12)
        self.assertAlmostEqual(max(p.y for p in rectangle) - min(p.y for p in rectangle), 8, places=12)
        self.assertAlmostEqual(flat.length, 20, places=12)

    def test_fold_lines_sit_at_the_cumulative_edge_lengths(self):
        flat = prism(SQUARE_3D, 8)
        self.assertEqual([round(a.x, 9) for a, _ in flat.folds], [6, 10, 16])
        for a, b in flat.folds:
            self.assertAlmostEqual(abs(b.y - a.y), 8, places=12)

    def test_a_concave_base_still_unrolls_to_its_own_perimeter(self):
        flat = prism(U_SHAPE_3D, 3)
        self.assertAlmostEqual(flat.length, 28, places=12)
        self.assertEqual(len(flat.folds), len(U_SHAPE_3D) - 1)

    def test_each_vertex_is_labelled_on_the_base_line(self):
        flat = prism(SQUARE_3D, 8)
        self.assertEqual([name for name, _ in flat.marks], ["1", "2", "3", "4"])
        self.assertTrue(all(at.y == 0 for _, at in flat.marks))

    def test_coincident_vertices_are_refused(self):
        with self.assertRaisesRegex(ValueError, "збігаються"):
            prism((Point3(0, 0, 0), Point3(0, 0, 0), Point3(1, 1, 0)), 5)


class PyramidTests(unittest.TestCase):
    def setUp(self):
        self.flat = pyramid(SQUARE_3D, APEX)
        self.fan = self.flat.outline[0]

    def test_lateral_edges_keep_their_true_lengths(self):
        expected = [hypot(hypot(p.x - APEX.x, p.y - APEX.y), p.z - APEX.z) for p in SQUARE_3D]
        for point, length in zip(self.fan[1:], expected):
            self.assertAlmostEqual(hypot(point.x, point.y), length, places=12)
        self.assertAlmostEqual(hypot(self.fan[-1].x, self.fan[-1].y), expected[0], places=12)

    def test_base_edges_keep_their_true_lengths(self):
        ring = [*SQUARE_3D, SQUARE_3D[0]]
        expected = [hypot(b.x - a.x, b.y - a.y) for a, b in zip(ring, ring[1:])]
        drawn = [hypot(b.x - a.x, b.y - a.y) for a, b in zip(self.fan[1:], self.fan[2:])]
        for actual, want in zip(drawn, expected):
            self.assertAlmostEqual(actual, want, places=12)

    def test_the_apex_angles_do_not_close_the_full_turn(self):
        angles = [atan2(p.x, -p.y) for p in self.fan[1:]]
        total = angles[-1] - angles[0]
        self.assertGreater(total, 0)
        self.assertLess(total, 2 * pi)

    def test_the_note_lists_the_true_slant_lengths(self):
        self.assertIn(f"{sqrt(94):.4g}", self.flat.note)
        self.assertIn("циркулем", self.flat.note)

    def test_an_apex_on_a_base_vertex_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Вершина піраміди"):
            pyramid(SQUARE_3D, Point3(0, 0, 0))


class RoundTests(unittest.TestCase):
    def test_the_cylinder_rectangle_is_the_circumference(self):
        flat = cylinder(5, 10)
        self.assertAlmostEqual(flat.length, 2 * pi * 5, places=12)
        self.assertEqual(len(flat.folds), 11)

    def test_the_cone_sector_radius_is_the_true_slant_length(self):
        flat = cone(5, 10)
        slant = sqrt(125)
        self.assertAlmostEqual(flat.length, slant, places=12)
        sector = flat.outline[0]
        for point in sector[1:]:
            self.assertAlmostEqual(hypot(point.x, point.y), slant, places=9)

    def test_the_cone_arc_length_equals_the_base_circumference(self):
        flat = cone(5, 10)
        sector = flat.outline[0]
        first, last = sector[1], sector[-1]
        sweep = atan2(last.x, -last.y) - atan2(first.x, -first.y)
        self.assertAlmostEqual(sweep * flat.length, 2 * pi * 5, places=9)

    def test_a_flat_or_negative_size_is_refused(self):
        for radius, height in ((0, 10), (5, 0), (-5, 10)):
            with self.subTest(radius=radius, height=height), self.assertRaises(ValueError):
                cone(radius, height)


class SceneTests(unittest.TestCase):
    def test_a_task_without_a_development_is_unchanged(self):
        data = scene(kind="poly-section", vertices=SQUARE, height=8, operation="projection")
        self.assertEqual([v["id"] for v in data["steps"][-1]["views"]], ["front", "top", "right"])
        self.assertNotIn("development", data)

    def test_requesting_one_adds_the_view_and_its_note(self):
        data = scene(kind="poly-section", vertices=SQUARE, height=8,
                     operation="projection", development=True)
        self.assertEqual([v["id"] for v in data["steps"][-1]["views"]],
                         ["front", "top", "right", "development"])
        self.assertEqual(data["development"]["kind"], "prism")
        self.assertAlmostEqual(data["development"]["length"], 20, places=9)
        self.assertIn("периметр основи", data["development"]["note"])

    def test_the_development_appears_in_every_frame(self):
        data = scene(kind="poly-section", vertices=SQUARE, height=8,
                     operation="projection", development=True)
        for frame in data["steps"]:
            self.assertIn("development", [v["id"] for v in frame["views"]])

    def test_an_apex_selects_the_pyramid_development(self):
        data = scene(kind="poly-section", vertices=SQUARE, operation="projection",
                     apex={"x": 3, "y": 2, "z": 9}, development=True)
        self.assertEqual(data["development"]["kind"], "pyramid")

    def test_round_bodies_select_their_own_builders(self):
        for solid, expected in (("cylinder", "cylinder"), ("cone", "cone")):
            with self.subTest(solid=solid):
                data = scene(kind="round-section", solid=solid, origin={"x": 0, "y": 0, "z": 0},
                             radius=5, height=10, operation="projection", development=True)
                self.assertEqual(data["development"]["kind"], expected)

    def test_every_builder_is_reachable_from_a_task(self):
        self.assertEqual(set(BUILDERS), {"prism", "pyramid", "cylinder", "cone"})


class RefusalTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_api_refuses_what_it_cannot_unroll(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            sphere = await client.post("/api/geometry/solve", json={
                "kind": "round-section", "solid": "sphere", "origin": {"x": 0, "y": 0, "z": 0},
                "radius": 5, "operation": "projection", "development": True})
            self.assertEqual(sphere.status_code, 422)
            self.assertIn("не є розгортною", sphere.json()["detail"])
            missed = await client.post("/api/geometry/solve", json={
                "kind": "round-section", "solid": "cone", "origin": {"x": 0, "y": 0, "z": 0},
                "radius": 5, "height": 10, "operation": "section", "development": True,
                "plane": {"origin": {"x": 0, "y": 0, "z": 40}, "normal": {"x": 0, "y": 0, "z": 1}}})
            self.assertEqual(missed.status_code, 422)
            self.assertIn("не перетинає бічної поверхні", missed.json()["detail"])
            segment = await client.post("/api/geometry/solve", json={
                "kind": "segment", "a": {"x": 0, "y": 0, "z": 0}, "b": {"x": 6, "y": 4, "z": 8},
                "development": True})
            self.assertEqual(segment.status_code, 422)

    async def test_a_valid_development_reaches_the_api(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/geometry/solve", json={
                "kind": "round-section", "solid": "cone", "origin": {"x": 0, "y": 0, "z": 0},
                "radius": 45, "height": 120, "operation": "projection", "development": True})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIn("розгортається у круговий сектор", response.json()["development"]["note"])


def tilted(z=30, nx=1, nz=2):
    return {"origin": {"x": 0, "y": 0, "z": z}, "normal": {"x": nx, "y": 0, "z": nz}}


def cut_points(data):
    view = next(v for v in data["steps"][-1]["views"] if v["id"] == "development")
    return [stroke["points"] for stroke in view["strokes"] if stroke["role"] == "result" and not stroke["closed"]]


class TruncatedTests(unittest.TestCase):
    def test_a_level_plane_cuts_a_cylinder_along_a_straight_line(self):
        data = scene(kind="round-section", solid="cylinder", origin={"x": 0, "y": 0, "z": 0}, radius=10,
                     height=40, plane={"origin": {"x": 0, "y": 0, "z": 15}, "normal": {"x": 0, "y": 0, "z": 1}},
                     development=True)
        (path,) = cut_points(data)
        self.assertTrue(all(abs(p.y + 15) < 1e-9 for p in path))
        self.assertAlmostEqual(span(path), 2 * pi * 10, places=9)
        self.assertEqual(data["development"]["kind"], "truncated-cylinder")

    def test_a_tilted_plane_gives_a_sine_on_the_cylinder(self):
        # z = 30 - x/2 on the surface x = 20 cos θ: the cut lies at height 30 - 10 cos θ.
        data = scene(kind="round-section", solid="cylinder", origin={"x": 0, "y": 0, "z": 0}, radius=20,
                     height=60, plane=tilted(), development=True)
        (path,) = cut_points(data)
        for point in path:
            theta = point.x / 20
            self.assertAlmostEqual(-point.y, 30 - 10 * cos(theta), places=9)
        self.assertTrue(all(check["passed"] for check in data["checks"]))

    def test_a_level_plane_cuts_a_cone_along_an_arc_about_the_apex(self):
        data = scene(kind="round-section", solid="cone", origin={"x": 0, "y": 0, "z": 0}, radius=5,
                     height=10, plane={"origin": {"x": 0, "y": 0, "z": 4}, "normal": {"x": 0, "y": 0, "z": 1}},
                     development=True)
        (path,) = cut_points(data)
        slant = sqrt(125)
        for point in path:
            self.assertAlmostEqual(hypot(point.x, point.y), slant * 6 / 10, places=9)

    def test_where_the_cut_leaves_through_the_base_is_exact(self):
        # 3x + z = 20 meets the base circle r = 25 where x = 20/3.
        flat = round_cut("cone", Point3(0, 0, 0), 25, 60,
                         TypeAdapter(GeometryTask).validate_python({
                             "kind": "round-section", "solid": "cone", "origin": {"x": 0, "y": 0, "z": 0},
                             "radius": 25, "height": 60,
                             "plane": {"origin": {"x": 0, "y": 0, "z": 20},
                                       "normal": {"x": 3, "y": 0, "z": 1}}}).plane.plane())
        slant = sqrt(25 ** 2 + 60 ** 2)
        (path,) = flat.cut
        for end in (path[0], path[-1]):
            self.assertAlmostEqual(hypot(end.x, end.y), slant, places=9)

    def test_a_vertical_plane_cuts_whole_generators(self):
        data = scene(kind="round-section", solid="cylinder", origin={"x": 0, "y": 0, "z": 0}, radius=10,
                     height=30, plane={"origin": {"x": 6, "y": 0, "z": 0}, "normal": {"x": 1, "y": 0, "z": 0}},
                     development=True)
        paths = cut_points(data)
        self.assertEqual(len(paths), 2)
        for a, b in paths:
            self.assertAlmostEqual(a.x, b.x, places=9)
            self.assertAlmostEqual(abs(a.y - b.y), 30, places=9)
            self.assertAlmostEqual(cos(a.x / 10), 0.6, places=9)

    def test_the_prism_cut_is_straight_on_each_face_and_meets_every_edge_at_its_height(self):
        data = scene(kind="poly-section", vertices=SQUARE, height=8, development=True,
                     plane={"origin": {"x": 0, "y": 0, "z": 4}, "normal": {"x": 1, "y": 0, "z": 3}})
        (path,) = cut_points(data)
        # Edges at x = 0, 6, 6, 0, 0 along the perimeter: heights 4, 2, 2, 4, 4.
        heights = {round(p.x, 9): round(-p.y, 9) for p in path}
        self.assertEqual(heights, {0: 4, 6: 2, 10: 2, 16: 4, 20: 4})
        self.assertEqual(data["development"]["kind"], "truncated-prism")

    def test_the_pyramid_cut_keeps_the_fraction_along_each_edge(self):
        data = scene(kind="poly-section", vertices=SQUARE, apex={"x": 3, "y": 2, "z": 9}, development=True,
                     plane={"origin": {"x": 0, "y": 0, "z": 3}, "normal": {"x": 0, "y": 0, "z": 1}})
        (path,) = cut_points(data)
        flat = pyramid(SQUARE_3D, APEX)
        apex, corners = flat.outline[0][0], flat.outline[0][1:]
        # A level plane at a third of the height cuts every lateral edge two thirds up from its foot.
        for corner in corners:
            expected = Point2(apex.x + (corner.x - apex.x) * 2 / 3, apex.y + (corner.y - apex.y) * 2 / 3)
            self.assertTrue(any(hypot(p.x - expected.x, p.y - expected.y) < 1e-9 for p in path))
        self.assertTrue(all(check["passed"] for check in data["checks"]))

    def test_the_outline_becomes_given_and_the_cut_is_the_result(self):
        data = scene(kind="round-section", solid="cone", origin={"x": 0, "y": 0, "z": 0}, radius=5,
                     height=10, plane=tilted(z=5, nx=1, nz=4), development=True)
        view = next(v for v in data["steps"][-1]["views"] if v["id"] == "development")
        self.assertEqual({s["role"] for s in view["strokes"] if s["closed"]}, {"given"})
        self.assertIn("лінію зрізу перенесено", data["development"]["note"].lower())


class SheetTests(unittest.TestCase):
    def data(self):
        return scene(kind="poly-section", vertices=SQUARE, height=8,
                     operation="projection", development=True)

    def test_the_development_has_its_own_cell_and_no_subscript(self):
        self.assertEqual(VIEWS["development"].subscript, "")
        self.assertFalse(VIEWS["development"].aligned)

    def test_the_development_is_drawn_and_titled_on_the_sheet(self):
        drawing = build_sheet(self.data(), SheetOptions(format="A3", scale="1:1",
                                                        views=["front", "top", "development"]))
        self.assertIn("development", {line.view for line in drawing.lines if line.view})
        self.assertIn("Розгортка", [label.text for label in drawing.labels])

    def test_its_drawn_width_matches_the_true_perimeter(self):
        drawing = build_sheet(self.data(), SheetOptions(format="A3", scale="1:1",
                                                        views=["front", "development"]))
        # Only the outline: fold lines and vertex crosses are drawn with their own line kinds.
        xs = [x for line in drawing.lines
              if line.view == "development" and line.kind == "result" for x, _ in line.points]
        self.assertAlmostEqual(max(xs) - min(xs), 20 + 8 + 6, places=6)

    def test_it_cannot_share_the_cell_with_the_isometric_view(self):
        data = scene(kind="poly-section", vertices=SQUARE, height=8, operation="projection",
                     development=True, axonometry="isometric")
        with self.assertRaisesRegex(ValueError, "те саме місце"):
            build_sheet(data, SheetOptions(format="A3", scale="1:1",
                                            views=["front", "isometric", "development"]))

    def test_the_sheet_exports_with_a_development(self):
        exported = export_sheet(self.data(), SheetOptions(format="A3", scale="1:1",
                                                           views=["front", "top", "development"]))
        self.assertIn("<svg", exported["svg"])
        self.assertTrue(exported["pdf"].startswith("JVBER"))


if __name__ == "__main__":
    unittest.main()
