import unittest

import httpx

from app.geometry import (
    FRONT, RIGHT, TOP, Circle, Line, Plane, Point2, Point3, Polyhedron, Segment, Vector3,
    intersect_line_plane, intersect_polyhedron_plane, rectangular_solid,
)
from app.main import app


class GeometryTests(unittest.TestCase):
    def test_vectors_and_arbitrary_orthogonal_projection(self):
        u, v = Vector3(1, 0, 0), Vector3(0, 1, 0)
        self.assertEqual(u.cross(v), Vector3(0, 0, 1))
        plane = Plane(Point3(1, 1, 0), Vector3(1, 1, 0))
        p = Point3(4, 2, 3)
        q = plane.project(p)
        self.assertAlmostEqual(q.x, 2)
        self.assertAlmostEqual(q.y, 0)
        self.assertAlmostEqual(q.z, 3)
        self.assertAlmostEqual(plane.origin.to(q).dot(plane.normal), 0)
        self.assertAlmostEqual(p.to(q).cross(plane.normal).z, 0)
        self.assertEqual(Circle(plane, 2).radius, 2)
        with self.assertRaises(ValueError):
            Circle(plane, 0)

    def test_orthographic_segment_uses_signed_coordinates_and_can_collapse(self):
        segment = Segment(Point3(-4, -3, 5), Point3(-4, 9, 5))
        self.assertEqual(FRONT.project_segment(segment), (Point2(4, -5), Point2(4, -5)))
        self.assertEqual(RIGHT.project(segment.start), Point2(3, -5))
        self.assertEqual(TOP.project_segment(segment), (Point2(4, -3), Point2(4, 9)))

    def test_line_plane_crossing_on_extension(self):
        a, b = Point3(1, 2, 3), Point3(3, 4, 4)
        plane = Plane(Point3(0, 0, 5), Vector3(0, 0, -2))
        result = intersect_line_plane(Line(a, b), plane)
        self.assertEqual(result.kind, "point")
        self.assertEqual(result.point, Point3(5, 6, 5))
        self.assertEqual(plane.signed_value(result.point), 0)
        self.assertEqual(a.to(result.point).cross(a.to(b)), Vector3(0, 0, 0))

    def test_line_plane_parallel_contained_and_nearly_parallel(self):
        plane = Plane(Point3(0, 0, 0), Vector3(0, 0, 1))
        for line, expected in [
            (Line(Point3(0, 0, 1), Point3(1, 1, 1)), "parallel"),
            (Line(Point3(0, 0, 0), Point3(1, 1, 0)), "contained"),
            (Line(Point3(0, 0, 1e-13), Point3(1, 0, 2e-13)), "point"),
        ]:
            with self.subTest(expected=expected):
                self.assertEqual(intersect_line_plane(line, plane).kind, expected)
        with self.assertRaises(ValueError):
            Line(Point3(0, 0, 0), Point3(0, 0, 0))
        with self.assertRaises(ValueError):
            Plane(Point3(0, 0, 0), Vector3(0, 0, 0))

    def test_prism_oblique_hexagon_in_boundary_order(self):
        solid = rectangular_solid("prism", Point3(0, 0, 0), 2, 2, 2)
        plane = Plane(Point3(1, 1, 1), Vector3(1, 1, 1))
        result = intersect_polyhedron_plane(solid, plane)
        points = result.vertices
        self.assertEqual(result.kind, "polygon")
        self.assertEqual(set(points), {
            Point3(0, 1, 2), Point3(0, 2, 1), Point3(1, 0, 2),
            Point3(1, 2, 0), Point3(2, 0, 1), Point3(2, 1, 0),
        })
        for a, b in zip(points, points[1:] + points[:1]):
            self.assertEqual(plane.signed_value(a), 0)
            # Each contour edge lies in one face of the cube.
            self.assertTrue(any(x == y and x in (0, 2) for x, y in zip(a, b)))

    def test_pyramid_horizontal_section_and_apex(self):
        solid = rectangular_solid("pyramid", Point3(10, 10, 0), 60, 40, 80)
        plane = Plane(Point3(0, 0, 40), Vector3(0, 0, 1))
        section = intersect_polyhedron_plane(solid, plane)
        self.assertEqual(section.kind, "polygon")
        self.assertEqual(set(section.vertices),
                         {Point3(x, y, 40) for x in (25, 55) for y in (20, 40)})
        result = intersect_polyhedron_plane(solid, Plane(Point3(0, 0, 80), plane.normal))
        self.assertEqual((result.kind, result.vertices), ("point", (Point3(40, 30, 80),)))

    def test_prism_empty_tangent_vertex_edge_and_coincident_face(self):
        solid = rectangular_solid("prism", Point3(0, 0, 0), 2, 2, 2)
        for origin, normal, kind, count in [
            (Point3(0, 0, 3), Vector3(0, 0, 1), "empty", 0),
            (Point3(0, 0, 0), Vector3(1, 1, 1), "point", 1),
            (Point3(0, 0, 0), Vector3(1, 1, 0), "segment", 2),
            (Point3(0, 0, 2), Vector3(0, 0, 1), "face", 4),
        ]:
            with self.subTest(kind=kind):
                plane = Plane(origin, normal)
                result = intersect_polyhedron_plane(solid, plane)
                self.assertEqual((result.kind, len(result.vertices)), (kind, count))
                self.assertTrue(all(plane.signed_value(point) == 0 for point in result.vertices))

    def test_section_removes_redundant_vertex_on_tangent_edge(self):
        cube = rectangular_solid("prism", Point3(0, 0, 0), 2, 2, 2)
        solid = Polyhedron(cube.vertices + (Point3(0, 0, 1),),
                           tuple(edge for edge in cube.edges if edge != (0, 4)) + ((0, 8), (8, 4)))
        plane = Plane(Point3(0, 0, 0), Vector3(1, 1, 0))
        section = intersect_polyhedron_plane(solid, plane)
        self.assertEqual(section.kind, "segment")
        self.assertEqual(set(section.vertices), {Point3(0, 0, 0), Point3(0, 0, 2)})
        self.assertIsNone(section.contour)

    def test_decimal_dimensions_preserve_face_contact(self):
        solid = rectangular_solid("prism", Point3(0, 0, 0.1), 1, 1, 0.2)
        result = intersect_polyhedron_plane(solid, Plane(Point3(0, 0, 0.3), Vector3(0, 0, 1)))
        self.assertEqual(result.kind, "face")


def xyz(x, y, z):
    return {"x": x, "y": y, "z": z}


class GeometryApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()

    async def solve(self, kind, **fields):
        return await self.client.post("/api/geometry/solve", json={"kind": kind, **fields})

    async def test_point_scene_has_signed_positions_and_two_view_orders(self):
        for scheme, order in [("first-angle", ["front", "top", "right"]), ("third-angle", ["top", "front", "right"])]:
            response = await self.solve("point", a=xyz(-4, -3, 5), scheme=scheme)
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result["result"]["points"], [xyz(-4, -3, 5)])
            views = result["steps"][-1]["views"]
            self.assertEqual([view["id"] for view in views], order)
            self.assertEqual({view["id"]: view["marks"][0]["at"] for view in views},
                             {"front": {"x": 4, "y": -5}, "top": {"x": 4, "y": -3}, "right": {"x": 3, "y": -5}})

    async def test_segment_scene_uses_projected_endpoints(self):
        response = await self.solve("segment", a=xyz(1, 2, 3), b=xyz(4, 5, 6))
        self.assertEqual(response.status_code, 200)
        views = response.json()["steps"][-1]["views"]
        self.assertEqual(views[0]["strokes"][0]["points"], [{"x": -1, "y": -3}, {"x": -4, "y": -6}])
        self.assertEqual(views[1]["strokes"][0]["points"], [{"x": -1, "y": 2}, {"x": -4, "y": 5}])
        same = await self.solve("segment", a=xyz(1, 2, 3), b=xyz(1, 2, 3))
        self.assertEqual(same.json()["result"], {"kind": "point", "points": [xyz(1, 2, 3)]})

    async def test_intersection_scene_marks_exact_expected_point(self):
        response = await self.solve("line-plane", a=xyz(10, 10, 10), b=xyz(70, 50, 70),
                                    plane={"origin": xyz(0, 0, 40), "normal": xyz(0, 0, 1)})
        self.assertEqual(response.status_code, 200)
        solution = response.json()
        self.assertEqual(solution["result"]["points"], [xyz(40, 30, 40)])
        self.assertEqual(solution["task"]["plane"]["origin"], xyz(0, 0, 40))
        auxiliary = next(frame for frame in solution["steps"] if frame["title"] == "Проведіть допоміжну пряму")
        front_aux = next(view for view in auxiliary["views"] if view["id"] == "front")
        marks = {mark["label"]: mark["at"] for mark in front_aux["marks"]}
        self.assertEqual(marks["Q"], {"x": -10, "y": -40})
        self.assertEqual(marks["R"], {"x": -70, "y": -40})
        self.assertNotIn("P", marks)
        self.assertTrue(any(stroke["role"] == "construction" and stroke["points"] == [marks["Q"], marks["R"]]
                            for stroke in front_aux["strokes"]))
        front, top, right = solution["steps"][-1]["views"]
        self.assertEqual(front["marks"][-1]["at"], {"x": -40, "y": -40})
        self.assertEqual(top["marks"][-1]["at"], {"x": -40, "y": 30})

    async def test_section_scene_projects_closed_contour(self):
        response = await self.solve("section", solid="pyramid", base=xyz(10, 10, 0),
                                    width=60, depth=40, height=80,
                                    plane={"origin": xyz(0, 0, 40), "normal": xyz(0, 0, 1)})
        self.assertEqual(response.status_code, 200)
        solution = response.json()
        top = solution["steps"][-1]["views"][1]
        contour = top["strokes"][-1]
        self.assertTrue(contour["closed"])
        self.assertEqual(contour["points"],
                         [{"x": -p["x"], "y": p["y"]} for p in solution["result"]["points"]])

    async def test_invalid_geometry_is_reported(self):
        for kind, fields in [
            ("point", {"a": xyz(1001, 0, 0)}),
            ("point", {"a": xyz("NaN", 0, 0)}),
            ("line-plane", {"a": xyz(0, 0, 0), "b": xyz(0, 0, 0),
                            "plane": {"origin": xyz(0, 0, 0), "normal": xyz(0, 0, 1)}}),
            ("line-plane", {"a": xyz(0, 0, 0), "b": xyz(0, 0, 1),
                            "plane": {"origin": xyz(0, 0, 0), "normal": xyz(0, 0, 0)}}),
            ("section", {"solid": "prism", "base": xyz(0, 0, 0), "width": 0, "depth": 1,
                         "height": 1, "plane": {"origin": xyz(0, 0, 0), "normal": xyz(0, 0, 1)}}),
        ]:
            with self.subTest(kind=kind):
                self.assertEqual((await self.solve(kind, **fields)).status_code, 422)
