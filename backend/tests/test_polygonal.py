import unittest

from app.geometry import Plane, Point3, Vector3
from app.polygonal import polygonal_body, polygonal_section


def base(coordinates):
    return tuple(Point3(x, y, 0) for x, y in coordinates)


class PolygonalSectionTests(unittest.TestCase):
    def test_concave_horizontal_prism_preserves_notch(self):
        points = base([(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)])
        body, cells = polygonal_body(points, height=6)
        section = polygonal_section(body, cells, Plane(Point3(0, 0, 3), Vector3(0, 0, 1)))
        self.assertEqual(section.kind, "polygon")
        self.assertEqual(set(section.vertices), {Point3(p.x, p.y, 3) for p in points})
        self.assertEqual(len(body.edges), 18)

    def test_two_disjoint_components_in_u_prism(self):
        points = base([(0, 0), (5, 0), (5, 5), (4, 5), (4, 1), (1, 1), (1, 5), (0, 5)])
        body, cells = polygonal_body(points, height=2)
        section = polygonal_section(body, cells, Plane(Point3(0, 3, 0), Vector3(0, 1, 0)))
        self.assertEqual(section.kind, "multiple")
        self.assertEqual(len(section.boundaries), 2)
        self.assertTrue(all(path.closed and len(path.points) == 4 for path in section.boundaries))
        self.assertEqual(set(section.vertices), {Point3(x, 3, z) for x in (0, 1, 4, 5) for z in (0, 2)})

    def test_oblique_pyramid_apex_and_homothetic_slice(self):
        points = base([(0, 0), (4, 0), (0, 2)])
        apex = Point3(6, 4, 8)
        body, cells = polygonal_body(points, apex=apex)
        section = polygonal_section(body, cells, Plane(Point3(0, 0, 4), Vector3(0, 0, 1)))
        self.assertEqual(set(section.vertices), {Point3(3, 2, 4), Point3(5, 2, 4), Point3(3, 3, 4)})
        self.assertEqual(polygonal_section(body, cells, Plane(apex, Vector3(0, 0, 1))).vertices, (apex,))

    def test_invalid_base(self):
        with self.assertRaises(ValueError):
            polygonal_body(base([(0, 0), (2, 2), (0, 2), (2, 0)]), height=1)
