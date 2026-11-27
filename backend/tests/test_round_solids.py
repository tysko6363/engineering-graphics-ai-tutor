import unittest

from app.geometry import FRONT, RIGHT, TOP, Plane, Point3, Vector3
from app.round_solids import RoundBody, outline, round_section


class RoundSectionTests(unittest.TestCase):
    def test_oblique_sphere_circle_radius_and_tangency(self):
        sphere = RoundBody("sphere", Point3(0, 0, 0), 5)
        plane = Plane(Point3(3, 0, 0), Vector3(3, 4, 0))
        result = round_section(sphere, plane)
        center = Point3(1.08, 1.44, 0)
        self.assertEqual(result.kind, "circle")
        for p in result.vertices:
            self.assertAlmostEqual(sum(v*v for v in p), 25)
            self.assertAlmostEqual(3*p.x + 4*p.y, 9)
            self.assertAlmostEqual(sum(v*v for v in center.to(p)), 25 - 1.8**2)
        tangent = Plane(Point3(3, 4, 0), Vector3(3, 4, 0))
        self.assertEqual(round_section(sphere, tangent).vertices, (Point3(3, 4, 0),))

    def test_finite_cylinder_sections_and_outlines(self):
        cylinder = RoundBody("cylinder", Point3(0, 0, 0), 5, 10)
        for plane, kind in [
            (Plane(Point3(0, 0, 10), Vector3(0, 0, 1)), "circle"),
            (Plane(Point3(0, 0, 11), Vector3(0, 0, 1)), "empty"),
            (Plane(Point3(3, 0, 0), Vector3(1, 0, 0)), "rectangle"),
            (Plane(Point3(3, 4, 0), Vector3(3, 4, 0)), "segment"),
            (Plane(Point3(0, 0, 5), Vector3(1, 0, 1)), "ellipse"),
            (Plane(Point3(0, 0, 1), Vector3(1, 0, 1)), "ellipse"),
        ]:
            with self.subTest(kind=kind, plane=plane):
                section = round_section(cylinder, plane)
                self.assertEqual(section.kind, kind)
                for p in section.vertices:
                    self.assertAlmostEqual(plane.origin.to(p).dot(plane.normal), 0)
                    self.assertTrue(0 <= p.z <= 10)
                    self.assertAlmostEqual(p.x*p.x + p.y*p.y, 25)
        cut = round_section(cylinder, Plane(Point3(0, 0, 1), Vector3(1, 0, 1)))
        self.assertEqual({round(p.y, 8) for p in cut.vertices if p.z == 0},
                         {-round(24**0.5, 8), round(24**0.5, 8)})
        self.assertEqual(len(outline(cylinder, FRONT).points), 4)
        self.assertEqual(len(outline(cylinder, RIGHT).points), 4)
        self.assertTrue(all(abs(p.x**2 + p.y**2 - 25) < 1e-10 for p in outline(cylinder, TOP).points))

    def test_conic_types_and_bounded_contours(self):
        cone = RoundBody("cone", Point3(0, 0, 0), 5, 10)
        for origin, normal, kind in [
            (Point3(0, 0, 4), Vector3(0, 0, 1), "circle"),
            (Point3(0, 0, 5), Vector3(1, 0, 1), "ellipse"),
            (Point3(0, 0, 3), Vector3(2, 0, 1), "parabola"),
            (Point3(2, 0, 0), Vector3(1, 0, 0), "hyperbola"),
            (Point3(0, 0, 0), Vector3(1, 0, 0), "triangle"),
            (Point3(0, 0, 10), Vector3(2, 0, 1), "segment"),
            (Point3(0, 0, 10), Vector3(1, 0, 1), "point"),
            (Point3(0, 0, 12), Vector3(1, 0, 1), "empty"),
        ]:
            with self.subTest(kind=kind):
                plane = Plane(origin, normal)
                section = round_section(cone, plane)
                self.assertEqual(section.kind, kind)
                for p in section.vertices:
                    self.assertAlmostEqual(plane.origin.to(p).dot(normal), 0)
                    self.assertTrue(0 <= p.z <= 10)
                    self.assertAlmostEqual(p.x**2 + p.y**2, (5 - p.z / 2)**2)
        hyperbola = round_section(cone, Plane(Point3(2, 0, 0), Vector3(1, 0, 0)))
        self.assertAlmostEqual(max(p.z for p in hyperbola.vertices), 6)
        self.assertEqual({round(p.y, 8) for p in hyperbola.vertices if p.z == 0},
                         {-round(21**0.5, 8), round(21**0.5, 8)})

    def test_translated_cone_single_base_contact(self):
        cone = RoundBody("cone", Point3(8, -2, 7), 5, 10)
        result = round_section(cone, Plane(Point3(13, 0, 0), Vector3(1, 0, 0)))
        self.assertEqual(result.kind, "point")
        self.assertEqual(result.vertices, (Point3(13, -2, 7),))
