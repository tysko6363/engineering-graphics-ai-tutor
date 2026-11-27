import unittest

from app.geometry import FRONT, Point2, Point3, Polyhedron
from app.visibility import projected_edges


class VisibilityTests(unittest.TestCase):
    def test_partial_occlusion_clips_at_face_edges(self):
        solid = Polyhedron(
            (Point3(2, 0, 0), Point3(-2, 0, 0),
             Point3(1, 1, -1), Point3(-1, 1, -1), Point3(-1, 1, 1), Point3(1, 1, 1)),
            ((0, 1),), ((2, 3, 4, 5),),
        )
        self.assertEqual(list(projected_edges(solid, FRONT)), [
            (Point2(-2, 0), Point2(-1, 0), False),
            (Point2(-1, 0), Point2(1, 0), True),
            (Point2(1, 0), Point2(2, 0), False),
        ])

    def test_depth_crossing_splits_edge_without_hiding_coplanar_edges(self):
        vertices = (Point3(1, 0, 0), Point3(-1, 2, 0),
                    Point3(2, 1, -1), Point3(-2, 1, -1), Point3(-2, 1, 1), Point3(2, 1, 1))
        solid = Polyhedron(vertices, ((0, 1), (2, 3)), ((2, 3, 4, 5),))
        self.assertEqual(list(projected_edges(solid, FRONT)), [
            (Point2(-1, 0), Point2(0, 0), True),
            (Point2(0, 0), Point2(1, 0), False),
            (Point2(-2, 1), Point2(2, 1), False),
        ])
