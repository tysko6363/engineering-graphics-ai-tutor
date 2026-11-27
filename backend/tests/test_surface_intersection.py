import unittest
from math import pi

import numpy as np

from app.geometry import FRONT, RIGHT, TOP
from app.surface_intersection import Cylinder, PerpendicularCylinderIntersection
from app.surface_tasks import control_task, solve_surface


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.task = control_task()
        self.first, self.second = self.task.first.geometry(), self.task.second.geometry()
        self.operation = PerpendicularCylinderIntersection(self.first, self.second)

    def test_control_has_two_closed_curves_without_jumps(self):
        curves = self.operation.curves()
        self.assertEqual(len(curves), 2)
        for curve in curves:
            self.assertTrue(curve.closed)
            p = np.asarray(curve.points)
            np.testing.assert_allclose(p[0], p[-1], atol=1e-10)
            np.testing.assert_allclose(p[:, 0]**2 + p[:, 1]**2, 900, atol=1e-8)
            np.testing.assert_allclose(p[:, 1]**2 + (p[:, 2]-50)**2, 400, atol=1e-8)
            self.assertTrue((p[:, 0] < 0).all() or (p[:, 0] > 0).all())
            self.assertLess(np.linalg.norm(np.diff(p, axis=0), axis=1).max(), 1)

    def test_clipping_and_tangent_stitching(self):
        finite = Cylinder.between((25, 0, 50), (40, 0, 50), 20)
        clipped = PerpendicularCylinderIntersection(self.first, finite).curves()
        self.assertEqual(len(clipped), 2)
        for path in clipped:
            self.assertFalse(path.closed)
            self.assertAlmostEqual(path.points[0][0], 25)
            self.assertAlmostEqual(path.points[-1][0], 25)
        wider = Cylinder.between((-40, 0, 50), (40, 0, 50), 40)
        stitched = PerpendicularCylinderIntersection(self.first, wider).curves()
        self.assertEqual(len(stitched), 2)
        self.assertTrue(all(c.closed for c in stitched))
        self.assertTrue(all(any(p[0] < 0 for p in c.points) and any(p[0] > 0 for p in c.points) for c in stitched))

    def test_offset_axis_and_isolated_contact(self):
        separate = Cylinder.between((-40, 60, 50), (40, 60, 50), 20)
        self.assertEqual(PerpendicularCylinderIntersection(self.first, separate).curves(), [])
        touching = Cylinder.between((-40, 50, 50), (40, 50, 50), 20)
        curves = PerpendicularCylinderIntersection(self.first, touching).curves()
        self.assertEqual(len(curves), 1)
        self.assertEqual(len(curves[0].points), 1)
        np.testing.assert_allclose(curves[0].points[0], [0, 30, 50])

    def test_sight_rays_and_known_projections(self):
        solids = self.first, self.second

        def hidden(point, view):
            toward = np.asarray(tuple(view.down.cross(view.right)))
            return any(solid.occludes(point, toward) for solid in solids)

        self.assertFalse(hidden(self.operation.point(pi/2, 1), FRONT))
        self.assertTrue(hidden(self.operation.point(3*pi/2, 1), FRONT))
        self.assertFalse(hidden(self.operation.point(0, 1), TOP))
        self.assertTrue(hidden(self.operation.point(pi, 1), TOP))
        self.assertFalse(hidden(self.operation.point(0, -1), RIGHT))
        self.assertTrue(hidden(self.operation.point(0, 1), RIGHT))
        result = solve_surface(self.task)
        frames = result["scene"]["steps"]
        self.assertEqual(len(frames), 9)
        final = {view["id"]: view for view in frames[-1]["views"]}
        for view, expected in {"front": (-30, -70), "top": (-30, 0), "right": (0, -70)}.items():
            mark = next(mark for mark in final[view]["marks"] if mark["label"] == "P01B")
            np.testing.assert_allclose([mark["at"].x, mark["at"].y], expected)
            styles = {s["hidden"] for s in final[view]["strokes"] if s["role"] == "result"}
            self.assertEqual(styles, {True, False})
            self.assertFalse(any(s["role"] == "construction" for s in final[view]["strokes"]))
        self.assertTrue(frames[5]["guides"])
        self.assertFalse(frames[-1]["guides"])
