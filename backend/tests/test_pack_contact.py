"""Polyhedra touching or flush in one plane, two-storey deviations, stepped sections and far hatching."""
import unittest
from importlib.util import find_spec

import numpy as np
from pydantic import TypeAdapter
from shapely.geometry import box

from app import dimensions
from app.contact import contact_patches, crease, seamless
from app.geometry import FRONT
from app.hatching import hatch_region
from app.polyhedra import Convex
from app.revolution import intersect, outline_strokes
from app.surface_tasks import SurfaceSpec, solve_surface
from app.tolerances import limits

SURFACES = TypeAdapter(SurfaceSpec)
CAD = find_spec("cadquery") is not None


def block(x0, y0, z0, x1, y1, z1):
    return Convex.prism([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0, 0, z1 - z0))


def xyz(x, y, z):
    return {"x": x, "y": y, "z": z}


class ContactTests(unittest.TestCase):
    def test_a_block_standing_on_another_touches_along_a_patch(self):
        base, top = block(0, 0, 0, 40, 30, 20), block(10, 5, 20, 30, 25, 35)
        patches = contact_patches(base, top)
        self.assertEqual(len(patches), 1)
        self.assertAlmostEqual(patches[0]["area_mm2"], 400, places=6)
        curves, _ = intersect(base, top)
        self.assertEqual([c.closed for c in curves], [True])  # the rim of the patch is where the part bends

    def test_flush_faces_leave_no_seams(self):
        base, arm = block(0, 0, 0, 40, 30, 20), block(20, 0, 5, 60, 30, 15)
        self.assertEqual(contact_patches(base, arm), [])
        curves, _ = intersect(base, arm)
        # Only where the arm's top and bottom meet the end face x = 40: two lines across the full depth.
        self.assertEqual(len(curves), 2)
        for curve in curves:
            ends = np.array(curve.points)
            self.assertTrue(np.allclose(ends[:, 0], 40))
            self.assertAlmostEqual(float(np.ptp(ends[:, 1])), 30)

    def test_crease_tells_an_edge_from_a_flat_seam(self):
        base, arm = block(0, 0, 0, 40, 30, 20), block(20, 0, 5, 60, 30, 15)
        bodies = (base, arm)
        self.assertTrue(crease(bodies, (40, 0, 5), (40, 30, 5), 60))      # re-entrant edge
        self.assertFalse(crease(bodies, (20, 0, 5), (20, 0, 15), 60))     # arm's edge inside the base's face
        self.assertFalse(crease(bodies, (40, 0, 5), (40, 0, 15), 60))     # base's edge the arm continues

    def test_outline_drops_seam_stretches_of_edges(self):
        base, arm = block(0, 0, 0, 40, 30, 20), block(20, 0, 5, 60, 30, 15)
        edges = seamless(base.silhouette((0, 1, 0)), base, [base, arm])
        on_end = [e for e, _ in edges if np.allclose([p[0] for p in e], 40) and np.allclose([p[1] for p in e], 0)]
        # The base's vertical edge at x = 40, y = 0 keeps only its parts below and above the arm.
        spans = sorted((round(min(p[2] for p in e), 6), round(max(p[2] for p in e), 6)) for e in on_end)
        self.assertEqual(spans, [(0, 5), (15, 20)])
        strokes = outline_strokes(arm, FRONT, [base, arm])
        self.assertTrue(strokes)

    def test_lesson_reports_contact(self):
        result = solve_surface(SURFACES.validate_python({"kind": "bodies", "first": {
            "kind": "prism", "base": [xyz(0, 0, 0), xyz(40, 0, 0), xyz(40, 30, 0), xyz(0, 30, 0)], "offset": xyz(0, 0, 20)},
            "second": {"kind": "prism", "base": [xyz(10, 5, 20), xyz(30, 5, 20), xyz(30, 25, 20), xyz(10, 25, 20)],
                       "offset": xyz(0, 0, 15)}}))
        contact = next(c for c in result["checks"] if c["kind"] == "face_contact")
        self.assertEqual(len(contact["patches"]), 1)
        self.assertTrue(any(c["kind"] == "edge_method_agreement" for c in result["checks"]))


class DeviationTests(unittest.TestCase):
    def test_stacked_deviations_by_the_standard(self):
        self.assertEqual(limits(26, upper=-0.025, lower=-0.064).stacked(),
                         {"field": "", "upper": "−0,025", "lower": "−0,064"})
        self.assertEqual(limits(10, "H7").stacked(), {"field": "H7", "upper": "+0,015", "lower": None})
        self.assertIsNone(limits(20, upper=0.1, lower=-0.1).stacked())

    def test_upper_above_lower_in_a_smaller_font_after_the_size(self):
        size = lambda text, height: 0.6 * height * len(text)
        base = dimensions.diameter((0, 0), 30, 60, size)
        placed = dimensions.stacked(base, {"field": "", "upper": "−0,025", "lower": "−0,064"}, size)
        (_, ux, uy, us, _), (_, lx, ly, ls, _) = placed.extra
        self.assertLess(us, base.label[3])
        self.assertAlmostEqual(ux, lx)
        self.assertLess(uy, ly)  # paper y grows downwards: the upper deviation is higher
        self.assertGreater(ux, base.label[1] + size(base.label[0], base.label[3]))

    def test_diameter_text_keeps_clear_of_concentric_circles(self):
        size = lambda text, height: 0.6 * height * len(text)
        fits = dimensions.diameter((0, 0), 20, 40, size, angle=135, avoid=(60,))
        _, x, y, _, _ = fits.label
        self.assertLess(np.hypot(x, y), 20)  # its own text fits inside it, clear of the larger circle
        small = dimensions.diameter((0, 0), 3, 6, size, angle=135, avoid=(60,))
        # Too small for its text and inside a larger circle: the text goes past the outer one.
        _, x, y, _, _ = small.label
        self.assertGreater(np.hypot(x, y), 60)
        outer = dimensions.diameter((0, 0), 60, 120, size, angle=-45, avoid=(10,))
        _, x, y, _, _ = outer.label
        self.assertGreater(np.hypot(x, y), 10)


class HatchingTests(unittest.TestCase):
    def test_a_region_far_from_the_origin_is_hatched_across_its_whole_width(self):
        near = hatch_region(box(0, 0, 15, 20))[0]
        far = hatch_region(box(-500, 300, -485, 320))[0]
        self.assertGreaterEqual(len(far), len(near) - 1)
        covered = sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in far)
        self.assertGreater(covered, 0.8 * sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in near))


@unittest.skipUnless(CAD, "CadQuery є необов'язковим extra backend[cad].")
class SteppedSectionTests(unittest.TestCase):
    @staticmethod
    def spec(steps):
        from app.cad_engine import CadSpec
        return CadSpec.model_validate({"features": [
            {"id": "plate", "op": "extrude", "profile": {"kind": "polygon", "vertices": [[0, 0], [80, 0], [80, 40], [0, 40]]},
             "height": 20, "z": 0},
            {"id": "h1", "op": "extrude", "profile": {"kind": "circle", "center": [20, 12], "radius": 5}, "height": 20, "z": 0},
            {"id": "h2", "op": "extrude", "profile": {"kind": "circle", "center": [60, 28], "radius": 7}, "height": 20, "z": 0},
            {"id": "a", "op": "cut", "left": "plate", "right": "h1"},
            {"id": "part", "op": "cut", "left": "a", "right": "h2"}], "output": "part", "section_steps": steps})

    def test_both_holes_are_cut_and_the_step_is_not_drawn(self):
        from app.cad_engine import solve_cad
        scene = solve_cad(self.spec([{"y": 12, "x_to": 40}, {"y": 28}]))["scene"]
        section = next(v for v in scene["steps"][-1]["views"] if v["id"] == "section")
        given = [s for s in section["strokes"] if s["role"] != "hatch"]
        verticals = {round(s["points"][0]["x"], 6) for s in given
                     if all(abs(p["x"] - s["points"][0]["x"]) < 1e-6 for p in s["points"])}
        # The walls of both holes (paper x = −model x) and the ends of the plate — nothing at the step x = 40.
        self.assertTrue({-15, -25, -53, -67} <= verticals)
        self.assertNotIn(-40, verticals)
        self.assertTrue(any(s["role"] == "hatch" for s in section["strokes"]))

    def test_steps_are_validated(self):
        from app.cad_engine import solve_cad
        with self.assertRaisesRegex(ValueError, "щонайменше дві"):
            self.spec([{"y": 12}])
        with self.assertRaisesRegex(ValueError, "x_to"):
            self.spec([{"y": 12}, {"y": 28}])
        with self.assertRaisesRegex(ValueError, "ребрі деталі"):
            solve_cad(self.spec([{"y": 12, "x_to": 25}, {"y": 28}]))  # the step on the wall of the first hole
