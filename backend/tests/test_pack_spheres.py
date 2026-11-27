"""Loci on a sphere, the fastener library, common zones and exact dimensions, concentric spheres."""
import unittest
from fractions import Fraction
from importlib.util import find_spec
from math import hypot

import numpy as np
from pydantic import TypeAdapter

from app.constraints import sphere_points_from_plane, sphere_points_from_point
from app.fasteners import HEX, LENGTHS, WASHER, check, designation, hexagon
from app.geometry_tasks import GeometryTask, geometry_result
from app.revolution import Solid
from app.revolved import Revolved, axes_meeting, other_parallels, sphere_parallels
from app.surface_tasks import SurfaceSpec, solve_surface

GEOMETRY = TypeAdapter(GeometryTask)
SURFACES = TypeAdapter(SurfaceSpec)
CAD = find_spec("cadquery") is not None
VASE = Revolved.make((0, 0, 0), (0, 0, 1), [(0, 0), (20, 0), (10, 30), (25, 60), (0, 60)])
VASE_INPUT = {"kind": "revolution", "base": {"x": 0, "y": 0, "z": 0}, "axis": {"x": 0, "y": 0, "z": 1},
              "profile": [[0, 0], [20, 0], [10, 30], [25, 60], [0, 60]]}


def F(*values):
    return tuple(Fraction(v) for v in values)


def xyz(x, y, z):
    return {"x": x, "y": y, "z": z}


class SphereLocusTests(unittest.TestCase):
    def test_from_a_point_the_circle_lies_in_the_radical_plane(self):
        (circle,), _ = sphere_points_from_point(F(0, 0, 0), Fraction(5), F(0, 0, 8), Fraction(5))
        self.assertEqual((circle["centre"], circle["radius"], circle["exact"]), (F(0, 0, 4), 3, True))

    def test_from_a_plane_two_circles(self):
        circles, _ = sphere_points_from_plane(F(0, 0, 0), Fraction(5), F(0, 0, 1), Fraction(0), Fraction(3))
        self.assertEqual(sorted(c["centre"][2] for c in circles), [-3, 3])
        self.assertEqual({c["radius"] for c in circles}, {4})

    def test_an_irrational_radius_is_exact_in_closed_form(self):
        # It used to be marked inexact; √500 is now written as 10·√5.
        result = geometry_result(GEOMETRY.validate_python({
            "kind": "sphere-locus", "center": xyz(0, 0, 40), "radius": 30, "distance": 30, "point": xyz(0, 0, 80)}))
        (circle,) = result["scene"]["circles"]
        self.assertTrue(circle["exact"])
        self.assertFalse(circle["rational"])
        self.assertEqual((circle["radius_squared"], circle["radius_exact"]), ("500", "10*sqrt(5)"))
        self.assertIn("R = 10√5 ≈ 22.3607 мм", result["scene"]["steps"][1]["explanation"])
        self.assertTrue(result["checks"][0]["passed"])

    def test_an_irrational_normal_keeps_centres_exact(self):
        # Plane x + y = 0 (|n| = √2), d = 1 from it, sphere R5 at the origin: centres ±(√2/2, √2/2, 0), R = 2√6.
        circles, _ = sphere_points_from_plane(F(0, 0, 0), Fraction(5), F(1, 1, 0), Fraction(0), Fraction(1))
        self.assertEqual(sorted(c["centre_exact"][0] for c in circles), ["-sqrt(2)/2", "sqrt(2)/2"])
        self.assertEqual({c["radius_exact"] for c in circles}, {"2*sqrt(6)"})
        self.assertTrue(all(c["exact"] for c in circles))

    def test_too_far_is_refused(self):
        with self.assertRaisesRegex(ValueError, "не перетинає"):
            sphere_points_from_point(F(0, 0, 0), Fraction(5), F(0, 0, 20), Fraction(5))


class FastenerTableTests(unittest.TestCase):
    def test_designations(self):
        self.assertEqual(designation("bolt", 10, 60), "Болт М10×60 ГОСТ 7798-70")
        self.assertEqual(designation("nut", 12, None), "Гайка М12 ГОСТ 5915-70")
        self.assertEqual(designation("washer", 8, None), "Шайба 8 ГОСТ 11371-78")

    def test_tables_cover_the_same_sizes_and_the_hexagon_has_its_width(self):
        self.assertEqual(set(HEX), set(WASHER))
        # Rows of ГОСТ 5915-70 (with its changes) and ГОСТ 11371-78 as printed, not the older editions.
        self.assertEqual(HEX[12][2], 10.8)
        self.assertEqual(WASHER[8], (8.4, 16.0, 1.6))
        self.assertEqual(HEX[48], (75, 30.0, 38.0))
        corners = hexagon(17)
        ys = [y for _, y in corners]
        self.assertAlmostEqual(max(ys) - min(ys), 17, places=9)

    def test_out_of_table_is_refused(self):
        with self.assertRaisesRegex(ValueError, "М11"):
            check("nut", 11, None)
        with self.assertRaisesRegex(ValueError, "33 мм для М10"):
            check("bolt", 10, 33)
        with self.assertRaisesRegex(ValueError, "М4"):
            check("bolt", 4, 20)
        self.assertIn(60, LENGTHS["bolt"][10])
        # The series of each size: M6 bolts end at 90 mm, M48 ones run to 300.
        self.assertEqual((LENGTHS["bolt"][6][-1], LENGTHS["bolt"][48][-1]), (90, 300))


class ConcentricSphereTests(unittest.TestCase):
    CONE = Solid.cone((-40, 0, 10), (40, 0, 50), 10)

    def test_the_axes_meet_on_the_vase_axis(self):
        centre = axes_meeting(VASE, self.CONE)
        np.testing.assert_allclose(centre, [0, 0, 30], atol=1e-12)
        self.assertIsNone(axes_meeting(VASE, Solid.cylinder((10, 0, 0), (10, 0, 50), 3)))

    def test_parallels_on_a_sphere(self):
        for h, rho in sphere_parallels(VASE, 30, 20):
            self.assertAlmostEqual(hypot(rho, h - 30), 20, places=9)
        for s in other_parallels(self.CONE, np.array([0.0, 0, 30]), 15):
            self.assertAlmostEqual(hypot(self.CONE.rim(s), s - float((np.array([0.0, 0, 30]) - self.CONE.base)
                                                                     @ self.CONE.axis)), 15, places=9)

    def test_the_lesson_agrees_with_the_traced_curve(self):
        result = solve_surface(SURFACES.validate_python({"kind": "bodies", "first": VASE_INPUT, "second": {
            "kind": "cone", "base": xyz(-40, 0, 10), "apex": xyz(40, 0, 50), "radius": 10}}))
        self.assertEqual(result["scene"]["method"]["kind"], "spheres")
        agreement = next(c for c in result["checks"] if c["kind"] == "auxiliary_agreement")
        self.assertGreater(agreement["points"], 10)
        self.assertLess(agreement["max_gap_to_traced_curve_mm"], 0.1)


@unittest.skipUnless(CAD, "CadQuery є необов'язковим extra backend[cad].")
class PartTests(unittest.TestCase):
    def test_library_fasteners_get_their_designation_and_stay_uncut(self):
        from app.cad_engine import fastened_demo, solve_cad
        result = solve_cad(fastened_demo())
        names = [r["name"] for r in result["scene"]["specification"] if r["standard"]]
        self.assertEqual(names, ["Болт М10×60 ГОСТ 7798-70", "Шайба 10 ГОСТ 11371-78", "Гайка М10 ГОСТ 5915-70"])
        volumes = {m["id"]: m["volume_mm3"] for m in result["scene"]["result"]["features"]}
        self.assertGreater(volumes["bolt"], 3.14 * 25 * 60)  # shank plus head

    def test_common_zone_and_exact_dimensions(self):
        from app.cad_engine import CadSpec, annotated_demo, solve_cad
        spec = annotated_demo().model_dump()
        spec["annotations"] = [
            {"kind": "position", "features": ["tapL", "tapR"], "axis": "x", "chain": True, "exact": True},
            {"kind": "form-tolerance", "characteristic": "flatness", "value": 0.03, "at": {"x": -20, "y": 0, "z": 8},
             "common": [{"x": 0, "y": 9, "z": 26}]}]
        notes = solve_cad(CadSpec.model_validate(spec))["scene"]["annotations"]
        self.assertTrue(all(n["boxed"] for n in notes if n["kind"] == "linear"))
        frame = next(n for n in notes if n["kind"] == "form_tolerance")
        self.assertEqual((frame["value"], len(frame["common"])), ("0,03 CZ", 1))
        spec["annotations"][1]["common"] = [{"x": 13, "y": 0, "z": 18}]
        with self.assertRaisesRegex(ValueError, "одного виду"):
            solve_cad(CadSpec.model_validate(spec))


if __name__ == "__main__":
    unittest.main()
