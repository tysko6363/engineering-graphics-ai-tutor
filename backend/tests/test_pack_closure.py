"""Screws and studs, loci on curved surfaces, keyways and the prism over a non-convex base in any position."""
import unittest
from importlib.util import find_spec

import numpy as np
from pydantic import TypeAdapter

from app.fasteners import SCREW, designation, minor, thread_length, thread_marks
from app.nonconvex import Prismatic, section_prismatic
from app.polyhedra import Convex
from app.revolution import Cut, Solid, intersect, outline_strokes
from app.geometry import FRONT
from app.surface_tasks import SurfaceSpec, solve_surface
from app.tolerances import key_for

SURFACES = TypeAdapter(SurfaceSpec)
CAD = find_spec("cadquery") is not None
L_BASE = [(0, 0, 0), (40, 0, 0), (40, 0, 10), (10, 0, 10), (10, 0, 40), (0, 0, 40)]


def xyz(x, y, z):
    return {"x": x, "y": y, "z": z}


class ThreadTests(unittest.TestCase):
    def test_designations_and_thread_lengths(self):
        self.assertEqual(designation("screw", 8, 30), "Гвинт М8×30 ГОСТ 11738-84")
        self.assertEqual(designation("stud", 10, 40), "Шпилька М10×40 ГОСТ 22032-76")
        self.assertEqual(thread_length("bolt", 10, 60), 26)
        self.assertEqual(thread_length("screw", 10, 60), 32)
        self.assertEqual(thread_length("screw", 10, 20), 20)  # fully threaded when shorter than b
        # ГОСТ 7798-70: a M6×20 bolt is threaded to the head (× in the table), though 2d + 6 = 18 < 20.
        self.assertEqual(thread_length("bolt", 6, 20), 20)
        self.assertEqual(thread_length("bolt", 6, 25), 18)
        self.assertEqual(thread_length("bolt", 20, 160), 52)   # 2d + 12 over 125
        self.assertEqual(thread_length("bolt", 20, 220), 65)   # 2d + 25 over 200
        self.assertEqual(thread_length("stud", 36, 150), 84)   # the copy prints 81; 2d + 12 and its neighbours give 84
        self.assertEqual(set(SCREW), {3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 27, 30, 33, 36})

    def test_fine_pitch_and_screwed_ends(self):
        from app.fasteners import check, screwed_end
        self.assertEqual(designation("bolt", 12, 60, 1.25), "Болт М12×1,25×60 ГОСТ 7798-70")
        self.assertEqual(designation("bolt", 12, 60, 1.75), "Болт М12×60 ГОСТ 7798-70")  # the coarse pitch is not written
        self.assertEqual(designation("stud", 16, 60, None, 2), "Шпилька М16×60 ГОСТ 22038-76")
        self.assertEqual([screwed_end(16, k) for k in (1, 1.6, 2, 2.5)], [16, 25, 32, 40])
        self.assertAlmostEqual(minor(12, 1.25), 12 - 1.0825 * 1.25)
        with self.assertRaisesRegex(ValueError, "дрібний 1,25"):
            check("bolt", 12, 60, 1.5)
        with self.assertRaisesRegex(ValueError, "великим кроком"):
            check("screw", 10, 30, 1.25)

    def test_marks_run_on_the_minor_diameter_and_close_with_an_end_line(self):
        thin, ends = thread_marks("bolt", 10, 60, (0, 0, 0), True)
        self.assertEqual(len(thin), 2)
        self.assertEqual(len(ends), 1)
        for a, b in thin:
            self.assertAlmostEqual(abs(a[0]), minor(10) / 2, places=12)
            self.assertAlmostEqual(abs(a[2] - b[2]), 26, places=12)
        stud_thin, stud_ends = thread_marks("stud", 10, 30, (0, 0, 0), True)
        self.assertEqual((len(stud_thin), len(stud_ends)), (4, 2))
        self.assertEqual(thread_marks("nut", 10, None, (0, 0, 0), True), ([], []))


class KeyTableTests(unittest.TestCase):
    def test_keys_by_shaft_diameter(self):
        self.assertEqual(key_for(40), (12, 8, 5.0, 3.3))
        self.assertEqual(key_for(30), (8, 7, 4.0, 3.3))     # 30 belongs to "over 22 up to 30"
        self.assertEqual(key_for(30.5), (10, 8, 5.0, 3.3))
        with self.assertRaisesRegex(ValueError, "поза таблицею"):
            key_for(100)


class LocusTests(unittest.TestCase):
    def solve(self, **spec):
        return solve_surface(SURFACES.validate_python({"kind": "surface-locus", **spec}))

    def test_on_a_cylinder_from_a_point(self):
        result = self.solve(surface={"kind": "cylinder", "start": xyz(0, 0, 0), "end": xyz(0, 0, 60), "radius": 20},
                            distance=25, point=xyz(30, 0, 30))
        self.assertTrue(all(c["passed"] for c in result["checks"]))
        for curve in result["scene"]["result"]["curves"]:
            for p in curve["points"]:
                self.assertAlmostEqual(float(np.linalg.norm([p.x - 30, p.y, p.z - 30])), 25, places=6)

    def test_on_a_torus_from_its_centre(self):
        result = self.solve(surface={"kind": "torus", "center": xyz(0, 0, 0), "axis": xyz(0, 0, 1), "major": 40,
                                     "minor": 15}, distance=30, point=xyz(0, 0, 0))
        self.assertEqual(result["outputs"]["curve_count"]["exact"], 2)

    def test_on_a_cone_from_a_plane_two_curves(self):
        result = self.solve(surface={"kind": "cone", "base": xyz(0, 0, 0), "apex": xyz(0, 0, 60), "radius": 25},
                            distance=10, plane={"kind": "plane", "origin": xyz(0, 0, 0), "normal": xyz(1, 0, 1)})
        self.assertEqual(result["outputs"]["curve_count"]["exact"], 2)

    def test_point_and_plane_together_are_refused(self):
        with self.assertRaisesRegex(ValueError, "одне"):
            self.solve(surface={"kind": "sphere", "center": xyz(0, 0, 0), "radius": 5}, distance=1)


class NonConvexTests(unittest.TestCase):
    BODY = Prismatic(L_BASE, (5, 30, 3))

    def test_a_section_crossing_every_lateral_face_is_one_closed_l(self):
        normal = np.array([0.0, 1, 0.3]) / np.linalg.norm([0, 1, 0.3])
        (curve,), residuals = intersect(self.BODY, Cut(np.array([0.0, 15, 0]), normal))
        self.assertTrue(curve.closed)
        self.assertEqual(len(curve.points), 7)  # six corners and the closing one
        self.assertLess(max(residuals), 1e-9)

    def test_a_level_section_through_the_foot_is_a_rectangle(self):
        (curve,), _ = intersect(self.BODY, Cut(np.array([20.0, 0, 5]), np.array([0.0, 0, 1])))
        self.assertTrue(curve.closed)
        self.assertEqual(len(curve.points), 5)

    def test_touching_a_vertex_gives_no_curve(self):
        segments = section_prismatic(self.BODY, (0, 0, 0), (1, 0, 1))
        self.assertEqual(segments, [])

    def test_a_bar_through_the_leg_gives_two_closed_loops(self):
        bar = Convex.prism([(-5, 10, 20), (50, 10, 20), (50, 20, 20), (-5, 20, 20)], (0, 0, 8))
        curves, residuals = intersect(self.BODY, bar)
        self.assertEqual([c.closed for c in curves], [True, True])
        self.assertLess(max(residuals), 1e-9)

    def test_a_cylinder_through_it(self):
        curves, residuals = intersect(self.BODY, Solid.cylinder((20, -10, 5), (20, 50, 5), 4))
        self.assertEqual(len(curves), 2)
        self.assertLess(max(residuals), 1e-9)

    def test_only_the_polygon_edges_are_drawn_and_the_notch_is_empty(self):
        self.assertEqual(len(self.BODY.edges), 18)
        self.assertFalse(self.BODY.contains((25, 15, 25)))   # inside the bounding box, outside the L
        self.assertTrue(self.BODY.contains((7, 15, 25)))
        self.assertTrue(outline_strokes(self.BODY, FRONT))

    def test_a_self_crossing_base_is_refused(self):
        with self.assertRaisesRegex(ValueError, "простий"):
            Prismatic([(0, 0, 0), (10, 0, 10), (10, 0, 0), (0, 0, 10)], (0, 10, 0))   # a bow tie: no net area
        with self.assertRaisesRegex(ValueError, "простим"):
            Prismatic([(0, 0, 0), (20, 0, 10), (20, 0, 0), (0, 0, 4)], (0, 10, 0))  # crossing, some net area


@unittest.skipUnless(CAD, "CadQuery є необов'язковим extra backend[cad].")
class PartTests(unittest.TestCase):
    def test_screw_and_stud_assembly(self):
        from app.cad_engine import screwed_demo, solve_cad
        result = solve_cad(screwed_demo())
        names = [r["name"] for r in result["scene"]["specification"] if r["standard"]]
        self.assertEqual(names, ["Гвинт М10×20 ГОСТ 11738-84", "Шпилька М10×30 ГОСТ 22032-76", "Гайка М10 ГОСТ 5915-70"])
        threads = [n for n in result["scene"]["annotations"] if n["kind"] in ("thread_line", "thread_end")]
        self.assertTrue(threads and all(n["view"] == "section" for n in threads))

    def test_keyway_against_the_table(self):
        from app.cad_engine import CadSpec, keyway_demo, solve_cad
        result = solve_cad(keyway_demo())
        check = next(c for c in result["checks"] if c.get("name") == "keyway_gost_23360")
        self.assertEqual((check["b_mm"], check["t1_mm"], check["key"]), (12, 5.0, "12×8"))
        values = sorted(n["value"] for n in result["scene"]["annotations"] if n["kind"] == "linear")
        self.assertEqual(values, [12, 35.0])
        spec = keyway_demo().model_dump()
        spec["features"][1]["profile"]["vertices"] = [[-5, 15], [5, 15], [5, 22], [-5, 22]]
        with self.assertRaisesRegex(ValueError, "ГОСТ 23360-78"):
            solve_cad(CadSpec.model_validate(spec))


if __name__ == "__main__":
    unittest.main()
