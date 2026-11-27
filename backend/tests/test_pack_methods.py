"""Traces, rotation methods, dimetry, DXF, sphere gores and inclined hatching: each against a closed form."""
import unittest
from fractions import Fraction
from math import atan2, degrees, hypot, pi, sqrt

from fastapi import HTTPException
from pydantic import TypeAdapter

from app.development import sphere_gores
from app.drawing_sheet import DXF_ENCODING, SheetOptions, build_sheet, dxf, dxf_text
from app.geometry import DIMETRIC, Point3
from app.geometry_tasks import GeometryTask, geometry_result
from app.methods import (area, line_traces, motion_checks, plane_parallel, plane_traces,
                         revolution_into_level, rotation_about_projecting, solve_on_plane)

GEOMETRY = TypeAdapter(GeometryTask)
TRIANGLE = (Point3(0, 0, 0), Point3(6, 0, 3), Point3(0, 4, 2))


def xyz(x, y, z):
    return {"x": x, "y": y, "z": z}


def solve(**spec):
    return geometry_result(GEOMETRY.validate_python(spec))


class LineTraceTests(unittest.TestCase):
    def test_traces_are_exact_fractions(self):
        traces, quadrants = line_traces(Point3(10, 20, 30), Point3(40, -10, 5))
        h, f, p = traces
        self.assertEqual(h.point, (46, -16, 0))
        self.assertEqual(f.point, (30, 0, Fraction(40, 3)))
        self.assertEqual(p.point, (0, 30, Fraction(115, 3)))
        self.assertEqual(quadrants, ["I", "II", "III"])

    def test_a_line_parallel_to_a_plane_has_no_trace_there(self):
        traces, _ = line_traces(Point3(0, 5, 10), Point3(10, 5, 20))
        self.assertIsNone(traces[1].point)
        self.assertIn("паралельна Π₂", traces[1].note)

    def test_the_scene_marks_each_trace(self):
        scene = solve(kind="line-traces", a=xyz(10, 20, 30), b=xyz(40, -10, 5))["scene"]
        labels = {m["label"] for v in scene["steps"][-1]["views"] for m in v["marks"]}
        self.assertTrue({"H", "F", "P"} <= labels)
        self.assertEqual(scene["traces"][0]["exact"], ["46", "-16", "0"])


class PlaneTraceTests(unittest.TestCase):
    def test_vanishing_points_are_the_intercepts(self):
        traces = plane_traces(Point3(60, 0, 0), Point3(2, 3, 4))
        self.assertEqual(traces.vanishing["x"], (60, 0, 0))
        self.assertEqual(traces.vanishing["y"], (0, 40, 0))
        self.assertEqual(traces.vanishing["z"], (0, 0, 30))

    def test_each_trace_lies_in_its_coordinate_plane_and_in_the_plane(self):
        traces = plane_traces(Point3(60, 0, 0), Point3(2, 3, 4))
        for name, axis in (("h0", 2), ("f0", 1), ("p0", 0)):
            point, direction = traces.lines[name]
            self.assertEqual(point[axis], 0)
            self.assertEqual(direction[axis], 0)
            self.assertEqual(sum(n * p for n, p in zip(traces.normal, point)), traces.offset)
            self.assertEqual(sum(n * d for n, d in zip(traces.normal, direction)), 0)

    def test_a_plane_parallel_to_an_axis_has_no_vanishing_point_on_it(self):
        traces = plane_traces(Point3(0, 0, 20), Point3(0, 1, 2))
        self.assertIsNone(traces.vanishing["x"])
        self.assertIsNotNone(traces.lines["p0"])

    def test_the_missing_coordinate_is_found_on_the_plane(self):
        traces = plane_traces(Point3(60, 0, 0), Point3(2, 3, 4))
        point, missing = solve_on_plane(traces, {"x": 10, "y": 10, "z": None})
        self.assertEqual((missing, point[2]), ("z", Fraction(35, 2)))
        with self.assertRaisesRegex(ValueError, "паралельна осі"):
            solve_on_plane(plane_traces(Point3(0, 0, 5), Point3(0, 0, 1)), {"x": 1, "y": None, "z": 5})


class RotationTests(unittest.TestCase):
    def test_vertical_axis_makes_the_segment_frontal(self):
        a, b = Point3(0, 0, 0), Point3(6, 4, 8)
        moved, _ = rotation_about_projecting((a, b), "vertical", a)
        self.assertAlmostEqual(moved[1].y, 0, places=12)
        self.assertEqual(moved[1].z, 8)
        self.assertAlmostEqual(hypot(moved[1].x, moved[1].z), sqrt(116), places=12)

    def test_frontal_axis_makes_the_segment_horizontal(self):
        a, b = Point3(0, 0, 0), Point3(6, 4, 8)
        moved, _ = rotation_about_projecting((a, b), "frontal-projecting", a)
        self.assertAlmostEqual(moved[1].z, 0, places=12)
        self.assertEqual(moved[1].y, 4)

    def test_a_segment_along_the_axis_is_refused(self):
        with self.assertRaisesRegex(ValueError, "паралельний осі"):
            rotation_about_projecting((Point3(0, 0, 0), Point3(0, 0, 9)), "vertical", Point3(0, 0, 0))

    def test_two_plane_parallel_moves_make_a_figure_horizontal(self):
        moves = plane_parallel(TRIANGLE, "top", None)
        self.assertEqual(len(moves), 2)
        checks = motion_checks(TRIANGLE, moves[-1], "horizontal")
        self.assertTrue(all(c["passed"] for c in checks))
        self.assertAlmostEqual(area(moves[-1]), 6 * sqrt(6), places=9)

    def test_revolution_into_a_level_plane_keeps_the_hinge_and_the_area(self):
        for about, goal in (("horizontal", "horizontal"), ("frontal", "frontal")):
            moved, _, radii = revolution_into_level(TRIANGLE, about)
            self.assertEqual(moved[0], TRIANGLE[0])
            self.assertEqual(radii[0], 0.0)
            self.assertTrue(all(c["passed"] for c in motion_checks(TRIANGLE, moved, goal)))

    def test_the_scene_reports_the_true_size(self):
        result = solve(kind="rotation", method="into-level-plane", vertices=[xyz(*p) for p in TRIANGLE])
        self.assertAlmostEqual(result["scene"]["rotation"]["true_area"], 6 * sqrt(6), places=9)
        self.assertEqual({c["name"] for c in result["checks"]},
                         {"lengths_preserved", "area_preserved", "level_position"})

    def test_methods_refuse_the_wrong_object(self):
        with self.assertRaises(HTTPException):
            solve(kind="rotation", method="about-projecting-line", vertices=[xyz(*p) for p in TRIANGLE])
        with self.assertRaises(HTTPException):
            solve(kind="rotation", method="into-level-plane", vertices=[xyz(0, 0, 0), xyz(1, 2, 3)])


class DimetryTests(unittest.TestCase):
    def test_axes_shorten_as_in_gost_2_317(self):
        lengths = [hypot(*(lambda p: (p.x, p.y))(DIMETRIC.project(Point3(*e))))
                   for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
        self.assertAlmostEqual(lengths[0], 2 * sqrt(2) / 3, places=12)
        self.assertAlmostEqual(lengths[2], 2 * sqrt(2) / 3, places=12)
        self.assertAlmostEqual(lengths[1], lengths[0] / 2, places=12)

    def test_axis_angles_are_7_10_and_41_25(self):
        x, y = DIMETRIC.project(Point3(1, 0, 0)), DIMETRIC.project(Point3(0, 1, 0))
        self.assertAlmostEqual(degrees(atan2(x.y, abs(x.x))), 7 + 10 / 60, delta=0.02)
        self.assertAlmostEqual(degrees(atan2(y.y, abs(y.x))), 41 + 25 / 60, delta=0.02)

    def test_a_round_body_gets_a_dimetric_view(self):
        scene = solve(kind="round-section", solid="cylinder", origin=xyz(0, 0, 0), radius=10, height=20,
                      operation="projection", axonometry="dimetric")["scene"]
        self.assertIn("dimetric", [v["id"] for v in scene["steps"][-1]["views"]])


class DxfTests(unittest.TestCase):
    def sheet(self):
        scene = solve(kind="segment", a=xyz(0, 0, 0), b=xyz(30, 20, 10))["scene"]
        return build_sheet(scene, SheetOptions(format="A3", scale="1:1"))

    def test_every_line_segment_becomes_a_line_entity(self):
        sheet = self.sheet()
        text = dxf(sheet)
        expected = sum(len(line.points) - 1 for line in sheet.lines
                       if not line.circle and not (line.fill and 3 <= len(line.points) <= 4))
        self.assertEqual(text.count("\n0\nLINE\n") + text.startswith("0\nLINE\n"), expected)
        self.assertTrue(text.rstrip().endswith("EOF"))
        self.assertIn("$DWGCODEPAGE\n3\nANSI_1251", text)
        text.encode(DXF_ENCODING)  # everything is representable in the declared code page

    def test_y_is_flipped_to_point_up(self):
        sheet = self.sheet()
        first = next(line for line in sheet.lines if not line.circle and not line.fill)
        text = dxf(sheet)
        self.assertIn(f"20\n{sheet.height - first.points[0][1]:.6f}", text)

    def test_drawing_symbols_get_plain_equivalents(self):
        self.assertEqual(dxf_text("A₂B₁′ Π₄ ⌀20"), "A2B1' П4 %%c20")
        self.assertEqual(dxf_text("Ω"), "\\U+03A9")  # outside cp1251 and without a plain equivalent

    def test_ezdxf_reads_it_when_available(self):
        try:
            import ezdxf
        except ImportError:
            self.skipTest("ezdxf не встановлено")
        import io
        document = ezdxf.read(io.StringIO(dxf(self.sheet())))
        self.assertGreater(len(document.modelspace()), 10)


class GoreTests(unittest.TestCase):
    def test_gores_keep_the_sphere_area_and_name_the_stretch(self):
        flat = sphere_gores(25)
        self.assertEqual(len(flat.outline), 12)
        self.assertAlmostEqual(flat.length, 2 * pi * 25, places=9)
        checks = {c["name"]: c for c in flat.checks}
        self.assertTrue(checks["gore_area"]["passed"])
        self.assertGreater(checks["gore_edge_stretch"]["stretch_percent"], 0)
        self.assertIn("наближена", flat.note)

    def test_more_gores_stretch_less(self):
        few, many = (sphere_gores(25, n).checks[1]["stretch_percent"] for n in (8, 24))
        self.assertLess(many, few)

    def test_without_the_explicit_request_a_sphere_is_still_refused(self):
        with self.assertRaises(HTTPException) as caught:
            solve(kind="round-section", solid="sphere", origin=xyz(0, 0, 0), radius=5,
                  operation="projection", development=True)
        self.assertIn("approximate=true", caught.exception.detail)


class InclinedHatchingTests(unittest.TestCase):
    BOX = [xyz(0, 0, 0), xyz(40, 0, 0), xyz(40, 30, 0), xyz(0, 30, 0)]

    def test_a_frontally_projecting_plane_is_hatched_on_pi_4(self):
        scene = solve(kind="poly-section", vertices=self.BOX, height=50, hatch=True,
                      plane={"origin": xyz(20, 15, 25), "normal": xyz(1, 0, 1)})["scene"]
        self.assertEqual(scene["hatching"]["view"], "aux1")
        self.assertTrue(scene["hatching"]["automatic_replacement"])
        aux = next(v for v in scene["steps"][-1]["views"] if v["id"] == "aux1")
        self.assertTrue(any(s["role"] == "hatch" for s in aux["strokes"]))

    def test_a_general_plane_needs_two_replacements(self):
        scene = solve(kind="poly-section", vertices=self.BOX, height=50, hatch=True,
                      plane={"origin": xyz(20, 15, 25), "normal": xyz(1, 1, 2)})["scene"]
        self.assertEqual(scene["hatching"]["view"], "aux2")
        self.assertEqual(len(scene["objective"]["axes"]), 2)


if __name__ == "__main__":
    unittest.main()
