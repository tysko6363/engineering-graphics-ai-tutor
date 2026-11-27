"""The torus taught like a solid of revolution, the section line by ГОСТ 2.303 and the broken section."""
import unittest
from importlib.util import find_spec
from math import cos, pi, sin

import numpy as np
from pydantic import TypeAdapter

from app import dimensions
from app.surface_tasks import SurfaceSpec, solve_surface
from app.torus import Torus

SURFACES = TypeAdapter(SurfaceSpec)
CAD = find_spec("cadquery") is not None
TORUS = {"kind": "torus", "center": {"x": 0, "y": 0, "z": 0}, "axis": {"x": 0, "y": 0, "z": 1}, "major": 30,
         "minor": 10}


def xyz(x, y, z):
    return {"x": x, "y": y, "z": z}


def agreement(other):
    result = solve_surface(SURFACES.validate_python({"kind": "bodies", "first": TORUS, "second": other}))
    return next(c for c in result["checks"] if c["kind"] == "auxiliary_agreement"), result


class TorusParallelTests(unittest.TestCase):
    def test_parallels_at_a_height(self):
        torus = Torus.ring((0, 0, 0), (0, 0, 1), 30, 10)
        self.assertEqual(torus.parallels_at(0), [40, 20])
        outer, inner = torus.parallels_at(6)
        self.assertAlmostEqual(outer, 38)
        self.assertAlmostEqual(inner, 22)
        self.assertEqual(torus.parallels_at(12), [])

    def test_parallels_on_a_sphere_lie_on_both(self):
        torus = Torus.ring((0, 0, 0), (0, 0, 1), 30, 10)
        for centre_h, radius in ((5, 30), (-8, 25), (0, 40)):
            found = torus.sphere_parallels_at(centre_h, radius)
            self.assertTrue(found)
            for h, rho in found:
                self.assertAlmostEqual((rho - 30) ** 2 + h * h, 100, places=9)
                self.assertAlmostEqual(rho * rho + (h - centre_h) ** 2, radius ** 2, places=9)


class TorusLessonTests(unittest.TestCase):
    def test_coaxial_sphere_meets_it_along_whole_parallels(self):
        check, result = agreement({"kind": "sphere", "center": xyz(0, 0, 5), "radius": 30})
        self.assertEqual(check["method"], "parallels")
        self.assertLess(check["max_gap_to_traced_curve_mm"], 1e-9)
        self.assertIn("співвісні", str(result["scene"]["steps"]))

    def test_coaxial_cylinder(self):
        check, _ = agreement({"kind": "cylinder", "start": xyz(0, 0, -20), "end": xyz(0, 0, 20), "radius": 35})
        self.assertLess(check["max_gap_to_traced_curve_mm"], 1e-9)

    def test_cylinder_across_the_axis_by_level_planes(self):
        check, _ = agreement({"kind": "cylinder", "start": xyz(-50, 0, 4), "end": xyz(50, 0, 4), "radius": 8})
        self.assertEqual(check["method"], "parallels")
        self.assertLess(check["max_surface_residual_mm"], 1e-6)

    def test_cone_whose_axis_meets_the_torus_axis_by_spheres(self):
        check, _ = agreement({"kind": "cone", "base": xyz(-60, 0, -30), "apex": xyz(20, 0, 20), "radius": 12})
        self.assertEqual(check["method"], "spheres")
        self.assertLess(check["max_surface_residual_mm"], 1e-6)

    def test_a_skew_cylinder_is_traced_without_a_lesson(self):
        result = solve_surface(SURFACES.validate_python({"kind": "bodies", "first": TORUS, "second": {
            "kind": "cylinder", "start": xyz(-50, 30, -3), "end": xyz(50, 25, 6), "radius": 6}}))
        self.assertFalse(any(c["kind"] == "auxiliary_agreement" for c in result["checks"]))


class DecimalCommaTests(unittest.TestCase):
    def test_sizes_use_a_decimal_comma(self):
        self.assertEqual(dimensions.format_value(60.176), "60,176")
        self.assertEqual(dimensions.format_value(12.5, "R"), "R12,5")


@unittest.skipUnless(CAD, "CadQuery є необов'язковим extra backend[cad].")
class SectionDesignationTests(unittest.TestCase):
    @staticmethod
    def flange(section):
        from app.cad_engine import CadSpec
        a = 45 * pi / 180
        return CadSpec.model_validate({"features": [
            {"id": "disk", "op": "extrude", "profile": {"kind": "circle", "center": [0, 0], "radius": 40}, "height": 12,
             "z": 0},
            {"id": "c", "op": "extrude", "profile": {"kind": "circle", "center": [0, 0], "radius": 10}, "height": 12,
             "z": 0},
            {"id": "h", "op": "extrude", "profile": {"kind": "circle", "center": [28 * cos(a), 28 * sin(a)], "radius": 5},
             "height": 12, "z": 0},
            {"id": "b1", "op": "cut", "left": "disk", "right": "c"},
            {"id": "part", "op": "cut", "left": "b1", "right": "h"}], "output": "part", **section})

    def views(self, section):
        from app.cad_engine import solve_cad
        frame = solve_cad(self.flange(section))["scene"]["steps"][-1]
        return {view["id"]: view for view in frame["views"]}

    def test_open_line_thick_strokes_and_same_letters(self):
        top = self.views({"section_y": 0})["top"]
        thick = [s for s in top["strokes"] if s.get("designation")]
        self.assertEqual(len(thick), 2)  # a simple section: one stroke at each end, no line between
        for stroke in thick:
            (a, b) = [(p["x"], p["y"]) for p in stroke["points"]]
            self.assertAlmostEqual(np.hypot(b[0] - a[0], b[1] - a[1]), 8)
        letters = [m for m in top["marks"] if m.get("designation")]
        self.assertEqual({m["text"] for m in letters}, {"A"})
        self.assertEqual(len(letters), 2)

    def test_designation_stays_out_of_the_overall_sizes(self):
        from app.cad_engine import solve_cad
        from app.drawing_sheet import SheetOptions, build_sheet
        sheet = build_sheet(solve_cad(self.flange({"section_y": 0}))["scene"],
                            SheetOptions(format="A3", scale="1:1", views=["front", "top", "section"]))
        texts = [label.text for label in sheet.labels]
        self.assertIn("80", texts)
        self.assertNotIn("102", texts)
        self.assertEqual(texts.count("A"), 2)

    def test_broken_section_turns_the_slanted_figure_into_the_plane(self):
        views = self.views({"section_broken": {"y": 0, "x_at": 0, "angle": 45}})
        section = views["section"]
        given = [s for s in section["strokes"] if s["role"] != "hatch"]
        xs = [p["x"] for s in given for p in s["points"]]
        # The turned figure runs 40 mm past the fold (paper x = −model x): the full radius, not 40·cos 45°.
        self.assertAlmostEqual(min(xs), -40, places=3)
        self.assertAlmostEqual(max(xs), 40, places=3)
        walls = {round(s["points"][0]["x"], 3) for s in given
                 if all(abs(p["x"] - s["points"][0]["x"]) < 1e-6 for p in s["points"])}
        # The small hole at radius 28 lands at 23…33 along the turned plane; no line at the fold x = 0.
        self.assertTrue({-23.0, -33.0} <= walls)
        self.assertNotIn(0.0, walls)
        top = views["top"]
        self.assertEqual(len([s for s in top["strokes"] if s.get("designation")]), 3)  # two ends and the bend

    def test_elements_behind_the_turned_plane_project_straight(self):
        from app.cad_engine import CadSpec, solve_cad
        spec = self.flange({"section_broken": {"y": 0, "x_at": 0, "angle": 45}}).model_dump()
        spec["features"].insert(3, {"id": "boss", "op": "extrude", "z": 12, "height": 10,
                                    "profile": {"kind": "circle", "center": [25, 5], "radius": 4}})
        spec["features"].append({"id": "whole", "op": "union", "left": "part", "right": "boss"})
        spec["output"] = "whole"
        section = next(v for v in solve_cad(CadSpec.model_validate(spec))["scene"]["steps"][-1]["views"]
                       if v["id"] == "section")
        walls = {(round(s["points"][0]["x"], 3), round(min(-p["y"] for p in s["points"]), 3))
                 for s in section["strokes"] if s["role"] != "hatch"
                 and all(abs(p["x"] - s["points"][0]["x"]) < 1e-6 for p in s["points"])}
        # The boss stands behind the turned plane: ГОСТ 2.305 draws it where it projects, x 21…29 above z = 12,
        # not turned with the cut (that would put it at 25√2·… along the plane).
        self.assertTrue({(-21.0, 12.0), (-29.0, 12.0)} <= walls)

    def test_an_assembly_takes_a_broken_section_part_by_part(self):
        from app.cad_engine import CadSpec, assembly_demo, solve_cad
        spec = assembly_demo().model_dump()
        spec["section_broken"] = {"y": 0, "x_at": 0, "angle": 40}
        section = next(v for v in solve_cad(CadSpec.model_validate(spec))["scene"]["steps"][-1]["views"]
                       if v["id"] == "section")
        self.assertTrue([s for s in section["strokes"] if s["role"] == "hatch"])

    def test_broken_section_is_validated(self):
        with self.assertRaisesRegex(ValueError, "простий розріз"):
            self.flange({"section_broken": {"y": 0, "x_at": 0, "angle": 0.5}})
        with self.assertRaisesRegex(ValueError, "без section_y"):
            self.flange({"section_y": 0, "section_broken": {"y": 0, "x_at": 0, "angle": 30}})
