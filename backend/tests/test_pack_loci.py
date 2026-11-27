"""Level-plane lessons for solids of revolution, loci, projected tolerance zones and standard parts."""
import unittest
from fractions import Fraction
from importlib.util import find_spec

import numpy as np
from pydantic import TypeAdapter

from app.constraints import circumcentre, equidistant_from_planes, equidistant_on_line
from app.geometry_tasks import GeometryTask, geometry_result
from app.revolution import Cut, Solid
from app.revolved import Revolved, level_points, parallels, simple_section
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


class LevelLessonTests(unittest.TestCase):
    def test_parallels_are_read_on_the_meridian(self):
        self.assertEqual(parallels(VASE, 30), [10.0])
        self.assertAlmostEqual(parallels(VASE, 45)[0], 17.5, places=12)

    def test_simple_sections_by_body(self):
        self.assertEqual(simple_section(VASE, Cut(np.array([5.0, 0, 0]), np.array([1.0, 0, 0])), 20)[0][0], "line")
        self.assertEqual(simple_section(VASE, Solid.sphere((15, 0, 30), 14), 30)[0][0], "circle")
        across = simple_section(VASE, Solid.cylinder((-50, 0, 40), (50, 0, 40), 8), 40)
        self.assertEqual([item[0] for item in across], ["line", "line"])
        self.assertIsNone(simple_section(VASE, Solid.cone((-40, 0, 10), (40, 0, 50), 10), 30))

    def test_level_points_lie_on_both_surfaces(self):
        sphere = Solid.sphere((15, 0, 30), 14)
        level = level_points(VASE, sphere, 30, lambda p: True)
        self.assertEqual(len(level["points"]), 2)
        for p in level["points"]:
            self.assertLess(VASE.residual(p), 1e-9)
            self.assertLess(sphere.residual(p), 1e-9)

    def test_the_lesson_agrees_with_the_traced_curve(self):
        for other in ({"kind": "sphere", "center": xyz(15, 0, 30), "radius": 14},
                      {"kind": "plane", "origin": xyz(5, 0, 0), "normal": xyz(1, 0, 0.6)},
                      {"kind": "cylinder", "start": xyz(18, 0, -5), "end": xyz(18, 0, 65), "radius": 7}):
            with self.subTest(other=other["kind"]):
                result = solve_surface(SURFACES.validate_python({"kind": "bodies", "first": VASE_INPUT, "second": other}))
                self.assertEqual(result["scene"]["method"]["kind"], "parallels")
                agreement = next(c for c in result["checks"] if c["kind"] == "auxiliary_agreement")
                self.assertLess(agreement["max_gap_to_traced_curve_mm"], 0.3)

    def test_without_a_simple_section_or_meeting_axes_it_says_traced(self):
        # The cone's axis passes 5 mm beside the vase's axis: no level plane cuts it simply, no sphere centre.
        result = solve_surface(SURFACES.validate_python({"kind": "bodies", "first": VASE_INPUT, "second": {
            "kind": "cone", "base": xyz(-40, 5, 10), "apex": xyz(40, 5, 50), "radius": 10}}))
        self.assertEqual(result["scene"]["method"]["kind"], "net")


class LocusTests(unittest.TestCase):
    def test_on_a_line_equidistant_from_two_points(self):
        point, _ = equidistant_on_line(F(0, 0, 0), F(1, 0, 0), F(0, 4, 0), F(6, 4, 0))
        self.assertEqual(point, F(3, 0, 0))

    def test_circumcentre_is_exact(self):
        point, _ = circumcentre(F(0, 0, 0), F(6, 0, 0), F(0, 8, 0))
        self.assertEqual(point, F(3, 4, 0))
        point, _ = circumcentre(F(1, 0, 0), F(0, 1, 0), F(0, 0, 1))
        self.assertEqual(point, (Fraction(1, 3),) * 3)

    def test_collinear_points_have_no_circle(self):
        with self.assertRaisesRegex(ValueError, "одній прямій"):
            circumcentre(F(0, 0, 0), F(1, 1, 1), F(2, 2, 2))

    def test_equidistant_from_two_planes(self):
        points, exact, _, _ = equidistant_from_planes(F(0, 0, 0), F(1, 1, 1), [(F(0, 0, 1), Fraction(0)),
                                                                             (F(1, 0, 0), Fraction(10))])
        self.assertTrue(exact)
        self.assertEqual(points, [(5.0, 5.0, 5.0)])

    def test_planes_with_irrational_normals_stay_exact(self):
        # z = 0 and x + y = 0 (|n| = √2), line (t, 0, t): bisectors z = ±(x + y)/√2 meet it only at the origin,
        # once; the line (t, 1, 1) gives two points in closed form.
        points, rational, _, closed = equidistant_from_planes(F(0, 1, 1), F(1, 1, 1), [(F(0, 0, 1), Fraction(0)),
                                                                                       (F(1, 1, 0), Fraction(0))])
        self.assertFalse(rational)
        self.assertEqual(sorted(c[0] for c in closed), ["-1 + sqrt(2)", "-sqrt(2) - 1"])
        for (x, y, z) in points:
            self.assertAlmostEqual(abs(z), abs(x + y) / 2 ** .5, places=12)

    def test_a_line_through_the_common_line_gives_one_point_once(self):
        points, _, _, _ = equidistant_from_planes(F(0, 0, 0), F(0, 1, 0), [(F(0, 0, 1), Fraction(0)),
                                                                         (F(0, 3, 4), Fraction(10))])
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points[0][1], 10 / 3, places=12)

    def test_the_task_checks_equal_distances(self):
        result = geometry_result(GEOMETRY.validate_python({"kind": "equidistant-point", "mode": "on-line-from-points",
                                                           "p": xyz(0, 0, 0), "q": xyz(1, 0, 0), "a": xyz(0, 4, 0),
                                                           "b": xyz(6, 4, 0)}))
        self.assertTrue(result["checks"][0]["passed"])
        with self.assertRaises(Exception):
            GEOMETRY.validate_python({"kind": "equidistant-point", "mode": "circumcentre", "a": xyz(0, 0, 0)})


@unittest.skipUnless(CAD, "CadQuery є необов'язковим extra backend[cad].")
class PartTests(unittest.TestCase):
    def test_projected_zone(self):
        from app.cad_engine import CadSpec, solve_cad, toleranced_demo
        spec = toleranced_demo().model_dump()
        spec["annotations"] = spec["annotations"][:2] + [
            {"kind": "form-tolerance", "characteristic": "position", "value": 0.1, "at": {"x": 24.5, "y": -12, "z": 4},
             "datum": "A", "modifier": "P", "projected": 10, "view": "top"}]
        note = next(n for n in solve_cad(CadSpec.model_validate(spec))["scene"]["annotations"]
                    if n["kind"] == "form_tolerance")
        self.assertEqual((note["modifier"], note["projected"]), ("P", "10"))
        spec["annotations"][-1].pop("projected")
        with self.assertRaisesRegex(ValueError, "парою"):
            solve_cad(CadSpec.model_validate(spec))

    def test_standard_parts_are_listed_apart_and_left_uncut(self):
        from app.cad_engine import solve_cad, standard_demo
        from app.drawing_sheet import SheetOptions, build_sheet
        result = solve_cad(standard_demo())
        rows = result["scene"]["specification"]
        self.assertEqual([r["standard"] for r in rows], [False, False, False, True])
        self.assertEqual(rows[-1]["position"], 4)
        section = next(v for v in result["scene"]["steps"][-1]["views"] if v["id"] == "section")
        # The bolt (|x| ≤ 4 on paper) is drawn but never hatched.
        hatched = [p for s in section["strokes"] if s["role"] == "hatch" for p in s["points"]]
        self.assertFalse(any(abs(p["x"]) < 3.9 and 0 > p["y"] > -40 for p in hatched))
        sheet = build_sheet(result["scene"], SheetOptions(format="A3", scale="1:2", views=["front", "top", "section"]))
        texts = [label.text for label in sheet.labels]
        self.assertIn("Деталі", texts)
        self.assertIn("Стандартні вироби", texts)


if __name__ == "__main__":
    unittest.main()
