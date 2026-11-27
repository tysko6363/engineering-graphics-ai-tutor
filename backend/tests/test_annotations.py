"""Feature sizes, tolerances, threads, roughness and the form-1 title block.

Values come from the model and are checked on the B-rep; the sheet only places them. The CAD part of
these tests needs the optional CadQuery extra and skips without it.
"""
import unittest
from fractions import Fraction
from importlib.util import find_spec

from app.dimensions import roughness, thread_arc
from app.drawing_sheet import SheetOptions, build_sheet, dxf
from app.tolerances import fit, limits, roughness_text, standard_tolerance, thread

CAD = find_spec("cadquery") is not None


def width(text, size):
    return len(text) * size * 0.6


class ToleranceTests(unittest.TestCase):
    def test_table_values_of_iso_286(self):
        self.assertEqual(standard_tolerance(20, 7), 21)
        self.assertEqual(standard_tolerance(20, 6), 13)
        self.assertEqual(standard_tolerance(10, 7), 15)       # 10 belongs to 6–10
        self.assertEqual(standard_tolerance(10.01, 7), 18)    # just above it, 10–18
        self.assertEqual(standard_tolerance(500, 11), 400)

    def test_fields_h_h_js(self):
        self.assertEqual(limits(20, "H7").text(), "H7(+0,021)")
        self.assertEqual(limits(20, "h6").text(), "h6(−0,013)")
        self.assertEqual(limits(20, "js9").text(), "js9±0,026")
        self.assertEqual((limits(20, "H7").upper, limits(20, "H7").lower), (Fraction(21, 1000), 0))

    def test_explicit_deviations(self):
        self.assertEqual(limits(20, upper=0.1, lower=-0.2).text(), "(+0,1/−0,2)")
        with self.assertRaisesRegex(ValueError, "більшим"):
            limits(20, upper=-0.1, lower=0.1)

    def test_an_untabulated_deviation_is_refused_by_name(self):
        # The table now covers a–zc and J; t up to 24 mm is a blank cell of the standard, zd is no letter at all.
        with self.assertRaisesRegex(ValueError, "«t»"):
            limits(20, "t6")
        with self.assertRaisesRegex(ValueError, "«zd»"):
            limits(20, "zd7")
        with self.assertRaisesRegex(ValueError, "3150"):
            limits(3200, "H7")

    def test_a_fit_reports_its_kind(self):
        result = fit(20, "H7", "h6")
        self.assertEqual(result["kind"], "із зазором")
        self.assertAlmostEqual(result["max_clearance_mm"], 0.034, places=12)


class ThreadAndRoughnessTests(unittest.TestCase):
    def test_metric_threads(self):
        self.assertEqual(thread(10).designation(), "M10")
        self.assertEqual(thread(10, 1.25).designation(), "M10×1,25")
        self.assertEqual(thread(12, left=True).designation(), "M12LH")
        self.assertAlmostEqual(thread(10).minor, 10 - 1.0825 * 1.5, places=12)
        with self.assertRaisesRegex(ValueError, "меншим"):
            thread(10, 2)
        with self.assertRaisesRegex(ValueError, "першого ряду"):
            thread(11)

    def test_roughness_series(self):
        self.assertEqual(roughness_text(1.6), "Ra 1,6")
        with self.assertRaisesRegex(ValueError, "ГОСТ 2789"):
            roughness_text(2)

    def test_the_thread_arc_is_three_quarters(self):
        arc = thread_arc((0, 0), 10)
        first, last = arc.points[0], arc.points[-1]
        self.assertTrue(all(abs((x * x + y * y) ** .5 - 10) < 1e-9 for x, y in arc.points))
        self.assertGreater(((first[0] - last[0]) ** 2 + (first[1] - last[1]) ** 2) ** .5, 5)

    def test_the_roughness_sign_opens_60_degrees_and_stands_upright(self):
        sign = roughness((0, 0), (0, -1), "Ra 1,6", width)
        short, tip, tall = next(p for p in sign.lines if p.kind == "roughness").points
        self.assertLess(tall[1], short[1])  # the long leg rises higher (paper y points down)
        import math
        # The angle between the legs, both measured from the tip.
        a = math.atan2(short[1] - tip[1], short[0] - tip[0])
        b = math.atan2(tall[1] - tip[1], tall[0] - tip[0])
        self.assertAlmostEqual(abs(math.degrees(a - b)), 60, places=6)
        self.assertEqual(sign.label[4], 0.0)


@unittest.skipUnless(CAD, "CadQuery є необов'язковим extra backend[cad].")
class PartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.cad_engine import annotated_demo, solve_cad
        cls.result = solve_cad(annotated_demo())
        cls.scene = cls.result["scene"]

    def notes(self, kind):
        return [n for n in self.scene["annotations"] if n["kind"] == kind]

    def test_every_note_was_checked_on_the_part(self):
        names = [c.get("name") for c in self.result["checks"]]
        self.assertEqual(names.count("diameter_on_model"), 2)
        self.assertEqual(names.count("thread_fits_model"), 2)
        self.assertEqual(names.count("roughness_on_face"), 2)
        self.assertTrue(all(c.get("passed", True) for c in self.result["checks"]))

    def test_sizes_come_from_the_model(self):
        diameters = sorted((n["value"], n["suffix"]) for n in self.notes("diameter"))
        self.assertEqual(diameters, [(10.0, "H7(+0,015)"), (26.0, "")])
        linear = sorted(n["value"] for n in self.notes("linear"))
        self.assertEqual(linear, [8.0, 8.0, 18.0, 44.0])  # chain 8 + 44, y position 8, boss height 18

    def test_the_tapped_holes_are_internal_m6(self):
        threads = self.notes("thread")
        self.assertEqual({(n["text"], n["internal"]) for n in threads}, {("M6", True)})
        self.assertEqual({(n["major"], n["minor"]) for n in threads}, {(3.0, 2.5)})

    def test_a_size_without_its_face_is_refused(self):
        from app.cad_engine import CadSpec, annotated_demo, solve_cad
        spec = annotated_demo().model_dump()
        spec["annotations"] = [{"kind": "diameter", "feature": "boss"}]
        spec["features"][1]["profile"]["radius"] = 13
        spec["features"].append({"id": "ghost", "op": "extrude", "z": 40, "height": 2,
                                 "profile": {"kind": "circle", "center": [0, 0], "radius": 3}})
        spec["annotations"] = [{"kind": "diameter", "feature": "ghost"}]
        with self.assertRaisesRegex(ValueError, "немає"):
            solve_cad(CadSpec.model_validate(spec))

    def test_a_thread_that_does_not_fit_the_hole_is_refused(self):
        from app.cad_engine import CadSpec, annotated_demo, solve_cad
        spec = annotated_demo().model_dump()
        spec["annotations"] = [{"kind": "thread", "feature": "tapL", "nominal": 10}]
        with self.assertRaisesRegex(ValueError, "не відповідає внутрішній різьбі M10"):
            solve_cad(CadSpec.model_validate(spec))

    def test_roughness_off_the_surface_is_refused(self):
        from app.cad_engine import CadSpec, annotated_demo, solve_cad
        spec = annotated_demo().model_dump()
        spec["annotations"] = [{"kind": "roughness", "ra": 1.6, "at": {"x": 0, "y": 0, "z": 40}}]
        with self.assertRaisesRegex(ValueError, "не лежить на поверхні"):
            solve_cad(CadSpec.model_validate(spec))

    def test_the_sheet_draws_them_and_omits_nothing(self):
        sheet = build_sheet(self.scene, SheetOptions(format="A3", scale="1:1", views=["front", "top", "right"]))
        self.assertEqual(sheet.omitted, 0)
        kinds = {line.kind for line in sheet.lines}
        self.assertTrue({"thread", "roughness", "dimension", "arrow"} <= kinds)
        texts = [label.text for label in sheet.labels]
        # ГОСТ 2.307: the field in the size's font, the deviation smaller after it, in brackets.
        at = texts.index("⌀10H7")
        self.assertEqual(texts[at + 1:at + 4], ["(", "+0,015", ")"])
        self.assertLess(next(l for l in sheet.labels if l.text == "+0,015").size,
                        next(l for l in sheet.labels if l.text == "⌀10H7").size)
        self.assertEqual(texts.count("M6"), 2)
        self.assertIn("Ra 6,3 (√)", texts)
        # The model dimensions its own circles: no automatic second ⌀26.
        self.assertEqual(texts.count("⌀26"), 1)

    def test_form_one_title_block(self):
        options = SheetOptions(format="A3", scale="1:1", views=["front", "top", "right"], title_block="form1",
                               title="Корпус", designation="ІГ.01.001.00", material="Сталь 45",
                               organization="Кафедра ІГ", student="Студент А.", sheet_number=1, sheets=2)
        sheet = build_sheet(self.scene, options)
        texts = [label.text for label in sheet.labels]
        for text in ("ІГ.01.001.00", "Корпус", "Сталь 45", "Кафедра ІГ", "Розроб.", "Аркуш 1", "Аркушів 2",
                     "Масштаб", "1:1"):
            self.assertIn(text, texts)
        frame = [line for line in sheet.lines if line.kind == "title"]
        xs = [x for line in frame for x, _ in line.points]
        ys = [y for line in frame for _, y in line.points]
        self.assertAlmostEqual(max(xs) - min(xs), 185, places=9)
        self.assertAlmostEqual(max(ys) - min(ys), 55, places=9)
        self.assertIn("AC1009", dxf(sheet))

    def test_form_one_needs_185_mm(self):
        with self.assertRaisesRegex(ValueError, "185"):
            build_sheet(self.scene, SheetOptions(format="A4", orientation="portrait", left=30, scale="1:2",
                                                 title_block="form1"))


if __name__ == "__main__":
    unittest.main()
