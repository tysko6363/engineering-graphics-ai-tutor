"""Involute splines, ГОСТ 6033-80, drawn by convention (ГОСТ 2.409)."""
import unittest
from importlib.util import find_spec

from app.tolerances import INVOLUTE_TEETH, involute_designation, involute_spline


class InvoluteRelationTests(unittest.TestCase):
    def test_pitch_shift_and_root(self):
        teeth = involute_spline(50, 2, 24)
        self.assertEqual((teeth["pitch"], teeth["root"]), (48, 45.6))
        self.assertAlmostEqual(teeth["shift"], -0.1)
        # Root and pitch inside D in every cell of the table. The root D − 2,2m does not depend on the shift, the
        # pitch mz = D − 1,1m − 2xm does: past x = 0,55 the pitch circle lies below the root (40×0,6, z = 64), as
        # with any large positive shift — so their order is not asserted.
        for (module, outer), z in INVOLUTE_TEETH.items():
            teeth = involute_spline(outer, module, z)
            with self.subTest(outer=outer, module=module, z=z):
                self.assertLess(teeth["root"], outer)
                self.assertLess(teeth["pitch"], outer)
                self.assertEqual(teeth["pitch"] < teeth["root"], teeth["x"] > 0.55)

    def test_table_two_of_the_standard(self):
        self.assertEqual(len(INVOLUTE_TEETH), 529)
        # Cells of each page of table 2 of the scan, the underlined (preferred) ones among them.
        for (module, outer), z in {(0.5, 4): 6, (0.8, 12): 13, (1.25, 45): 34, (2, 50): 24, (3.5, 52): 12,
                                   (2, 150): 74, (5, 320): 62, (10, 500): 48, (8, 450): 55, (6, 460): 75}.items():
            with self.subTest(outer=outer, module=module):
                self.assertEqual(INVOLUTE_TEETH[(module, outer)], z)
        # The table goes beyond |x| ≤ 0,5 that the engine used to require: 50×0,8 has z = 60, x = 0,7.
        self.assertAlmostEqual(involute_spline(50, 0.8, 60)["x"], 0.7)
        shifts = [involute_spline(D, m, z)["x"] for (m, D), z in INVOLUTE_TEETH.items()]
        self.assertGreater(min(shifts), -0.41)
        self.assertLess(max(shifts), 0.88)

    def test_refusals_name_the_way_out(self):
        with self.assertRaisesRegex(ValueError, r"z = 24, а не 20"):
            involute_spline(50, 2, 20)
        with self.assertRaisesRegex(ValueError, "Модуля m = 2,2"):
            involute_spline(50, 2.2, 20)
        with self.assertRaisesRegex(ValueError, "D = 600 у табл. 2"):
            involute_spline(600, 10, 58)
        with self.assertRaisesRegex(ValueError, "для цього D є: 0,5"):
            involute_spline(4, 1, 6)

    def test_designations(self):
        self.assertEqual(involute_designation(50, 2, "flanks", "9g"), "50×2×9g ГОСТ 6033-80")
        self.assertEqual(involute_designation(50, 2, "D", "g6"), "50×g6×2 ГОСТ 6033-80")
        self.assertEqual(involute_designation(12, 0.8, "flanks"), "12×0,8 ГОСТ 6033-80")
        with self.assertRaisesRegex(ValueError, "полем допуску D"):
            involute_designation(50, 2, "D")


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery є необов'язковим extra backend[cad].")
class InvoluteDrawingTests(unittest.TestCase):
    def solve(self, **changes):
        from app.cad_engine import CadSpec, involute_spline_demo, solve_cad
        spec = involute_spline_demo().model_dump()
        spec["annotations"][0].update(changes)
        return solve_cad(CadSpec.model_validate(spec))

    def test_conventional_representation(self):
        result = self.solve()
        check = next(c for c in result["checks"] if c.get("name") == "involute_spline_gost_6033")
        self.assertEqual((check["designation"], check["pitch_mm"], check["root_mm"]), ("50×2×9g ГОСТ 6033-80", 48, 45.6))
        notes = result["scene"]["annotations"]
        end = next(n for n in notes if n["kind"] == "spline")
        self.assertEqual((end["major"], end["minor"], end["pitch"]), (25, 22.8, 24))
        self.assertEqual(sorted(abs(n["start"][0]) for n in notes if n["kind"] == "center_line"), [24, 24])
        # Two root lines and the boundary at z = 30; the length of the teeth.
        self.assertEqual(len([n for n in notes if n["kind"] == "thread_line"]), 3)
        self.assertEqual([n["value"] for n in notes if n["kind"] == "linear"], [40])

    def test_centering_by_outer_diameter_uses_a_real_iso_field(self):
        check = next(c for c in self.solve(centering="D", field="g6")["checks"]
                     if c.get("name") == "involute_spline_gost_6033")
        self.assertEqual(check["designation"], "50×g6×2 ГОСТ 6033-80")
        self.assertTrue(check["tolerance_field"].startswith("g6("))
        with self.assertRaisesRegex(ValueError, "ступенем і літерою"):
            self.solve(field="g6")

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "z = 24, а не 30"):
            self.solve(teeth=30)
        with self.assertRaisesRegex(ValueError, "виходять за поверхню"):
            self.solve(high=80)

    def test_sheet_draws_the_pitch_dash_dotted(self):
        from app.drawing_sheet import SheetOptions, build_sheet
        sheet = build_sheet(self.solve()["scene"], SheetOptions(format="A3", orientation="portrait", scale="1:1",
                                                                 views=["front", "top"]))
        self.assertIn("50×2×9g ГОСТ 6033-80", [label.text for label in sheet.labels])
        self.assertTrue([line for line in sheet.lines if line.kind == "center" and line.dash])
        self.assertEqual(sheet.omitted, 0)


if __name__ == "__main__":
    unittest.main()
