"""Straight-sided splines, ГОСТ 1139-80, drawn by convention (ГОСТ 2.409)."""
import unittest
from importlib.util import find_spec

from app.tolerances import SPLINE_SERIES, spline_designation, spline_for


class SplineTableTests(unittest.TestCase):
    def test_rows_of_each_series(self):
        self.assertEqual(spline_for(8, 36, 40), (7, "легка"))
        self.assertEqual(spline_for(8, 36, 42), (7, "середня"))
        self.assertEqual(spline_for(6, 13, 16), (3.5, "середня"))
        self.assertEqual(spline_for(20, 102, 115), (8, "важка"))
        self.assertEqual([len(rows) for rows in SPLINE_SERIES.values()], [15, 20, 18])

    def test_table_is_consistent(self):
        # Every row is unique, the inner diameter is below the outer, a tooth fits on the inner circle.
        rows = [row for rows in SPLINE_SERIES.values() for row in rows]
        self.assertEqual(len({row[:3] for row in rows}), len(rows))
        for z, d, big, b in rows:
            with self.subTest(row=(z, d, big)):
                self.assertLess(d, big)
                self.assertLess(z * b, 3.1416 * d)

    def test_unknown_row_names_its_neighbours(self):
        with self.assertRaisesRegex(ValueError, r"8×36×40 \(b = 7\)"):
            spline_for(8, 35, 40)

    def test_designation(self):
        self.assertEqual(spline_designation("d", 8, 36, 40, 7), "d−8×36×40×7")
        self.assertEqual(spline_designation("b", 6, 13, 16, 3.5), "b−6×13×16×3,5")


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery є необов'язковим extra backend[cad].")
class SplineDrawingTests(unittest.TestCase):
    def solve(self, **changes):
        from app.cad_engine import CadSpec, solve_cad, spline_demo
        spec = spline_demo().model_dump()
        spec["annotations"][0].update(changes)
        return solve_cad(CadSpec.model_validate(spec))

    def test_conventional_representation(self):
        result = self.solve()
        check = next(c for c in result["checks"] if c.get("name") == "spline_gost_1139")
        self.assertEqual((check["series"], check["b_mm"], check["designation"]), ("легка", 7, "d−8×36×40×7"))
        notes = result["scene"]["annotations"]
        end = next(n for n in notes if n["kind"] == "spline")
        self.assertEqual((end["major"], end["minor"], end["view"]), (20, 18, "top"))
        lines = [n for n in notes if n["kind"] == "thread_line"]
        # Two thin lines of d over z 30…70 and one thin boundary at z = 30; the shaft's end is its own edge.
        self.assertEqual(len(lines), 3)
        self.assertEqual(sorted(abs(n["start"][0]) for n in lines[:2]), [18, 18])
        self.assertEqual([n["value"] for n in notes if n["kind"] == "linear"], [40])

    def test_whole_shaft_has_no_boundary_nor_length(self):
        notes = self.solve(low=None)["scene"]["annotations"]
        self.assertEqual(len([n for n in notes if n["kind"] == "thread_line"]), 2)
        self.assertFalse([n for n in notes if n["kind"] == "linear"])

    def test_tolerance_fields_as_in_the_standards_example(self):
        # ГОСТ 1139-80 п. 2.7, the shaft of the example joint: d − 8×36f7×40a11×7f9.
        result = self.solve(fields={"d": "f7", "D": "a11", "b": "f9"})
        check = next(c for c in result["checks"] if c.get("name") == "spline_gost_1139")
        self.assertEqual(check["designation"], "d−8×36f7×40a11×7f9")
        self.assertEqual(check["tolerance_fields"]["D"], "a11(−0,31/−0,47)")
        with self.assertRaisesRegex(ValueError, "всіх трьох"):
            self.solve(fields={"d": "f7"})
        with self.assertRaisesRegex(ValueError, "«zd»"):
            self.solve(fields={"d": "zd7", "D": "a11", "b": "f9"})

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "ГОСТ 1139-80 немає"):
            self.solve(inner=35)
        with self.assertRaisesRegex(ValueError, "виходять за поверхню"):
            self.solve(high=80)

    def test_sheet_writes_the_designation_on_a_leader(self):
        from app.drawing_sheet import SheetOptions, build_sheet
        sheet = build_sheet(self.solve()["scene"], SheetOptions(format="A3", orientation="portrait", scale="1:1",
                                                                 views=["front", "top"]))
        self.assertIn("d−8×36×40×7", [label.text for label in sheet.labels])
        self.assertEqual(sheet.omitted, 0)


if __name__ == "__main__":
    unittest.main()
