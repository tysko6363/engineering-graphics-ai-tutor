import unittest
from importlib.util import find_spec

from app import bearings
from app.cad_engine import bearing_demo as bearing_unit, solve_cad


class BearingTableTest(unittest.TestCase):
    def test_rows_of_both_series(self):
        self.assertEqual(bearings.dimensions(205), (25, 52, 15))
        self.assertEqual(bearings.dimensions(310), (50, 110, 27))
        self.assertEqual(bearings.designation(205), "Підшипник 205 ГОСТ 8338-75")

    def test_series_are_ordered_and_medium_is_larger_than_light(self):
        for series in (200, 300):
            rows = [bearings.BEARINGS[n] for n in sorted(bearings.BEARINGS) if series <= n < series + 100]
            for (d1, o1, b1), (d2, o2, b2) in zip(rows, rows[1:]):
                self.assertTrue(d1 < d2 and o1 < o2 and b1 <= b2)
        for n in range(200, 231):
            if n in bearings.BEARINGS and n + 100 in bearings.BEARINGS:
                light, medium = bearings.BEARINGS[n], bearings.BEARINGS[n + 100]
                self.assertEqual(light[0], medium[0])
                self.assertLess(light[1], medium[1])

    def test_bore_code_from_04_is_five_times_the_bore(self):
        for n, (d, _, _) in bearings.BEARINGS.items():
            if n % 100 >= 4:
                self.assertEqual(d, 5 * (n % 100))

    def test_unknown_number_is_refused(self):
        with self.assertRaisesRegex(ValueError, "у рушії немає"):
            bearings.dimensions(406)


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery is optional")
class BearingAssemblyTest(unittest.TestCase):
    def test_bearing_between_shaft_and_housing_is_a_standard_item(self):
        out = solve_cad(bearing_unit())
        rows = out["scene"]["specification"]
        row = next(r for r in rows if r["name"] == "Підшипник 205 ГОСТ 8338-75")
        self.assertTrue(row["standard"])
        self.assertEqual(rows[-1]["name"], row["name"])

    def test_housing_bore_smaller_than_the_bearing_is_refused(self):
        with self.assertRaises(ValueError):
            solve_cad(bearing_unit(bore_radius=25))


if __name__ == "__main__":
    unittest.main()
