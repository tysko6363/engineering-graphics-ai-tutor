import unittest
from importlib.util import find_spec

from app import fasteners
from app.cad_engine import CadSpec, fastened_demo, solve_cad


class SpringWasherTableTest(unittest.TestCase):
    """ГОСТ 6402-70, normal type: bore d and square section s = b."""

    def test_rows_and_designation(self):
        self.assertEqual(fasteners.SPRING[12], (12.2, 3.0))
        self.assertEqual(fasteners.SPRING[16], (16.3, 3.5))
        self.assertEqual(fasteners.designation("spring_washer", 12, None), "Шайба 12 65Г ГОСТ 6402-70")

    def test_section_grows_and_bore_clears_the_thread(self):
        rows = sorted(fasteners.SPRING.items())
        for (d1, (b1, s1)), (d2, (b2, s2)) in zip(rows, rows[1:]):
            self.assertLessEqual(s1, s2)
            self.assertLess(b1, b2)
        for d, (bore, _) in rows:
            self.assertGreater(bore, d)

    def test_length_and_pitch_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Довжину"):
            fasteners.check("spring_washer", 10, 20)
        with self.assertRaisesRegex(ValueError, "різьби"):
            fasteners.check("spring_washer", 10, None, 1.5)
        with self.assertRaisesRegex(ValueError, "М2,5|М2.5|розміру|Розміру"):
            fasteners.check("spring_washer", 9, None)


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery is optional")
class SpringWasherAssemblyTest(unittest.TestCase):
    def test_bolted_joint_with_spring_washer(self):
        spec = fastened_demo().model_dump()
        for f in spec["features"]:
            if f["id"] == "washer":
                f["kind"] = "spring_washer"
            if f["id"] == "nut":
                f["base"]["z"] = 48.5
        out = solve_cad(CadSpec.model_validate(spec))
        names = [row["name"] for row in out["scene"]["specification"]]
        self.assertIn("Шайба 10 65Г ГОСТ 6402-70", names)
        row = next(r for r in out["scene"]["specification"] if r["name"].startswith("Шайба 10 65Г"))
        self.assertTrue(row["standard"])

    def test_spring_washer_overlapping_the_nut_is_refused(self):
        spec = fastened_demo().model_dump()
        for f in spec["features"]:
            if f["id"] == "washer":
                f["kind"] = "spring_washer"
        with self.assertRaises(ValueError):
            solve_cad(CadSpec.model_validate(spec))


if __name__ == "__main__":
    unittest.main()
