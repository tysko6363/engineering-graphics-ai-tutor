"""ISO 286 fundamental deviations and fits. Expected values come from the sources the table was checked against:
RoyMech (fundamental deviations of shafts), Miki Pulley's excerpt of JIS B 0401 (limit deviations of fields) and
IS 919-2 = ISO 286-2:1988 (tables 9, 10, 17) and ГОСТ 25347-2013 (ISO 286-2:2010) for t–zc, j/J, cd/ef/fg and sizes
over 500 mm, not from the engine itself."""
import unittest
from fractions import Fraction
from importlib.util import find_spec

from app.tolerances import IT, SHAFT_LOWER, SHAFT_UPPER, STEPS, deviations, fit, limits

# (size, field) → (upper, lower), micrometres.
REFERENCE = {
    (40, "g6"): (-9, -25), (110, "e9"): (-72, -159), (300, "K7"): (16, -36),          # RoyMech worked examples
    (270, "f9"): (-56, -186),                                                         # ISO 286-2 corrigendum
    (35, "E8"): (89, 50), (150, "F7"): (83, 43), (8, "G6"): (14, 5),                   # JIS B 0401
    (35, "K6"): (3, -13), (90, "N7"): (-10, -45), (450, "P7"): (-45, -108), (12, "P7"): (-11, -29),
    (290, "M5"): (-13, -36), (290, "M6"): (-9, -41), (290, "M7"): (0, -52), (290, "M8"): (9, -72),  # IS 919-2
    (290, "N6"): (-25, -57), (290, "N9"): (0, -130), (350, "P5"): (-55, -80), (4, "P6"): (-9, -17),
    (20, "R7"): (-20, -41), (70, "R7"): (-32, -62),
    (8, "a11"): (-280, -370), (480, "a11"): (-1650, -2050), (2, "N9"): (-4, -29),
    # ГОСТ 25347-2013: t–zc, j and J, cd/ef/fg, over 500 mm. x8 over 355 up to 400 settles the cell the copy of
    # ГОСТ 25346 prints as +650; j7 over 180 up to 250 the one it prints as −20.
    (30, "t6"): (54, 41), (50, "u7"): (95, 70), (400, "x8"): (749, 660), (20, "zc9"): (240, 188),
    (200, "j7"): (25, -21), (300, "j6"): (16, -16), (2, "j8"): (8, -6), (40, "J7"): (14, -11),
    (5, "J7"): (6, -6), (8, "cd7"): (-56, -71), (40, "EF8"): (74, 35), (70, "X7"): (-135, -165),
    (600, "H7"): (70, 0), (600, "k6"): (44, 0), (700, "d11"): (-290, -790), (1050, "r7"): (355, 250),
    (2200, "m7"): (243, 68), (1100, "T6"): (-780, -846),
}


class FundamentalDeviationTests(unittest.TestCase):
    def test_reference_values(self):
        for (size, field), expected in REFERENCE.items():
            with self.subTest(field=field, size=size):
                letter, grade = field[:-1] if not field[-2].isdigit() else field[:-2], int(field[-1] if not field[-2].isdigit() else field[-2:])
                self.assertEqual(deviations(size, letter, grade), expected)

    def test_tables_are_well_formed(self):
        for table in (SHAFT_UPPER, SHAFT_LOWER):
            for letter, row in table.items():
                with self.subTest(letter=letter):
                    self.assertEqual(len(row), len(STEPS))
                    # Deviations move away from zero as the size grows, never back — within each part of the
                    # table (k is 0 for every grade over 500 mm).
                    for part in (row[:25], row[25:]):
                        known = [v for v in part if v is not None]
                        self.assertEqual(known, sorted(known, key=abs))
        for grade, row in IT.items():
            with self.subTest(grade=grade):
                known = [v for v in row if v is not None]
                self.assertEqual(known, sorted(known))

    def test_holes_mirror_shafts(self):
        # A–G: EI = −es; above IT8 (K, M, N) and IT7 (P–S) ES = −ei without Δ.
        self.assertEqual(deviations(45, "D", 9)[1], 80)
        self.assertEqual(deviations(45, "P", 8)[0], -26)
        self.assertEqual(deviations(45, "K", 9)[0], 0)
        self.assertEqual(deviations(45, "M", 9)[0], -9)

    def test_k_is_zero_outside_it4_to_it7(self):
        self.assertEqual(deviations(45, "k", 6)[1], 2)
        self.assertEqual(deviations(45, "k", 8)[1], 0)

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "до 1 мм"):
            limits(0.5, "a11")
        with self.assertRaisesRegex(ValueError, "IT1–IT18"):
            limits(20, "H19")
        self.assertEqual(limits(20, "H15").upper, Fraction(84, 100))
        self.assertEqual(limits(2, "js1").upper, Fraction(4, 10000))
        with self.assertRaisesRegex(ValueError, "до 1 мм"):
            limits(0.8, "h14")
        with self.assertRaisesRegex(ValueError, "до 3 мм"):
            limits(2, "H17")
        with self.assertRaisesRegex(ValueError, "Δ"):
            limits(20, "K2")
        with self.assertRaisesRegex(ValueError, "«zd»"):
            limits(20, "zd8")
        # Blank cells of the standard: t up to 24, v up to 14, y up to 18 mm; a–c, j, v–zc over 500.
        for size, field in ((20, "t6"), (12, "v7"), (16, "y8"), (600, "a11"), (600, "zc9"), (600, "j6"),
                            (60, "cd7"), (5, "j8")):
            with self.subTest(field=field, size=size), self.assertRaisesRegex(ValueError, "не визначає"):
                limits(size, field)
        with self.assertRaisesRegex(ValueError, "до 3150"):
            limits(3200, "H7")


class WritingTests(unittest.TestCase):
    def test_deviations_have_equal_places(self):
        # ГОСТ 2.307 п. 3.6: the shorter deviation is padded with zeros.
        self.assertEqual(limits(36, "f7").text(), "f7(−0,025/−0,050)")
        self.assertEqual(limits(36, "f7").stacked(), {"field": "f7", "upper": "−0,025", "lower": "−0,050"})
        self.assertEqual(limits(20, upper=0.1, lower=-0.25).text(), "(+0,10/−0,25)")
        self.assertEqual(limits(20, "H7").text(), "H7(+0,021)")

    def test_fit_kinds(self):
        self.assertEqual(fit(40, "H7", "f7")["kind"], "із зазором")
        self.assertEqual(fit(40, "H7", "k6")["kind"], "перехідна")
        self.assertEqual(fit(40, "H7", "s6")["kind"], "з натягом")
        self.assertEqual(fit(40, "H7", "k6")["shaft"].lower, Fraction(2, 1000))


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery є необов'язковим extra backend[cad].")
class AssemblyFitTests(unittest.TestCase):
    def test_fit_on_the_common_cylinder_of_two_parts(self):
        from app.cad_engine import fit_demo, solve_cad
        result = solve_cad(fit_demo())
        check = next(c for c in result["checks"] if c.get("name") == "fit_on_assembly")
        self.assertEqual((check["parts"], check["kind"]), (["housing", "bush"], "перехідна"))
        self.assertAlmostEqual(check["max_clearance_mm"], 0.023, places=12)
        self.assertAlmostEqual(check["min_clearance_mm"], -0.018, places=12)
        note = next(n for n in result["scene"]["annotations"] if n["kind"] == "diameter")
        self.assertEqual(note["suffix"], "H7/k6")

    def test_a_fit_needs_two_parts(self):
        from app.cad_engine import CadSpec, fit_demo, solve_cad
        spec = fit_demo().model_dump()
        spec["parts"] = []
        with self.assertRaisesRegex(ValueError, "складання"):
            solve_cad(CadSpec.model_validate(spec))
        spec = fit_demo().model_dump()
        spec["parts"] = [{"feature": "housing", "name": "Корпус"}]
        with self.assertRaisesRegex(ValueError, "лише 1 деталі"):
            solve_cad(CadSpec.model_validate(spec))

    def test_the_text_stays_inside_the_part(self):
        from app.cad_engine import fit_demo, solve_cad
        from app.drawing_sheet import SheetOptions, build_sheet
        sheet = build_sheet(solve_cad(fit_demo())["scene"], SheetOptions(format="A3", scale="1:1", views=["front", "top"]))
        label = next(l for l in sheet.labels if l.text == "⌀40H7/k6")
        self.assertNotEqual(round(label.angle), 45)  # 45° runs into the housing's outline; another angle is taken.


if __name__ == "__main__":
    unittest.main()
