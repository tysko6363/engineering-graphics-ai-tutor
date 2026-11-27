"""Which sizes a threaded-joints sheet takes is the user's choice, asked before drawing; the guide's tables and its
relations of d; the conventional images of ГОСТ 2.315."""
import json
import re
import unittest
from importlib.util import find_spec

from app import fasteners

HAS_CQ = find_spec("cadquery") is not None


class ProportionTableTests(unittest.TestCase):
    def test_three_bases(self):
        self.assertEqual(fasteners.hex_dims(16, "gost"), (24, 10.0, 14.8))
        self.assertEqual(fasteners.hex_dims(16, "course"), (24, 10, 13))
        s, k, m = fasteners.hex_dims(20, "relative")
        self.assertAlmostEqual(s / 2 / 0.8660254, 20, places=4)  # circumscribed circle 2d
        self.assertAlmostEqual(k, 14)
        self.assertAlmostEqual(m, 16)
        self.assertEqual(fasteners.washer_dims(20, "relative")[1:], (44.0, 3.0))
        self.assertEqual(fasteners.washer_dims(20, "course"), fasteners.WASHER[20])
        self.assertEqual(fasteners.thread_length("bolt", 20, 60, proportions="course"), 46)
        self.assertEqual(fasteners.thread_length("stud", 20, 40, proportions="course"), 30)
        self.assertEqual(fasteners.chamfer_size(24, proportions="course"), 3.0)
        self.assertEqual(fasteners.chamfer_size(24), 2.5)
        with self.assertRaisesRegex(ValueError, "лише для М16–М24"):
            fasteners.hex_dims(12, "course")


class ChoiceTests(unittest.TestCase):
    def test_the_template_asks_before_drawing(self):
        from app.cad_engine import CadSpec
        with self.assertRaisesRegex(ValueError, "запитайте користувача.*Самі не вибирайте"):
            CadSpec.model_validate({"template": {"kind": "threaded-joints", "size": 20, "plate": 16, "screwed": 2}})

    @unittest.skipUnless(HAS_CQ, "CadQuery є необов'язковим extra backend[cad].")
    def test_both_choices_draw_variant_three(self):
        from app.cad_engine import CadSpec, solve_cad
        from app.drawing_sheet import SheetOptions, build_sheet
        found = {}
        for choice in ("gost", "course"):
            spec = CadSpec.model_validate({"template": {"kind": "threaded-joints", "size": 20, "plate": 16,
                                                        "screwed": 2, "proportions": choice}})
            result = solve_cad(spec)
            text = json.dumps(result, ensure_ascii=False)
            found[choice] = re.search(r"Шпилька М20×(\d+)", text).group(1)
            nut = next(f for f in spec.features if f.id == "nut2")
            self.assertEqual(nut.proportions, choice)
            self.assertEqual(next(f for f in spec.features if f.id == "nut").proportions,
                             "gost" if choice == "gost" else "relative")
            conventional = [c for c in result["checks"] if c.get("name") == "conventional_image"]
            self.assertEqual(len(conventional), 3)
            sheet = build_sheet(result["scene"], SheetOptions(format="A1", orientation="landscape", scale="1:1",
                                                              views=["section"], specification="separate"))
            self.assertEqual(sheet.omitted, 0)
        # l = δ + s + m + 0,25d: 16 + 3 + 18 + 5 = 42 by the current table, 16 + 3 + 16 + 5 = 40 by the guide.
        self.assertEqual(found, {"gost": "42", "course": "40"})

    @unittest.skipUnless(HAS_CQ, "CadQuery є необов'язковим extra backend[cad].")
    def test_conventional_signs(self):
        from app.cad_engine import CadSpec, solve_cad
        spec = CadSpec.model_validate({"template": {"kind": "threaded-joints", "size": 16, "plate": 16,
                                                    "screwed": 2, "proportions": "gost",
                                                    "screw": "countersunk_screw"}})
        notes = [n for n in solve_cad(spec)["scene"]["annotations"] if n.get("kind") == "conventional"]
        # Bolt: 2 plates × 4 sides + axis + «T» + washer + «X» (2) = 13, its plan sign (diamond 4 + cross 2) = 19;
        # stud: 8 + axis + tick + washer + «X» (2) + 6 = 19; countersunk screw: 8 + axis + «Y» (2) = 11 and the
        # circle (24 chords) with its slanted cross (2) = 37.
        self.assertEqual(len(notes), 75)
        self.assertTrue(all(n["kind"] == "conventional" and n["view"] == "section" for n in notes))

    @unittest.skipUnless(HAS_CQ, "CadQuery є необов'язковим extra backend[cad].")
    def test_proportions_only_where_the_guide_gives_them(self):
        from app.cad_engine import CadSpec, solve_cad
        with self.assertRaisesRegex(ValueError, "лише для болта, шпильки, гайки й шайби"):
            solve_cad(CadSpec.model_validate({"features": [
                {"id": "s", "op": "fastener", "kind": "cheese_screw", "size": 16, "length": 45,
                 "proportions": "course", "base": {"x": 0, "y": 0, "z": 0}}], "output": "s"}))


if __name__ == "__main__":
    unittest.main()
