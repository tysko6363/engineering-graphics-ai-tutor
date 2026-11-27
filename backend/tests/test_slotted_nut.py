import unittest
from importlib.util import find_spec
from math import cos, radians, sin

from app import fasteners
from app.cad_engine import CadSpec, fastened_demo, solve_cad


class SlottedNutTableTest(unittest.TestCase):
    def test_rows_designation_and_pitches(self):
        self.assertEqual(fasteners.SLOTTED[12][:4], (18, 15.8, 10.8, 3.5))
        self.assertEqual(fasteners.designation("slotted_nut", 12, None), "Гайка М12 ГОСТ 5918-73")
        self.assertEqual(fasteners.designation("slotted_nut", 12, None, 1.25), "Гайка М12×1,25 ГОСТ 5918-73")
        fasteners.check("slotted_nut", 33, None, 2)
        with self.assertRaisesRegex(ValueError, "Кроку"):
            fasteners.check("slotted_nut", 6, None, 0.75)

    def test_slot_bottom_is_below_the_top_and_the_hexagon_grows(self):
        rows = sorted(fasteners.SLOTTED.items())
        for d, (s, h, f, n, _) in rows:
            self.assertTrue(0 < f < h and 0 < n < d)
        for (_, a), (_, b) in zip(rows, rows[1:]):
            self.assertLess(a[0], b[0])


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery is optional")
class SlottedNutSolidTest(unittest.TestCase):
    def test_six_slots_open_at_the_top_down_to_f(self):
        import cadquery as cq
        nut = fasteners.solid(cq, "slotted_nut", 12, None, (0, 0, 0), True)
        s, h, f, n, _ = fasteners.SLOTTED[12]
        r = s / 2 * 0.9
        inside = lambda a, z: nut.isInside(cq.Vector(r * cos(radians(a)), r * sin(radians(a)), z))
        for a in (30, 90, 150, 210, 270, 330):
            self.assertFalse(inside(a, h - 0.5), a)      # slot
            self.assertTrue(inside(a, f - 0.5), a)       # below the slot bottom
        for a in (0, 60, 120, 180, 240, 300):
            self.assertTrue(inside(a, h - 0.5), a)       # between the slots, toward a corner

    def test_bolted_joint_with_slotted_nut(self):
        spec = fastened_demo().model_dump()
        for f in spec["features"]:
            if f["id"] == "nut":
                f["kind"] = "slotted_nut"
        out = solve_cad(CadSpec.model_validate(spec))
        self.assertIn("Гайка М10 ГОСТ 5918-73", [r["name"] for r in out["scene"]["specification"]])


if __name__ == "__main__":
    unittest.main()
