"""The coursework sheet «threaded joints»: slotted screws ГОСТ 1491-80 and 17475-80 with slots ГОСТ 24669-81, the
stud 1,25d ГОСТ 22034-76, optional chamfers, the constructive drawing of one item and the sheet of three joints."""
import unittest
from importlib.util import find_spec

from app import fasteners

HAS_CQ = find_spec("cadquery") is not None


class SlottedScrewTableTests(unittest.TestCase):
    def test_rows_of_the_tables(self):
        self.assertEqual(fasteners.CHEESE[16], (24.0, 9.0))
        self.assertEqual(fasteners.COUNTERSUNK[16], (28.5, 8.0))
        self.assertEqual(fasteners.SLOTTED_B[16], (58, 38))
        self.assertEqual(fasteners.LENGTHS["cheese_screw"][16][0], 30)
        self.assertEqual(fasteners.LENGTHS["cheese_screw"][16][-1], 100)
        self.assertEqual(fasteners.LENGTHS["countersunk_screw"][8][0], 10)
        self.assertNotIn(2.5, fasteners.LENGTHS["countersunk_screw"][2])
        self.assertEqual(fasteners.slot("cheese_screw", 16), (4.0, 4.3))
        self.assertEqual(fasteners.slot("countersunk_screw", 16), (4.0, 3.6))
        # ГОСТ 24669: each depth range is ordered, the slot is narrower than the head and shallower than it.
        for size, (width, cheese, countersunk) in fasteners.SLOT.items():
            with self.subTest(size=size):
                self.assertLess(cheese[0], cheese[1])
                self.assertLess(countersunk[0], countersunk[1])
                self.assertLess(width, fasteners.CHEESE[size][0] / 2)
                self.assertLess(cheese[1], fasteners.CHEESE[size][1])

    def test_designations_and_refusals(self):
        self.assertEqual(fasteners.designation("cheese_screw", 16, 45), "Гвинт М16×45 ГОСТ 1491-80")
        self.assertEqual(fasteners.designation("countersunk_screw", 8, 50, 1, extended=True),
                         "Гвинт М8×1×50-34 ГОСТ 17475-80")
        self.assertEqual(fasteners.designation("stud", 16, 40, screwed=1.25), "Шпилька М16×40 ГОСТ 22034-76")
        self.assertEqual(fasteners.screwed_end(16, 1.25), 20)
        with self.assertRaisesRegex(ValueError, "Довжини 25 мм для М16 у ГОСТ 1491-80 немає: 30, 32"):
            fasteners.check("cheese_screw", 16, 25)
        # A shank shorter than b is threaded all along (the head of a countersunk screw is part of l).
        self.assertEqual(fasteners.thread_length("cheese_screw", 16, 30), 30)
        self.assertEqual(fasteners.thread_length("countersunk_screw", 16, 30), 30 - 6.25)
        self.assertEqual(fasteners.thread_length("cheese_screw", 16, 100, extended=True), 58)


@unittest.skipUnless(HAS_CQ, "CadQuery є необов'язковим extra backend[cad].")
class ShapeTests(unittest.TestCase):
    def setUp(self):
        import cadquery as cq
        self.cq = cq

    def band(self, solid, low, high):
        slab = self.cq.Workplane("XY", origin=(0, 0, low)).rect(400, 400).extrude(high - low).val()
        return solid.intersect(slab)

    def reach(self, shape):
        return max((v.X ** 2 + v.Y ** 2) ** 0.5 for v in shape.Vertices())

    def test_slotted_heads(self):
        cheese = fasteners.solid(self.cq, "cheese_screw", 16, 45, (0, 0, 0), True)
        box = cheese.BoundingBox()
        self.assertAlmostEqual(box.zmin, -9, places=6)
        self.assertAlmostEqual(box.zmax, 45, places=6)
        # The slot splits the top of the head in two, across x (it runs along y).
        self.assertEqual(len(self.band(cheese, -9, -8).Solids()), 2)
        sunk = fasteners.solid(self.cq, "countersunk_screw", 16, 45, (0, 0, 0), True)
        box = sunk.BoundingBox()
        self.assertAlmostEqual(box.zmax - box.zmin, 45, places=6)
        self.assertAlmostEqual(self.reach(self.band(sunk, 0, 0.01)), 14.25, places=2)
        self.assertAlmostEqual(self.reach(self.band(sunk, 6.3, 6.4)), 8, places=3)

    def test_chamfers(self):
        plain = fasteners.solid(self.cq, "bolt", 16, 55, (0, 0, 0), True)
        bolt = fasteners.solid(self.cq, "bolt", 16, 55, (0, 0, 0), True, chamfered=True)
        self.assertLess(bolt.Volume(), plain.Volume())
        # c = P = 2 at the tip: the end face is ⌀12.
        self.assertAlmostEqual(self.reach(self.band(bolt, 54.99, 55)), 6, places=1)
        # The head's 30° chamfer leaves the circle ⌀0,95S on its outer face.
        self.assertAlmostEqual(self.reach(self.band(bolt, -10, -9.99)), 0.95 * 12, places=1)
        nut = fasteners.solid(self.cq, "nut", 16, None, (0, 0, 0), True, chamfered=True)
        for level in (0, 14.79):
            self.assertAlmostEqual(self.reach(self.band(nut, level, level + 0.01)), 11.4, places=1)
        stud = fasteners.solid(self.cq, "stud", 16, 40, (0, 0, 0), True, screwed=1.25, chamfered=True)
        self.assertAlmostEqual(self.reach(self.band(stud, -20, -19.99)), 6, places=1)


@unittest.skipUnless(HAS_CQ, "CadQuery є необов'язковим extra backend[cad].")
class DrawingTests(unittest.TestCase):
    def item(self, **feature):
        from app.cad_engine import CadSpec, solve_cad
        from app.drawing_sheet import SheetOptions, build_sheet
        feature = {"id": "it", "op": "fastener", "base": {"x": 0, "y": 0, "z": 0}, **feature}
        result = solve_cad(CadSpec.model_validate({"features": [feature], "output": "it",
                                                   "annotations": [{"kind": "item", "item": "it"}]}))
        sheet = build_sheet(result["scene"], SheetOptions(format="A4", orientation="portrait", scale="1:1",
                                                          views=["front", "top"]))
        check = next(c for c in result["checks"] if c.get("name") == "item_dimensions")
        return check, [label.text for label in sheet.labels], sheet

    def test_bolt_drawn_alone_carries_its_table_sizes(self):
        check, labels, sheet = self.item(kind="bolt", size=16, length=55, chamfered=True)
        self.assertEqual((check["l_mm"], check["b_mm"], check["k_mm"], check["S_mm"]), (55, 38, 10, 24))
        for text in ("55", "38", "10", "24", "M16"):
            self.assertIn(text, labels)
        # No overall sizes: the hexagon's corners (27,71) are not a size of the bolt.
        self.assertFalse([t for t in labels if t.startswith("27,")])
        self.assertEqual(sheet.omitted, 0)

    def test_screws_studs_nuts_washers(self):
        check, labels, _ = self.item(kind="countersunk_screw", size=16, length=45)
        self.assertEqual((check["D_mm"], check["b_mm"]), (28.5, 38))
        self.assertIn("28,5", labels)
        check, labels, _ = self.item(kind="stud", size=16, length=40, screwed=1.25)
        self.assertEqual(check["b1_mm"], 20)
        self.assertEqual(labels.count("40"), 1)  # threaded all along: l, not l and b
        check, labels, _ = self.item(kind="nut", size=16, chamfered=True)
        self.assertEqual((check["m_mm"], check["S_mm"]), (14.8, 24))
        self.assertIn("M16", labels)
        check, _, _ = self.item(kind="washer", size=16)
        self.assertEqual((check["s_mm"], check["outer_mm"]), (3.0, 30.0))

    def test_item_drawing_refusals(self):
        from app.cad_engine import CadSpec, solve_cad
        spec = {"features": [{"id": "it", "op": "fastener", "kind": "bolt", "size": 16, "length": 55, "up": False,
                              "base": {"x": 0, "y": 0, "z": 0}}], "output": "it",
                "annotations": [{"kind": "item", "item": "it"}]}
        with self.assertRaisesRegex(ValueError, "up = true"):
            solve_cad(CadSpec.model_validate(spec))
        spec["features"][0].update(up=True, kind="bolt", extended_thread=True)
        with self.assertRaisesRegex(ValueError, "лише для гвинтів ГОСТ 1491-80 і 17475-80"):
            solve_cad(CadSpec.model_validate(spec))

    def test_the_sheet_of_three_joints(self):
        import json
        from app.cad_engine import joints_demo, solve_cad
        from app.drawing_sheet import SheetOptions, build_sheet
        result = solve_cad(joints_demo())
        self.assertTrue(next(c for c in result["checks"] if c.get("name") == "assembly_no_overlap")["passed"])
        text = json.dumps(result, ensure_ascii=False)
        # Lengths by the course formula with table heights: 16 + 16 + 3 + 14,8 + 4 → 55; 16 + 3 + 14,8 + 4 → 38.
        for name in ("Болт М16×55 ГОСТ 7798-70", "Шпилька М16×38 ГОСТ 22038-76", "Гвинт М16×45 ГОСТ 1491-80",
                     "Гайка М16 ГОСТ 5915-70", "Шайба 16 ГОСТ 11371-78"):
            self.assertIn(name, text)
        sheet = build_sheet(result["scene"], SheetOptions(format="A1", orientation="landscape", scale="1:1",
                                                          views=["section"], specification="separate"))
        self.assertEqual(sheet.omitted, 0)


if __name__ == "__main__":
    unittest.main()
