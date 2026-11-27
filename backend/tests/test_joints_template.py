"""The template of the threaded-joints sheet and the standards behind it: chamfers and undercuts (ГОСТ 10549-80),
radii under the head (ГОСТ 24670-81), through holes (ГОСТ 11284-75), slots as one line (ГОСТ 2.315-68 п. 7)."""
import json
import re
import unittest
from importlib.util import find_spec

from app import fasteners

HAS_CQ = find_spec("cadquery") is not None


class StandardTableTests(unittest.TestCase):
    def test_tables(self):
        # ГОСТ 10549 table 1: z by the pitch; M24 (P = 3) gets 2,5, not the 3 of the coursework sheet.
        self.assertEqual([fasteners.chamfer_size(d) for d in (16, 18, 20, 22, 24, 30, 48)], [2.0, 2.5, 2.5, 2.5, 2.5, 3.0, 4.0])
        self.assertEqual(fasteners.chamfer_size(12, 1.25), 1.6)
        self.assertEqual((fasteners.undercut(16), fasteners.undercut(20), fasteners.undercut(24)), (8.0, 10.0, 9.0))
        self.assertEqual([fasteners.head_radius(d) for d in (3, 4, 6, 10, 16, 20, 24, 42, 48)],
                         [0.1, 0.2, 0.25, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6])
        self.assertEqual([fasteners.clearance(20, row) for row in (1, 2, 3)], [21.0, 22.0, 24.0])
        self.assertEqual(fasteners.clearance(16), 18.0)
        for size, rows in fasteners.CLEARANCE.items():
            with self.subTest(size=size):
                self.assertTrue(size < rows[0] < rows[1] < rows[2])


@unittest.skipUnless(HAS_CQ, "CadQuery є необов'язковим extra backend[cad].")
class TemplateTests(unittest.TestCase):
    def solve(self, **template):
        from app.cad_engine import CadSpec, solve_cad
        spec = CadSpec.model_validate({"template": {"kind": "threaded-joints", "proportions": "gost", **template}})
        return spec, solve_cad(spec)

    def test_variant_three(self):
        from app.drawing_sheet import SheetOptions, build_sheet
        spec, result = self.solve(size=20, plate=16, screwed=2)
        text = json.dumps(result, ensure_ascii=False)
        # L = 16 + 16 + 3 + 18 + 5 = 58 → 60; l = 16 + 3 + 18 + 5 = 42 (in the series).
        for name in ("Болт М20×60 ГОСТ 7798-70", "Шпилька М20×42 ГОСТ 22038-76", "Гвинт М16×45 ГОСТ 1491-80",
                     "Гайка М20 ГОСТ 5915-70", "Шайба 20 ГОСТ 11371-78"):
            self.assertIn(name, text)
        # The stud's socket, the screw's, and the tapped socket drawn on its own (the guide's «Гніздо під шпильку»).
        self.assertEqual(sum(1 for c in result["checks"] if c.get("name") == "thread_fits_model"), 3)
        # Holes of ГОСТ 11284 row 2: ⌀22 under M20, ⌀18 under the M16 screw.
        radii = {f.id: f.profile.radius for f in spec.features if f.id.startswith("hole") or f.id == "ha"}
        self.assertEqual((radii["ha"], radii["hole_s"], radii["hole_v"]), (11.0, 11.0, 9.0))
        sheet = build_sheet(result["scene"], SheetOptions(format="A1", orientation="landscape", scale="1:1",
                                                          views=["section"], specification="separate"))
        self.assertEqual(sheet.omitted, 0)
        annotations = result["scene"]["annotations"]
        # The screw's slot is one line along its axis on the section (ГОСТ 2.315 п. 7), not a cut notch.
        slots = [n for n in annotations if n["kind"] == "slot"]
        self.assertEqual(sorted(n["view"] for n in slots), ["section", "top"])  # the head faces the plan's viewer
        # The tapped socket ends its thread above the drill: thread b1 + 0,25d = 45, drill b1 + 0,5d = 50.
        ends = [n for n in annotations if n["kind"] == "thread_end" and n["view"] == "section"]
        self.assertTrue(any(abs(n["start"][1] - n["end"][1]) < 1e-6 for n in ends))

    def test_countersunk_screw_and_the_slot_on_the_plan(self):
        _, result = self.solve(size=16, plate=16, screwed=1.25, screw="countersunk_screw")
        self.assertIn("Гвинт М16×45 ГОСТ 17475-80", json.dumps(result, ensure_ascii=False))
        self.assertIn("Шпилька М16×", json.dumps(result, ensure_ascii=False))
        plan = [n for n in result["scene"]["annotations"] if n["kind"] == "slot" and n["view"] == "top"]
        self.assertEqual(len(plan), 1)
        dx = plan[0]["end"][0] - plan[0]["start"][0]
        dy = plan[0]["end"][1] - plan[0]["start"][1]
        self.assertAlmostEqual(abs(dx), abs(dy), places=6)  # 45° to the frame

    def test_refusals(self):
        from app.cad_engine import CadSpec
        with self.assertRaisesRegex(ValueError, "не задавайте разом"):
            CadSpec.model_validate({"template": {"kind": "threaded-joints", "size": 20, "plate": 16, "screwed": 2,
                                                 "proportions": "gost"},
                                    "features": [{"id": "x", "op": "extrude", "z": 0, "height": 1,
                                                  "profile": {"kind": "circle", "center": [0, 0], "radius": 1}}]})
        with self.assertRaisesRegex(ValueError, "Довжини 33"):
            CadSpec.model_validate({"template": {"kind": "threaded-joints", "size": 20, "plate": 16, "screwed": 2,
                                                 "bolt_length": 33, "proportions": "gost"}})
        with self.assertRaisesRegex(ValueError, "не проходить"):
            CadSpec.model_validate({"template": {"kind": "threaded-joints", "size": 20, "plate": 50, "screwed": 2,
                                                 "proportions": "gost"}})

    def test_simplified_and_chamfered_exclude_each_other(self):
        from app.cad_engine import CadSpec, solve_cad
        with self.assertRaisesRegex(ValueError, "фасок не має"):
            solve_cad(CadSpec.model_validate({"features": [
                {"id": "b", "op": "fastener", "kind": "bolt", "size": 16, "length": 55, "simplified": True,
                 "chamfered": True, "base": {"x": 0, "y": 0, "z": 0}}], "output": "b"}))

    def test_radius_under_the_head(self):
        import cadquery as cq
        plain = fasteners.solid(cq, "bolt", 20, 60, (0, 0, 0), True)
        bolt = fasteners.solid(cq, "bolt", 20, 60, (0, 0, 0), True, chamfered=True)
        # The fillet R0,8 adds a ring of material where the shank meets the head.
        ring = cq.Workplane("XY").circle(10.8).circle(10).extrude(0.8).val()
        self.assertGreater(bolt.intersect(ring).Volume(), plain.intersect(ring).Volume() + 1e-3)


if __name__ == "__main__":
    unittest.main()
