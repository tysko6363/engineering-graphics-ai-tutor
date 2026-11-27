"""Tables read from the scans of the official editions in docs/standards: spring washers of types Л, Т, ОТ
(ГОСТ 6402-70), low slotted and castle nuts (ГОСТ 5919-73), cotter pins (ГОСТ 397-79), cylindrical pins
(ГОСТ 3128-70)."""
import unittest
from importlib.util import find_spec
from math import pi

from app import fasteners, pins

HAS_CQ = find_spec("cadquery") is not None


class SpringWasherTypeTests(unittest.TestCase):
    def test_rows_of_the_table(self):
        self.assertEqual(fasteners.spring(24, "light"), (24.5, 6.5, 4.8))
        self.assertEqual(fasteners.spring(36, "heavy"), (36.5, 10.0, 10.0))
        self.assertEqual(fasteners.spring(30, "extra_heavy"), (30.5, 10.0, 10.0))
        self.assertEqual(fasteners.spring(12, "normal"), (12.2, 3.0, 3.0))
        # Light washers are thinner than they are wide; heavier types are thicker than the normal one.
        for size, (width, thick) in fasteners.SPRING_LIGHT.items():
            with self.subTest(size=size):
                self.assertGreater(width, thick)
        for size, side in fasteners.SPRING_HEAVY.items():
            self.assertGreater(side, fasteners.SPRING[size][1])
        for size, side in fasteners.SPRING_EXTRA.items():
            self.assertGreater(side, fasteners.SPRING_HEAVY.get(size, 0))

    def test_designation_and_refusals(self):
        self.assertEqual(fasteners.designation("spring_washer", 8, None, series="light"), "Шайба 8Л 65Г ГОСТ 6402-70")
        self.assertEqual(fasteners.designation("spring_washer", 8, None, series="extra_heavy"),
                         "Шайба 8ОТ 65Г ГОСТ 6402-70")
        self.assertEqual(fasteners.designation("spring_washer", 8, None), "Шайба 8 65Г ГОСТ 6402-70")
        with self.assertRaisesRegex(ValueError, "типу важка \\(Т\\) у ГОСТ 6402-70 немає"):
            fasteners.check("spring_washer", 33, None, series="heavy")
        with self.assertRaisesRegex(ValueError, "лише для пружинної шайби"):
            fasteners.check("washer", 12, None, series="light")

    @unittest.skipUnless(HAS_CQ, "CadQuery є необов'язковим extra backend[cad].")
    def test_light_washer_is_a_rectangular_ring(self):
        import cadquery as cq
        bore, width, thick = fasteners.spring(12, "light")
        ring = fasteners.solid(cq, "spring_washer", 12, None, (0, 0, 0), True, series="light")
        self.assertAlmostEqual(ring.Volume(), pi * ((bore / 2 + width) ** 2 - (bore / 2) ** 2) * thick, places=3)


class LowNutTests(unittest.TestCase):
    def test_rows_and_designations(self):
        self.assertEqual(fasteners.LOW[12], (18, 10, 6.0, 3.5, 16, 6, 1.25))
        self.assertEqual(fasteners.LOW[48][5], 8)
        self.assertEqual(fasteners.designation("low_slotted_nut", 12, None), "Гайка М12 ГОСТ 5919-73")
        self.assertEqual(fasteners.designation("castle_nut", 12, None, 1.25), "Гайка 2М12×1,25 ГОСТ 5919-73")
        fasteners.check("castle_nut", 39, None, 3)
        with self.assertRaisesRegex(ValueError, "М10 у ГОСТ 5919-73"):
            fasteners.check("castle_nut", 10, None)  # no crown below M12
        with self.assertRaisesRegex(ValueError, "великий 1"):
            fasteners.check("low_slotted_nut", 6, None, 0.75)
        # ГОСТ 5918 M42, M48: their number of slots is not in its copies.
        with self.assertRaisesRegex(ValueError, "М42 у ГОСТ 5918-73"):
            fasteners.check("slotted_nut", 42, None)

    def test_recommended_cotters_are_in_the_cotter_table(self):
        for size, pair in fasteners.LOW_COTTER.items():
            for version in pair:
                if version is not None:
                    with self.subTest(size=size, cotter=version):
                        pins.check("cotter", *version)
        self.assertEqual(fasteners.recommended_cotter("castle_nut", 20), (4, 36))
        self.assertEqual(fasteners.recommended_cotter("low_slotted_nut", 20), (4, 40))

    @unittest.skipUnless(HAS_CQ, "CadQuery є необов'язковим extra backend[cad].")
    def test_castle_nut_shape(self):
        import cadquery as cq
        for kind, size in (("castle_nut", 12), ("castle_nut", 42), ("low_slotted_nut", 16)):
            across, height, base, width, crown, count, _ = fasteners.LOW[size]
            nut = fasteners.solid(cq, kind, size, None, (0, 0, 0), True)
            box = nut.BoundingBox()
            with self.subTest(kind=kind, size=size):
                self.assertAlmostEqual(box.zmax - box.zmin, height, places=6)
                # Through the slotted band, the slots cut it into as many pieces as there are slots.
                slab = cq.Workplane("XY", origin=(0, 0, (height + base) / 2)).rect(200, 200).extrude(0.1).val()
                band = nut.intersect(slab)
                self.assertEqual(len(band.Solids()), count)
                if kind == "castle_nut":
                    # The crown is round ⌀D (the slots cut its axes, so not its box); the hexagon stays below m.
                    reach = max((v.X ** 2 + v.Y ** 2) ** 0.5 for v in band.Vertices())
                    self.assertAlmostEqual(reach, crown / 2, places=3)


class PinTests(unittest.TestCase):
    def test_cotter_table(self):
        self.assertEqual(pins.COTTER[5.0], (4.6, 10.0, 9.2))
        self.assertEqual(pins.lengths("cotter", 0.6), (4, 5, 6, 8, 10, 12))
        self.assertEqual(pins.lengths("cotter", 20.0)[0], 160)
        self.assertEqual(pins.designation("cotter", 5, 28), "Шплінт 5×28 ГОСТ 397-79")
        self.assertEqual(pins.designation("cotter", 6.3, 63), "Шплінт 6,3×63 ГОСТ 397-79")
        with self.assertRaisesRegex(ValueError, "Довжини 30 мм для 5 у ГОСТ 397-79 немає"):
            pins.check("cotter", 5, 30)
        with self.assertRaisesRegex(ValueError, "лише для штифта"):
            pins.check("cotter", 5, 28, 2)

    def test_pin_table(self):
        self.assertEqual(pins.lengths("pin", 10.0)[:2], (18, 20))
        self.assertEqual(pins.lengths("pin", 50.0)[-1], 280)
        self.assertEqual(pins.designation("pin", 10, 60), "Штифт 10×60 ГОСТ 3128-70")
        self.assertEqual(pins.designation("pin", 10, 60, 2), "Штифт 2.10×60 ГОСТ 3128-70")
        for size in (1.5, 1.6, 30, 32):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "суперечлива"):
                pins.check("pin", size, 20)

    @unittest.skipUnless(HAS_CQ, "CadQuery є необов'язковим extra backend[cad].")
    def test_solids(self):
        import cadquery as cq
        pin = pins.solid(cq, "pin", 6, 20, (0, 0, 0), True)
        self.assertAlmostEqual(pin.Volume(), pi * 9 * 20, places=3)
        d, eye, width = pins.COTTER[3.2]
        box = pins.solid(cq, "cotter", 3.2, 25, (0, 0, 0), True).BoundingBox()
        self.assertAlmostEqual(box.zmin, -eye, places=6)
        self.assertAlmostEqual(box.zmax, 25, places=6)
        self.assertAlmostEqual(box.xlen, width, places=6)
        self.assertAlmostEqual(box.ylen, d, places=6)


@unittest.skipUnless(HAS_CQ, "CadQuery є необов'язковим extra backend[cad].")
class PinnedAssemblyTests(unittest.TestCase):
    def test_cotter_and_pin_in_an_assembly(self):
        from app.cad_engine import pinned_demo, resolved_parts, solve_cad
        result = solve_cad(pinned_demo())
        self.assertTrue(next(c for c in result["checks"] if c.get("name") == "assembly_no_overlap")["passed"])
        names = {p.name: p.standard for p in resolved_parts(pinned_demo())}
        self.assertTrue(names["Шплінт 3,2×25 ГОСТ 397-79"])
        self.assertTrue(names["Штифт 6×20 ГОСТ 3128-70"])

    def test_cotter_through_the_axle_needs_its_hole(self):
        from app.cad_engine import CadSpec, pinned_demo, solve_cad
        spec = pinned_demo().model_dump()
        for f in spec["features"]:
            if f["id"] == "axle":
                f.update(op="extrude", z=-5, height=40, profile={"kind": "circle", "center": [0, 0], "radius": 6})
                for key in ("left", "right"):
                    f.pop(key, None)
        with self.assertRaisesRegex(ValueError, "проникають одна в одну"):
            solve_cad(CadSpec.model_validate(spec))

    def test_cotter_against_the_nut_it_secures(self):
        from app.cad_engine import CadSpec, cotter_checks
        spec = CadSpec.model_validate({"features": [
            {"id": "nut", "op": "fastener", "kind": "castle_nut", "size": 12, "base": {"x": 0, "y": 0, "z": 0}},
            {"id": "right", "op": "pin", "kind": "cotter", "size": 3.2, "length": 25, "axis": "x",
             "base": {"x": 0, "y": 0, "z": 20}},
            {"id": "long", "op": "pin", "kind": "cotter", "size": 3.2, "length": 32, "axis": "x",
             "base": {"x": 0, "y": 0, "z": 30}}], "output": "nut"})
        found = cotter_checks(spec, {"nut", "right"})
        self.assertEqual((found[0]["passed"], found[0]["recommended"]), (True, "Шплінт 3,2×25 ГОСТ 397-79"))
        self.assertFalse(cotter_checks(spec, {"nut", "long"})[0]["passed"])
        self.assertEqual(cotter_checks(spec, {"nut"}), [])


if __name__ == "__main__":
    unittest.main()
