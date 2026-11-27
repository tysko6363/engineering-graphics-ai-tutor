import unittest
from importlib.util import find_spec

from app.cad_engine import CadSpec, build_all, crosswise_demo, solve_cad, turned


class TurnTest(unittest.TestCase):
    def test_z_becomes_the_axis_and_base_stays(self):
        base = (1, 2, 3)
        self.assertEqual(turned("x", base, (1, 2, 13)), (11, 2, 3))
        self.assertEqual(turned("y", base, (1, 2, 13)), (1, 12, 3))
        self.assertEqual(turned("z", base, (4, 5, 6)), (4, 5, 6))
        self.assertEqual(turned("x", base, base), base)

    def test_turn_keeps_distances(self):
        a, b = (5, -1, 7), (-2, 4, 0)
        for axis in "xyz":
            ta, tb = turned(axis, (0, 0, 0), a), turned(axis, (0, 0, 0), b)
            self.assertAlmostEqual(sum((p - q) ** 2 for p, q in zip(a, b)), sum((p - q) ** 2 for p, q in zip(ta, tb)))


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery is optional")
class CrosswiseTest(unittest.TestCase):
    def test_extrude_along_x_and_y_lands_where_its_profile_says(self):
        for axis, expected in (("x", (5, 15, 1, 9, 3, 7)), ("y", (1, 9, 5, 15, 3, 7))):
            spec = CadSpec.model_validate({"features": [
                {"id": "pin", "op": "extrude", "axis": axis, "z": 5, "height": 10,
                 "profile": {"kind": "polygon", "vertices": [[1, 3], [9, 3], [9, 7], [1, 7]]}}], "output": "pin"})
            box = build_all(spec)[0]["pin"].BoundingBox()
            got = (box.xmin, box.xmax, box.ymin, box.ymax, box.zmin, box.zmax)
            for g, e in zip(got, expected):
                self.assertAlmostEqual(g, e, places=6)

    def test_bolt_along_x_through_a_crosswise_hole(self):
        out = solve_cad(crosswise_demo())
        names = [r["name"] for r in out["scene"]["specification"]]
        self.assertIn("Болт М10×80 ГОСТ 7798-70", names)
        lines = [n for n in out["scene"]["annotations"] if n["kind"] == "thread_line"]
        self.assertEqual(len(lines), 2)
        for line in lines:
            # Along x on the front view: the paper y (−z) is constant, the paper x (−x) runs over the thread.
            self.assertAlmostEqual(line["start"][1], line["end"][1])
            self.assertGreater(abs(line["start"][0] - line["end"][0]), 20)
        ends = [n for n in out["scene"]["annotations"] if n["kind"] == "thread_end"]
        self.assertEqual(len(ends), 1)
        self.assertAlmostEqual(ends[0]["start"][0], ends[0]["end"][0])

    def test_bolt_along_x_into_solid_wall_is_refused(self):
        spec = crosswise_demo().model_dump()
        spec["features"] = [f for f in spec["features"] if f["id"] not in ("hole",)]
        spec["features"] = [f if f["id"] != "body" else {"id": "body", "op": "extrude", "z": 0, "height": 40,
                            "profile": {"kind": "polygon", "vertices": [[-30, -20], [30, -20], [30, 20], [-30, 20]]}}
                            for f in spec["features"] if f["id"] != "block"]
        with self.assertRaises(ValueError):
            solve_cad(CadSpec.model_validate(spec))

    def test_bearing_along_y_in_a_bore_along_y(self):
        def unit(radius):
            return CadSpec.model_validate({"features": [
                {"id": "block", "op": "extrude", "z": 0, "height": 60,
                 "profile": {"kind": "polygon", "vertices": [[-40, 0], [40, 0], [40, 20], [-40, 20]]}},
                {"id": "bore", "op": "extrude", "axis": "y", "z": -1, "height": 22,
                 "profile": {"kind": "circle", "center": [0, 30], "radius": radius}},
                {"id": "housing", "op": "cut", "left": "block", "right": "bore"},
                {"id": "bearing", "op": "bearing", "number": 205, "axis": "y", "base": {"x": 0, "y": 2, "z": 30}}],
                "output": "housing", "parts": [{"feature": "housing", "name": "Корпус"}, {"feature": "bearing"}]})
        solids = build_all(unit(26))[0]
        box = solids["bearing"].BoundingBox()
        self.assertAlmostEqual(box.ymin, 2)
        self.assertAlmostEqual(box.ymax, 17)
        self.assertAlmostEqual(box.zmax - box.zmin, 52)
        self.assertIn("Підшипник 205 ГОСТ 8338-75", [r["name"] for r in solve_cad(unit(26))["scene"]["specification"]])
        with self.assertRaises(ValueError):
            solve_cad(unit(25))

    def test_diameter_of_a_crosswise_hole_stands_on_the_profile_view(self):
        spec = crosswise_demo().model_dump()
        spec["annotations"] = [{"kind": "diameter", "feature": "hole", "tolerance": "H12"}]
        out = solve_cad(CadSpec.model_validate(spec))
        (note,) = [n for n in out["scene"]["annotations"] if n["kind"] == "diameter"]
        self.assertEqual((note["view"], note["value"]), ("right", 11))
        # The profile view draws (−y, −z): the axis y = 0, z = 20.
        self.assertEqual(tuple(note["center"]), (0, -20))

    def test_other_annotations_on_a_crosswise_hole_are_refused_by_name(self):
        spec = crosswise_demo().model_dump()
        spec["annotations"] = [{"kind": "height", "feature": "hole"}]
        with self.assertRaisesRegex(ValueError, "hole.*вздовж z"):
            solve_cad(CadSpec.model_validate(spec))


if __name__ == "__main__":
    unittest.main()
