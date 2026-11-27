"""Sizes of pockets and slots, and the complete dimensioning of a part: every value read on the built B-rep."""
import unittest
from importlib.util import find_spec


def plate_with_pocket(annotations, pocket=((10, 5), (30, 5), (30, 15), (10, 15)), z=12):
    return {"features": [
        {"id": "plate", "op": "extrude", "z": 0, "height": 20,
         "profile": {"kind": "polygon", "vertices": [[0, 0], [60, 0], [60, 40], [0, 40]]}},
        {"id": "pocket", "op": "extrude", "z": z, "height": 10,
         "profile": {"kind": "polygon", "vertices": [list(p) for p in pocket]}},
        {"id": "part", "op": "cut", "left": "plate", "right": "pocket"}],
        "output": "part", "annotations": annotations}


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery є необов'язковим extra backend[cad].")
class PocketTests(unittest.TestCase):
    def solve(self, spec):
        from app.cad_engine import CadSpec, solve_cad
        return solve_cad(CadSpec.model_validate(spec))

    def test_a_blind_pocket_is_located_by_its_sides_and_has_its_depth(self):
        result = self.solve(plate_with_pocket([
            {"kind": "position", "features": ["pocket"], "axis": "x"},
            {"kind": "position", "features": ["pocket"], "axis": "y"},
            {"kind": "height", "feature": "pocket"}]))
        values = [n["value"] for n in result["scene"]["annotations"] if n["kind"] == "linear"]
        # From the edges x = 0 and y = 0 to the near sides; the walls run from z = 12 to the top face z = 20.
        self.assertEqual(values, [10, 5, 8])

    def test_complete_dimensioning_fixes_every_feature_once(self):
        result = self.solve(plate_with_pocket([{"kind": "complete"}]))
        check = next(c for c in result["checks"] if c.get("name") == "dimensioning_complete")
        by = {entry["feature"]: entry["by"] for entry in check["features"]}
        self.assertEqual(by["plate"], "габарити")
        # A rectangle: one side along x and one along y — the opposite sides would repeat them.
        self.assertEqual(sorted(by["pocket"]), ["edge", "edge", "height", "position", "position"])
        values = sorted(n["value"] for n in result["scene"]["annotations"] if n["kind"] == "linear")
        self.assertEqual(values, [5, 8, 10, 10, 20])

    def test_a_through_slot_and_a_bored_boss(self):
        from app.cad_engine import CadSpec, annotated_demo, solve_cad
        spec = annotated_demo().model_dump()
        spec["annotations"] = [{"kind": "complete"}]
        check = next(c for c in solve_cad(CadSpec.model_validate(spec))["checks"]
                     if c.get("name") == "dimensioning_complete")
        entries = {entry["feature"]: entry for entry in check["features"]}
        # The bore is on the boss's axis and goes through: only its diameter. The boss keeps its height.
        self.assertEqual(entries["bore"]["by"], ["diameter"])
        self.assertIn("height", entries["boss"]["by"])
        self.assertIn("глибина — отвір наскрізний", entries["tapL"]["omitted"])

    def test_a_slanted_side_is_left_to_the_designer_by_name(self):
        pocket = ((10, 5), (30, 5), (25, 15), (10, 15))
        with self.assertRaisesRegex(ValueError, "похилу сторону 1–2"):
            self.solve(plate_with_pocket([{"kind": "complete"}], pocket))
        result = self.solve(plate_with_pocket([{"kind": "edge", "feature": "pocket", "edge": 1},
                                               {"kind": "angle", "feature": "pocket", "vertex": 1},
                                               {"kind": "complete"}], pocket))
        self.assertTrue(next(c for c in result["checks"] if c.get("name") == "dimensioning_complete")["passed"])

    def test_a_side_lost_in_the_part_is_refused(self):
        # A pocket reaching past the plate's edge: its side x = 70 is not an edge of the finished part.
        with self.assertRaisesRegex(ValueError, "не збереглася"):
            self.solve(plate_with_pocket([{"kind": "position", "features": ["pocket"], "axis": "x", "base": "max"}],
                                         ((50, 5), (70, 5), (70, 15), (50, 15))))


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery є необов'язковим extra backend[cad].")
class ThreadChamferTests(unittest.TestCase):
    """ГОСТ 2.311: a chamfer on a threaded rod or hole is not drawn along the axis; the thread runs across it."""

    def solve(self, features, output, thread):
        from app.cad_engine import CadSpec, solve_cad
        return solve_cad(CadSpec.model_validate({"features": features, "output": output, "annotations": [thread]}))

    def circles(self, result):
        top = next(v for v in result["scene"]["steps"][-1]["views"] if v["id"] == "top")
        return sorted(round(s["circle"]["radius"], 6) for s in top["strokes"] if s.get("circle"))

    def test_a_chamfered_rod(self):
        rod = [{"id": "rod", "op": "extrude", "z": 0, "height": 40,
                "profile": {"kind": "circle", "center": [0, 0], "radius": 8}},
               {"id": "end", "op": "chamfer", "source": "rod", "edge_near": {"x": 0, "y": 8, "z": 40}, "size": 1}]
        result = self.solve(rod, "end", {"kind": "thread", "feature": "rod", "nominal": 16})
        self.assertEqual(self.circles(result), [8])  # the circle r = 7 where the chamfer meets the end is gone
        lines = [n for n in result["scene"]["annotations"] if n["kind"] == "thread_line"]
        self.assertEqual({round(n["end"][1], 6) for n in lines}, {-40})  # up to the end face, across the chamfer
        check = next(c for c in result["checks"] if c.get("name") == "thread_fits_model")
        self.assertEqual(check["chamfers"], 1)

    def test_a_chamfered_tapped_hole(self):
        plate = [{"id": "plate", "op": "extrude", "z": 0, "height": 12,
                  "profile": {"kind": "polygon", "vertices": [[-15, -15], [15, -15], [15, 15], [-15, 15]]}},
                 {"id": "tap", "op": "extrude", "z": -1, "height": 14,
                  "profile": {"kind": "circle", "center": [0, 0], "radius": 2.5}},
                 {"id": "holed", "op": "cut", "left": "plate", "right": "tap"},
                 {"id": "sink", "op": "chamfer", "source": "holed", "edge_near": {"x": 0, "y": 2.5, "z": 12}, "size": 0.5}]
        result = self.solve(plate, "sink", {"kind": "thread", "feature": "tap", "nominal": 6})
        self.assertNotIn(3.0, self.circles(result))
        self.assertIn(2.5, self.circles(result))
