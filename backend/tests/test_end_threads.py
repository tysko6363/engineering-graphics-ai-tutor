import unittest
from importlib.util import find_spec

from app.cad_engine import CadSpec, crosswise_demo, fastened_demo, screwed_demo, solve_cad
from app.drawing_sheet import SheetOptions
from app.drawing_sheet_api import export_sheet


def arcs(out, view=None):
    return [n for n in out["scene"]["annotations"] if n["kind"] == "thread" and n.get("text") is None
            and (view is None or n["view"] == view)]


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery is optional")
class EndThreadTest(unittest.TestCase):
    def test_bolt_end_through_the_nut_is_seen_on_the_plan_and_the_nut_bore_is_not(self):
        found = arcs(solve_cad(fastened_demo()), "top")
        self.assertEqual(len(found), 1)
        self.assertFalse(found[0]["internal"])
        self.assertAlmostEqual(found[0]["major"], 5)

    def test_free_nut_shows_the_major_diameter_arc(self):
        spec = fastened_demo().model_dump()
        for f in spec["features"]:
            if f["id"] == "bolt":
                f["length"] = 45  # ends inside the washer: the nut's bore is free above it
        found = arcs(solve_cad(CadSpec.model_validate(spec)), "top")
        # The bore is free, and the bolt's end is seen down it: both arcs, concentric.
        self.assertEqual(sorted(a["internal"] for a in found), [False, True])
        self.assertEqual(len({tuple(a["center"]) for a in found}), 1)

    def test_screw_head_up_shows_no_arc_and_a_covered_stud_end_neither(self):
        # The screw's head faces the plan; the stud's end stands above its nut and is seen.
        found = arcs(solve_cad(screwed_demo()), "top")
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]["center"][0], -20)

    def test_bolt_along_x_is_seen_from_minus_x_only_by_its_head(self):
        self.assertEqual(arcs(solve_cad(crosswise_demo()), "right"), [])

    def test_sheet_draws_the_bare_arc_without_a_dimension(self):
        scene = solve_cad(fastened_demo())["scene"]
        bare = {**scene, "annotations": [n for n in scene["annotations"] if not (n["kind"] == "thread" and n.get("text") is None)]}
        drawn, without = (export_sheet(s, SheetOptions(format="A3"), include_pdf=False) for s in (scene, bare))
        self.assertGreater(len(drawn["svg"]), len(without["svg"]))
        self.assertEqual(len(drawn["dimensions"]), len(without["dimensions"]))


if __name__ == "__main__":
    unittest.main()
