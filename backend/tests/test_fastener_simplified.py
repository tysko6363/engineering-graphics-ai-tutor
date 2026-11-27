import unittest
from importlib.util import find_spec

from app import fasteners
from app.cad_engine import CadSpec, screwed_demo, solve_cad


class SimplifiedThreadTest(unittest.TestCase):
    """ГОСТ 2.315-68: on an assembly drawing the thread runs over the whole shank."""

    def test_bolt_thread_covers_the_shank_without_end_line(self):
        thin, ends = fasteners.thread_marks("bolt", 12, 80, (0, 0, 0), True, simplified=True)
        self.assertEqual(ends, [])
        self.assertEqual({(a[2], b[2]) for a, b in thin}, {(80, 0)})
        exact, exact_ends = fasteners.thread_marks("bolt", 12, 80, (0, 0, 0), True)
        self.assertEqual(len(exact_ends), 1)
        self.assertEqual({(a[2], b[2]) for a, b in exact}, {(80, 80 - 30)})

    def test_stud_becomes_one_span_through_its_screwed_end(self):
        thin, ends = fasteners.thread_marks("stud", 10, 30, (0, 0, 30), True, screwed=1, simplified=True)
        self.assertEqual(ends, [])
        self.assertEqual({(a[2], b[2]) for a, b in thin}, {(60, 20)})

    def test_downward_screw_runs_from_tip_to_bearing_face(self):
        thin, _ = fasteners.thread_marks("screw", 10, 20, (0, 0, 40), False, simplified=True)
        self.assertEqual({(a[2], b[2]) for a, b in thin}, {(20, 40)})

    def test_nut_and_washer_have_no_shank_thread(self):
        self.assertEqual(fasteners.thread_marks("nut", 10, None, (0, 0, 0), True, simplified=True), ([], []))


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery is optional")
class SimplifiedAssemblyTest(unittest.TestCase):
    def test_assembly_draws_no_thread_end_on_simplified_fasteners(self):
        spec = screwed_demo().model_dump()
        exact = solve_cad(CadSpec.model_validate(spec))["scene"]["annotations"]
        for feature in spec["features"]:
            if feature["op"] == "fastener":
                feature["simplified"] = True
        simple = solve_cad(CadSpec.model_validate(spec))["scene"]["annotations"]
        ends = lambda notes: [n for n in notes if n["kind"] == "thread_end"]
        # Only the tapped holes keep their thread end: the hole is not a fastener.
        self.assertLess(len(ends(simple)), len(ends(exact)))
        self.assertEqual(sum(n["kind"] == "thread_line" for n in simple), sum(n["kind"] == "thread_line" for n in exact) - 2)


if __name__ == "__main__":
    unittest.main()
