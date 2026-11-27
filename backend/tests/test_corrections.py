import unittest

import httpx

from app.construction_examples import EXAMPLES, node, plan, point
from app.corrections import CORRECTIONS, review_graph, review_spec
from app.geometry_tasks import GeometryTask, geometry_result
from app.main import app
from app.surface_tasks import SurfaceSpec, control_task, solve_surface
from pydantic import TypeAdapter

CHORD = EXAMPLES["sphere-section-chord"][1]
IRRATIONAL = plan([point("A", 0, 0, 0), point("B", 1, 1, 0), node("D", "distance", ("A", "B"))], ["D"])


def judge(graph, *raw):
    return review_graph(graph, CORRECTIONS.validate_python(list(raw)))


def only(review):
    (entry,) = review.entries
    return entry


class GraphCorrectionTests(unittest.TestCase):
    def test_true_claim_is_confirmed_without_touching_the_drawing(self):
        review, graph, result = judge(CHORD, {"kind": "assert_value", "target": "D", "value": "8"})
        self.assertEqual(review.status, "confirmed")
        self.assertEqual(only(review).match, "exact")
        self.assertEqual(only(review).actual, "8")
        self.assertFalse(review.recomputed)
        self.assertIsNone(graph)
        self.assertIsNone(result)

    def test_false_claim_is_refuted_with_the_exact_value_and_its_operation(self):
        review, graph, _ = judge(CHORD, {"kind": "assert_value", "target": "D", "value": 9})
        entry = only(review)
        self.assertEqual(review.status, "refuted")
        self.assertEqual((entry.status, entry.match, entry.actual, entry.claimed), ("refuted", "mismatch", "8", 9))
        self.assertIn("distance", entry.reason)
        self.assertIn("8", entry.reason)
        self.assertTrue(entry.teaching)
        self.assertIsNone(graph)

    def test_claims_about_a_point_and_a_derived_radius(self):
        review, _, _ = judge(CHORD, {"kind": "assert_value", "target": "A", "value": ["-4", "0", "3"]},
                             {"kind": "assert_value", "target": "CR", "value": "4"})
        self.assertEqual(review.status, "confirmed")
        self.assertEqual([entry.status for entry in review.entries], ["accepted", "accepted"])

    def test_decimal_claim_about_an_irrational_length_is_separated_from_a_contradiction(self):
        close, _, _ = judge(IRRATIONAL, {"kind": "assert_value", "target": "D", "value": 1.4142136})
        self.assertEqual((close.status, only(close).match), ("confirmed", "approximate"))
        self.assertEqual(only(close).actual, "sqrt(2)")
        rough, _, _ = judge(IRRATIONAL, {"kind": "assert_value", "target": "D", "value": 1.414})
        self.assertEqual((rough.status, only(rough).match), ("refuted", "mismatch"))

    def test_changed_given_recomputes_every_dependent_result(self):
        review, graph, result = judge(CHORD, {"kind": "set_node", "target": "H", "values": ["0", "0", "4"]})
        self.assertEqual(review.status, "applied")
        self.assertTrue(review.recomputed)
        self.assertEqual(result["outputs"]["D"]["exact"], "6")
        self.assertEqual(result["outputs"]["CR"]["exact"], "3")
        self.assertEqual({change.name: (change.before, change.after) for change in review.changes}
                         ["D"], ("8", "6"))
        self.assertEqual([n.values for n in graph.nodes if n.id == "H"], [["0", "0", "4"]])

    def test_a_stale_prediction_is_judged_against_the_recomputed_value(self):
        review, graph, result = judge(CHORD, {"kind": "set_node", "target": "H", "values": ["0", "0", "4"]},
                                      {"kind": "assert_value", "target": "D", "value": "8"})
        self.assertEqual(review.status, "refuted")
        self.assertEqual([entry.status for entry in review.entries], ["accepted", "refuted"])
        self.assertEqual(review.entries[1].actual, "6")
        # The valid change still stands; only the prediction sent with it was refuted.
        self.assertTrue(review.recomputed)
        self.assertEqual(result["outputs"]["D"]["exact"], "6")
        self.assertEqual([n.values for n in graph.nodes if n.id == "H"], [["0", "0", "4"]])

    def test_a_derived_object_cannot_be_set_and_the_refusal_names_the_givens(self):
        review, _, _ = judge(CHORD, {"kind": "set_node", "target": "C", "values": ["1", "2", "3"]})
        entry = only(review)
        self.assertEqual((review.status, entry.status), ("refuted", "refuted"))
        self.assertIn("sphere_plane", entry.reason)
        for given in ("O", "R", "H", "N"):
            self.assertIn(given, entry.reason.split("виправте вихідні дані:")[1])

    def test_an_impossible_given_is_refused_and_the_verified_result_is_kept(self):
        review, graph, result = judge(CHORD, {"kind": "set_node", "target": "H", "values": ["0", "0", "6"]})
        self.assertEqual(review.status, "refuted")
        self.assertIn("не перетинає сферу", only(review).reason)
        self.assertIn("без змін", only(review).reason)
        self.assertEqual(review.changes, [])
        self.assertIsNone(graph)
        self.assertIsNone(result)

    def test_relations_are_checked_by_exact_arithmetic(self):
        held, _, _ = judge(CHORD, {"kind": "assert_relation", "relation": "on", "args": ["A", "C"]})
        self.assertEqual(held.status, "confirmed")
        failed, _, _ = judge(CHORD, {"kind": "assert_relation", "relation": "perpendicular", "args": ["AB", "AB"]})
        self.assertEqual(failed.status, "refuted")
        self.assertIn("не виконується", only(failed).reason)

    def test_unknown_names_wrong_arity_and_unsupported_kinds(self):
        for raw, status in (({"kind": "assert_value", "target": "Zz", "value": "1"}, "clarify"),
                            ({"kind": "set_node", "target": "Zz", "values": ["1", "2", "3"]}, "clarify"),
                            ({"kind": "set_node", "target": "R", "values": ["1", "2"]}, "clarify"),
                            ({"kind": "set_node", "target": "R", "values": ["5 мм"]}, "clarify"),
                            ({"kind": "assert_value", "target": "C", "value": "4"}, "unsupported"),
                            ({"kind": "assert_value", "target": "D", "value": "дуже багато"}, "clarify"),
                            ({"kind": "set_field", "path": "sphere_radius", "value": 4}, "unsupported")):
            with self.subTest(raw=raw):
                review, graph, _ = judge(CHORD, raw)
                self.assertEqual(review.status, status)
                self.assertIsNone(graph)

    def test_the_same_given_cannot_be_corrected_twice_in_one_message(self):
        review, graph, _ = judge(CHORD, {"kind": "set_node", "target": "R", "values": ["6"]},
                                 {"kind": "set_node", "target": "R", "values": ["7"]})
        self.assertEqual(review.status, "clarify")
        self.assertIsNone(graph)


class SpecCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.spec = control_task().model_dump(mode="json")
        self.adapter = TypeAdapter(SurfaceSpec)
        self.base = None

    def judge(self, *raw):
        return review_spec(self.spec, CORRECTIONS.validate_python(list(raw)),
                           solve=solve_surface, adapter=self.adapter, base=self.base)

    def test_claim_about_a_module_output_is_confirmed_or_refuted(self):
        held, _, _ = self.judge({"kind": "assert_value", "target": "curve_count", "value": 2})
        self.assertEqual(held.status, "confirmed")
        failed, _, _ = self.judge({"kind": "assert_value", "target": "curve_count", "value": 3})
        self.assertEqual((failed.status, only(failed).actual), ("refuted", 2))

    def test_changed_field_is_revalidated_and_resolved(self):
        review, spec, result = self.judge({"kind": "set_field", "path": "second.radius", "value": 25})
        self.assertEqual(review.status, "applied")
        self.assertTrue(review.recomputed)
        self.assertEqual(spec["second"]["radius"], 25)
        self.assertIn("outputs", result)

    def test_out_of_range_and_missing_fields_are_refused(self):
        rejected, spec, _ = self.judge({"kind": "set_field", "path": "second.radius", "value": 5000})
        self.assertEqual(rejected.status, "refuted")
        self.assertIn("без змін", only(rejected).reason)
        self.assertIsNone(spec)
        missing, _, _ = self.judge({"kind": "set_field", "path": "second.diameter", "value": 40})
        self.assertEqual(missing.status, "clarify")
        self.assertIn("не створює", only(missing).reason)

    def test_graph_only_corrections_report_the_supported_route(self):
        review, _, _ = self.judge({"kind": "set_node", "target": "R", "values": ["5"]})
        self.assertEqual(review.status, "unsupported")
        self.assertIn("plan", only(review).reason)

    def test_unknown_output_lists_what_the_module_returns(self):
        review, _, _ = self.judge({"kind": "assert_value", "target": "chord", "value": 8})
        self.assertEqual(review.status, "clarify")
        self.assertIn("curve_count", only(review).reason)


class GeometryModuleCorrectionTests(unittest.TestCase):
    def test_section_height_is_corrected_inside_a_formalized_spec(self):
        spec = {"kind": "round-section", "solid": "cone", "scheme": "first-angle",
                "origin": {"x": 0, "y": 0, "z": 0}, "radius": 45, "height": 120, "operation": "section",
                "plane": {"origin": {"x": 0, "y": 0, "z": 60}, "normal": {"x": 0, "y": 0, "z": 1}}}
        review, updated, result = review_spec(
            spec, CORRECTIONS.validate_python([{"kind": "set_field", "path": "plane.origin.z", "value": 80}]),
            solve=geometry_result, adapter=TypeAdapter(GeometryTask))
        self.assertEqual(review.status, "applied")
        self.assertEqual(updated["plane"]["origin"]["z"], 80)
        self.assertEqual(result["scene"]["task"]["plane"]["origin"]["z"], 80)


class CorrectionApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_graph_and_spec_corrections_over_http(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            schema = (await client.get("/api/construction/corrections/schema")).json()
            self.assertIn("set_node", schema["kinds"])
            refuted = (await client.post("/api/construction/corrections", json={
                "plan": CHORD.model_dump(),
                "corrections": [{"kind": "assert_value", "target": "D", "value": "10"}]})).json()
            self.assertEqual(refuted["status"], "refuted")
            self.assertEqual(refuted["entries"][0]["actual"], "8")
            self.assertIsNone(refuted["plan"])
            applied = (await client.post("/api/construction/corrections", json={
                "plan": CHORD.model_dump(),
                "corrections": [{"kind": "set_node", "target": "H", "values": ["0", "0", "4"]}]})).json()
            self.assertEqual(applied["status"], "applied")
            self.assertEqual(applied["result"]["outputs"]["D"]["exact"], "6")
            both = await client.post("/api/construction/corrections", json={
                "plan": CHORD.model_dump(), "spec": {},
                "corrections": [{"kind": "assert_value", "target": "D", "value": "8"}]})
            self.assertEqual(both.status_code, 422)


if __name__ == "__main__":
    unittest.main()
