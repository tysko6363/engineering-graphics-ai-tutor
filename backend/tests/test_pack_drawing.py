"""Oblique bodies on any base, the line-by-conditions solver, form tolerances, chamfers and fillets, assemblies."""
import unittest
from fractions import Fraction
from importlib.util import find_spec
from math import pi

import numpy as np
from fastapi import HTTPException
from pydantic import TypeAdapter

from app.constraints import Condition, primitive, solve
from app.dimensions import arc_length, datum_mark, leader_note, tolerance_frame, tolerance_symbol
from app.drawing_sheet import SheetOptions, build_sheet
from app.geometry_tasks import GeometryTask, geometry_result
from app.oblique import Oblique
from app.revolution import Cut, Solid, intersect

GEOMETRY = TypeAdapter(GeometryTask)
CAD = find_spec("cadquery") is not None


def F(*values):
    return tuple(Fraction(v) for v in values)


def width(text, size):
    return len(text) * size * 0.6


class ObliqueBaseTests(unittest.TestCase):
    BODY = Oblique.make("cylinder", (0, 0, 0), (30, 10, 50), 15, normal=(1, 0, 1))

    def test_sections_parallel_to_the_tilted_base_are_circles_of_its_radius(self):
        normal = np.array([1.0, 0, 1]) / 2 ** .5
        (curve,), residuals = intersect(self.BODY, Cut(np.array([20.0, 5, 25]), normal))
        centre = self.BODY.base + float((np.array([20.0, 5, 25]) - self.BODY.base) @ self.BODY.axis) / self.BODY.height \
            * (self.BODY.peak - self.BODY.base)
        for p in curve.points:
            self.assertAlmostEqual(float(np.linalg.norm(p - centre)), 15, places=9)
        self.assertLess(max(residuals), 1e-9)

    def test_it_meets_other_bodies(self):
        curves, residuals = intersect(self.BODY, Solid.sphere((10, 5, 20), 18))
        self.assertTrue(curves)
        self.assertLess(max(residuals), 1e-9)

    def test_a_top_in_the_base_plane_is_refused(self):
        with self.assertRaisesRegex(ValueError, "площині основи"):
            Oblique.make("cone", (0, 0, 0), (10, 0, -10), 5, normal=(1, 0, 1))


class ConstraintTests(unittest.TestCase):
    A = F(10, 10, 10)

    def test_parallel_to_a_plane_and_meeting_a_line(self):
        solution = solve(self.A, [Condition("parallel-plane", F(0, 0, 1)),
                                  Condition("meets-line", None, F(40, 0, 0), F(40, 40, 40))])
        self.assertEqual(solution.direction, F(-1, 0, 0))
        self.assertEqual(solution.meets, (F(40, 10, 10),))
        self.assertTrue(all(c["passed"] for c in solution.checks))

    def test_perpendicular_to_a_line_and_in_a_plane(self):
        solution = solve(self.A, [Condition("perpendicular-line", None, F(0, 0, 0), F(1, 1, 0)),
                                  Condition("in-plane", F(0, 0, 1), F(0, 0, 10))])
        self.assertEqual(solution.direction, primitive(F(1, -1, 0)))

    def test_parallel_to_a_line_alone(self):
        solution = solve(self.A, [Condition("parallel-line", None, F(0, 0, 0), F(2, 4, 6))])
        self.assertEqual(solution.direction, F(1, 2, 3))

    def test_dependent_and_contradictory_conditions_are_refused(self):
        with self.assertRaisesRegex(ValueError, "безліч"):
            solve(self.A, [Condition("parallel-plane", F(0, 0, 1)), Condition("in-plane", F(0, 0, 2), F(5, 5, 10))])
        with self.assertRaisesRegex(ValueError, "паралельна прямій умови"):
            solve(self.A, [Condition("parallel-plane", F(1, 0, 0)),
                           Condition("meets-line", None, F(40, 0, 0), F(40, 10, 0))])
        with self.assertRaisesRegex(ValueError, "не лежить у заданій площині"):
            solve(self.A, [Condition("parallel-plane", F(1, 0, 0)), Condition("in-plane", F(0, 0, 1), F(0, 0, 0))])

    def test_the_task_reports_exact_checks(self):
        result = geometry_result(GEOMETRY.validate_python({
            "kind": "constrained-line", "a": {"x": 10, "y": 10, "z": 10}, "conditions": [
                {"kind": "parallel-plane", "normal": {"x": 0, "y": 0, "z": 1}},
                {"kind": "meets-line", "p": {"x": 40, "y": 0, "z": 0}, "q": {"x": 40, "y": 40, "z": 40}}]}))
        self.assertEqual(result["scene"]["line"]["direction"], ["-1", "0", "0"])
        self.assertTrue(all(c["passed"] and c["exact"] for c in result["checks"]))
        with self.assertRaises(HTTPException):
            geometry_result(GEOMETRY.validate_python({
                "kind": "constrained-line", "a": {"x": 0, "y": 0, "z": 0},
                "conditions": [{"kind": "parallel-plane", "normal": {"x": 0, "y": 0, "z": 1}}]}))


class PrimitiveTests(unittest.TestCase):
    def test_every_characteristic_has_a_drawn_sign(self):
        for kind in ("straightness", "flatness", "roundness", "cylindricity", "parallelism", "perpendicularity",
                     "angularity", "position", "concentricity", "symmetry", "runout"):
            self.assertTrue(tolerance_symbol(kind, (0, 0)))
        with self.assertRaises(ValueError):
            tolerance_symbol("wobble", (0, 0))

    def test_the_frame_has_a_cell_per_part_and_an_arrow_on_the_surface(self):
        parts = tolerance_frame((0, 0), (0, -1), "parallelism", "0,05", "A", width)
        texts = [p.label[0] for p in parts]
        self.assertEqual(texts, ["0,05", "A"])
        arrow = next(p for p in parts[0].lines if p.fill)
        self.assertEqual(arrow.points[0], (0, 0))

    def test_datum_triangle_is_filled_and_on_the_surface(self):
        mark = datum_mark((5, 5), (0, 1), "B")
        triangle = mark.lines[0]
        self.assertTrue(triangle.fill)
        self.assertAlmostEqual((triangle.points[0][1] + triangle.points[2][1]) / 2, 5, places=9)

    def test_leader_note_and_arc_length(self):
        note = leader_note((0, 0), (1, -1), "2×45°", width)
        self.assertEqual(note.label[0], "2×45°")
        arc = arc_length((0, 0), 6, 0.0, pi / 2, 9.4248, width)
        self.assertTrue(arc.text.startswith("⌒"))


@unittest.skipUnless(CAD, "CadQuery є необов'язковим extra backend[cad].")
class PartTests(unittest.TestCase):
    def test_tolerances_are_checked_against_the_model(self):
        from app.cad_engine import CadSpec, solve_cad, toleranced_demo
        result = solve_cad(toleranced_demo())
        found = [c["characteristic"] for c in result["checks"] if c.get("name") == "form_tolerance_on_model"]
        self.assertEqual(found, ["flatness", "parallelism", "perpendicularity", "runout"])
        spec = toleranced_demo().model_dump()
        base = spec["annotations"][:2]
        cases = (({"kind": "form-tolerance", "characteristic": "perpendicularity", "value": 0.03,
                   "at": {"x": 0, "y": 9, "z": 26}, "datum": "A"}, "не перпендикулярна"),
                 ({"kind": "form-tolerance", "characteristic": "flatness", "value": 0.02,
                   "at": {"x": -20, "y": 0, "z": 8}, "datum": "A"}, "не має бази"),
                 ({"kind": "form-tolerance", "characteristic": "parallelism", "value": 0.02,
                   "at": {"x": -20, "y": 0, "z": 8}}, "потребує бази"),
                 ({"kind": "form-tolerance", "characteristic": "roundness", "value": 0.02,
                   "at": {"x": -20, "y": 0, "z": 8}}, "циліндричної"),
                 ({"kind": "form-tolerance", "characteristic": "runout", "value": 0.02,
                   "at": {"x": 0, "y": -13, "z": 18}, "datum": "C"}, "не позначена"))
        for bad, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                solve_cad(CadSpec.model_validate({**spec, "annotations": base + [bad]}))

    def test_chamfer_and_fillet_come_from_the_part(self):
        from app.cad_engine import finished_demo, solve_cad
        result = solve_cad(finished_demo())
        texts = [n["text"] for n in result["scene"]["annotations"] if n["kind"] == "leader_note"]
        self.assertEqual(sorted(texts), ["3×45°", "R6"])
        fillet = next(c for c in result["checks"] if c.get("name") == "fillet_on_model")
        self.assertAlmostEqual(fillet["arc_mm"], 6 * pi / 2, places=6)

    def test_a_note_on_the_wrong_operation_is_refused(self):
        from app.cad_engine import CadSpec, finished_demo, solve_cad
        spec = finished_demo().model_dump()
        spec["annotations"] = [{"kind": "chamfer", "feature": "round"}]
        with self.assertRaisesRegex(ValueError, "не операція chamfer"):
            solve_cad(CadSpec.model_validate(spec))

    def test_assembly_positions_and_specification(self):
        from app.cad_engine import assembly_demo, solve_cad
        result = solve_cad(assembly_demo())
        scene = result["scene"]
        numbers = [n["number"] for n in scene["annotations"] if n["kind"] == "balloon"]
        self.assertEqual(numbers, [1, 2, 3])
        self.assertEqual([r["name"] for r in scene["specification"]], ["Плита", "Втулка", "Кришка"])
        sheet = build_sheet(scene, SheetOptions(format="A3", scale="1:2", views=["front", "top", "right"],
                                                title_block="form1", title="Вузол"))
        texts = [label.text for label in sheet.labels]
        for text in ("Поз.", "Найменування", "Втулка", "ІГ.02.003", "1", "2", "3"):
            self.assertIn(text, texts)

    def test_overlapping_parts_are_refused(self):
        from app.cad_engine import CadSpec, assembly_demo, solve_cad
        spec = assembly_demo().model_dump()
        spec["features"].append({"id": "pin", "op": "extrude", "z": 5, "height": 20,
                                 "profile": {"kind": "circle", "center": [30, 0], "radius": 3}})
        spec["parts"].append({"feature": "pin", "name": "Штифт"})
        with self.assertRaisesRegex(ValueError, "проникають"):
            solve_cad(CadSpec.model_validate(spec))


if __name__ == "__main__":
    unittest.main()
