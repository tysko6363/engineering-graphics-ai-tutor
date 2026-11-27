"""Hatching must mark material by ГОСТ 2.306: 45°, uniform step, holes left clear."""
import unittest
from importlib.util import find_spec
from math import hypot, isclose

import httpx
from pydantic import TypeAdapter

from app import hatching
from app.drawing_sheet import SheetOptions, build_sheet
from app.geometry_tasks import GeometryTask, geometry_result
from app.main import app

GEOMETRY = TypeAdapter(GeometryTask)
SQUARE = [(0, 0), (20, 0), (20, 20), (0, 20)]
HOLE = [(6, 6), (14, 6), (14, 14), (6, 14)]
STRIP = [(0, 0), (40, 0), (40, 1.2), (0, 1.2)]
ROOT = 0.5 ** .5
LEVEL = {"origin": {"x": 0, "y": 0, "z": 4}, "normal": {"x": 0, "y": 0, "z": 1}}
TILTED = {"origin": {"x": 0, "y": 0, "z": 4}, "normal": {"x": 1, "y": 0, "z": 1}}
BOX = [{"x": 0, "y": 0, "z": 0}, {"x": 20, "y": 0, "z": 0},
       {"x": 20, "y": 12, "z": 0}, {"x": 0, "y": 12, "z": 0}]
U_SHAPE = [{"x": x, "y": y, "z": 0} for x, y in
           ((0, 0), (10, 0), (10, 10), (8, 10), (8, 2), (2, 2), (2, 10), (0, 10))]


def scene(**spec):
    return geometry_result(GEOMETRY.validate_python(spec))["scene"]


def length(segments):
    return sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in segments)


def offsets(segments):
    return [round(-a[0] * ROOT + a[1] * ROOT, 6) for a, _ in segments]


class StandardTests(unittest.TestCase):
    def test_the_step_must_stay_inside_the_standard_range(self):
        for spacing in (0.5, 0, 12, float("inf")):
            with self.subTest(spacing=spacing), self.assertRaisesRegex(ValueError, "від 1 до 10"):
                hatching.hatch([SQUARE], spacing=spacing)
        for spacing in (hatching.MIN_SPACING, hatching.MAX_SPACING):
            with self.subTest(spacing=spacing):
                self.assertTrue(hatching.hatch([SQUARE], spacing=spacing)[0])

    def test_every_line_runs_at_forty_five_degrees(self):
        segments, _ = hatching.hatch([SQUARE])
        self.assertTrue(segments)
        for a, b in segments:
            span = hypot(b[0] - a[0], b[1] - a[1])
            self.assertAlmostEqual(abs((b[0] - a[0]) / span), ROOT, places=9)
            self.assertAlmostEqual(abs((b[1] - a[1]) / span), ROOT, places=9)

    def test_the_step_between_lines_is_uniform(self):
        segments, _ = hatching.hatch([SQUARE], spacing=4)
        for value in offsets(segments):
            self.assertAlmostEqual(value / 4, round(value / 4), places=6)
        distinct = sorted(set(offsets(segments)))
        gaps = {round(b - a, 6) for a, b in zip(distinct, distinct[1:])}
        self.assertEqual(gaps, {4.0})

    def test_the_opposite_direction_mirrors_the_lines(self):
        segments, _ = hatching.hatch([SQUARE], angle=hatching.OPPOSITE)
        for a, b in segments:
            span = hypot(b[0] - a[0], b[1] - a[1])
            self.assertAlmostEqual((b[0] - a[0]) * (b[1] - a[1]) / (span * span), -0.5, places=9)


class MaterialTests(unittest.TestCase):
    def test_a_hole_is_left_clear(self):
        segments, solids = hatching.hatch([SQUARE, HOLE])
        self.assertEqual(solids, ())
        for a, b in segments:
            middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            inside = 6 < middle[0] < 14 and 6 < middle[1] < 14
            self.assertFalse(inside, "лінія штрихування перетнула отвір")

    def test_a_hole_shortens_the_hatching_and_splits_lines(self):
        whole, _ = hatching.hatch([SQUARE])
        pierced, _ = hatching.hatch([SQUARE, HOLE])
        self.assertLess(length(pierced), length(whole))
        counted = {}
        for value in offsets(pierced):
            counted[value] = counted.get(value, 0) + 1
        self.assertTrue(any(total >= 2 for total in counted.values()),
                        "отвір мусить розбивати принаймні одну лінію на дві")

    def test_separate_regions_share_one_family_of_lines(self):
        apart = [(x + 30, y) for x, y in SQUARE]
        segments, _ = hatching.hatch([SQUARE, apart], spacing=5)
        for value in offsets(segments):
            self.assertAlmostEqual(value / 5, round(value / 5), places=6)

    def test_a_narrow_region_is_filled_solid_instead(self):
        segments, solids = hatching.hatch([STRIP])
        self.assertEqual(segments, ())
        self.assertEqual(len(solids), 1)
        self.assertGreaterEqual(len(solids[0]), 4)

    def test_broken_and_deeply_nested_contours_are_refused(self):
        with self.assertRaises(ValueError):
            hatching.hatch([[(0, 0), (10, 0), (0, 10), (10, 10)]])
        middle = [(4, 4), (16, 4), (16, 16), (4, 16)]
        inner = [(8, 8), (12, 8), (12, 12), (8, 12)]
        with self.assertRaisesRegex(ValueError, "Вкладеність"):
            hatching.hatch([SQUARE, middle, inner])


class SceneTests(unittest.TestCase):
    def test_a_level_section_is_hatched_on_the_view_that_shows_it_true_size(self):
        data = scene(kind="poly-section", vertices=BOX, height=8, hatch=True, plane=LEVEL)
        top = next(view for view in data["steps"][-1]["views"] if view["id"] == "top")
        self.assertTrue([stroke for stroke in top["strokes"] if stroke["role"] == "hatch"])
        front = next(view for view in data["steps"][-1]["views"] if view["id"] == "front")
        self.assertEqual([stroke for stroke in front["strokes"] if stroke["role"] == "hatch"], [])
        self.assertEqual(data["hatching"]["view"], "top")
        self.assertEqual(data["hatching"]["angle"], 45)
        self.assertIn("ГОСТ 2.306", data["hatching"]["note"])

    def test_a_task_without_the_flag_has_no_hatching(self):
        data = scene(kind="poly-section", vertices=BOX, height=8, plane=LEVEL)
        self.assertNotIn("hatching", data)
        for view in data["steps"][-1]["views"]:
            self.assertEqual([s for s in view["strokes"] if s["role"] == "hatch"], [])

    def test_a_split_section_is_hatched_in_both_parts(self):
        data = scene(kind="poly-section", vertices=U_SHAPE, height=6, hatch=True,
                     plane={"origin": {"x": 0, "y": 0, "z": 3}, "normal": {"x": 0, "y": 0, "z": 1}})
        self.assertGreater(data["hatching"]["segments"], 0)

    def test_only_the_final_frame_carries_the_hatching(self):
        data = scene(kind="poly-section", vertices=BOX, height=8, hatch=True, plane=LEVEL)
        early = [stroke for frame in data["steps"][:-1] for view in frame["views"]
                 for stroke in view["strokes"] if stroke["role"] == "hatch"]
        self.assertEqual(early, [])


class RefusalTests(unittest.IsolatedAsyncioTestCase):
    async def test_given_axes_without_a_true_size_view_and_a_missing_section_are_refused(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # The user's own replacement axis is kept, and it does not give the true size: refused.
            tilted = await client.post("/api/geometry/solve", json={
                "kind": "poly-section", "vertices": BOX, "height": 8, "hatch": True, "plane": TILTED,
                "transforms": [{"base": "front", "axis": {"x": 1, "y": 0, "z": 0}}]})
            self.assertEqual(tilted.status_code, 422)
            self.assertIn("натуральну величину", tilted.json()["detail"])
            without = await client.post("/api/geometry/solve", json={
                "kind": "poly-section", "vertices": BOX, "height": 8,
                "operation": "projection", "hatch": True})
            self.assertEqual(without.status_code, 422)
            self.assertIn("operation=section", without.json()["detail"])

    async def test_a_level_section_reaches_the_api(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/geometry/solve", json={
                "kind": "poly-section", "vertices": BOX, "height": 8, "hatch": True, "plane": LEVEL})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["hatching"]["spacing"], hatching.SPACING)


class SheetTests(unittest.TestCase):
    def test_the_sheet_draws_the_hatching_as_thin_lines(self):
        data = scene(kind="poly-section", vertices=BOX, height=8, hatch=True, plane=LEVEL)
        drawing = build_sheet(data, SheetOptions(format="A3", scale="1:1"))
        hatched = [line for line in drawing.lines if line.kind == "hatch"]
        self.assertTrue(hatched)
        self.assertTrue(all(line.view == "top" for line in hatched))
        self.assertTrue(all(isclose(line.width, SheetOptions().thin_width) for line in hatched))


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery є необов'язковим extra backend[cad].")
class CadSectionTests(unittest.TestCase):
    def test_the_cad_section_uses_the_shared_hatching(self):
        from app.cad_engine import demo, solve_cad
        result = solve_cad(demo())
        section = next(view for frame in result["scene"]["steps"] for view in frame["views"]
                       if view["id"] == "section")
        self.assertTrue([stroke for stroke in section["strokes"] if stroke["role"] == "hatch"])


if __name__ == "__main__":
    unittest.main()
