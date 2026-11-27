"""Dimensions must follow ГОСТ 2.307 and must state the model size, not the paper distance."""
import re
import unittest
from math import radians, tan
from pathlib import Path
from xml.etree import ElementTree

from pydantic import TypeAdapter

from app import dimensions as dim
from app.drawing_sheet import MIN_OFFSET, Sheet, SheetOptions, build_sheet, overall, pdf, svg
from app.geometry_tasks import GeometryTask, geometry_result

GEOMETRY = TypeAdapter(GeometryTask)
SQUARE = [{"x": 0, "y": 0, "z": 0}, {"x": 6, "y": 0, "z": 0},
          {"x": 6, "y": 4, "z": 0}, {"x": 0, "y": 4, "z": 0}]
PRISM = {"kind": "poly-section", "vertices": SQUARE, "height": 8, "operation": "projection"}
CONE = {"kind": "round-section", "solid": "cone", "origin": {"x": 0, "y": 0, "z": 0},
        "radius": 45, "height": 120, "operation": "projection"}


def measure(text, size):
    return len(text) * size * 0.6


def scene(spec):
    return geometry_result(GEOMETRY.validate_python(spec))["scene"]


def kinds(drawing, kind):
    return [line for line in drawing.lines if line.kind == kind]


class SpacingTests(unittest.TestCase):
    def test_the_first_line_stands_ten_millimetres_off_the_contour(self):
        self.assertEqual(dim.offset_for(0), 10)

    def test_parallel_lines_keep_seven_millimetres_between_them(self):
        self.assertEqual(dim.offset_for(1) - dim.offset_for(0), 7)
        self.assertEqual(dim.offset_for(3) - dim.offset_for(2), 7)

    def test_a_negative_index_is_refused(self):
        with self.assertRaises(ValueError):
            dim.offset_for(-1)


class ValueTests(unittest.TestCase):
    def test_sizes_are_written_without_units_and_without_trailing_zeros(self):
        self.assertEqual(dim.format_value(20), "20")
        self.assertEqual(dim.format_value(20.5), "20,5")  # ГОСТ 2.307: decimal comma
        self.assertEqual(dim.format_value(20.0), "20")

    def test_prefixes_mark_a_diameter_and_a_radius(self):
        self.assertEqual(dim.format_value(90, dim.SIGN), "⌀90")
        self.assertEqual(dim.format_value(45, "R"), "R45")

    def test_impossible_sizes_are_refused(self):
        for value in (0, -5, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                dim.format_value(value)


class ArrowTests(unittest.TestCase):
    def setUp(self):
        self.arrow = dim.arrowhead((10, 0), (1, 0))

    def test_it_is_a_solid_triangle_with_its_tip_on_the_line(self):
        self.assertTrue(self.arrow.fill)
        self.assertEqual(self.arrow.kind, "arrow")
        self.assertEqual(len(self.arrow.points), 3)
        self.assertEqual(self.arrow.points[0], (10, 0))

    def test_its_length_and_included_angle_follow_the_standard(self):
        tip, left, right = self.arrow.points
        self.assertAlmostEqual(abs(left[0] - tip[0]), dim.ARROW, places=12)
        half = dim.ARROW * tan(radians(dim.INCLUDED / 2))
        self.assertAlmostEqual(abs(left[1] - right[1]) / 2, half, places=12)

    def test_it_opens_away_from_the_tip_in_the_given_direction(self):
        back = dim.arrowhead((10, 0), (-1, 0))
        self.assertLess(back.points[1][0], 10)
        self.assertGreater(self.arrow.points[1][0], 10)


class LinearTests(unittest.TestCase):
    def setUp(self):
        self.d = dim.linear((0, 0), (60, 0), 10, 60, measure)

    def test_extension_lines_start_at_the_measured_points_and_overrun_the_arrow(self):
        extensions = [p for p in self.d.lines if p.kind == "extension"]
        self.assertEqual(len(extensions), 2)
        self.assertEqual([p.points[0] for p in extensions], [(0, 0), (60, 0)])
        for shape in extensions:
            self.assertAlmostEqual(abs(shape.points[1][1]), 10 + dim.OVERRUN, places=12)

    def test_the_dimension_line_sits_exactly_at_the_offset(self):
        (line,) = [p for p in self.d.lines if p.kind == "dimension"]
        self.assertEqual(line.points, ((0, 10), (60, 10)))

    def test_both_arrow_tips_touch_the_ends_of_the_dimension_line(self):
        arrows = [p for p in self.d.lines if p.kind == "arrow"]
        self.assertEqual({p.points[0] for p in arrows}, {(0, 10), (60, 10)})
        self.assertTrue(all(p.fill for p in arrows))

    def test_the_text_is_centred_above_the_line_and_reads_horizontally(self):
        text, x, y, size, angle = self.d.label
        self.assertEqual(text, "60")
        self.assertEqual(angle, 0)
        self.assertLess(y, 10)
        self.assertAlmostEqual(x + measure("60", size) / 2, 30, places=12)
        self.assertFalse(self.d.outside)

    def test_the_written_size_is_the_model_size_not_the_paper_distance(self):
        halved = dim.linear((0, 0), (10, 0), 10, 20, measure)
        self.assertEqual(halved.text, "20")

    def test_a_vertical_dimension_turns_its_text_a_quarter_turn(self):
        vertical = dim.linear((0, 20), (0, 0), 10, 20, measure, flip=True)
        (line,) = [p for p in vertical.lines if p.kind == "dimension"]
        self.assertEqual(line.points, ((-10, 20), (-10, 0)))
        self.assertEqual(vertical.label[4], 90)

    def test_a_short_span_moves_the_arrows_and_the_text_outside(self):
        short = dim.linear((0, 0), (2, 0), 10, 2, measure)
        self.assertTrue(short.outside)
        arrows = [p for p in short.lines if p.kind == "arrow"]
        self.assertLess(arrows[0].points[1][0], 0)
        self.assertGreater(arrows[1].points[1][0], 2)
        (line,) = [p for p in short.lines if p.kind == "dimension"]
        self.assertLess(line.points[0][0], 0)
        self.assertGreater(line.points[1][0], 2)
        self.assertGreater(short.label[1], 2)

    def test_degenerate_input_is_refused(self):
        with self.assertRaisesRegex(ValueError, "двох різних точок"):
            dim.linear((0, 0), (0, 0), 10, 5, measure)
        with self.assertRaisesRegex(ValueError, "від'ємним"):
            dim.linear((0, 0), (10, 0), -1, 10, measure)


class DiameterAndRadiusTests(unittest.TestCase):
    def test_a_diameter_spans_the_circle_through_its_centre(self):
        d = dim.diameter((50, 50), 20, 40, measure)
        (line,) = [p for p in d.lines if p.kind == "dimension"]
        self.assertEqual(line.points, ((30, 50), (70, 50)))
        self.assertEqual(d.text, "⌀40")
        self.assertEqual([p.kind for p in d.lines if p.kind == "extension"], [])

    def test_a_small_circle_puts_its_diameter_outside(self):
        d = dim.diameter((0, 0), 1.2, 2.4, measure)
        self.assertTrue(d.outside)
        self.assertGreater(d.label[1], 1.2)

    def test_a_radius_has_a_single_arrow_on_the_arc(self):
        r = dim.radius((0, 0), (30, 0), 30, measure)
        arrows = [p for p in r.lines if p.kind == "arrow"]
        self.assertEqual(len(arrows), 1)
        self.assertEqual(arrows[0].points[0], (30, 0))
        self.assertEqual(r.text, "R30")

    def test_impossible_circles_are_refused(self):
        with self.assertRaises(ValueError):
            dim.diameter((0, 0), 0, 10, measure)
        with self.assertRaises(ValueError):
            dim.radius((0, 0), (0, 0), 10, measure)


class PlacementTests(unittest.TestCase):
    def test_no_room_omits_the_dimension_instead_of_overlapping(self):
        sheet = Sheet(100, 100)
        panel = (0, 0, 20, 20)
        points = [(0, 0), (10, 0), (10, 5)]
        produced = overall(points, [(5, 19), (15, 19), (15, 14)], panel, sheet, 1)
        self.assertEqual(produced, [])
        self.assertEqual(sheet.omitted, 2)

    def test_a_tight_but_usable_gap_still_gets_a_dimension(self):
        sheet = Sheet(100, 100)
        panel = (0, 0, 60, 60)
        drawn = [(20, 40), (40, 40), (40, 20)]
        produced = overall([(0, 0), (20, 0), (20, 20)], drawn, panel, sheet, 1)
        self.assertEqual(len(produced), 2)
        self.assertEqual(sheet.omitted, 0)
        lines = [p.points for d in produced for p in d.lines if p.kind == "dimension"]
        horizontal = next(points for points in lines if points[0][1] == points[1][1])
        vertical = next(points for points in lines if points[0][0] == points[1][0])
        # The contour reaches y=40 and x=20; both lines clear it by the standard offset.
        self.assertEqual(horizontal[0][1] - 40, dim.FIRST_OFFSET)
        self.assertEqual(20 - vertical[0][0], dim.FIRST_OFFSET)
        self.assertGreaterEqual(dim.FIRST_OFFSET, MIN_OFFSET)


class SheetIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.drawing = build_sheet(scene(PRISM), SheetOptions(format="A3", scale="1:1"))

    def test_the_overall_sizes_come_from_the_model(self):
        texts = {label.text for label in self.drawing.labels}
        self.assertIn("6", texts)
        self.assertIn("8", texts)

    def test_the_sheet_carries_solid_arrowheads(self):
        arrows = kinds(self.drawing, "arrow")
        self.assertTrue(arrows)
        self.assertTrue(all(line.fill and len(line.points) == 3 for line in arrows))

    def test_a_vertical_size_is_written_turned(self):
        self.assertIn(90, [label.angle for label in self.drawing.labels])

    def test_every_dimension_belongs_to_its_view(self):
        for line in kinds(self.drawing, "dimension") + kinds(self.drawing, "arrow"):
            self.assertIsNotNone(line.view)

    def test_turning_dimensions_off_removes_them_entirely(self):
        plain = build_sheet(scene(PRISM), SheetOptions(format="A3", scale="1:1", dimensions=False))
        for kind in ("dimension", "extension", "arrow"):
            self.assertEqual(kinds(plain, kind), [])

    def test_a_cone_gets_its_diameter_with_the_standard_sign(self):
        drawing = build_sheet(scene(CONE), SheetOptions(format="A3", scale="1:2"))
        self.assertIn("⌀90", {label.text for label in drawing.labels})

    def test_both_exports_render_the_new_primitives(self):
        drawing = self.drawing
        picture = svg(drawing)
        self.assertIn('<polygon', picture)
        self.assertIn('fill="#111"', picture)
        self.assertIn('transform="rotate(-90', picture)
        self.assertTrue(pdf(drawing).startswith(b"%PDF"))


class WidgetContractTests(unittest.TestCase):
    """The card sanitises the sheet SVG against an allow-list; a new primitive must be in it."""

    def allowed(self):
        html = (Path(__file__).resolve().parents[1] / "app" / "mcp_widget.html").read_text(encoding="utf-8-sig")
        shared = re.search(r'const stroke="([^"]*)"', html).group(1)
        block = re.search(r"const allowed=\{(.*?)\};", html, re.S).group(1)
        table = {}
        for name, attrs, plus in re.findall(r'(\w+):"([^"]*)"(\+stroke)?', block):
            table[name] = set((attrs + " " + shared).split() if plus else attrs.split())
        return table

    def test_the_widget_accepts_every_element_and_attribute_the_sheet_emits(self):
        allowed = self.allowed()
        self.assertIn("polygon", allowed, "зачернені стрілки малюються polygon")
        for spec in (PRISM, CONE):
            with self.subTest(task=spec["kind"]):
                picture = svg(build_sheet(scene(spec), SheetOptions(format="A3", scale="1:2")))
                root = ElementTree.fromstring(picture)
                for node in root.iter():
                    tag = node.tag.split("}")[-1]
                    self.assertIn(tag, allowed, f"віджет відкине елемент {tag}")
                    unknown = set(node.attrib) - allowed[tag]
                    self.assertEqual(unknown, set(), f"віджет відкине атрибути {unknown} у {tag}")


if __name__ == "__main__":
    unittest.main()
