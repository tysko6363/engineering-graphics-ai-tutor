"""A transition development is only right if every side on paper is the true length in space."""
import unittest
from math import cos, hypot, isclose, pi, radians, sin, sqrt

from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

from app.drawing_sheet import SheetOptions
from app.drawing_sheet_api import export_sheet
from app.geometry import Point2
from app.geometry_tasks import GeometryTask, geometry_result
from app.transition import Contour, distance, simple, transition

GEOMETRY = TypeAdapter(GeometryTask)
SQUARE = ((-30, -30), (30, -30), (30, 30), (-30, 30))
SQUARE_TO_ROUND = (Contour(0, SQUARE), Contour(50, center=(0, 0), radius=20))


def paper(a: Point2, b: Point2) -> float:
    return hypot(b.x - a.x, b.y - a.y)


def scene(**spec):
    return geometry_result(GEOMETRY.validate_python({"kind": "transition", **spec}))


def xy(points):
    return [{"x": x, "y": y} for x, y in points]


class TriangulationTests(unittest.TestCase):
    def test_consecutive_rulings_share_exactly_one_end(self):
        piece = transition(*SQUARE_TO_ROUND)
        rulings = piece.sequence
        for first, second in zip(rulings, (*rulings[1:], rulings[0])):
            self.assertEqual((first[0] == second[0]) + (first[1] == second[1]), 1)

    def test_square_to_round_is_flat_triangles_and_cone_fans(self):
        piece = transition(*SQUARE_TO_ROUND)
        # 12 points of the circle and 4 corners: one triangle per new point on either contour.
        self.assertEqual(len(piece.sequence), 16)
        lows = {low for low, _ in piece.sequence}
        self.assertEqual(len(lows), 4)
        # Each side of the square is the base of one flat triangle: both corners see the same point.
        for a, b in zip(SQUARE, (*SQUARE[1:], SQUARE[0])):
            apexes = {high for low, high in piece.sequence if (low.x, low.y) == a} & \
                     {high for low, high in piece.sequence if (low.x, low.y) == b}
            self.assertEqual(len(apexes), 1)
            (apex,) = apexes
            middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            # The tangent to the circle there is parallel to the side: the point faces its middle.
            self.assertAlmostEqual((apex.x * (b[0] - a[0]) + apex.y * (b[1] - a[1])),
                                   middle[0] * (b[0] - a[0]) + middle[1] * (b[1] - a[1]), places=9)

    def test_the_seam_is_the_shortest_ruling(self):
        piece = transition(*SQUARE_TO_ROUND)
        self.assertEqual(distance(*piece.sequence[0]), min(distance(*r) for r in piece.sequence))

    def test_true_lengths_follow_the_right_triangle(self):
        for row in transition(*SQUARE_TO_ROUND).table:
            self.assertAlmostEqual(row["true_mm"], hypot(row["plan_mm"], row["height_mm"]), places=12)
            self.assertEqual(row["height_mm"], 50)

    def test_contours_given_upside_down_are_swapped(self):
        low, high = SQUARE_TO_ROUND
        piece = transition(Contour(50, center=(0, 0), radius=20), Contour(0, SQUARE))
        self.assertEqual((piece.lower, piece.upper), (low, high))


class DevelopmentTests(unittest.TestCase):
    def test_every_fold_and_edge_on_paper_is_the_true_length(self):
        piece = transition(*SQUARE_TO_ROUND)
        folds = piece.flat.folds
        for (low, high), (a, b) in zip(piece.sequence[1:], folds):
            self.assertAlmostEqual(paper(a, b), distance(low, high), places=9)
        self.assertTrue(all(check["passed"] for check in piece.checks))
        self.assertLess(piece.checks[0]["residual_mm"], 1e-9)

    def test_the_lower_edge_unrolls_to_the_square_perimeter(self):
        piece = transition(*SQUARE_TO_ROUND)
        self.assertAlmostEqual(piece.flat.length, 240, places=9)

    def test_two_polygons_develop_exactly(self):
        piece = transition(Contour(0, SQUARE), Contour(40, ((-10, -10), (10, -10), (10, 10), (-10, 10))))
        self.assertAlmostEqual(piece.flat.length, 240, places=9)
        self.assertIn("розгортка точна", piece.flat.note)
        self.assertNotIn("Наближення", piece.flat.note)
        # A frustum of a regular pyramid: its trapezoids have the true slant edge.
        edge = sqrt(20 ** 2 + 20 ** 2 + 40 ** 2)
        self.assertTrue(any(isclose(row["true_mm"], edge) for row in piece.table))

    def test_coaxial_circles_give_the_frustum_of_a_cone(self):
        piece = transition(Contour(0, center=(0, 0), radius=30), Contour(40, center=(0, 0), radius=10))
        slant = sqrt(20 ** 2 + 40 ** 2)
        generators = [row["true_mm"] for row in piece.table
                      if row["ruling"].split("–")[0] == row["ruling"].split("–")[1].rstrip("′")]
        self.assertTrue(generators)
        for length in generators:
            self.assertAlmostEqual(length, slant, places=9)
        # The lower edge of a cone frustum lies on one circle about the developed apex.
        lows = [a for a, _ in piece.flat.folds]
        self.assertTrue(all(check["passed"] for check in piece.checks))
        self.assertGreater(len(lows), 12)

    def test_the_chord_approximation_is_stated_with_its_size(self):
        piece = transition(*SQUARE_TO_ROUND)
        drawn = 12 * 2 * 20 * sin(pi / 12)
        self.assertIn("12 хордами", piece.flat.note)
        self.assertIn(f"{drawn:.4g} мм", piece.flat.note)
        self.assertIn(f"{2 * pi * 20:.4g} мм", piece.flat.note)

    def test_an_offset_circle_still_develops_without_stretching(self):
        piece = transition(Contour(0, ((0, 0), (80, 0), (80, 50), (0, 50))),
                           Contour(60, center=(55, 30), radius=15))
        self.assertTrue(all(check["passed"] for check in piece.checks))

    def test_a_development_that_would_overlap_is_cut_into_pieces(self):
        # Found by a random search: one strip from the shortest ruling would cross itself.
        lower = Contour(0, ((-14.032772170417763, 1.4142256235510948), (-18.929780458870276, -8.30352066446311),
                            (-16.231406176041574, -11.430583636787112), (13.676130461811855, -10.627870804337206)))
        upper = Contour(1.1498789676718846, center=(-21.908142114358935, -20.370113485291963), radius=43.82631858495412)
        piece = transition(lower, upper)
        pieces = next(c for c in piece.checks if c["name"] == "development_simple")["pieces"]
        self.assertEqual(pieces, 2)
        self.assertTrue(all(check["passed"] for check in piece.checks))  # every side true, areas add up
        parts = piece.flat.outline[:pieces]
        self.assertTrue(all(simple(part) for part in parts))
        # Laid side by side, not over each other.
        self.assertLess(max(p.x for p in parts[0]), min(p.x for p in parts[1]))
        self.assertIn("2 частин", piece.flat.note)

    def test_a_self_overlapping_outline_is_detected(self):
        bowtie = (Point2(0, 0), Point2(1, 1), Point2(1, 0), Point2(0, 1))
        self.assertFalse(simple(bowtie))
        self.assertTrue(simple((Point2(0, 0), Point2(1, 0), Point2(1, 1), Point2(0, 1))))


class InclinedTests(unittest.TestCase):
    """Contours in parallel inclined planes: solved in the planes' own frame, drawn in the world."""
    A = radians(30)
    NORMAL = {"x": 0, "y": -sin(A), "z": cos(A)}

    def at(self, x, y, h=0):
        a = self.A
        return {"x": x, "y": y * cos(a) - h * sin(a), "z": y * sin(a) + h * cos(a)}

    def test_a_tilted_piece_develops_like_the_level_one(self):
        tilted = scene(bottom={"points": [self.at(*p) for p in SQUARE]}, top={"origin": self.at(0, 0, 50), "radius": 20},
                       normal=self.NORMAL)
        level = scene(bottom={"z": 0, "vertices": xy(SQUARE)}, top={"z": 50, "center": {"x": 0, "y": 0}, "radius": 20})
        lengths = sorted(round(row["true_mm"], 9) for row in tilted["scene"]["development"]["true_lengths"])
        self.assertEqual(lengths, sorted(round(row["true_mm"], 9)
                                         for row in level["scene"]["development"]["true_lengths"]))
        self.assertTrue(all(c["passed"] for c in tilted["checks"]))
        # The plan is no longer true size: the square's corners project with y shortened by cos 30°.
        top = next(v for v in tilted["scene"]["steps"][-1]["views"] if v["id"] == "top")
        square = {(round(p.x, 6), round(p.y, 6)) for s in top["strokes"] if s["role"] == "given" and not s.get("outline")
                  for p in s["points"] if abs(abs(p.x) - 30) < 1e-6}
        self.assertAlmostEqual(max(y for _, y in square) - min(y for _, y in square), 60 * cos(self.A), places=5)

    def test_planes_must_be_parallel_and_the_normal_given(self):
        crooked = [self.at(*p) for p in SQUARE]
        crooked[0] = {**crooked[0], "z": crooked[0]["z"] + 5}
        with self.assertRaises(HTTPException):
            scene(bottom={"points": crooked}, top={"origin": self.at(0, 0, 50), "radius": 20}, normal=self.NORMAL)
        with self.assertRaises(ValidationError):
            GEOMETRY.validate_python({"kind": "transition", "bottom": {"points": [self.at(*p) for p in SQUARE]},
                                      "top": {"origin": self.at(0, 0, 50), "radius": 20}})
        with self.assertRaises(ValidationError):
            GEOMETRY.validate_python({"kind": "transition", "bottom": {"z": 0, "vertices": xy(SQUARE)},
                                      "top": {"origin": self.at(0, 0, 50), "radius": 20}, "normal": self.NORMAL})


class RefusalTests(unittest.TestCase):
    def test_a_concave_contour_is_refused(self):
        notch = ((0, 0), (10, 0), (5, 2), (10, 10), (0, 10))
        with self.assertRaisesRegex(ValueError, "неопуклий"):
            transition(Contour(0, notch), Contour(10, center=(5, 5), radius=2))

    def test_collinear_vertices_are_refused(self):
        with self.assertRaisesRegex(ValueError, "одній прямій"):
            transition(Contour(0, ((0, 0), (5, 0), (10, 0), (10, 10), (0, 10))),
                       Contour(10, center=(5, 5), radius=2))

    def test_contours_in_one_plane_are_refused(self):
        with self.assertRaisesRegex(ValueError, "різних горизонтальних"):
            transition(Contour(0, SQUARE), Contour(0, center=(0, 0), radius=5))

    def test_a_contour_is_either_a_polygon_or_a_circle(self):
        for contour in ({"z": 0, "vertices": xy(SQUARE), "radius": 3},
                        {"z": 0, "center": {"x": 0, "y": 0}},
                        {"z": 0}):
            with self.subTest(contour=contour), self.assertRaises(ValidationError):
                GEOMETRY.validate_python({"kind": "transition", "bottom": contour,
                                          "top": {"z": 9, "center": {"x": 0, "y": 0}, "radius": 2}})

    def test_the_engine_answers_a_refusal_with_422(self):
        with self.assertRaises(HTTPException) as caught:
            scene(bottom={"z": 0, "vertices": xy(((0, 0), (10, 0), (5, 2), (10, 10), (0, 10)))},
                  top={"z": 10, "center": {"x": 5, "y": 5}, "radius": 2})
        self.assertEqual(caught.exception.status_code, 422)


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.result = scene(bottom={"z": 0, "vertices": xy(SQUARE)},
                            top={"z": 50, "center": {"x": 0, "y": 0}, "radius": 20})
        self.scene = self.result["scene"]

    def test_the_answer_carries_the_development_and_its_checks(self):
        final = self.scene["steps"][-1]
        self.assertEqual([view["id"] for view in final["views"]], ["front", "top", "right", "development"])
        self.assertEqual(self.scene["preferred_views"], ["front", "top", "right", "development"])
        self.assertEqual(self.scene["development"]["kind"], "transition")
        self.assertEqual({c["name"] for c in self.result["checks"]},
                         {"development_lengths", "development_area", "development_simple"})
        self.assertTrue(all(c["passed"] for c in self.result["checks"]))
        self.assertTrue(self.scene["development"]["true_lengths"])

    def test_outline_rulings_are_found_per_view(self):
        def outline(view_id):
            view = next(v for v in self.scene["steps"][-1]["views"] if v["id"] == view_id)
            return [s for s in view["strokes"] if s.get("outline")]
        # In plan the square encloses the circle, so no ruling bounds the surface there.
        self.assertEqual(outline("top"), [])
        front = outline("front")
        self.assertTrue(front)
        xs = sorted({round(p.x, 9) for stroke in front for p in stroke["points"]})
        self.assertEqual((xs[0], xs[-1]), (-30, 30))

    def test_rulings_behind_the_sheet_are_hidden_and_the_plan_shows_all(self):
        def rulings(view_id):
            view = next(v for v in self.scene["steps"][-1]["views"] if v["id"] == view_id)
            return [s for s in view["strokes"] if s["role"] == "construction"]
        front = rulings("front")
        # Seen from the front, the rulings of the back half lie behind the front half of the sheet.
        self.assertTrue([s for s in front if s.get("hidden")] and [s for s in front if not s.get("hidden")])
        # From above the outer side of every ruling faces the viewer: the hopper narrows upwards.
        self.assertFalse([s for s in rulings("top") if s.get("hidden")])

    def test_the_sheet_exports_with_the_development(self):
        sheet = export_sheet(self.scene, SheetOptions(format="A3", scale="1:2"))
        self.assertIn("<svg", sheet["svg"])
        self.assertIn("Розгортка", sheet["svg"])
        self.assertTrue(sheet["pdf"].startswith("JVBER"))

    def test_lesson_lists_each_true_length(self):
        paper_steps = self.scene["steps"][-1]["paper"]["instructions"]
        self.assertEqual(len(paper_steps), len(self.scene["development"]["true_lengths"]))
        self.assertTrue(all("натуральна довжина" in line for line in paper_steps))


if __name__ == "__main__":
    unittest.main()
