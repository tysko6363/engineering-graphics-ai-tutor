"""Changing the projection planes must produce true lengths and true sizes, not just a new view."""
import unittest
from math import gcd, hypot, sqrt

import httpx
from pydantic import TypeAdapter

from app.drawing_sheet import VIEWS, SheetOptions, build_sheet, goal_views, pair
from app.geometry import (
    FRONT, RIGHT, TOP, Point3, Vector3, align_axes, area_vector, coplanar, replace_plane, sight)
from app.geometry_tasks import GeometryTask, geometry_result
from app.main import app

GEOMETRY = TypeAdapter(GeometryTask)
A, B = Point3(0, 0, 0), Point3(6, 4, 8)
# The frontal projection of AB runs along (6, 0, 8); an axis parallel to it makes the new plane
# parallel to AB, which is the whole point of the true-length construction.
TRUE_LENGTH_AXIS = Vector3(6, 0, 8)
# A triangle in a general-position plane with normal (-1, -1, 2).
TRIANGLE = (Point3(0, 0, 0), Point3(6, 0, 3), Point3(0, 4, 2))
FIRST_AXIS = Vector3(1, 0, -2)       # makes that plane projecting on Π₄
SECOND_AXIS = Vector3(1, -5, -2)     # lies in Π₄ and in the plane, so Π₅ ends up parallel to it
# Two faces of a 120° dihedral: both legs are perpendicular to the edge (6, 6, 6), and C is
# pushed along the edge so that the plain angle CAD is a different number.
EDGE = (Point3(0, 0, 0), Point3(6, 6, 6))
LEFT, RIGHT_POINT = Point3(16, -4, 6), Point3(0, 10, -10)


def flat(view, point):
    at = view.project(point)
    return at.x, at.y


def scene(**extra):
    return geometry_result(GEOMETRY.validate_python(
        {"kind": "segment", "a": {"x": 0, "y": 0, "z": 0},
         "b": {"x": 6, "y": 4, "z": 8}, **extra}))["scene"]


def area(points):
    closed = [*points, points[0]]
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(closed, closed[1:]))) / 2


def coordinates(point):
    return {"x": point.x, "y": point.y, "z": point.z}


def solved(**task):
    return geometry_result(GEOMETRY.validate_python(task))


def figure_task(vertices=TRIANGLE, **extra):
    return {"kind": "plane-figure", "vertices": [coordinates(point) for point in vertices], **extra}


def dihedral_task(edge=EDGE, left=LEFT, right=RIGHT_POINT, **extra):
    return {"kind": "dihedral", "a": coordinates(edge[0]), "b": coordinates(edge[1]),
            "c": coordinates(left), "d": coordinates(right), **extra}


def refusal(**task):
    """The Ukrainian reason the engine gives, so a test can require it names the violated rule."""
    try:
        solved(**task)
    except Exception as error:
        return str(getattr(error, "detail", error))
    raise AssertionError("рушій мусив відмовити")


def views_of(scene):
    return [view["id"] for view in scene["steps"][-1]["views"]]


class ReplacementRuleTests(unittest.TestCase):
    def test_replacing_the_plan_from_the_elevation_reproduces_the_standard_plan(self):
        self.assertEqual(replace_plane(FRONT, Vector3(-1, 0, 0)), TOP)

    def test_the_new_basis_stays_orthonormal(self):
        view = replace_plane(FRONT, TRUE_LENGTH_AXIS)
        self.assertAlmostEqual(view.right.dot(view.right), 1, places=12)
        self.assertAlmostEqual(view.down.dot(view.down), 1, places=12)
        self.assertAlmostEqual(view.right.dot(view.down), 0, places=12)

    def test_the_preserved_direction_is_the_retained_line_of_sight(self):
        self.assertEqual(replace_plane(FRONT, TRUE_LENGTH_AXIS).down, sight(FRONT))
        self.assertEqual(replace_plane(TOP, Vector3(0, -1, 0)).down, sight(TOP))

    def test_an_axis_outside_the_retained_plane_is_refused(self):
        with self.assertRaisesRegex(ValueError, "мусить лежати в площині"):
            replace_plane(FRONT, Vector3(0, 1, 0))
        with self.assertRaisesRegex(ValueError, "мусить лежати в площині"):
            replace_plane(TOP, Vector3(0, 0, 1))

    def test_a_zero_axis_is_refused(self):
        with self.assertRaisesRegex(ValueError, "нульовим"):
            replace_plane(FRONT, Vector3(0, 0, 0))

    def test_a_nearly_valid_axis_is_still_refused(self):
        with self.assertRaises(ValueError):
            replace_plane(FRONT, Vector3(6, 1e-3, 8))


class TrueLengthTests(unittest.TestCase):
    def test_the_new_plane_is_parallel_to_the_segment(self):
        view = replace_plane(FRONT, TRUE_LENGTH_AXIS)
        direction = Vector3(*(b - a for a, b in zip(A, B)))
        self.assertAlmostEqual(sight(view).dot(direction), 0, places=12)

    def test_the_auxiliary_view_shows_the_exact_true_length(self):
        view = replace_plane(FRONT, TRUE_LENGTH_AXIS)
        drawn = hypot(*(q - p for p, q in zip(flat(view, A), flat(view, B))))
        self.assertAlmostEqual(drawn, sqrt(116), places=12)

    def test_the_frontal_view_is_shorter_so_the_construction_is_doing_work(self):
        shortened = hypot(*(q - p for p, q in zip(flat(FRONT, A), flat(FRONT, B))))
        self.assertLess(shortened, sqrt(116))

    def test_the_scene_carries_the_true_length_in_the_auxiliary_view(self):
        final = scene(transforms=[{"base": "front", "axis": {"x": 6, "y": 0, "z": 8}}])["steps"][-1]
        marks = {m["label"]: pair(m["at"]) for v in final["views"] if v["id"] == "aux1" for m in v["marks"]}
        self.assertEqual(sorted(marks), ["A", "B"])
        self.assertAlmostEqual(hypot(*(q - p for p, q in zip(marks["A"], marks["B"]))),
                               sqrt(116), places=9)


class DoubleReplacementTests(unittest.TestCase):
    def setUp(self):
        self.first = replace_plane(FRONT, FIRST_AXIS)
        self.second = replace_plane(self.first, SECOND_AXIS)

    def test_the_first_replacement_makes_the_plane_project_as_a_line(self):
        projected = [flat(self.first, point) for point in TRIANGLE]
        self.assertAlmostEqual(area(projected), 0, places=9)

    def test_the_second_replacement_is_parallel_to_the_plane(self):
        normal = Vector3(-1, -1, 2)
        direction = sight(self.second)
        self.assertAlmostEqual(abs(direction.dot(normal)) / (normal.dot(normal) ** .5), 1, places=12)

    def test_the_second_replacement_shows_the_exact_true_size(self):
        projected = [flat(self.second, point) for point in TRIANGLE]
        self.assertAlmostEqual(area(projected), 6 * sqrt(6), places=9)

    def test_the_original_views_shrink_the_figure(self):
        for view in (FRONT, TOP):
            self.assertLess(area([flat(view, point) for point in TRIANGLE]), 6 * sqrt(6))


class SceneTests(unittest.TestCase):
    def test_a_task_without_transforms_keeps_three_views_and_no_notes(self):
        plain = scene()
        self.assertEqual([v["id"] for v in plain["steps"][-1]["views"]], ["front", "top", "right"])
        self.assertNotIn("transforms", plain)

    def test_one_replacement_adds_aux1_and_explains_it(self):
        data = scene(transforms=[{"base": "front", "axis": {"x": 6, "y": 0, "z": 8}}])
        self.assertEqual([v["id"] for v in data["steps"][-1]["views"]],
                         ["front", "top", "right", "aux1"])
        (note,) = data["transforms"]
        self.assertEqual((note["view"], note["plane"], note["axis_label"]), ("aux1", "Π₄", "x₂₄"))
        self.assertIn("глибину y", note["instruction"])

    def test_two_replacements_number_the_planes_and_axes_in_order(self):
        data = scene(transforms=[{"base": "front", "axis": {"x": 6, "y": 0, "z": 8}},
                                 {"base": "aux1", "axis": {"x": 0, "y": 1, "z": 0}}])
        self.assertEqual([v["id"] for v in data["steps"][-1]["views"]],
                         ["front", "top", "right", "aux1", "aux2"])
        self.assertEqual([n["axis_label"] for n in data["transforms"]], ["x₂₄", "x₄₅"])
        self.assertEqual([n["plane"] for n in data["transforms"]], ["Π₄", "Π₅"])

    def test_keeping_the_plan_names_the_height_as_the_preserved_distance(self):
        data = scene(transforms=[{"base": "top", "axis": {"x": 1, "y": 1, "z": 0}}])
        self.assertIn("висоту z", data["transforms"][0]["instruction"])
        self.assertEqual(data["transforms"][0]["axis_label"], "x₁₄")

    def test_every_frame_carries_the_auxiliary_view(self):
        data = scene(transforms=[{"base": "front", "axis": {"x": 6, "y": 0, "z": 8}}])
        for frame in data["steps"]:
            self.assertIn("aux1", [v["id"] for v in frame["views"]])

    def test_a_replacement_from_a_plane_that_does_not_exist_yet_is_refused(self):
        with self.assertRaises(Exception) as caught:
            scene(transforms=[{"base": "aux1", "axis": {"x": 1, "y": 0, "z": 0}}])
        self.assertIn("ще не побудовано", str(getattr(caught.exception, "detail", caught.exception)))


class SheetTests(unittest.TestCase):
    def test_the_auxiliary_planes_have_their_own_cells_and_subscripts(self):
        self.assertEqual((VIEWS["aux1"].subscript, VIEWS["aux2"].subscript), ("₄", "₅"))
        self.assertNotEqual((VIEWS["aux1"].column, VIEWS["aux1"].row),
                            (VIEWS["aux2"].column, VIEWS["aux2"].row))

    def test_the_auxiliary_view_is_drawn_on_the_sheet(self):
        data = scene(transforms=[{"base": "front", "axis": {"x": 6, "y": 0, "z": 8}}])
        drawing = build_sheet(data, SheetOptions(format="A3", scale="1:1",
                                                 views=["front", "top", "right", "aux1"]))
        self.assertEqual({line.view for line in drawing.lines if line.view},
                         {"front", "top", "right", "aux1"})
        self.assertIn("Додаткова проєкція Π₄", [label.text for label in drawing.labels])

    def test_the_second_auxiliary_plane_cannot_share_the_sheet_with_the_plan(self):
        data = scene(transforms=[{"base": "front", "axis": {"x": 6, "y": 0, "z": 8}},
                                 {"base": "aux1", "axis": {"x": 0, "y": 1, "z": 0}}])
        with self.assertRaisesRegex(ValueError, "те саме місце"):
            build_sheet(data, SheetOptions(format="A3", scale="1:1", views=["front", "top", "aux2"]))
        allowed = build_sheet(data, SheetOptions(format="A3", scale="1:1",
                                                 views=["front", "aux1", "aux2"]))
        self.assertEqual({line.view for line in allowed.lines if line.view},
                         {"front", "aux1", "aux2"})

    def test_adding_a_transform_leaves_the_classic_layout_untouched(self):
        reference = build_sheet(scene(), SheetOptions(format="A3", scale="1:1"))
        data = scene(transforms=[{"base": "front", "axis": {"x": 6, "y": 0, "z": 8}}])
        actual = build_sheet(data, SheetOptions(format="A3", scale="1:1",
                                                views=["front", "top", "right"]))
        self.assertEqual([(line.view, line.points) for line in actual.lines if line.view],
                         [(line.view, line.points) for line in reference.lines if line.view])


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_api_builds_and_refuses_replacements(self):
        body = {"kind": "segment", "a": {"x": 0, "y": 0, "z": 0}, "b": {"x": 6, "y": 4, "z": 8}}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            ok = await client.post("/api/geometry/solve", json={
                **body, "transforms": [{"base": "front", "axis": {"x": 6, "y": 0, "z": 8}}]})
            self.assertEqual(ok.status_code, 200, ok.text)
            self.assertEqual(ok.json()["transforms"][0]["axis_label"], "x₂₄")
            bad = await client.post("/api/geometry/solve", json={
                **body, "transforms": [{"base": "front", "axis": {"x": 0, "y": 1, "z": 0}}]})
            self.assertEqual(bad.status_code, 422)
            self.assertIn("мусить лежати в площині", bad.json()["detail"])
            too_many = await client.post("/api/geometry/solve", json={
                **body, "transforms": [{"base": "front", "axis": {"x": 1, "y": 0, "z": 0}}] * 3})
            self.assertEqual(too_many.status_code, 422)


def parallel(first, second):
    return not any(Vector3(*map(float, first)).cross(Vector3(*map(float, second))))


class AutomaticAxisTests(unittest.TestCase):
    def test_the_derived_axes_are_the_hand_picked_ones_of_the_double_replacement(self):
        (first, _), (second, _) = align_axes(FRONT, area_vector(TRIANGLE), "parallel")
        self.assertTrue(parallel(first, FIRST_AXIS))
        self.assertTrue(parallel(second, SECOND_AXIS))

    def test_the_true_length_axis_is_parallel_to_the_projection_of_the_segment(self):
        ((axis, relation),) = align_axes(FRONT, A.to(B), "perpendicular")
        self.assertTrue(parallel(axis, TRUE_LENGTH_AXIS))
        self.assertEqual(relation, "perpendicular")

    def test_every_retained_view_yields_the_same_true_length(self):
        for view in (FRONT, TOP, RIGHT):
            with self.subTest(view=view):
                ((axis, _),) = align_axes(view, A.to(B), "perpendicular")
                new = replace_plane(view, axis)
                self.assertAlmostEqual(hypot(*(q - p for p, q in zip(flat(new, A), flat(new, B)))),
                                       sqrt(116), places=12)

    def test_a_projecting_line_ends_as_a_single_point(self):
        (first, _), (second, _) = align_axes(FRONT, A.to(B), "parallel")
        final = replace_plane(replace_plane(FRONT, first), second)
        self.assertAlmostEqual(hypot(*(q - p for p, q in zip(flat(final, A), flat(final, B)))), 0,
                               places=12)

    def test_a_retained_view_that_already_shows_it_needs_no_replacement(self):
        level = (Point3(0, 0, 5), Point3(10, 0, 5), Point3(10, 6, 5))
        self.assertEqual(align_axes(TOP, area_vector(level), "parallel"), ())
        self.assertEqual(len(align_axes(FRONT, area_vector(level), "parallel")), 1)
        self.assertEqual(align_axes(FRONT, Vector3(6, 0, 8), "perpendicular"), ())

    def test_a_projecting_plane_needs_a_single_replacement(self):
        upright = (Point3(0, 0, 0), Point3(6, 6, 0), Point3(6, 6, 10))
        ((axis, _),) = align_axes(TOP, area_vector(upright), "parallel")
        new = replace_plane(TOP, axis)
        self.assertAlmostEqual(area([flat(new, point) for point in upright]), 30 * sqrt(2), places=9)

    def test_a_line_along_the_line_of_sight_is_refused_for_true_length(self):
        with self.assertRaisesRegex(ValueError, "вироджується в точку"):
            align_axes(FRONT, Vector3(0, 3, 0), "perpendicular")

    def test_derived_axes_are_irreducible_whole_directions(self):
        for axis, _ in align_axes(FRONT, Vector3(-60, -40, 120), "parallel"):
            self.assertTrue(all(isinstance(c, int) for c in axis))
            self.assertEqual(gcd(*axis), 1)


class PlaneFigureTests(unittest.TestCase):
    def test_the_area_vector_is_exact_and_detects_coplanarity(self):
        normal = area_vector(TRIANGLE)
        self.assertEqual(tuple(normal), (-12, -12, 24))
        self.assertTrue(coplanar(TRIANGLE, normal))
        self.assertTrue(coplanar((*TRIANGLE, Point3(1, 1, 1)), normal))   # −1 − 1 + 2 = 0
        self.assertFalse(coplanar((*TRIANGLE, Point3(1, 1, 0)), normal))

    def test_the_true_size_on_pi5_is_exactly_6_sqrt_6(self):
        result = solved(**figure_task(objective={"goal": "true-size"}))
        data = result["scene"]
        self.assertEqual(views_of(data)[-2:], ["aux1", "aux2"])
        self.assertEqual((data["objective"]["replacements"], data["objective"]["view"]), (2, "aux2"))
        self.assertAlmostEqual(data["figure"]["area"], 6 * sqrt(6), places=12)
        (check,) = result["checks"]
        self.assertEqual((check["kind"], check["view"], check["passed"]), ("true_size_figure", "aux2", True))
        self.assertAlmostEqual(check["measured_area_mm2"], 6 * sqrt(6), places=9)

    def test_the_drawn_sides_on_pi5_equal_the_spatial_sides(self):
        data = solved(**figure_task(objective={"goal": "true-size"}))["scene"]
        marks = {m["label"]: pair(m["at"]) for v in data["steps"][-1]["views"] if v["id"] == "aux2"
                 for m in v["marks"]}
        for (first, p), (second, q) in zip(zip("ABC", TRIANGLE), zip("BCA", TRIANGLE[1:] + TRIANGLE[:1])):
            with self.subTest(side=first + second):
                self.assertAlmostEqual(hypot(*(b - a for a, b in zip(marks[first], marks[second]))),
                                       hypot(*p.to(q)), places=9)

    def test_without_an_objective_the_figure_is_measured_but_not_claimed_on_paper(self):
        result = solved(**figure_task())
        self.assertEqual(views_of(result["scene"]), ["front", "top", "right"])
        self.assertIsNone(result["scene"]["figure"]["view"])
        self.assertEqual(result["checks"], [])
        self.assertIn("true-size", result["scene"]["steps"][-1]["explanation"])

    def test_the_level_line_is_named_for_the_retained_view(self):
        for base, title in (("front", "фронталь"), ("top", "горизонталь")):
            with self.subTest(base=base):
                data = solved(**figure_task(objective={"goal": "true-size", "base": base}))["scene"]
                self.assertIn(title, data["steps"][1]["title"])
                self.assertTrue(all("reason" in note for note in data["transforms"]))

    def test_a_level_figure_takes_one_replacement_and_names_the_plan(self):
        level = (Point3(0, 0, 5), Point3(10, 0, 5), Point3(10, 6, 5))
        data = solved(**figure_task(level, objective={"goal": "true-size"}))["scene"]
        self.assertEqual(data["objective"]["replacements"], 1)
        self.assertEqual(data["figure"]["natural_views"], ["top"])
        self.assertAlmostEqual(data["figure"]["area"], 30, places=12)

    def test_invalid_figures_are_refused_by_name(self):
        cases = {"в одній площині": (*TRIANGLE, Point3(1, 1, 0)),
                 "на одній прямій": (Point3(0, 0, 0), Point3(1, 1, 1), Point3(2, 2, 2)),
                 "різними": (Point3(0, 0, 0), Point3(1, 0, 0), Point3(0, 0, 0))}
        for reason, vertices in cases.items():
            with self.subTest(reason=reason):
                self.assertIn(reason, refusal(**figure_task(vertices)))

    def test_an_inclined_section_gets_its_true_size(self):
        result = solved(kind="section", solid="prism", base={"x": 0, "y": 0, "z": 0}, width=60,
                        depth=40, height=50, objective={"goal": "true-size"},
                        plane={"origin": {"x": 0, "y": 0, "z": 20}, "normal": {"x": 0, "y": 1, "z": 2}})
        self.assertAlmostEqual(result["scene"]["figure"]["area"], 60 * sqrt(2000), places=9)
        self.assertTrue(result["checks"][0]["passed"])

    def test_a_sphere_section_is_shown_but_its_polyline_area_is_not_claimed(self):
        result = solved(kind="round-section", solid="sphere", origin={"x": 0, "y": 0, "z": 0},
                        radius=10, objective={"goal": "true-size"},
                        plane={"origin": {"x": 0, "y": 0, "z": 3}, "normal": {"x": 1, "y": 1, "z": 2}})
        self.assertIn("aux2", views_of(result["scene"]))
        self.assertNotIn("figure", result["scene"])

    def test_a_cylinder_section_gets_its_true_size_view_with_elliptic_outlines(self):
        result = solved(kind="round-section", solid="cylinder", origin={"x": 0, "y": 0, "z": 0},
                        radius=10, height=40, objective={"goal": "true-size"},
                        plane={"origin": {"x": 0, "y": 0, "z": 20}, "normal": {"x": 1, "y": 1, "z": 2}})
        final = next(v for v in result["scene"]["steps"][-1]["views"] if v["id"] == "aux2")
        self.assertTrue(any(s.get("hidden") for s in final["strokes"] if s["role"] == "given"))
        self.assertNotIn("figure", result["scene"])   # a curved contour's polygon area is not claimed


class DihedralTests(unittest.TestCase):
    def test_the_dihedral_is_the_linear_angle_not_the_angle_between_the_points(self):
        result = solved(**dihedral_task(objective={"goal": "projecting-line"}))
        angle = result["scene"]["angle"]
        self.assertAlmostEqual(angle["degrees"], 120, places=9)
        ac, ad = EDGE[0].to(LEFT), EDGE[0].to(RIGHT_POINT)
        plain = ac.dot(ad) / (hypot(*ac) * hypot(*ad))
        self.assertGreater(abs(plain + .5), .05)

    def test_on_pi5_the_edge_is_a_point_and_the_drawn_angle_is_true(self):
        result = solved(**dihedral_task(objective={"goal": "projecting-line"}))
        self.assertEqual(result["scene"]["angle"]["view"], "aux2")
        (check,) = result["checks"]
        self.assertEqual(check["kind"], "true_size_angle")
        self.assertAlmostEqual(check["measured_degrees"], 120, places=9)

    def test_a_level_edge_takes_one_replacement(self):
        result = solved(**dihedral_task((Point3(0, 0, 0), Point3(10, 0, 0)), Point3(0, 0, 5),
                                        Point3(0, 5, 0), objective={"goal": "projecting-line"}))
        self.assertEqual(result["scene"]["objective"]["replacements"], 1)
        self.assertAlmostEqual(result["checks"][0]["measured_degrees"], 90, places=9)

    def test_degenerate_dihedrals_are_refused(self):
        self.assertIn("одній площині", refusal(**dihedral_task(right=Point3(-10, 10, 0))))
        self.assertIn("на спільному ребрі", refusal(**dihedral_task(left=Point3(3, 3, 3))))

    def test_a_figure_goal_for_a_dihedral_points_at_the_edge(self):
        self.assertIn("projecting-line", refusal(**dihedral_task(objective={"goal": "true-size"})))


class ObjectivePlumbingTests(unittest.TestCase):
    def test_given_and_derived_axes_cannot_be_mixed(self):
        message = refusal(kind="segment", a=coordinates(A), b=coordinates(B),
                          objective={"goal": "true-length"},
                          transforms=[{"base": "front", "axis": {"x": 6, "y": 0, "z": 8}}])
        self.assertIn("Виберіть одне", message)

    def test_goals_need_a_line_or_a_plane_of_the_task(self):
        self.assertIn("заданої прямої", refusal(kind="point", a=coordinates(A),
                                                 objective={"goal": "true-length"}))
        self.assertIn("заданої площини", refusal(kind="segment", a=coordinates(A), b=coordinates(B),
                                                  objective={"goal": "true-size"}))

    def test_an_already_true_view_reports_an_empty_chain(self):
        data = solved(kind="segment", a=coordinates(A), b={"x": 6, "y": 0, "z": 8},
                      objective={"goal": "true-length"})["scene"]
        self.assertEqual((data["objective"]["replacements"], data["objective"]["view"]), (0, "front"))
        self.assertNotIn("transforms", data)

    def test_the_sheet_keeps_every_free_standard_view_beside_the_new_planes(self):
        self.assertEqual(goal_views({"base": "front", "replacements": 2}, []),
                         ["front", "right", "aux1", "aux2"])
        self.assertEqual(goal_views({"base": "top", "replacements": 1}, []),
                         ["top", "front", "right", "aux1"])
        data = solved(**figure_task(objective={"goal": "true-size"}))["scene"]
        drawing = build_sheet(data, SheetOptions(format="A3", scale="1:1",
                                                 views=goal_views(data["objective"], [])))
        self.assertEqual({line.view for line in drawing.lines if line.view},
                         {"front", "right", "aux1", "aux2"})


if __name__ == "__main__":
    unittest.main()
