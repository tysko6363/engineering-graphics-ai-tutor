"""Cylinders and cones whose axis is x, y or a negative axis in round-section: solved in the body's own frame."""
import unittest

from pydantic import TypeAdapter, ValidationError

from app.geometry import FRONT, RIGHT, TOP, Plane, Point3, Vector3
from app.geometry_tasks import GeometryTask, geometry_result
from app.round_solids import FRAMES, RoundBody, outline, round_section


GEOMETRY = TypeAdapter(GeometryTask)


def geo(**spec):
    return geometry_result(GEOMETRY.validate_python(spec))


def extent(section, axis):
    values = [getattr(p, axis) for path in section.boundaries for p in path.points]
    return round(min(values), 9), round(max(values), 9)


class FrameTests(unittest.TestCase):
    def test_frames_are_rotations_and_round_trip_exactly(self):
        for axis, (e1, e2, e3) in FRAMES.items():
            with self.subTest(axis=axis):
                self.assertEqual(Vector3(*e1).cross(Vector3(*e2)), Vector3(*e3))
                body = RoundBody("cylinder", Point3(3, -4, 5), 2, 7, axis)
                p = Point3(1.25, 6.5, -2.75)
                self.assertEqual(body.to_world(body.to_local(p)), p)
                self.assertEqual(body.to_world(Point3(3, -4, 12)), body.origin.translated(body.direction.scaled(7)))

    def test_unknown_axis_is_refused(self):
        with self.assertRaisesRegex(ValueError, "-x, -y або -z"):
            RoundBody("cylinder", Point3(0, 0, 0), 1, 1, "xy")
        with self.assertRaises(ValidationError):
            GEOMETRY.validate_python({"kind": "round-section", "solid": "cylinder", "origin": {"x": 0, "y": 0, "z": 0},
                                      "radius": 1, "height": 1, "axis": "w"})


class SectionTests(unittest.TestCase):
    def test_horizontal_cylinder(self):
        body = RoundBody("cylinder", Point3(0, 0, 0), 10, 40, "y")
        across = round_section(body, Plane(Point3(0, 20, 0), Vector3(0, 1, 0)))
        self.assertEqual((across.kind, extent(across, "y"), extent(across, "z")), ("circle", (20, 20), (-10, 10)))
        along = round_section(body, Plane(Point3(0, 0, 5), Vector3(0, 0, 1)))
        # Half the chord at 5 from the axis is √(10² − 5²).
        self.assertEqual((along.kind, extent(along, "y"), extent(along, "x")), ("rectangle", (0, 40), (-8.660254038, 8.660254038)))
        oblique = round_section(body, Plane(Point3(0, 20, 0), Vector3(0, 1, 1)))
        self.assertEqual((oblique.kind, extent(oblique, "y")), ("ellipse", (10, 30)))

    def test_cone_pointing_down_x(self):
        cone = RoundBody("cone", Point3(0, 0, 0), 10, 30, "-x")
        section = round_section(cone, Plane(Point3(-15, 0, 0), Vector3(1, 0, 0)))
        self.assertEqual((section.kind, extent(section, "x"), extent(section, "y")), ("circle", (-15, -15), (-5, 5)))

    def test_outline_follows_the_axis(self):
        body = RoundBody("cylinder", Point3(0, 0, 0), 10, 40, "y")
        self.assertEqual(len(outline(body, FRONT).points), 128)  # along the axis: the circle
        for view in (TOP, RIGHT):
            with self.subTest(view=view):
                corners = outline(body, view).points
                self.assertEqual(len(corners), 4)
                self.assertEqual({round(p.y, 9) for p in corners}, {0, 40})


class TaskTests(unittest.TestCase):
    TASK = dict(kind="round-section", solid="cylinder", origin={"x": 0, "y": 0, "z": 20}, radius=15, height=60,
                axis="y", plane={"origin": {"x": 0, "y": 30, "z": 20}, "normal": {"x": 0, "y": 1, "z": 1}})

    def test_lesson_speaks_of_the_right_planes_in_world_coordinates(self):
        result = geo(**self.TASK)
        steps = result["scene"]["steps"]
        text = " ".join(steps[1]["paper"]["instructions"])
        self.assertIn("фронтальні", steps[1]["explanation"])
        # Plane y + z = 50: at y = 15 the trace is at z = 35, said as (x, z) on the front view.
        self.assertIn("На рівні y=15 мм", text)
        self.assertIn("(0, 35) мм у просторових координатах x, z", text)
        self.assertNotIn("На плані", text)
        self.assertIn("уздовж осі y", " ".join(steps[0]["paper"]["instructions"]))

    def test_hatch_and_development_work_on_a_horizontal_axis(self):
        result = geo(**self.TASK, hatch=True, development=True)
        views = [v["id"] for v in result["scene"]["steps"][-1]["views"]]
        self.assertIn("aux1", views)
        self.assertIn("development", views)
        self.assertTrue(all(c["passed"] for c in result["checks"] if c["name"].startswith("cut_line")))
        # The seam is said in world coordinates: the base centre moved by r along local x, which is world z.
        self.assertIn("основи (0; 0; 35)", str(result["scene"]))
        self.assertIn("з кінця осі y", str(result["scene"]))

    def test_development_does_not_depend_on_the_axis(self):
        # The same body and plane turned so the axis is vertical give the same flat pattern.
        turned = dict(self.TASK, axis="z", origin={"x": 0, "y": 0, "z": 0},
                      plane={"origin": {"x": 0, "y": 0, "z": 30}, "normal": {"x": 1, "y": 0, "z": 1}})
        flat = [geo(**task, development=True)["scene"]["steps"][-1] for task in (self.TASK, turned)]
        def development(frame):
            view = next(v for v in frame["views"] if v["id"] == "development")
            return sorted((round(p.x, 6), round(p.y, 6)) for s in view["strokes"] for p in s["points"])
        # The frame of axis y reads a point as (z, x, y) from the origin: the plane through (0, 30, 20) with normal
        # (0, 1, 1) becomes the plane through height 30 with normal (1, 0, 1) of a vertical cylinder at the origin.
        self.assertEqual(development(flat[0]), development(flat[1]))


if __name__ == "__main__":
    unittest.main()


class TangentTests(unittest.TestCase):
    BASE = dict(kind="tangent-plane", solid="cylinder", origin={"x": 0, "y": 0, "z": 20}, radius=15, height=60, axis="y")

    def test_point_by_one_projection_on_a_horizontal_cylinder(self):
        # x² + (z − 20)² = 15² at x = 9: z = 8 or 32; side=max takes 32. Normal (9, 0, 12)/15.
        result = geo(**self.BASE, point={"x": 9, "y": 30}, side="max")
        self.assertEqual(result["outputs"]["geometry"]["exact"][0], Point3(9, 30, 32))
        self.assertTrue(all(c["passed"] for c in result["checks"]))
        steps = result["scene"]["steps"]
        self.assertIn("0.6·x + 0.8·z = 31", steps[2]["explanation"])
        self.assertIn("фронталь f і твірну l", steps[2]["explanation"])
        self.assertIn("при y = 30 мм", steps[1]["explanation"])

    def test_messages_speak_the_world(self):
        for point, side, text in (({"x": 9, "z": 32}, None, "Задайте y"), ({"x": 9, "y": 30}, None, "z = 8 і 32"),
                                  ({"x": 20, "y": 30}, "max", "при x = 20")):
            with self.subTest(point=point):
                with self.assertRaisesRegex(Exception, text):
                    geo(**self.BASE, point=point, side=side)

    def test_side_follows_the_world_on_a_reversed_axis(self):
        # Axis −y reads world x as local −y: side=max must still give the larger world x.
        result = geo(**dict(self.BASE, axis="-y"), point={"y": -30, "z": 32}, side="max")
        self.assertEqual(result["outputs"]["geometry"]["exact"][0], Point3(9, -30, 32))

    def test_planes_through_a_point(self):
        cylinder = geo(kind="tangent-plane-condition", solid="cylinder", origin={"x": 0, "y": 0, "z": 0}, radius=10,
                       height=50, axis="x", condition="through-point", a={"x": 25, "y": 30, "z": 0})
        self.assertTrue(all(c["passed"] for c in cylinder["checks"]))
        for p in cylinder["outputs"]["geometry"]["exact"]:
            self.assertAlmostEqual(p.y ** 2 + p.z ** 2, 100, places=9)
            self.assertAlmostEqual(p.x, 25, places=12)
        cone = geo(kind="tangent-plane-condition", solid="cone", origin={"x": 0, "y": 0, "z": 0}, radius=10,
                   height=50, axis="x", condition="through-point", a={"x": 60, "y": 0, "z": 30})
        self.assertTrue(all(c["passed"] for c in cone["checks"]))
        self.assertIn("профільною прямою й твірною", cone["scene"]["steps"][2]["explanation"])


class BalloonTests(unittest.TestCase):
    def test_a_hidden_part_gets_its_position_where_it_is_seen(self):
        from importlib.util import find_spec
        if find_spec("cadquery") is None:
            self.skipTest("CadQuery є необов'язковим extra backend[cad].")
        from app.cad_engine import fit_demo, solve_cad
        notes = [n for n in solve_cad(fit_demo())["scene"]["annotations"] if n["kind"] == "balloon"]
        # The bush hides inside the housing on the front view: its position goes to the plan, on its own face.
        self.assertEqual([n["view"] for n in notes], ["front", "top"])
        x, y = notes[1]["at"]
        self.assertTrue(12.5 < (x * x + y * y) ** 0.5 < 20)


class ParallelToLineTests(unittest.TestCase):
    O = {"x": 0, "y": 0, "z": 0}

    def solve(self, solid, b, **extra):
        spec = dict(kind="tangent-plane-condition", solid=solid, origin=self.O, radius=30 if solid == "cone" else 10,
                    height=60 if solid == "cone" else 40, condition="parallel-to-line", a=extra.pop("a", self.O), b=b,
                    **extra)
        if solid == "sphere":
            spec.pop("height")
        return geo(**spec)

    def contacts(self, result):
        return [tuple(round(v, 6) for v in p) for p in result["outputs"]["geometry"]["exact"]]

    def test_cylinder_contacts_are_a_diameter_across_the_line(self):
        result = self.solve("cylinder", {"x": 1, "y": 1, "z": 1})
        self.assertTrue(all(c["passed"] for c in result["checks"]))
        self.assertEqual(self.contacts(result), [(-7.071068, 7.071068, 20), (7.071068, -7.071068, 20)])

    def test_cone_through_the_trace_of_the_parallel_through_the_apex(self):
        # S(0, 0, 60) + t(1, 0, −1) meets the base at Q(60, 0, 0); tangents from Q to R30 touch at 60°.
        result = self.solve("cone", {"x": 101, "y": 0, "z": -1}, a={"x": 100, "y": 0, "z": 0})
        self.assertTrue(all(c["passed"] for c in result["checks"]))
        self.assertEqual(self.contacts(result), [(15, 25.980762, 0), (15, -25.980762, 0)])
        # A line parallel to the base: the tangents to the base circle run along it.
        self.assertEqual(self.contacts(self.solve("cone", {"x": 0, "y": 1, "z": 0})), [(-30, 0, 0), (30, 0, 0)])

    def test_refusals_name_the_reason(self):
        with self.assertRaisesRegex(Exception, "проходить крізь конус"):
            self.solve("cone", {"x": 0.1, "y": 0, "z": -1})
        with self.assertRaisesRegex(Exception, "паралельна осі циліндра"):
            self.solve("cylinder", {"x": 0, "y": 0, "z": 5})
        with self.assertRaisesRegex(Exception, "сфери, паралельних прямій, безліч"):
            self.solve("sphere", {"x": 0, "y": 1, "z": 0})

    def test_turned_axis(self):
        result = self.solve("cylinder", {"x": 1, "y": 1, "z": 1}, axis="x")
        self.assertTrue(all(c["passed"] for c in result["checks"]))
        self.assertEqual(self.contacts(result), [(20, -7.071068, 7.071068), (20, 7.071068, -7.071068)])


class ConditionCompletenessTests(unittest.TestCase):
    O = {"x": 0, "y": 0, "z": 0}

    def solve(self, solid, condition, **extra):
        spec = dict(kind="tangent-plane-condition", solid=solid, origin=self.O, radius=30 if solid == "cone" else 10,
                    height=60 if solid == "cone" else 40, condition=condition, **extra)
        result = geo(**spec)
        self.assertTrue(all(c["passed"] for c in result["checks"]))
        return [tuple(round(v, 4) for v in p) for p in result["outputs"]["geometry"]["exact"]]

    def test_through_line(self):
        self.assertEqual(len(self.solve("cylinder", "through-line", a={"x": 30, "y": 0, "z": 0},
                                        b={"x": 30, "y": 0, "z": 10})), 2)          # parallel to the axis
        self.assertEqual(self.solve("cylinder", "through-line", a={"x": 10, "y": 0, "z": 0},
                                    b={"x": 10, "y": 1, "z": 1}), [(10, 0, 20)])    # the one plane at distance R
        self.assertEqual(len(self.solve("cone", "through-line", a={"x": 0, "y": 0, "z": 60},
                                        b={"x": 60, "y": 0, "z": 0})), 2)           # through the apex
        self.assertEqual(self.solve("cone", "through-line", a={"x": 30, "y": -5, "z": 0},
                                    b={"x": 30, "y": 5, "z": 0}), [(30, 0, 0)])     # tangent to the base
        with self.assertRaisesRegex(Exception, "на 12 мм, не на R = 10"):
            self.solve("cylinder", "through-line", a={"x": 12, "y": 0, "z": 0}, b={"x": 12, "y": 1, "z": 1})
        with self.assertRaisesRegex(Exception, "25 мм від центра"):
            self.solve("cone", "through-line", a={"x": 25, "y": -5, "z": 0}, b={"x": 25, "y": 5, "z": 0})

    def test_parallel_to_plane(self):
        plane = lambda n: {"origin": {"x": 100, "y": 0, "z": 0}, "normal": n}
        self.assertEqual(self.solve("cylinder", "parallel-to-plane", plane=plane({"x": 1, "y": 1, "z": 0})),
                         [(7.0711, 7.0711, 20), (-7.0711, -7.0711, 20)])
        # A generator from (30, 0, 0) to the apex (0, 0, 60) is across (2, 0, 1).
        self.assertEqual(self.solve("cone", "parallel-to-plane", plane=plane({"x": 2, "y": 0, "z": 1})), [(30, 0, 0)])
        with self.assertRaisesRegex(Exception, "задана площина — ні"):
            self.solve("cylinder", "parallel-to-plane", plane=plane({"x": 1, "y": 0, "z": 1}))
        self.assertEqual(self.solve("cylinder", "parallel-to-plane", plane=plane({"x": 1, "y": 0, "z": 0}), axis="y"),
                         [(10, 20, 0), (-10, 20, 0)])
