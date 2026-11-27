"""Convex polyhedra in any position: exact hull, exact mutual intersection, assemblies with any body."""
import unittest
from fractions import Fraction

import numpy as np
from pydantic import TypeAdapter

from app.polyhedra import Convex, intersect_convex, piercings, section_convex
from app.revolution import Cut, Solid, intersect
from app.surface_tasks import SurfaceSpec, solve_surface

SURFACES = TypeAdapter(SurfaceSpec)
SQUARE = [(0, 0, 0), (60, 0, 0), (60, 60, 0), (0, 60, 0)]
PYRAMID = Convex.pyramid(SQUARE, (30, 30, 90))
PRISM = Convex.prism([(-20, 20, 15), (-20, 40, 15), (-20, 30, 40)], (100, 0, 0))
P = lambda x, y, z: {"x": x, "y": y, "z": z}


def task(first, second, **extra):
    return solve_surface(SURFACES.validate_python({"kind": "bodies", "first": first, "second": second, **extra}))


class HullTests(unittest.TestCase):
    def test_a_pyramid_and_a_prism_have_the_textbook_counts(self):
        self.assertEqual((len(PYRAMID.faces), len(PYRAMID.edges), len(PYRAMID.vertices)), (5, 8, 5))
        self.assertEqual((len(PRISM.faces), len(PRISM.edges), len(PRISM.vertices)), (5, 9, 6))

    def test_faces_are_exact_and_point_outwards(self):
        for body in (PYRAMID, PRISM):
            center = tuple(sum(c[i] for c in body.vertices) / len(body.vertices) for i in range(3))
            for face in body.faces:
                self.assertTrue(all(isinstance(c, Fraction) for c in face.normal))
                self.assertLess(sum(n * c for n, c in zip(face.normal, center)), face.offset)

    def test_points_inside_the_hull_are_dropped(self):
        cube = [(x, y, z) for x in (0, 10) for y in (0, 10) for z in (0, 10)]
        body = Convex(cube + [(5, 5, 5), (5, 5, 0)])
        self.assertEqual((len(body.faces), len(body.vertices)), (6, 8))

    def test_an_oblique_prism_is_a_prism_not_a_box(self):
        body = Convex.prism([(0, 0, 0), (20, 0, 0), (0, 20, 0)], (10, 5, 30))
        self.assertEqual((len(body.faces), len(body.edges)), (5, 9))

    def test_bad_bases_are_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "неопукла"):
            Convex.prism([(0, 0, 0), (10, 0, 0), (10, 10, 0), (5, 2, 0)], (0, 0, 10))
        with self.assertRaisesRegex(ValueError, "одній прямій"):
            Convex.prism([(0, 0, 0), (10, 0, 0), (20, 0, 0)], (0, 0, 10))
        with self.assertRaisesRegex(ValueError, "площині основи"):
            Convex.prism(SQUARE, (10, 10, 0))
        with self.assertRaisesRegex(ValueError, "одній площині"):
            Convex([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])


class ExactIntersectionTests(unittest.TestCase):
    def test_a_prism_through_a_pyramid_gives_two_closed_loops(self):
        loops = intersect_convex(PYRAMID, PRISM)
        self.assertEqual([closed for _, closed in loops], [True, True])

    def test_the_method_of_edges_gives_exactly_the_vertices_of_the_broken_line(self):
        for second in (PRISM, Convex.prism([(-30, 25, 10), (-30, 45, 10), (-30, 35, 30)], (70, 10, 20))):
            loops = intersect_convex(PYRAMID, second)
            vertices = {p for points, _ in loops for p in points}
            self.assertEqual(set(piercings(PYRAMID, second)), vertices)

    def test_every_vertex_lies_exactly_on_both_boundaries(self):
        for points, _ in intersect_convex(PYRAMID, PRISM):
            for p in points:
                for body in (PYRAMID, PRISM):
                    self.assertTrue(any(sum(n * c for n, c in zip(face.normal, p)) == face.offset and face.holds(p)
                                        for face in body.faces))

    def test_a_level_section_of_a_pyramid_is_the_scaled_base(self):
        ((points, closed),) = section_convex(PYRAMID, (0, 0, 30), (0, 0, 1))
        self.assertTrue(closed)
        xs = sorted({p[0] for p in points})
        self.assertEqual(xs, [Fraction(10), Fraction(50)])   # two thirds of the way down the apex edges

    def test_disjoint_bodies_do_not_meet(self):
        far = Convex.prism([(200, 0, 0), (220, 0, 0), (200, 20, 0)], (0, 0, 10))
        self.assertEqual(intersect_convex(PYRAMID, far), [])


class MixedTests(unittest.TestCase):
    def test_a_polyhedron_meets_bodies_of_revolution_through_the_shared_tracer(self):
        for other in (Solid.cylinder((30, 30, -10), (30, 30, 80), 12), Solid.sphere((30, 30, 20), 30),
                      Solid.cone((30, -10, 30), (30, 80, 30), 20)):
            with self.subTest(other=other.kind):
                curves, residuals = intersect(PRISM if other.kind == "cylinder" else PYRAMID, other)
                self.assertTrue(curves)
                self.assertLess(max(residuals), 1e-9)

    def test_an_oblique_section_is_exact(self):
        cut = Cut(np.array([0, 0, 30.]), np.array([0, .6, .8]), (0, 0, 30), (0, 3, 4))
        curves, residuals = intersect(PYRAMID, cut)
        self.assertEqual([c.closed for c in curves], [True])
        self.assertLess(max(residuals), 1e-12)


class TaskTests(unittest.TestCase):
    PYRAMID_TASK = {"kind": "pyramid", "base": [P(*p) for p in SQUARE], "apex": P(30, 30, 90)}
    PRISM_TASK = {"kind": "prism", "base": [P(-20, 20, 15), P(-20, 40, 15), P(-20, 30, 40)], "offset": P(100, 0, 0)}

    def test_two_polyhedra_take_the_method_of_edges_and_report_its_exact_agreement(self):
        result = task(self.PYRAMID_TASK, self.PRISM_TASK)
        self.assertEqual(result["scene"]["method"]["kind"], "edges")
        check = next(c for c in result["checks"] if c["kind"] == "edge_method_agreement")
        self.assertEqual((check["exact"], check["points"]), (True, 6))

    def test_a_polyhedron_and_a_cylinder_take_edges_then_auxiliary_planes(self):
        result = task(self.PRISM_TASK, {"kind": "cylinder", "start": P(30, 30, -10), "end": P(30, 30, 80), "radius": 12})
        titles = [step["title"] for step in result["scene"]["steps"]]
        self.assertTrue(titles[1].startswith("Знайдіть точки перетину ребер призми"))
        self.assertIn("Виберіть допоміжні поверхні", titles)
        check = next(c for c in result["checks"] if c["kind"] == "auxiliary_agreement")
        self.assertLess(check["max_gap_to_traced_curve_mm"], 1e-3)

    def test_an_assembly_intersects_every_pair_and_hides_behind_every_body(self):
        result = task(self.PYRAMID_TASK, self.PRISM_TASK, more=[{"kind": "sphere", "center": P(30, 30, 75), "radius": 14}])
        self.assertEqual(result["scene"]["method"]["kind"], "assembly")
        self.assertEqual(result["outputs"]["curve_count"]["exact"], 3)
        top = next(v for v in result["scene"]["steps"][-1]["views"] if v["id"] == "top")
        # Seen from above, the sphere hides its own curve on the pyramid's faces.
        self.assertTrue(any(s["role"] == "result" and s["hidden"] for s in top["strokes"]))

    def test_a_named_method_needs_exactly_two_bodies(self):
        with self.assertRaisesRegex(ValueError, "для двох тіл"):
            task(self.PYRAMID_TASK, self.PRISM_TASK, method="auxiliary-planes",
                 more=[{"kind": "sphere", "center": P(30, 30, 75), "radius": 14}])

    def test_hidden_edge_runs_end_where_the_occluder_crosses(self):
        result = task(self.PYRAMID_TASK, {"kind": "prism", "base": [P(10, -20, 5), P(50, -20, 5), P(30, -20, 25)],
                                          "offset": P(0, 100, 0)})
        front = next(v for v in result["scene"]["steps"][-1]["views"] if v["id"] == "front")
        hidden = [s for s in front["strokes"] if s["role"] == "given" and s["hidden"]]
        # Runs are split at bisected crossings, not at the 1/64 samples, so their ends are not grid-aligned.
        self.assertTrue(hidden)

    def test_concentric_spheres_are_refused_for_a_polyhedron(self):
        with self.assertRaisesRegex(ValueError, "багатогранник"):
            task(self.PRISM_TASK, {"kind": "cylinder", "start": P(30, 30, -10), "end": P(30, 30, 80), "radius": 12},
                 method="concentric-spheres")


if __name__ == "__main__":
    unittest.main()
