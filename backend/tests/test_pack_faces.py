"""A polyhedron given by its faces, loci about a line, and the thread of a tapped hole on a section."""
import unittest
from importlib.util import find_spec

import numpy as np
from pydantic import TypeAdapter

from app.body_tasks import choose
from app.nonconvex import Faced, Prismatic, section_planar
from app.polyhedra import Convex
from app.revolution import Cut, Solid, intersect
from app.surface_tasks import SurfaceSpec, solve_surface

SURFACES = TypeAdapter(SurfaceSpec)
CAD = find_spec("cadquery") is not None
STEP = [(0, 0), (50, 0), (50, 15), (20, 15), (20, 40), (0, 40)]


def xyz(x, y, z):
    return {"x": x, "y": y, "z": z}


def step_block():
    """An L-shaped block: the outline in the front plane, 30 mm deep along y, given face by face."""
    vertices = [(x, y, z) for y in (0, 30) for x, z in STEP]
    faces = [[0, 1, 2, 3, 4, 5], [11, 10, 9, 8, 7, 6]] + [[(i + 1) % 6, i, i + 6, (i + 1) % 6 + 6] for i in range(6)]
    return vertices, faces


class FacedTests(unittest.TestCase):
    def test_inside_counts_ray_crossings_and_excludes_the_surface(self):
        body = Faced(*step_block())
        inside = body.inside(np.array([[10, 15, 30], [35, 15, 30], [35, 15, 5], [50, 15, 5], [25, 15, 15]]))
        self.assertEqual(list(inside), [True, False, True, False, False])

    def test_open_or_inconsistent_surfaces_are_refused(self):
        vertices, faces = step_block()
        with self.assertRaisesRegex(ValueError, "не замкнена"):
            Faced(vertices, faces[:-1])
        with self.assertRaisesRegex(ValueError, "не замкнена"):
            Faced(vertices, [faces[0][::-1]] + faces[1:])
        bent = [list(p) for p in vertices]
        bent[4][1] = 3
        with self.assertRaisesRegex(ValueError, "одній площині"):
            Faced([tuple(p) for p in bent], faces)

    def test_section_matches_the_same_prism_given_by_its_base(self):
        faced = Faced(*step_block())
        prism = Prismatic([(x, 0, z) for x, z in STEP], (0, 30, 0))
        origin, normal = (0, 0, 25), (2, 0, 5)
        a = sorted(round(float(np.linalg.norm(b - c)), 9) for b, c in section_planar(faced, origin, normal))
        b = sorted(round(float(np.linalg.norm(p - q)), 9) for p, q in section_planar(prism, origin, normal))
        self.assertEqual(a, b)
        curves, _ = intersect(faced, Cut(np.array(origin, float), np.array(normal, float)))
        self.assertEqual(len(curves), 2)  # the plane leaves the step and passes through air into the upright

    def test_cylinder_through_the_step_gives_two_rims(self):
        body = Faced(*step_block())
        curves, (first, second) = intersect(body, Solid.cylinder((35, 15, -10), (35, 15, 60), 8))
        self.assertEqual(len(curves), 2)
        heights = sorted(round(float(np.mean([p[2] for p in c.points])), 6) for c in curves)
        self.assertEqual(heights, [0, 15])
        self.assertLess(max(first, second), 1e-9)

    def test_against_a_convex_polyhedron_face_by_face(self):
        box = Convex.prism([(10, 10, 5), (60, 10, 5), (60, 20, 5), (10, 20, 5)], (0, 0, 30))
        curves, residual = intersect(Faced(*step_block()), box)
        self.assertTrue(curves)
        self.assertLess(max(residual), 1e-9)

    def test_lesson_is_the_method_of_edges_and_hides_behind_the_block(self):
        body = {"kind": "polyhedron-faces", "vertices": [xyz(*p) for p in step_block()[0]], "faces": step_block()[1]}
        result = solve_surface(SURFACES.validate_python({"kind": "bodies", "first": body, "second": {
            "kind": "cylinder", "start": xyz(35, 15, -10), "end": xyz(35, 15, 60), "radius": 8}}))
        titles = [step["title"] for step in result["scene"]["steps"]]
        self.assertTrue(any("ребер багатогранника" in title for title in titles))
        block = Faced(*step_block())
        self.assertTrue(block.occludes(np.array([35, -5, 5.0]), np.array([0, 1, 0.0])))
        self.assertFalse(block.occludes(np.array([35, 40, 5.0]), np.array([0, 1, 0.0])))
        self.assertFalse(block.occludes(np.array([35, -5, 30.0]), np.array([0, 1, 0.0])))  # above the step: air
        self.assertIsNone(choose("auto", Faced(*step_block()), Solid.sphere((10, 15, 40), 8)))


class BoxLessonTests(unittest.TestCase):
    def test_auto_lesson_falls_back_when_the_curve_lies_in_the_family_planes(self):
        box = {"kind": "prism", "base": [xyz(0, 0, 0), xyz(50, 0, 0), xyz(50, 30, 0), xyz(0, 30, 0)],
               "offset": xyz(0, 0, 40)}
        result = solve_surface(SURFACES.validate_python({"kind": "bodies", "first": box, "second": {
            "kind": "cylinder", "start": xyz(35, 15, -10), "end": xyz(35, 15, 60), "radius": 8}}))
        self.assertFalse(any(check["kind"] == "auxiliary_agreement" for check in result["checks"]))


class LineLocusTests(unittest.TestCase):
    def test_sphere_points_at_a_distance_from_its_diameter_are_two_circles(self):
        result = solve_surface(SURFACES.validate_python({
            "kind": "surface-locus", "surface": {"kind": "sphere", "center": xyz(0, 0, 0), "radius": 20},
            "distance": 12, "line": [xyz(0, 0, 0), xyz(0, 0, 10)]}))
        check = next(c for c in result["checks"] if c["kind"] == "locus_distance")
        self.assertTrue(check["passed"])
        self.assertLess(check["max_gap_mm"], 1e-6)

    def test_line_needs_two_distinct_points_and_excludes_other_references(self):
        with self.assertRaisesRegex(ValueError, "однаковими"):
            solve_surface(SURFACES.validate_python({
                "kind": "surface-locus", "surface": {"kind": "sphere", "center": xyz(0, 0, 0), "radius": 20},
                "distance": 12, "line": [xyz(1, 1, 1), xyz(1, 1, 1)]}))
        with self.assertRaisesRegex(ValueError, "Задайте одне"):
            solve_surface(SURFACES.validate_python({
                "kind": "surface-locus", "surface": {"kind": "sphere", "center": xyz(0, 0, 0), "radius": 20},
                "distance": 12, "point": xyz(0, 0, 0), "line": [xyz(0, 0, 0), xyz(0, 0, 10)]}))


@unittest.skipUnless(CAD, "CadQuery є необов'язковим extra backend[cad].")
class SectionThreadTests(unittest.TestCase):
    def test_tapped_holes_show_their_thread_on_the_section(self):
        from app.cad_engine import screwed_demo, solve_cad
        notes = [n for n in solve_cad(screwed_demo())["scene"]["annotations"] if n.get("view") == "section"]
        ends = [n for n in notes if n["kind"] == "thread_end"]
        self.assertTrue(ends)
        lines = [n for n in notes if n["kind"] == "thread_line"]
        self.assertGreaterEqual(len(lines), 2 * len(ends))
