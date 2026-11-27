"""The registry must stay honest: supported entries run, unsupported ones name a real gap."""
import unittest
from fractions import Fraction
from importlib.util import find_spec

import httpx

from pydantic import TypeAdapter

from app.cad_engine import (CadSpec, angled_demo, annotated_demo, assembly_demo, demo as cad_demo, finished_demo, solve_cad,
                             fastened_demo, fit_demo, keyway_demo, spline_demo, involute_spline_demo, screwed_demo, standard_demo, toleranced_demo)
from app.construction import run
from app.construction_examples import EXAMPLES
from app.corrections import CORRECTIONS, review_graph
from app.coverage import PLANNED, REGISTRY, SECTIONS, missing, present, report
from app.drawing_sheet import SheetOptions
from app.cad_engine import CadSpec as Spec, bearing_demo as bearing_unit, crosswise_demo, joints_demo, pinned_demo


def simplified_demo():
    spec = screwed_demo().model_dump()
    for feature in spec["features"]:
        if feature["op"] == "fastener":
            feature["simplified"] = True
    return CadSpec.model_validate(spec)
from app.drawing_sheet_api import export_sheet
from app.geometry_tasks import GeometryTask, geometry_result
from app.goal_examples import EXAMPLES as GOAL_EXAMPLES
from app.goal_planner import solve as solve_goals
from app.main import app
from app.surface_tasks import SurfaceSpec, control_task, solve_surface, sphere_control

GEOMETRY = TypeAdapter(GeometryTask)
SURFACES = TypeAdapter(SurfaceSpec)

PLANE = {"origin": {"x": 0, "y": 0, "z": 4}, "normal": {"x": 0, "y": 0, "z": 1}}
BASE = {"x": 0, "y": 0, "z": 0}
SQUARE = [{"x": 0, "y": 0, "z": 0}, {"x": 6, "y": 0, "z": 0}, {"x": 6, "y": 4, "z": 0}, {"x": 0, "y": 4, "z": 0}]
U_SHAPE = [{"x": x, "y": y, "z": 0} for x, y in
           ((0, 0), (5, 0), (5, 5), (4, 5), (4, 1), (1, 1), (1, 5), (0, 5))]
TORUS = {"kind": "torus", "center": BASE, "axis": {"x": 0, "y": 0, "z": 1}, "major": 40, "minor": 15}
PLANE_TILTED = {"origin": {"x": 0, "y": 0, "z": 5}, "normal": {"x": 1, "y": 0, "z": 2}}
SQUARE_XY = [{"x": p["x"], "y": p["y"]} for p in SQUARE]
# A triangle in a general-position plane: no standard view shows its true size.
TRIANGLE = [{"x": 0, "y": 0, "z": 0}, {"x": 6, "y": 0, "z": 3}, {"x": 0, "y": 4, "z": 2}]


def geo(**spec):
    return geometry_result(GEOMETRY.validate_python(spec))


def round_task(solid, **extra):
    # A sphere is defined by centre and radius alone; a height would be rejected.
    height = {} if solid == "sphere" else {"height": 10}
    return geo(kind="round-section", solid=solid, origin=BASE, radius=5, **height, **extra)


PYRAMID = {"kind": "pyramid", "apex": {"x": 30, "y": 30, "z": 90},
           "base": [BASE, {"x": 60, "y": 0, "z": 0}, {"x": 60, "y": 60, "z": 0}, {"x": 0, "y": 60, "z": 0}]}
PRISM = {"kind": "prism", "offset": {"x": 100, "y": 0, "z": 0},
         "base": [{"x": -20, "y": 20, "z": 15}, {"x": -20, "y": 40, "z": 15}, {"x": -20, "y": 30, "z": 40}]}


def body_task(first, second):
    return SURFACES.validate_python({"kind": "bodies", "first": first, "second": second})


def turned(p):
    """Exact rotation by (3/5, 4/5) about z and (12/13, 5/13) about x: halves stay exact in floats."""
    x, y, z = (Fraction(c) for c in p)
    x, y = x * Fraction(3, 5) - y * Fraction(4, 5), x * Fraction(4, 5) + y * Fraction(3, 5)
    y, z = y * Fraction(12, 13) - z * Fraction(5, 13), y * Fraction(5, 13) + z * Fraction(12, 13)
    return {"x": float(x), "y": float(y), "z": float(z + 60)}


def sheet_probe():
    scene = geo(kind="segment", a=BASE, b={"x": 30, "y": 20, "z": 10})["scene"]
    return export_sheet(scene, SheetOptions(format="A3", scale="1:1"))


def correction_probe():
    review, _, _ = review_graph(EXAMPLES["sphere-section-chord"][1],
                                CORRECTIONS.validate_python([{"kind": "assert_value", "target": "D", "value": "8"}]))
    assert review.status == "confirmed", review.status
    return {"outputs": {"verdict": review.status}}


# A probe runs the real engine for a registered task type. "supported" means this passes.
PROBES = {
    "point": lambda: geo(kind="point", a={"x": 10, "y": 20, "z": 30}),
    "segment": lambda: geo(kind="segment", a=BASE, b={"x": 30, "y": 20, "z": 10}),
    "line-plane": lambda: geo(kind="line-plane", a=BASE, b={"x": 30, "y": 20, "z": 10}, plane=PLANE),
    "round-projection": lambda: round_task("cylinder", operation="projection"),
    "round-section": lambda: round_task("sphere", operation="section", plane=PLANE),
    "cone-section": lambda: round_task("cone", operation="section", plane=PLANE),
    "cylinder-section": lambda: round_task("cylinder", operation="section", plane=PLANE),
    "poly-projection": lambda: geo(kind="poly-section", vertices=SQUARE, height=8, operation="projection"),
    "pyramid-projection": lambda: geo(kind="poly-section", vertices=SQUARE, operation="projection",
                                      apex={"x": 3, "y": 2, "z": 9}),
    "prism-section": lambda: geo(kind="section", solid="prism", base=BASE, width=6, depth=4,
                                 height=8, plane=PLANE),
    "pyramid-section": lambda: geo(kind="section", solid="pyramid", base=BASE, width=6, depth=4,
                                   height=8, plane=PLANE),
    "concave-section": lambda: geo(kind="poly-section", vertices=U_SHAPE, height=2,
                                   plane={"origin": {"x": 0, "y": 3, "z": 0},
                                          "normal": {"x": 0, "y": 1, "z": 0}}),
    "cylinders": lambda: solve_surface(control_task()),
    "sphere-cylinder": lambda: solve_surface(sphere_control()),
    "plan-graph": lambda: run(EXAMPLES["sphere-section-chord"][1]),
    "goal-problem": lambda: solve_goals(GOAL_EXAMPLES["nearest-line-of-planes"][1])["result"],
    "skew-lines-distance": lambda: solve_goals(GOAL_EXAMPLES["skew-lines-distance"][1])["result"],
    "parallel-planes-distance": lambda: solve_goals(GOAL_EXAMPLES["parallel-planes-distance"][1])["result"],
    "line-plane-angle": lambda: solve_goals(GOAL_EXAMPLES["line-plane-angle"][1])["result"],
    "parallel-lines-distance": lambda: solve_goals(GOAL_EXAMPLES["parallel-lines-distance"][1])["result"],
    "line-plane-distance": lambda: solve_goals(GOAL_EXAMPLES["line-plane-distance"][1])["result"],
    "line-line-angle": lambda: solve_goals(GOAL_EXAMPLES["line-line-angle"][1])["result"],
    "plane-plane-angle": lambda: solve_goals(GOAL_EXAMPLES["plane-plane-angle"][1])["result"],
    "line-projection": lambda: solve_goals(GOAL_EXAMPLES["line-projection"][1])["result"],
    "isometric": lambda: geo(kind="poly-section", vertices=SQUARE, height=8, operation="projection",
                             axonometry="isometric"),
    "hatching": lambda: geo(kind="poly-section", vertices=SQUARE, height=8, hatch=True,
                            plane={"origin": {"x": 0, "y": 0, "z": 4},
                                   "normal": {"x": 0, "y": 0, "z": 1}}),
    "hatching-holes": lambda: geo(kind="poly-section", vertices=U_SHAPE, height=4, hatch=True,
                                  plane={"origin": {"x": 0, "y": 0, "z": 2},
                                         "normal": {"x": 0, "y": 0, "z": 1}}),
    "prism-development": lambda: geo(kind="poly-section", vertices=SQUARE, height=8,
                                     operation="projection", development=True),
    "pyramid-development": lambda: geo(kind="poly-section", vertices=SQUARE, operation="projection",
                                       apex={"x": 3, "y": 2, "z": 9}, development=True),
    "cylinder-development": lambda: round_task("cylinder", operation="projection", development=True),
    "cone-development": lambda: round_task("cone", operation="projection", development=True),
    "tangent-plane": lambda: geo(kind="tangent-plane", solid="sphere", origin=BASE, radius=5,
                                 point={"x": 3, "z": 0}, side="min"),
    "truncated-development": lambda: round_task("cylinder", plane=PLANE_TILTED, development=True),
    "transition-development": lambda: geo(kind="transition", bottom={"z": 0, "vertices": SQUARE_XY},
                                          top={"z": 8, "center": {"x": 3, "y": 2}, "radius": 1.5}),
    "plane-change": lambda: geo(kind="segment", a=BASE, b={"x": 6, "y": 4, "z": 8},
                                transforms=[{"base": "front", "axis": {"x": 6, "y": 0, "z": 8}}]),
    "double-plane-change": lambda: geo(
        kind="segment", a=BASE, b={"x": 6, "y": 4, "z": 8},
        transforms=[{"base": "front", "axis": {"x": 6, "y": 0, "z": 8}},
                    {"base": "aux1", "axis": {"x": 0, "y": 1, "z": 0}}]),
    "auto-true-length": lambda: geo(kind="segment", a=BASE, b={"x": 6, "y": 4, "z": 8},
                                    objective={"goal": "true-length"}),
    "figure-true-size": lambda: geo(kind="plane-figure", vertices=TRIANGLE,
                                    objective={"goal": "true-size"}),
    "section-true-size": lambda: geo(kind="section", solid="prism", base=BASE, width=6, depth=4,
                                     height=8, objective={"goal": "true-size"},
                                     plane={"origin": {"x": 0, "y": 0, "z": 2},
                                            "normal": {"x": 0, "y": 1, "z": 2}}),
    "dihedral-angle": lambda: geo(kind="dihedral", a=BASE, b={"x": 6, "y": 4, "z": 2},
                                  c={"x": 1, "y": 5, "z": 0}, d={"x": 2, "y": 0, "z": 5},
                                  objective={"goal": "projecting-line"}),
    "cone-cylinder": lambda: solve_surface(body_task(
        {"kind": "cone", "base": BASE, "apex": {"x": 0, "y": 0, "z": 120}, "radius": 50},
        {"kind": "cylinder", "start": {"x": -80, "y": 0, "z": 40}, "end": {"x": 80, "y": 0, "z": 40}, "radius": 15})),
    "cone-cone": lambda: solve_surface(body_task(
        {"kind": "cone", "base": BASE, "apex": {"x": 0, "y": 0, "z": 100}, "radius": 40},
        {"kind": "cone", "base": {"x": -70, "y": 10, "z": 40}, "apex": {"x": 60, "y": 10, "z": 50}, "radius": 25})),
    "oblique-cylinders": lambda: solve_surface(body_task(
        {"kind": "cylinder", "start": BASE, "end": {"x": 10, "y": 20, "z": 90}, "radius": 25},
        {"kind": "cylinder", "start": {"x": -60, "y": 0, "z": 40}, "end": {"x": 60, "y": 30, "z": 30}, "radius": 12})),
    "torus-section": lambda: solve_surface(body_task(
        TORUS, {"kind": "plane", "origin": BASE, "normal": {"x": 0, "y": 1, "z": 2}})),
    "torus-cylinder": lambda: solve_surface(body_task(
        TORUS, {"kind": "cylinder", "start": {"x": -60, "y": 0, "z": 0}, "end": {"x": 60, "y": 0, "z": 0},
                "radius": 10})),
    "tilted-section": lambda: solve_surface(body_task(
        {"kind": "cylinder", "start": BASE, "end": {"x": 30, "y": 0, "z": 80}, "radius": 20},
        {"kind": "plane", "origin": {"x": 0, "y": 0, "z": 40}, "normal": {"x": 0, "y": 0, "z": 1}})),
    "planes-lesson": lambda: solve_surface(SURFACES.validate_python({
        "kind": "bodies", "method": "auxiliary-planes",
        "first": {"kind": "cone", "base": BASE, "apex": {"x": 0, "y": 0, "z": 120}, "radius": 50},
        "second": {"kind": "cylinder", "start": {"x": -80, "y": 0, "z": 40}, "end": {"x": 80, "y": 0, "z": 40},
                   "radius": 15}})),
    "spheres-lesson": lambda: solve_surface(SURFACES.validate_python({
        "kind": "bodies", "method": "concentric-spheres",
        "first": {"kind": "cone", "base": BASE, "apex": {"x": 0, "y": 0, "z": 100}, "radius": 40},
        "second": {"kind": "cylinder", "start": {"x": -60, "y": 0, "z": 10}, "end": {"x": 60, "y": 0, "z": 70},
                   "radius": 12}})),
    "polyhedron-hull": lambda: solve_surface(body_task(
        {"kind": "polyhedron", "vertices": [BASE, {"x": 40, "y": 0, "z": 5}, {"x": 10, "y": 30, "z": 0},
                                            {"x": 15, "y": 10, "z": 35}]},
        {"kind": "plane", "origin": {"x": 0, "y": 0, "z": 10}, "normal": {"x": 0, "y": 1, "z": 3}})),
    "pyramid-cut": lambda: solve_surface(body_task(
        {"kind": "pyramid", "base": [BASE, {"x": 60, "y": 0, "z": 0}, {"x": 60, "y": 60, "z": 0},
                                     {"x": 0, "y": 60, "z": 0}], "apex": {"x": 50, "y": 40, "z": 90}},
        {"kind": "plane", "origin": {"x": 0, "y": 0, "z": 30}, "normal": {"x": 0, "y": 3, "z": 4}})),
    "prism-pyramid": lambda: solve_surface(body_task(PYRAMID, PRISM)),
    "prism-cylinder": lambda: solve_surface(body_task(
        PRISM, {"kind": "cylinder", "start": {"x": 30, "y": 30, "z": -10}, "end": {"x": 30, "y": 30, "z": 80},
                "radius": 12})),
    "assembly": lambda: solve_surface(SURFACES.validate_python({
        "kind": "bodies", "first": PYRAMID, "second": PRISM,
        "more": [{"kind": "sphere", "center": {"x": 30, "y": 30, "z": 75}, "radius": 14}]})),
    "line-traces": lambda: geo(kind="line-traces", a={"x": 10, "y": 20, "z": 30}, b={"x": 40, "y": -10, "z": 5}),
    "plane-traces": lambda: geo(kind="plane-traces", plane={"origin": {"x": 60, "y": 0, "z": 0},
                                                            "normal": {"x": 2, "y": 3, "z": 4}}),
    "rotation": lambda: geo(kind="rotation", method="about-projecting-line", vertices=[BASE, {"x": 6, "y": 4, "z": 8}]),
    "plane-parallel": lambda: geo(kind="rotation", method="plane-parallel", vertices=TRIANGLE),
    "into-level-plane": lambda: geo(kind="rotation", method="into-level-plane", vertices=TRIANGLE),
    "sphere-gores": lambda: round_task("sphere", operation="projection", development=True, approximate=True),
    "dimetric": lambda: round_task("cylinder", operation="projection", axonometry="dimetric"),
    "inclined-hatching": lambda: geo(kind="poly-section", vertices=SQUARE, height=8, hatch=True, plane=PLANE_TILTED),
    "dxf": lambda: export_sheet(geo(kind="segment", a=BASE, b={"x": 30, "y": 20, "z": 10})["scene"],
                                SheetOptions(format="A3", scale="1:1", dxf=True)),
    "isometric-cylinder": lambda: round_task("cylinder", operation="projection", axonometry="isometric"),
    "sheet": sheet_probe,
    "cone-sheet": lambda: export_sheet(
        geo(kind="round-section", solid="cone", origin=BASE, radius=45, height=120,
            operation="projection")["scene"], SheetOptions(format="A3", scale="1:2")),
    "correction": correction_probe,
    "cad": lambda: solve_cad(cad_demo()),
    "annotated-part": lambda: solve_cad(annotated_demo()),
    "angled-part": lambda: solve_cad(angled_demo()),
    "toleranced-part": lambda: solve_cad(toleranced_demo()),
    "finished-part": lambda: solve_cad(finished_demo()),
    "cad-assembly": lambda: solve_cad(assembly_demo()),
    "assembly-section": lambda: solve_cad(CadSpec.model_validate({**assembly_demo().model_dump(), "section_y": 0})),
    "unequal-chamfer": lambda: solve_cad(CadSpec.model_validate({**finished_demo().model_dump(), "features": [
        *finished_demo().model_dump()["features"][:2], {**finished_demo().model_dump()["features"][2], "size2": 5}]})),
    "composite-tolerance": lambda: solve_cad(CadSpec.model_validate({**toleranced_demo().model_dump(), "annotations": [
        *toleranced_demo().model_dump()["annotations"][:2],
        {"kind": "datum", "label": "C", "at": {"x": -30, "y": 0, "z": 4}},
        {"kind": "form-tolerance", "characteristic": "position", "value": 0.1, "at": {"x": 24.5, "y": -12, "z": 4},
         "datums": ["A", "C"], "modifier": "M", "view": "top"}]})),
    "revolved-bodies": lambda: solve_surface(body_task(
        {"kind": "revolution", "base": BASE, "axis": {"x": 0, "y": 0, "z": 1},
         "profile": [[0, 0], [20, 0], [10, 30], [25, 60], [0, 60]]},
        {"kind": "plane", "origin": {"x": 5, "y": 0, "z": 0}, "normal": {"x": 1, "y": 0, "z": 0.6}})),
    "standard-parts": lambda: solve_cad(standard_demo()),
    "fasteners": lambda: solve_cad(fastened_demo()),
    "screws": lambda: solve_cad(screwed_demo()),
    "fastener-sections": lambda: solve_cad(screwed_demo()),
    "fastener-simplified": lambda: solve_cad(simplified_demo()),
    "bearings": lambda: solve_cad(bearing_unit()),
    "crosswise": lambda: solve_cad(crosswise_demo()),
    "pins": lambda: solve_cad(pinned_demo()),
    "joints": lambda: solve_cad(joints_demo()),
    "item": lambda: solve_cad(Spec.model_validate({"features": [
        {"id": "bolt", "op": "fastener", "kind": "bolt", "size": 16, "length": 55, "chamfered": True,
         "base": {"x": 0, "y": 0, "z": 0}}], "output": "bolt", "annotations": [{"kind": "item", "item": "bolt"}]})),
    "torus-cone-spheres": lambda: solve_surface(body_task(
        TORUS, {"kind": "cone", "base": {"x": -70, "y": 0, "z": -35}, "apex": {"x": 25, "y": 0, "z": 25},
                "radius": 14})),
    "broken-section": lambda: solve_cad(CadSpec.model_validate({"features": [
        {"id": "disk", "op": "extrude", "profile": {"kind": "circle", "center": [0, 0], "radius": 40}, "height": 12, "z": 0},
        {"id": "c", "op": "extrude", "profile": {"kind": "circle", "center": [0, 0], "radius": 10}, "height": 12, "z": 0},
        {"id": "h", "op": "extrude", "profile": {"kind": "circle", "center": [20, 20], "radius": 5}, "height": 12, "z": 0},
        {"id": "b1", "op": "cut", "left": "disk", "right": "c"},
        {"id": "part", "op": "cut", "left": "b1", "right": "h"}],
        "output": "part", "section_broken": {"y": 0, "x_at": 0, "angle": 45}})),
    "stepped-section": lambda: solve_cad(CadSpec.model_validate({"features": [
        {"id": "plate", "op": "extrude", "profile": {"kind": "polygon", "vertices": [[0, 0], [80, 0], [80, 40], [0, 40]]},
         "height": 20, "z": 0},
        {"id": "h1", "op": "extrude", "profile": {"kind": "circle", "center": [20, 12], "radius": 5}, "height": 20, "z": 0},
        {"id": "h2", "op": "extrude", "profile": {"kind": "circle", "center": [60, 28], "radius": 7}, "height": 20, "z": 0},
        {"id": "a", "op": "cut", "left": "plate", "right": "h1"},
        {"id": "part", "op": "cut", "left": "a", "right": "h2"}],
        "output": "part", "section_steps": [{"y": 12, "x_to": 40}, {"y": 28}]})),
    "face-contact": lambda: solve_surface(body_task(
        {"kind": "prism", "base": [BASE, {"x": 40, "y": 0, "z": 0}, {"x": 40, "y": 30, "z": 0}, {"x": 0, "y": 30, "z": 0}],
         "offset": {"x": 0, "y": 0, "z": 20}},
        {"kind": "prism", "base": [{"x": 10, "y": 5, "z": 20}, {"x": 30, "y": 5, "z": 20}, {"x": 30, "y": 25, "z": 20},
                                   {"x": 10, "y": 25, "z": 20}], "offset": {"x": 0, "y": 0, "z": 15}})),
    "line-locus": lambda: solve_surface(SURFACES.validate_python({
        "kind": "surface-locus", "surface": {"kind": "sphere", "center": BASE, "radius": 20}, "distance": 12,
        "line": [BASE, {"x": 0, "y": 0, "z": 10}]})),
    "faced-polyhedron": lambda: solve_surface(body_task(
        {"kind": "polyhedron-faces",
         "vertices": [{"x": x, "y": y, "z": z} for y in (0, 30) for x, z in
                      ((0, 0), (50, 0), (50, 15), (20, 15), (20, 40), (0, 40))],
         "faces": [[0, 1, 2, 3, 4, 5], [11, 10, 9, 8, 7, 6]] + [[(i + 1) % 6, i, i + 6, (i + 1) % 6 + 6] for i in range(6)]},
        {"kind": "cylinder", "start": {"x": 35, "y": 15, "z": -10}, "end": {"x": 35, "y": 15, "z": 60}, "radius": 8})),
    "keyway": lambda: solve_cad(keyway_demo()),
    "spline": lambda: solve_cad(spline_demo()),
    "involute-spline": lambda: solve_cad(involute_spline_demo()),
    "fit": lambda: solve_cad(fit_demo()),
    "round-axis": lambda: geo(kind="round-section", solid="cone", origin=BASE, radius=10, height=30, axis="-x",
                              plane={"origin": {"x": -15, "y": 0, "z": 0}, "normal": {"x": 1, "y": 0, "z": 1}},
                              hatch=True, development=True),
    "surface-locus": lambda: solve_surface(SURFACES.validate_python({
        "kind": "surface-locus", "surface": {"kind": "cylinder", "start": BASE, "end": {"x": 0, "y": 0, "z": 60},
                                             "radius": 20}, "distance": 25, "point": {"x": 30, "y": 0, "z": 30}})),
    # A cube with a pyramidal dent, turned by exact Pythagorean rotations so the faces stay exactly planar.
    "tilted-faced": lambda: (solve_surface(body_task(
        {"kind": "nonconvex-prism", "base": [BASE, {"x": 40, "y": 0, "z": 0}, {"x": 40, "y": 0, "z": 10},
                                             {"x": 10, "y": 0, "z": 10}, {"x": 10, "y": 0, "z": 40}, {"x": 0, "y": 0, "z": 40}],
         "offset": {"x": 5, "y": 30, "z": 3}},
        {"kind": "plane", "origin": {"x": 0, "y": 15, "z": 0}, "normal": {"x": 0, "y": 1, "z": 0.3}})), solve_surface(body_task(
        {"kind": "polyhedron-faces",
         "vertices": [turned(p) for p in ((0, 0, 0), (65, 0, 0), (65, 65, 0), (0, 65, 0), (0, 0, 65), (65, 0, 65),
                                         (65, 65, 65), (0, 65, 65), (32.5, 32.5, 32.5))],
         "faces": [[3, 2, 1, 0], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7],
                   [4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8]]},
        {"kind": "cylinder", "start": turned((32.5, 20, -20)), "end": turned((32.5, 20, 90)), "radius": 8})))[1],
    "common-zone": lambda: solve_cad(CadSpec.model_validate({**annotated_demo().model_dump(), "annotations": [
        {"kind": "position", "features": ["tapL", "tapR"], "axis": "x", "chain": True, "exact": True},
        {"kind": "form-tolerance", "characteristic": "flatness", "value": 0.03, "at": {"x": -20, "y": 0, "z": 8},
         "common": [{"x": 0, "y": 9, "z": 26}]}]})),
    "revolved-spheres": lambda: solve_surface(body_task(
        {"kind": "revolution", "base": BASE, "axis": {"x": 0, "y": 0, "z": 1},
         "profile": [[0, 0], [20, 0], [10, 30], [25, 60], [0, 60]]},
        {"kind": "cone", "base": {"x": -40, "y": 0, "z": 10}, "apex": {"x": 40, "y": 0, "z": 50}, "radius": 10})),
    "sphere-locus": lambda: geo(kind="sphere-locus", center={"x": 0, "y": 0, "z": 0}, radius=5, distance=5,
                                point={"x": 0, "y": 0, "z": 8}),
    "projected-tolerance": lambda: solve_cad(CadSpec.model_validate({**toleranced_demo().model_dump(), "annotations": [
        *toleranced_demo().model_dump()["annotations"][:2],
        {"kind": "datum", "label": "C", "at": {"x": -30, "y": 0, "z": 4}},
        {"kind": "form-tolerance", "characteristic": "position", "value": 0.1, "at": {"x": 24.5, "y": -12, "z": 4},
         "datums": ["A", "C"], "modifier": "P", "projected": 10, "view": "top"}]})),
    "revolved-lesson": lambda: solve_surface(body_task(
        {"kind": "revolution", "base": BASE, "axis": {"x": 0, "y": 0, "z": 1},
         "profile": [[0, 0], [20, 0], [10, 30], [25, 60], [0, 60]]},
        {"kind": "sphere", "center": {"x": 15, "y": 0, "z": 30}, "radius": 14})),
    "equidistant": lambda: geo(kind="equidistant-point", mode="circumcentre", a=BASE, b={"x": 6, "y": 0, "z": 0},
                               c={"x": 0, "y": 8, "z": 0}),
    "constrained-plane": lambda: geo(kind="constrained-plane", a={"x": 10, "y": 10, "z": 10}, conditions=[
        {"kind": "contains-line", "p": BASE, "q": {"x": 0, "y": 0, "z": 5}}]),
    "oblique-tilted": lambda: solve_surface(body_task(
        {"kind": "oblique-cylinder", "base": BASE, "top": {"x": 30, "y": 10, "z": 50}, "radius": 15,
         "normal": {"x": 1, "y": 0, "z": 1}},
        {"kind": "plane", "origin": {"x": 20, "y": 5, "z": 25}, "normal": {"x": 1, "y": 0, "z": 1}})),
    "constrained-line": lambda: geo(kind="constrained-line", a={"x": 10, "y": 10, "z": 10}, conditions=[
        {"kind": "parallel-plane", "normal": {"x": 0, "y": 0, "z": 1}},
        {"kind": "meets-line", "p": {"x": 40, "y": 0, "z": 0}, "q": {"x": 40, "y": 40, "z": 40}}]),
    "oblique-section": lambda: solve_surface(body_task(
        {"kind": "oblique-cylinder", "base": BASE, "top": {"x": -30, "y": 0, "z": 60}, "radius": 20},
        {"kind": "plane", "origin": {"x": 0, "y": 0, "z": 30}, "normal": {"x": 0.4, "y": 0, "z": 1}})),
    "tangent-condition": lambda: geo(kind="tangent-plane-condition", solid="cone", origin=BASE, radius=30,
                                     height=60, condition="through-point", a={"x": 50, "y": 20, "z": 20}),
    "revolution-section": lambda: geo(kind="revolution-section", profile=[[0, 0], [20, 0], [10, 30], [25, 60], [0, 60]],
                                      plane={"origin": {"x": 5, "y": 0, "z": 0}, "normal": {"x": 1, "y": 0, "z": 0.6}}),
}
CAD_PROBES = {"cad", "annotated-part", "angled-part", "toleranced-part", "finished-part", "cad-assembly",
              "assembly-section", "unequal-chamfer", "composite-tolerance", "standard-parts", "projected-tolerance",
              "fasteners", "common-zone", "screws", "keyway", "spline", "involute-spline", "fit", "fastener-sections", "fastener-simplified", "bearings", "crosswise", "pins", "joints", "item", "stepped-section", "broken-section"}


class RegistryIntegrityTests(unittest.TestCase):
    def test_identifiers_sections_and_statuses_are_well_formed(self):
        ids = [item.id for item in REGISTRY]
        self.assertEqual(len(set(ids)), len(ids))
        for item in REGISTRY:
            with self.subTest(task_type=item.id):
                self.assertIn(item.section, SECTIONS)
                self.assertTrue(item.title.strip())
                self.assertTrue(item.requires)

    def test_no_capability_is_both_present_and_planned(self):
        self.assertEqual(present() & set(PLANNED), set())

    def test_every_required_capability_is_either_present_or_planned(self):
        known = present() | set(PLANNED)
        for item in REGISTRY:
            for token in item.requires:
                with self.subTest(task_type=item.id, capability=token):
                    self.assertIn(token, known, "невідомий токен спроможності: ймовірна описка")

    def test_supported_and_partial_entries_require_only_existing_capabilities(self):
        capabilities = present()
        for item in REGISTRY:
            if item.status in ("supported", "partial"):
                with self.subTest(task_type=item.id):
                    self.assertEqual([t for t in item.requires if t not in capabilities], [])
                    self.assertTrue(item.route, "маршрут обов'язковий для доступного типу задачі")

    def test_unsupported_entries_name_a_missing_capability_and_claim_no_route(self):
        for item in REGISTRY:
            if item.status == "unsupported":
                with self.subTest(task_type=item.id):
                    self.assertTrue([t for t in item.requires if t in PLANNED],
                                    "непідтриманий тип має назвати відсутню спроможність")
                    self.assertEqual((item.route, item.probe), ("", ""))

    def test_partial_entries_state_their_limit(self):
        for item in REGISTRY:
            if item.status == "partial":
                with self.subTest(task_type=item.id):
                    self.assertGreater(len(item.limits), 30)

    def test_every_runnable_entry_has_a_declared_probe(self):
        for item in REGISTRY:
            if item.status == "supported" or (item.status == "partial" and item.probe):
                with self.subTest(task_type=item.id):
                    self.assertIn(item.probe, PROBES)

    def test_no_probe_is_declared_without_a_task_type(self):
        declared = {item.probe for item in REGISTRY if item.probe}
        self.assertEqual(set(PROBES) - declared, set())


class ProvenSupportTests(unittest.TestCase):
    def test_each_supported_task_type_actually_runs_through_the_engine(self):
        for item in REGISTRY:
            if not item.probe:
                continue
            with self.subTest(task_type=item.id, probe=item.probe):
                if item.probe in CAD_PROBES and find_spec("cadquery") is None:
                    self.skipTest("CadQuery є необов'язковим extra backend[cad].")
                result = PROBES[item.probe]()
                if item.probe in ("sheet", "cone-sheet", "dxf"):
                    self.assertIn("<svg", result["svg"])
                    self.assertTrue(result["pdf"].startswith("JVBER"))
                    if item.probe == "dxf":
                        self.assertIn("AC1009", result["dxf"])
                else:
                    self.assertIn("outputs", result)
                    self.assertTrue(result.get("scene", {"steps": [1]})["steps"])


class ReportTests(unittest.TestCase):
    def test_totals_match_the_registry_and_sections_partition_it(self):
        summary = report()
        self.assertEqual(summary["totals"]["total"], len(REGISTRY))
        self.assertEqual(sum(summary["totals"][s] for s in ("supported", "partial", "unsupported")),
                         len(REGISTRY))
        self.assertEqual(sum(section["total"] for section in summary["sections"]), len(REGISTRY))
        self.assertEqual([section["section"] for section in summary["sections"]], list(SECTIONS))
        self.assertIn("не означає частку курсу", summary["note"])

    def test_missing_capabilities_are_ranked_and_traceable_to_task_types(self):
        ranked = missing()
        # Empty once every registered type has a route: then nothing is blocked either.
        self.assertEqual(bool(ranked), any(item.status == "unsupported" for item in REGISTRY))
        self.assertEqual([entry["blocks"] for entry in ranked],
                         sorted((entry["blocks"] for entry in ranked), reverse=True))
        blocked = {item.id for item in REGISTRY if item.status == "unsupported"}
        for entry in ranked:
            with self.subTest(capability=entry["capability"]):
                self.assertEqual(entry["blocks"], len(entry["task_types"]))
                self.assertTrue(set(entry["task_types"]) <= blocked)
                self.assertTrue(entry["description"].strip())
        self.assertEqual(blocked, {id for entry in ranked for id in entry["task_types"]})

    def test_each_section_has_at_least_one_registered_task_type(self):
        counts = {section["section"]: section["total"] for section in report()["sections"]}
        self.assertEqual([name for name, total in counts.items() if total == 0], [])


class CoverageApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_coverage_endpoints_expose_the_registry(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            summary = (await client.get("/api/coverage")).json()
            self.assertEqual(summary["totals"]["total"], len(REGISTRY))
            self.assertTrue(all(entry["blocks"] >= 1 for entry in summary["missing"]))
            unsupported = (await client.get("/api/coverage/task-types?status=unsupported")).json()
            self.assertEqual(unsupported["count"], summary["totals"]["unsupported"])
            self.assertTrue(all(item["status"] == "unsupported" for item in unsupported["task_types"]))
            transforms = (await client.get("/api/coverage/task-types",
                                           params={"section": SECTIONS[2]})).json()
            self.assertTrue(transforms["count"])
            self.assertTrue(all(i["section"] == SECTIONS[2] for i in transforms["task_types"]))
            self.assertEqual((await client.get("/api/coverage/task-types?status=bogus")).status_code, 422)


if __name__ == "__main__":
    unittest.main()
