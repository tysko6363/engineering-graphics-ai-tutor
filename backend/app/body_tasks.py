"""Bodies of revolution and convex polyhedra in any position, a cutting plane, or an assembly of them."""
from math import cos, sin, tau
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .geometry import AXONOMETRIC, FRONT, RIGHT, TOP
from .geometry_tasks import XYZ, Mark, Step, Stroke, drawing_steps
from .auxiliary import Circle, construct, families
from .polyhedra import Convex, piercings
from .contact import contact_patches, seam_points
from .nonconvex import Faced, Prismatic
from .oblique import Oblique
from .revolved import Revolved, axes_meeting, level_points, simple_section, span, sphere_levels
from .torus import Torus, plane_levels
from .revolution import Cut, Lateral, Solid, as_point, frame, hits, intersect, outline_strokes, projected, unit

Size = Annotated[float, Field(ge=0.001, le=1000, allow_inf_nan=False)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SphereBody(Strict):
    kind: Literal["sphere"]
    center: XYZ
    radius: Size

    def solid(self):
        return Solid.sphere(tuple(self.center.point()), self.radius)


class CylinderBody(Strict):
    kind: Literal["cylinder"]
    start: XYZ = Field(description="Centre of one end disk.")
    end: XYZ = Field(description="Centre of the other end disk; the axis may point anywhere.")
    radius: Size

    def solid(self):
        return Solid.cylinder(tuple(self.start.point()), tuple(self.end.point()), self.radius)


class ConeBody(Strict):
    kind: Literal["cone"]
    base: XYZ = Field(description="Centre of the base disk.")
    apex: XYZ = Field(description="Apex; the axis from base to apex may point anywhere.")
    radius: Size

    def solid(self):
        return Solid.cone(tuple(self.base.point()), tuple(self.apex.point()), self.radius)


class PlaneBody(Strict):
    """A cutting plane. It bounds nothing and hides nothing."""
    kind: Literal["plane"]
    origin: XYZ
    normal: XYZ

    def solid(self):
        return Cut(np.asarray(tuple(self.origin.point()), dtype=float),
                   unit(tuple(self.normal.point()), "Нормаль січної площини не може бути нульовою."),
                   tuple(self.origin.point()), tuple(self.normal.point()))


class ObliqueCylinderBody(Strict):
    """An oblique circular cylinder: base circle in the plane of `normal` (horizontal by default), generators parallel
    to base → top centre."""
    kind: Literal["oblique-cylinder"]
    base: XYZ = Field(description="Centre of the base circle.")
    top: XYZ = Field(description="Centre of the top circle, off the base plane and off its perpendicular.")
    radius: Size
    normal: XYZ | None = Field(default=None, description="Normal of the base plane; horizontal base if omitted.")

    def solid(self):
        return Oblique.make("cylinder", tuple(self.base.point()), tuple(self.top.point()), self.radius,
                            tuple(self.normal.point()) if self.normal else (0.0, 0.0, 1.0))


class ObliqueConeBody(Strict):
    """An oblique circular cone: base circle in the plane of `normal` (horizontal by default), apex off its axis."""
    kind: Literal["oblique-cone"]
    base: XYZ = Field(description="Centre of the base circle.")
    apex: XYZ
    radius: Size
    normal: XYZ | None = Field(default=None, description="Normal of the base plane; horizontal base if omitted.")

    def solid(self):
        return Oblique.make("cone", tuple(self.base.point()), tuple(self.apex.point()), self.radius,
                            tuple(self.normal.point()) if self.normal else (0.0, 0.0, 1.0))


class RevolvedBody(Strict):
    """A solid of revolution about any axis, given by its meridian: (r, h) pairs, r from the axis and h along it
    from `base`. Start and end on the axis (r = 0) for a closed body."""
    kind: Literal["revolution"]
    base: XYZ
    axis: XYZ
    profile: Annotated[list[tuple[Annotated[float, Field(ge=0, le=1000)], Annotated[float, Field(ge=-1000, le=1000)]]],
                       Field(min_length=2, max_length=32)]

    def solid(self):
        return Revolved.make(tuple(self.base.point()), tuple(self.axis.point()), self.profile)


class TorusBody(Strict):
    """A torus: a circle of radius `minor` revolved about an axis at distance `major` — open (minor < major), horn
    (equal) or spindle (minor > major, the tube crosses the axis and the inner lemon is material)."""
    kind: Literal["torus"]
    center: XYZ = Field(description="Centre of the torus, on its axis.")
    axis: XYZ = Field(description="Direction of the axis of revolution; any direction.")
    major: Size = Field(description="Distance from the axis to the centre of the generating circle.")
    minor: Size = Field(description="Radius of the generating circle; less than major for an open torus.")

    def solid(self):
        return Torus.ring(tuple(self.center.point()), tuple(self.axis.point()), self.major, self.minor)


Corners = Annotated[list[XYZ], Field(min_length=3, max_length=16)]


class PrismBody(Strict):
    """A prism over a convex base in any plane; `offset` carries the base to the top, oblique allowed."""
    kind: Literal["prism"]
    base: Corners
    offset: XYZ

    def solid(self):
        return Convex.prism([tuple(p.point()) for p in self.base], tuple(self.offset.point()))


class PyramidBody(Strict):
    """A pyramid over a convex base in any plane."""
    kind: Literal["pyramid"]
    base: Corners
    apex: XYZ

    def solid(self):
        return Convex.pyramid([tuple(p.point()) for p in self.base], tuple(self.apex.point()))


class NonConvexPrismBody(Strict):
    """A prism over a simple, possibly non-convex base in any plane; `offset` carries the base to the top."""
    kind: Literal["nonconvex-prism"]
    base: Annotated[list[XYZ], Field(min_length=3, max_length=32)]
    offset: XYZ

    def solid(self):
        return Prismatic([tuple(p.point()) for p in self.base], tuple(self.offset.point()))


class PolyhedronFacesBody(Strict):
    """A closed polyhedron by vertices and faces (index loops, outward by the right hand); non-convex allowed."""
    kind: Literal["polyhedron-faces"]
    vertices: Annotated[list[XYZ], Field(min_length=4, max_length=48)]
    faces: Annotated[list[Annotated[list[int], Field(min_length=3, max_length=32)]], Field(min_length=4, max_length=48)]

    def solid(self):
        return Faced([tuple(p.point()) for p in self.vertices], self.faces)


class PolyhedronBody(Strict):
    """The convex hull of the given vertices; points inside the hull are dropped."""
    kind: Literal["polyhedron"]
    vertices: Annotated[list[XYZ], Field(min_length=4, max_length=32)]

    def solid(self):
        return Convex([tuple(p.point()) for p in self.vertices])


Body = Annotated[SphereBody | CylinderBody | ConeBody | ObliqueCylinderBody | ObliqueConeBody | TorusBody | RevolvedBody |
                 PrismBody | PyramidBody | PolyhedronBody | NonConvexPrismBody | PolyhedronFacesBody | PlaneBody,
                 Field(discriminator="kind")]
NAMES = {"sphere": "сфери", "cylinder": "циліндра", "cone": "конуса", "torus": "тора", "plane": "площини",
         "oblique-cylinder": "похилого циліндра", "oblique-cone": "похилого конуса", "revolution": "поверхні обертання",
         "nonconvex-prism": "неопуклої призми", "polyhedron-faces": "багатогранника",
         "prism": "призми", "pyramid": "піраміди", "polyhedron": "багатогранника"}


class BodiesTask(Strict):
    """Intersection of two bodies of revolution with any axes, or the section of one by a plane."""
    kind: Literal["bodies"]
    first: Body
    second: Body
    more: Annotated[list[Body], Field(max_length=4)] = Field(
        default_factory=list, description="Further bodies of an assembly: every pair is intersected and every "
                                          "body hides what lies behind it. Lessons by a named method need exactly two.")
    caps: bool = Field(default=True, description="Include the end disks of cylinders and cones, so a "
                                                 "body passing through another's base gives its curve there too.")
    scheme: Literal["first-angle", "third-angle"] = "first-angle"
    axonometry: Literal["isometric", "dimetric"] | None = None
    method: Literal["auto", "generators", "auxiliary-planes", "concentric-spheres"] = Field(
        default="auto", description="How the lesson finds the points. auto picks the textbook choice: level or "
        "projecting auxiliary planes, then concentric spheres when the axes meet, then a pencil of planes "
        "through the apexes, then planes in general position. A family exists for every pair of solids.")


METHODS = {"auxiliary-planes": ("parallel", "pencil"), "concentric-spheres": ("spheres",)}


class LocusTask(Strict):
    """Points of a body's surface at a given distance from a point or a plane.

    From a point they lie on the sphere (point, distance), from a plane on the two planes parallel to it at
    that distance; the locus is that sphere's or those planes' intersection with the surface, traced and
    checked on both like any intersection.
    """
    kind: Literal["surface-locus"]
    surface: Body
    distance: Size
    point: XYZ | None = None
    plane: PlaneBody | None = None
    line: Annotated[list[XYZ], Field(min_length=2, max_length=2)] | None = Field(
        default=None, description="Two points of a line: the locus is at the distance from that line.")
    caps: bool = Field(default=False, description="Include end disks of cylinders and cones in the surface.")
    scheme: Literal["first-angle", "third-angle"] = "first-angle"


def solve_locus(task: LocusTask):
    if sum(item is not None for item in (task.point, task.plane, task.line)) != 1:
        raise ValueError("Задайте одне: точку point, площину plane або пряму line, від якої відкладається відстань.")
    body = task.surface.solid()
    if isinstance(body, Cut):
        raise ValueError("Геометричне місце шукають на поверхні тіла, а не на площині.")
    if task.point is not None:
        centre = np.asarray(tuple(task.point.point()), dtype=float)
        helpers = [Solid.sphere(tuple(centre), task.distance)]
        how = (f"Точки на відстані {task.distance:g} мм від A лежать на сфері з центром A цього радіуса; геометричне "
               "місце — її перетин із поверхнею.")
        measure = lambda p: abs(float(np.linalg.norm(p - centre)) - task.distance)
    elif task.line is not None:
        a, b = (np.asarray(tuple(p.point()), dtype=float) for p in task.line)
        direction = unit(b - a, "Пряма задана двома однаковими точками.")
        # The points at distance d from a line lie on the cylinder of radius d about it; one long enough to
        # reach across the whole surface stands in for the infinite one.
        reach = 4 * body.scale + float(np.linalg.norm(a)) + float(np.linalg.norm(b))
        helpers = [Solid.cylinder(tuple(a - reach * direction), tuple(a + reach * direction), task.distance)]
        how = (f"Точки на відстані {task.distance:g} мм від прямої лежать на циліндрі радіуса {task.distance:g} мм "
               "навколо неї; геометричне місце — його перетин із поверхнею.")

        def measure(p):
            offset = p - a
            return abs(float(np.linalg.norm(offset - (offset @ direction) * direction)) - task.distance)
    else:
        cut = task.plane.solid()
        helpers = [Cut(cut.origin + sign * task.distance * cut.normal, cut.normal) for sign in (1, -1)]
        how = (f"Точки на відстані {task.distance:g} мм від площини лежать на двох паралельних їй площинах; "
               "геометричне місце — їхні перетини з поверхнею.")
        measure = lambda p: abs(abs(float((p - cut.origin) @ cut.normal)) - task.distance)
    curves, residual = [], 0.0
    for helper in helpers:
        found, residuals = intersect(body, helper, task.caps)
        curves += found
        residual = max(residual, residuals[0])
    if not curves:
        raise ValueError("Жодна точка поверхні не лежить на заданій відстані.")
    gap = max(measure(np.asarray(p)) for c in curves for p in c.points)
    views = [("front", FRONT), ("top", TOP)]
    if task.scheme == "third-angle":
        views.reverse()
    views.append(("right", RIGHT))
    marks = (Mark("A", as_point(task.point.point())),) if task.point is not None else ()
    steps = [Step(f"Побудуйте обриси {NAMES[body.kind]}", "Обриси — за координатами; закрите — штриховою.",
                  marks, axis_stroke(body)),
             Step("Знайдіть геометричне місце", how + " Кожну точку перевірено на поверхні й на відстані.", marks),
             Step("Проведіть криві", "З'єднайте точки лекалом; видимість — за тілом.")]
    frames = drawing_steps(steps, task.scheme)
    paths = [(c.points, c.closed) for c in curves if len(c.points) > 1]
    for name, view in views:
        outline = outline_strokes(body, view, [body])
        visible = projected(paths, view, [body], "result")
        for index, frame in enumerate(frames):
            drawing = next(item for item in frame["views"] if item["id"] == name)
            drawing["strokes"] = (sorted(outline, key=lambda s: not s["hidden"]) + drawing["strokes"]
                                  + (sorted(visible, key=lambda s: not s["hidden"]) if index >= 1 else []))
    checks = [{"kind": "surface_membership", "passed": residual < 1e-6 * body.scale, "max_first_residual_mm": residual},
              {"kind": "locus_distance", "passed": gap < 1e-6 * body.scale, "max_gap_mm": gap,
               "note": "Відстань кожної точки кривої від заданого елемента звірено із заданою."}]
    return {"outputs": {"curve_count": {"kind": "count", "exact": len(paths)}},
            "checks": checks,
            "scene": {"scheme": task.scheme, "unit": "mm", "initial_step": len(frames) - 1,
                      "method": {"kind": "locus", "reason": how}, "task": task.model_dump(),
                      "result": {"kind": "surface-locus", "points": [],
                                 "curves": [{"closed": c.closed, "points": [as_point(p) for p in c.points]}
                                            for c in curves]},
                      "steps": frames}}


def choose(method, first, second):
    """The family of auxiliary surfaces for the lesson, or None for the method of generators or edges."""
    flat = all(isinstance(body, (Convex, Prismatic, Faced, Cut)) for body in (first, second))
    if any(isinstance(body, (Prismatic, Faced)) for body in (first, second)) and not flat:
        if method in ("auto", "generators"):
            return None
        raise ValueError("Для неопуклого багатогранника урок будується способом ребер; використайте method=auto.")
    if any(isinstance(body, Oblique) for body in (first, second)):
        if method in ("auto", "generators"):
            return None
        raise ValueError("Для похилого тіла урок будується способом твірних: горизонтальні площини ріжуть його "
                         "по колах, але сімейства допоміжних поверхонь для нього рушій ще не добирає. "
                         "Використайте method=auto.")
    if any(isinstance(body, (Torus, Revolved)) for body in (first, second)):
        if method in ("auto", "generators"):
            return None
        raise ValueError("Для тора урок заданим способом допоміжних поверхонь ще не будується: рушій ріже тор "
                         "площинами, перпендикулярними до його осі, лише в перерізі площиною. "
                         "Використайте method=auto.")
    if method == "generators" or (flat and method == "auto"):
        return None
    if isinstance(first, Cut) or isinstance(second, Cut):
        if method == "auto":
            return None
        raise ValueError("Для перерізу площиною допоміжні поверхні не потрібні: крива лежить у самій "
                         "січній площині. Використайте method=auto або generators.")
    options = families(first, second)
    if method == "auto":
        return options[0] if options else None
    allowed = [family for family in options if family.kind in METHODS[method]]
    if not allowed:
        raise ValueError("Спосіб концентричних сфер потребує двох тіл обертання, осі яких перетинаються; тут "
                         "вони мимобіжні, паралельні або одне з тіл — сфера чи багатогранник. Використайте "
                         "auxiliary-planes."
                         if method == "concentric-spheres" else
                         "Для цієї пари немає сімейства площин, що перетинає обидва тіла по колах чи твірних.")
    return allowed[0]


def working_views(family, first, second, views):
    """Where the lesson's construction is drawn. Concentric spheres work on the view parallel to both
    axes, where each sphere is a circle and every circle it cuts is a straight line; elsewhere the
    same lines are tangled ellipses, so only the points are carried there. Planes use every view."""
    names = [name for name, _ in views]
    if family is None or family.kind != "spheres":
        return names
    normal = unit(np.cross(first.axis, second.axis))
    level = [name for name, view in views
             if np.linalg.norm(np.cross(np.asarray(tuple(view.down.cross(view.right)), dtype=float), normal)) < 1e-9]
    return level or names


def trace_strokes(trace, name, view, where, solids):
    """A level's auxiliary surface on one view: a plane only where it is projecting, a sphere's circle."""
    strokes = []
    for shape, kind in trace:
        if kind == "plane" and name in where:
            strokes += [{**run, "role": "construction"} for run in
                        projected([(list(map(np.asarray, map(tuple, plane_patch(shape, solids)))), True)], view, [])]
        elif kind == "sphere":
            sight = np.asarray(tuple(view.down.cross(view.right)), dtype=float)
            outline = Circle(shape.center, sight, shape.radius)
            strokes += [{**run, "role": "construction"} for run in projected([(outline.points(), True)], view, [])]
    return strokes


def agreement(levels, first, second, curves, family):
    """Two independent methods must give one curve: every lesson point lies on the traced polyline."""
    points = [p for level in levels for p in level["points"]]
    if not points:
        raise ValueError("Допоміжні поверхні не дали жодної точки кривої; урок цим способом не побудовано.")
    gaps = []
    for point in points:
        best = float("inf")
        for curve in curves:
            ends = np.asarray(curve.points)
            if len(ends) < 2:
                # A point of tangency is a curve of one point.
                best = min(best, float(np.linalg.norm(point - ends[0])))
                continue
            d = ends[1:] - ends[:-1]
            t = np.clip(np.einsum("ij,ij->i", point - ends[:-1], d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30), 0, 1)
            best = min(best, float(np.min(np.linalg.norm(point - ends[:-1] - t[:, None] * d, axis=1))))
        gaps.append(best)
    surface = max(max(first.residual(p), second.residual(p)) for p in points)
    limit = 0.005 * max(first.scale, second.scale)
    if max(gaps) > limit:
        raise ValueError("Точки допоміжних поверхонь не лягли на обчислену криву: урок цим способом відхилено.")
    return {"kind": "auxiliary_agreement", "passed": True, "method": family.kind, "levels": len(levels),
            "points": len(points), "max_surface_residual_mm": surface, "max_gap_to_traced_curve_mm": max(gaps)}


def plane_patch(cut, solids):
    """A rectangle of the plane just covering the bodies, so a trace spans them and stops."""
    u = unit(np.cross(cut.normal, np.eye(3)[int(np.argmin(np.abs(cut.normal)))]))
    v = np.cross(cut.normal, u)
    samples = np.array([p for s in solids for p in extent(s)])
    center = samples.mean(axis=0)
    center = center - ((center - cut.origin) @ cut.normal) * cut.normal
    reach = [float(np.abs((samples - center) @ w).max()) * 1.08 + 2 for w in (u, v)]
    return tuple(as_point(center + a * reach[0] * u + b * reach[1] * v)
                 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)))


def extent(solid):
    """Points spanning a body: its end rims, its vertices, or six poles of a sphere."""
    if isinstance(solid, Revolved):
        ts = np.linspace(0, tau, 17)
        return [p for t in solid.lengths for p in solid.at(ts, np.full_like(ts, t))]
    if isinstance(solid, Oblique):
        ts = np.linspace(0, tau, 17)
        rims = [solid.base] + ([] if solid.cone else [solid.peak])
        u, v = solid.frame
        return [c + solid.radius * (cos(t) * u + sin(t) * v) for c in rims for t in ts] + [solid.peak]
    if solid.kind == "torus":
        ts = np.linspace(0, tau, 17)
        return [p for phi in (0, tau / 4, tau / 2, 3 * tau / 4) for p in solid.at(ts, np.full_like(ts, phi))]
    if solid.kind == "polyhedron":
        return list(solid.points)
    if solid.kind == "sphere":
        return [solid.base + sign * solid.radius * axis for axis in np.eye(3) for sign in (-1, 1)]
    u, v = frame(solid.axis)
    ends = [solid.base, solid.base + solid.height * solid.axis]
    return [end + rim * (cos(t) * u + sin(t) * v) for end, rim in zip(ends, (solid.radius, solid.rim(solid.height)))
            for t in np.linspace(0, tau, 17)]


def axis_stroke(solid):
    if solid.kind in ("sphere", "polyhedron"):
        return ()
    if isinstance(solid, Revolved):
        heights = [h for _, h in solid.profile]
        reach = 0.1 * (max(heights) - min(heights)) + 2
        return (Stroke((as_point(solid.base + (min(heights) - reach) * solid.axis),
                        as_point(solid.base + (max(heights) + reach) * solid.axis)), "center"),)
    if isinstance(solid, Oblique):
        # The line through the centres of the level sections: from the base centre to the top or apex.
        return (Stroke((as_point(solid.base), as_point(solid.peak)), "center"),)
    if solid.kind == "torus":
        reach = solid.minor * 1.3
        return (Stroke((as_point(solid.center - reach * solid.axis), as_point(solid.center + reach * solid.axis)),
                       "center"),)
    reach = 0.15 * solid.radius
    return (Stroke((as_point(solid.base - reach * solid.axis),
                    as_point(solid.base + (solid.height + reach) * solid.axis)), "center"),)


def edge_steps(first, second, caps):
    """The method of edges: where each edge of a polyhedron pierces the other body.

    Between two polyhedra these points are every vertex of the broken line of intersection, so the
    lesson ends with joining them; against a curved body they are its characteristic points.
    """
    steps = []
    counter = 1
    for body, other in ((first, second), (second, first)):
        if not isinstance(body, (Convex, Prismatic, Faced)):
            continue
        found = []
        if isinstance(body, Convex) and isinstance(other, Convex):
            found = [np.array([float(c) for c in p]) for p in piercings(body, other, one_way=True)]
            vertices = [p for curve in intersect(first, second)[0] for p in curve.points]
            seams = seam_points(first, second, found, vertices)
            found = [p for p in found if not any(p is q for q in seams)]
        else:
            for a, b in body.edges:
                start, end = (np.array([float(c) for c in point]) for point in (a, b))
                found += [p for p in hits((start, end - start, 0.0, 1.0), other, caps)
                          if not any(np.linalg.norm(p - q) < 1e-6 for q in found)]
        points = tuple(Mark(f"P{counter + i // 2:02}{'AB'[i % 2]}", as_point(p), "result")
                       for i, p in enumerate(found))
        counter += (len(found) + 1) // 2
        steps.append(Step(f"Знайдіть точки перетину ребер {body.name} з {WITH[getattr(other, 'kind', 'plane')]}",
                          "Ребро — відрізок прямої, тому його спільну точку з гранню чи поверхнею другого тіла "
                          f"знаходять як перетин прямої з площиною або поверхнею. Знайдено точок: {len(found)}. "
                          "Між двома багатогранниками це всі вершини ламаної перетину, інакше — її опорні точки.",
                          points, tools="Лінійка, косинець"))
    if isinstance(first, Convex) and isinstance(second, Convex):
        steps.append(Step("Сполучіть точки, що лежать на одній грані обох тіл",
                          "Дві точки сполучають відрізком, лише якщо вони належать одній грані першого тіла й одній "
                          "грані другого: тоді відрізок лежить на обох гранях. Так ламана замикається."))
    return steps


WITH = {"sphere": "сферою", "cylinder": "циліндром", "cone": "конусом", "torus": "тором", "plane": "площиною",
        "oblique-cylinder": "похилим циліндром", "oblique-cone": "похилим конусом", "revolution": "поверхнею обертання",
        "polyhedron": "багатогранником"}


def method_note(family, bodies):
    if family is not None:
        return {"kind": family.kind, "reason": family.reason}
    revolved = next((b for b in bodies if isinstance(b, (Revolved, Torus))), None) if len(bodies) == 2 else None
    other = next((b for b in bodies if b is not revolved), None)
    method = (revolved_method(revolved, other) if revolved is not None
              and (isinstance(revolved, Revolved) or not isinstance(other, Cut)) else None)
    if method == "spheres":
        return {"kind": "spheres", "reason": "Концентричні сфери з центром у точці перетину осей: на кожній — паралелі "
                                             "поверхні обертання й кола другого тіла."}
    if method == "parallels":
        return {"kind": "parallels", "reason": "Допоміжні площини рівня, перпендикулярні до осі: паралелі поверхні "
                                               "обертання проти простого перерізу другого тіла."}
    if len(bodies) == 2 and any(isinstance(b, Revolved) for b in bodies):
        return {"kind": "net", "reason": "Поверхня обертання за меридіаном не є квадрикою: криву знайдено на сітці "
                                         "її паралелей і меридіанів, кожну точку уточнено на обох поверхнях."}
    if len(bodies) == 2 and any(isinstance(b, Torus) for b in bodies):
        if any(isinstance(b, Cut) for b in bodies):
            return {"kind": "parallels", "reason": "Допоміжні площини, перпендикулярні до осі тора: кожна ріже тор "
                                                   "по двох колах-паралелях, а січну площину — по прямій."}
        return {"kind": "net", "reason": "Тор — поверхня четвертого порядку: криву знайдено на сітці його паралелей "
                                         "і меридіанів, кожну точку уточнено на обох поверхнях."}
    if len(bodies) > 2:
        return {"kind": "assembly", "reason": "Кожну пару тіл перетнуто окремо; видимість — для всієї збірки."}
    if any(isinstance(body, (Convex, Prismatic, Faced)) for body in bodies):
        return {"kind": "edges", "reason": "Спосіб ребер: точки, де ребра багатогранника протинають друге тіло."}
    return {"kind": "generators", "reason": "Спосіб твірних."}


def edge_agreement(first, second, curves):
    """Between polyhedra the method of edges and the face-against-face segments must give the same
    points exactly: each piercing is a vertex of the broken line, and each vertex is a piercing."""
    vertices = {tuple(float(c) for c in p) for curve in curves for p in curve.points}
    # A piercing on a seam of flush faces in one plane is not a vertex of the part's edges.
    found = [np.array([float(c) for c in p]) for p in piercings(first, second)]
    seams = seam_points(first, second, found, [np.array(v) for v in vertices])
    pierced = {tuple(p) for p in found if not any(p is q for q in seams)}
    if pierced != vertices:
        raise ValueError("Точки способу ребер не збіглися з вершинами ламаної перетину.")
    return {"kind": "edge_method_agreement", "passed": True, "exact": True, "points": len(pierced)}


def generator_steps(first, second, caps):
    """The method of generators: walk twelve generators of the first ruled body."""
    walked = next((body for body in (first, second) if isinstance(body, Solid) and body.kind != "sphere"), None)
    if walked is None:
        return [Step("Знайдіть площину кола",
                     "Обидві поверхні — сфера або площина, тому крива є колом: центр лежить на лінії центрів "
                     "або на перпендикулярі до площини, радіус — катет прямокутного трикутника.")], []
    other = second if walked is first else first
    generators, marks, bases = [], [], []
    lateral = walked.pieces(False)[0]
    for index in range(12):
        line = lateral.line(tau * index / 12)
        start, direction, low, high = line
        generators.append(Stroke((as_point(start + low * direction), as_point(start + high * direction)),
                                 "construction"))
        bases.append(Mark(f"G{index + 1:02}", as_point(start), "construction"))
        for number, point in enumerate(hits(line, other, caps)):
            marks.append(Mark(f"P{index + 1:02}{'AB'[number % 2]}", as_point(point), "result"))
    return [
        Step("Розділіть торець на 12 частин і проведіть твірні",
             f"Твірна {NAMES[walked.kind]} — пряма, тому її спільні точки з другою поверхнею є коренями "
             "квадратного рівняння. Там, де друга поверхня проєціювальна (циліндр уздовж осі дає коло), "
             "точку читають прямо з креслення; інакше її будують допоміжною площиною через твірну.",
             tuple(bases), tuple(generators), tools="Циркуль, лінійка, косинець"),
        Step("Знайдіть точки перетину твірних з другою поверхнею",
             "На кожній твірній позначте її спільні точки з другою поверхнею в межах обох тіл. "
             "Точку за торцем будь-якого тіла відкиньте.", tuple(marks)),
    ], []


def torus_steps(torus, other, views, solids, curves=()):
    """Lesson for a torus. Against a plane: level planes perpendicular to the torus axis, each cutting the
    torus along two parallels and the plane along one line. Against a body: the curve is traced on the
    torus net, and the lesson says so instead of pretending to a construction it did not perform."""
    # A torus is a solid of revolution too: against anything but a plane it takes the same two lessons.
    method = revolved_method(torus, other) if isinstance(torus, Revolved) or not isinstance(other, Cut) else None
    if method == "parallels":
        return revolved_steps(torus, other, views, curves)
    if method == "spheres":
        return revolved_sphere_steps(torus, other, views)
    if isinstance(torus, Revolved) or not isinstance(other, Cut):
        what = ("Тор — поверхня четвертого порядку, і пряма перетинає його до чотирьох разів"
                if isinstance(torus, Torus) else
                "Поверхня обертання за меридіаном-ламаною — ланцюг конусів, циліндрів і кілець, не одна квадрика")
        return [Step(f"Знайдіть точки кривої на сітці {NAMES[torus.kind]}",
                     f"{what}. Рушій перебирає паралелі й меридіани цієї поверхні, на кожному знаходить спільні "
                     f"точки з поверхнею {NAMES[getattr(other, 'kind', 'plane')]} і уточнює кожну точку на обох "
                     "поверхнях. Урок способом допоміжних поверхонь для цієї пари не будується; вручну таку криву "
                     "будують площинами рівня, перпендикулярними до осі.", tools="Лекало")], [], []
    levels = plane_levels(torus, other)
    sight_names = [name for name, view in views
                   if abs(float(np.asarray(tuple(view.down.cross(view.right)), dtype=float) @ torus.axis)) < 1e-9]
    steps = [Step("Виберіть допоміжні площини, перпендикулярні до осі тора",
                  "Така площина ріже тор по двох колах-паралелях радіусів R ± √(r² − h²), де h — її відстань "
                  "від центра тора вздовж осі, а січну площину — по прямій. Спільні точки прямої з паралелями "
                  "належать кривій перерізу. Крайні площини h = ±r дотикаються тора по одному колу."
                  + (" На " + ", ".join(PLANE_NAMES[n] for n in sight_names) + " допоміжні площини проєціювальні: "
                     "проведіть їхні сліди прямими." if sight_names else
                     " На стандартних виглядах ці площини не проєціювальні; рушій подає точки в просторі."),
                  tools="Лінійка, циркуль, косинець")]
    extras = []
    counter = 1
    for number, level in enumerate(levels, 1):
        circles = tuple(Stroke(tuple(as_point(level["centre"] + radius * (cos(t) * torus.frame[0]
                                                                          + sin(t) * torus.frame[1]))
                                     for t in np.linspace(0, tau, 97)), "construction", True)
                        for radius in level["radii"] if radius > 1e-9)
        line = level["line"]
        reach = 1.2 * (torus.major + torus.minor)
        strokes = circles + ((Stroke((as_point(line[0] - reach * line[1]), as_point(line[0] + reach * line[1])),
                                     "construction"),) if line is not None else ())
        marks = tuple(Mark(f"P{counter + i // 2:02}{'AB'[i % 2]}", as_point(p), "result")
                      for i, p in enumerate(level["points"]))
        counter += (len(level["points"]) + 1) // 2
        steps.append(Step(
            f"Площина {'αβγδεζηθικλμνξοπρστυφχψω'[(number - 1) % 24]}{number}: h = {level['height']:+.4g} мм",
            "Паралел" + ("і" if len(level["radii"]) > 1 else "ь") + " тора: R = "
            + " і ".join(f"{radius:.4g}" for radius in level["radii"]) + " мм. "
            + (f"Слід січної площини перетинає їх у {len(marks)} точк{'ах' if len(marks) != 1 else 'ці'}."
               if marks else "Слід січної площини паралелей не перетинає: на цьому рівні точок немає."),
            marks, strokes, tools="Циркуль, лінійка"))
        extras.append((len(steps) - 1, [(Cut(level["centre"], torus.axis), "plane")], sight_names))
    return steps, extras, levels


def revolved_method(body, other):
    """Level planes when they cut the other body simply; concentric spheres when the axes meet; else none."""
    middle = 0.5 * sum(span(body))
    if simple_section(body, other, middle) is not None:
        return "parallels"
    if getattr(other, "kind", "") in ("cylinder", "cone") and axes_meeting(body, other) is not None:
        return "spheres"
    return "net"


def revolved_sphere_steps(body, other, views):
    """Concentric spheres centred where the axes meet: the body's parallels and the other's circles on each."""
    from .auxiliary import Circle
    from .revolution import surface_residual
    tolerance = 1e-6 * max(body.scale, other.scale)
    levels = sphere_levels(body, other, lambda p: surface_residual(other, p) < tolerance and body.residual(p) < tolerance)
    normal = np.cross(body.axis, other.axis)
    normal /= np.linalg.norm(normal)
    sight_names = [name for name, view in views
                   if np.linalg.norm(np.cross(np.asarray(tuple(view.down.cross(view.right)), dtype=float), normal)) < 1e-9]
    centre = levels[0]["centre"] if levels else axes_meeting(body, other)
    steps = [Step("Виберіть концентричні сфери з центром у точці перетину осей",
                  f"Осі перетинаються в точці O ({centre[0]:.4g}; {centre[1]:.4g}; {centre[2]:.4g}). Сфера з центром O "
                  "ріже кожне тіло обертання, вісь якого проходить через O, по колах у площинах, перпендикулярних до "
                  "його осі. На вигляді, паралельному обом осям, ці кола — прямі, а їхні перетини — точки кривої."
                  + (" Цей вигляд: " + ", ".join(PLANE_NAMES[n] for n in sight_names) + "." if sight_names else
                     " Стандартного вигляду, паралельного обом осям, немає: рушій подає точки в просторі."),
                  tools="Циркуль, лінійка")]
    extras = []
    counter = 1
    u, v = body.frame
    for number, level in enumerate(levels, 1):
        strokes = [Stroke(tuple(as_point(body.base + h * body.axis + rho * (cos(t) * u + sin(t) * v))
                                for t in np.linspace(0, tau, 97)), "construction", True) for h, rho in level["mine"]]
        ou, ov = frame(other.axis)
        for s in level["theirs"]:
            rim = other.rim(s)
            strokes.append(Stroke(tuple(as_point(other.base + s * other.axis + rim * (cos(t) * ou + sin(t) * ov))
                                        for t in np.linspace(0, tau, 97)), "construction", True))
        marks = tuple(Mark(f"P{counter + i // 2:02}{'AB'[i % 2]}", as_point(p), "result")
                      for i, p in enumerate(level["points"]))
        counter += (len(level["points"]) + 1) // 2
        steps.append(Step(f"Сфера {number}: R = {level['radius']:.4g} мм",
                          f"Паралелей поверхні обертання на ній: {len(level['mine'])}, кіл "
                          f"{NAMES[other.kind]}: {len(level['theirs'])}. Спільних точок: {len(marks)}.",
                          marks, tuple(strokes), tools="Циркуль"))
        extras.append((len(steps) - 1, [(Circle(level["centre"], normal, level["radius"]), "sphere")], sight_names))
    return steps, extras, levels


def revolved_steps(body, other, views, curves=()):
    """Level planes ⟂ the axis of a solid of revolution: parallels against the other body's simple section.

    Besides equal steps, the levels of each curve's highest and lowest points: a coaxial body meets the surface
    along parallels at a few heights only, which equal steps would miss, and elsewhere they are the curve's
    characteristic points."""
    from .revolution import surface_residual
    low, high = span(body)
    tolerance = 1e-6 * max(body.scale, getattr(other, "scale", 1.0))

    def holds(p):
        return surface_residual(other, p) < tolerance and body.residual(p) < tolerance

    sight_names = [name for name, view in views
                   if abs(float(np.asarray(tuple(view.down.cross(view.right)), dtype=float) @ body.axis)) < 1e-9]
    heights = [low + (high - low) * k / 10 for k in range(1, 10)]
    for curve in curves:
        along = [float((np.asarray(p) - body.base) @ body.axis) for p in curve.points]
        if along:
            heights += [min(along), max(along)]
    levels = []
    for h in sorted(heights):
        if any(abs(h - level["height"]) < 1e-3 * body.scale for level in levels):
            continue
        level = level_points(body, other, h, holds)
        if level is not None:
            levels.append(level)
    simple = {"plane": "по прямій", "sphere": "по колу", "cylinder": "по колу чи двох твірних", "cone": "по колу",
              "polyhedron": "по многокутнику"}
    steps = [Step("Виберіть допоміжні площини рівня, перпендикулярні до осі",
                  "Кожна така площина ріже поверхню обертання по паралелях, радіуси яких читають на меридіані, а "
                  f"поверхню {NAMES[getattr(other, 'kind', 'plane')]} — "
                  f"{simple.get(getattr(other, 'kind', 'plane'), 'просто')}. Спільні точки належать кривій."
                  + (" На " + ", ".join(PLANE_NAMES[n] for n in sight_names) + " допоміжні площини проєціювальні." if
                     sight_names else ""), tools="Лінійка, циркуль, косинець")]
    extras = []
    counter = 1
    u, v = body.frame
    for number, level in enumerate(levels, 1):
        strokes = [Stroke(tuple(as_point(level["centre"] + r * (cos(t) * u + sin(t) * v))
                                for t in np.linspace(0, tau, 97)), "construction", True) for r in level["radii"]]
        for item in level["section"]:
            if item[0] == "line":
                _, p, d = item
                reach = 1.2 * body.scale
                strokes.append(Stroke((as_point(p - reach * d), as_point(p + reach * d)), "construction"))
            elif item[0] == "segment":
                strokes.append(Stroke((as_point(item[1]), as_point(item[2])), "construction"))
            else:
                _, c, rho = item
                strokes.append(Stroke(tuple(as_point(c + rho * (cos(t) * u + sin(t) * v))
                                            for t in np.linspace(0, tau, 97)), "construction", True))
        marks = tuple(Mark(f"P{counter + i // 2:02}{'AB'[i % 2]}", as_point(p), "result")
                      for i, p in enumerate(level["points"]))
        counter += (len(level["points"]) + 1) // 2
        steps.append(Step(
            f"Площина {'αβγδεζηθικλμνξοπρστυφχψω'[(number - 1) % 24]}{number}",
            "Паралелі: " + ", ".join(f"R = {r:.4g} мм" for r in level["radii"]) + ". "
            + ("Паралель R = " + ", ".join(f"{r:.4g}" for r in level["whole"]) + " мм збігається з колом другого "
               "тіла: уся вона належить кривій (тіла співвісні), позначено вісім її точок."
               if level.get("whole") else
               f"Спільних точок: {len(marks)}." if marks else "Спільних точок на цьому рівні немає."),
            marks, tuple(strokes), tools="Циркуль, лінійка"))
        extras.append((len(steps) - 1, [(Cut(level["centre"], body.axis), "plane")], sight_names))
    return steps, extras, levels


def torus_agreement(levels, curves, first, second):
    """The parallels' points and the traced curve are two independent constructions of one section."""
    points = [p for level in levels for p in level["points"]]
    if not points:
        raise ValueError("Допоміжні площини не дали жодної точки перерізу; урок не побудовано.")
    gaps = []
    for point in points:
        best = float("inf")
        for curve in curves:
            ends = np.asarray(curve.points)
            if len(ends) < 2:
                best = min(best, float(np.linalg.norm(point - ends[0])))
                continue
            d = ends[1:] - ends[:-1]
            t = np.clip(np.einsum("ij,ij->i", point - ends[:-1], d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30),
                        0, 1)
            best = min(best, float(np.min(np.linalg.norm(point - ends[:-1] - t[:, None] * d, axis=1))))
        gaps.append(best)
    torus = first if isinstance(first, (Torus, Revolved)) else second
    surface = max(max(first.residual(p), second.residual(p)) for p in points)
    if max(gaps) > 0.005 * torus.scale or surface > 1e-6 * torus.scale:
        raise ValueError("Точки допоміжних площин не лягли на обчислений переріз тора: урок відхилено.")
    return {"kind": "auxiliary_agreement", "passed": True,
            "method": "spheres" if "mine" in levels[0] else "parallels", "levels": len(levels),
            "points": len(points), "max_surface_residual_mm": surface, "max_gap_to_traced_curve_mm": max(gaps)}


def describe(lines, kind):
    circles = [line for line in lines if isinstance(line, Circle)]
    if circles:
        return f"{NAMES[kind]} — по колу радіуса " + ", ".join(f"{c.radius:.4g}" for c in circles) + " мм"
    return f"{NAMES[kind]} — по {len(lines)} твірн{'ій' if len(lines) == 1 else 'их'}" if lines else \
        f"{NAMES[kind]} не перетинає"


def projecting_views(family, views):
    """Views on which the family's surfaces show as lines, so a trace can be drawn there."""
    names = []
    for name, view in views:
        sight = np.asarray(tuple(view.down.cross(view.right)), dtype=float)
        if family.kind == "parallel" and abs(float(sight @ family.direction)) < 1e-9:
            names.append(name)
        if family.kind == "pencil" and np.linalg.norm(np.cross(sight, family.direction)) < 1e-9:
            names.append(name)
    return names


def auxiliary_steps(first, second, family, curves, views, solids):
    """One step per auxiliary surface: the simple lines it cuts and their common points."""
    scale = max(first.scale, second.scale)
    tolerance = 1e-6 * scale
    levels = construct(first, second, family, curves,
                       lambda p: max(first.residual(p), second.residual(p)), tolerance)
    shown = projecting_views(family, views)
    word = {"parallel": "площина", "pencil": "площина пучка", "spheres": "сфера"}[family.kind]
    where = ("На " + ", ".join(PLANE_NAMES[name] for name in shown) + " вона проєціювальна: проведіть її слід "
             "прямою лінією." if shown else
             "Сфера проєктується колом того самого радіуса на всіх виглядах." if family.kind == "spheres" else
             "На стандартних виглядах ці площини не проєціювальні; вручну побудову ведуть після заміни "
             "площин проєкцій, рушій подає точки в просторі.")
    steps = [Step("Виберіть допоміжні поверхні", family.reason + " " + where,
                  tools="Лінійка, циркуль, косинець")]
    extras = []
    counter = 1
    for number, level in enumerate(levels, 1):
        kind, center, value = level["surface"]
        left, right = level["first"], level["second"]
        strokes = tuple(Stroke(tuple(as_point(p) for p in line.points()), "construction",
                               isinstance(line, Circle)) for line in level["lines"])
        # Points are numbered in pairs, as on paper: each pair on one surface gets n and n′.
        marks = tuple(Mark(f"P{counter + i // 2:02}{'AB'[i % 2]}", as_point(p), "result")
                      for i, p in enumerate(level["points"]))
        counter += (len(level["points"]) + 1) // 2
        extremes = number in (1, len(levels))
        steps.append(Step(
            f"{word.capitalize()} {'αβγδεζηθικλμνξοπρστυφχψω'[(number - 1) % 24]}{number}"
            + (" — крайня" if extremes else ""),
            f"Вона перетинає {describe(left, first.kind)}, а {describe(right, second.kind)}. "
            + (f"Їхні спільні точки — {len(marks)} точк{'а' if len(marks) == 1 else 'и'} кривої."
               if marks else "Спільних точок на цьому рівні немає.")
            + (" Крайня поверхня дає найвищі чи найнижчі точки кривої вздовж сімейства." if extremes else ""),
            marks, strokes, tools="Циркуль, лінійка"))
        trace = surface_trace(family, level["surface"], solids)
        extras.append((len(steps) - 1, trace, shown))
    return steps, extras, levels


PLANE_NAMES = {"front": "Π₂", "top": "Π₁", "right": "Π₃", "isometric": "ізометрії", "dimetric": "диметрії"}


def surface_trace(family, surface, solids):
    """The auxiliary surface as drawn: a plane's square (a line where it is projecting) or a circle."""
    kind, center, value = surface
    if kind == "sphere":
        return [(Circle(center, np.array([0., 0., 1.]), value), "sphere")]
    return [(Cut(center, value), "plane")]


def solve_bodies(task: BodiesTask):
    bodies = [item.solid() for item in (task.first, task.second, *task.more)]
    kinds = [item.kind for item in (task.first, task.second, *task.more)]
    solids = [body for body in bodies if not isinstance(body, Cut)]
    if not solids:
        raise ValueError("Дві площини перетинаються по прямій: для неї є mode=goals з метою intersection.")
    pairs = [(i, j) for i in range(len(bodies)) for j in range(i + 1, len(bodies))
             if not (isinstance(bodies[i], Cut) and isinstance(bodies[j], Cut))]
    found = {}
    try:
        for i, j in pairs:
            found[(i, j)] = intersect(bodies[i], bodies[j], task.caps)
    except ArithmeticError as error:
        raise ValueError(str(error)) from None
    curves = [curve for pair in pairs for curve in found[pair][0]]
    views = [("front", FRONT), ("top", TOP)]
    if task.scheme == "third-angle":
        views.reverse()
    views.append(("right", RIGHT))
    extra = [(task.axonometry, AXONOMETRIC[task.axonometry])] if task.axonometry else []
    first, second = bodies[0], bodies[1]
    extras, levels, family = [], [], None
    if len(bodies) > 2:
        if task.method != "auto":
            raise ValueError("Урок заданим способом будується для двох тіл. Для збірки з кількох тіл використайте "
                             "method=auto: рушій перетне кожну пару й визначить видимість для всіх разом.")
        construction = [Step(f"Перетин {NAMES[kinds[i]]} і {NAMES[kinds[j]]}",
                             f"Ця пара дає кривих: {sum(len(c.points) > 1 for c in found[(i, j)][0])}. Кожна "
                             "точка перевірена на обох поверхнях.") for i, j in pairs]
    else:
        family = choose(task.method, first, second)
        polyhedral = isinstance(first, (Convex, Prismatic, Faced)) or isinstance(second, (Convex, Prismatic, Faced))
        construction = edge_steps(first, second, task.caps) if polyhedral else []
        toric = next((b for b in (first, second) if isinstance(b, (Torus, Revolved))), None)
        if toric is not None:
            more, extras, levels = torus_steps(toric, second if toric is first else first, views + extra, solids,
                                               found[(0, 1)][0])
            extras = [(start + len(construction), trace, where) for start, trace, where in extras]
            construction += more
        elif family is None and not polyhedral:
            construction, _ = generator_steps(first, second, task.caps)
        elif family is not None:
            lateral, _ = intersect(first, second, caps=False)
            more, extras, levels = auxiliary_steps(first, second, family, lateral, views + extra, solids)
            if task.method == "auto" and not any(level["points"] for level in levels):
                # The curve lies in planes of the family itself (a cylinder through the top and bottom of a box):
                # every level then coincides with a face and cuts no points. Auto falls back rather than fail.
                family, more, extras, levels = None, [] if polyhedral else generator_steps(
                    first, second, task.caps)[0], [], []
            # The auxiliary steps follow the edge steps; their traces start at their own frames.
            extras = [(start + len(construction), trace, where) for start, trace, where in extras]
            construction += more
    title = " і ".join(NAMES[kind] for kind in kinds)
    steps = [
        Step(f"Побудуйте обриси {title}",
             "Ребра багатогранника — відрізками. Вісь тіла обертання — штрихпунктиром; торці в похилому вигляді "
             "проєктуються еліпсами, обрис циліндра доповнюють дотичні твірні, конуса — твірні з вершини. "
             "Закрите матеріалом будь-якого тіла — штриховою лінією; всередині іншого тіла ліній немає.",
             strokes=tuple(s for body in solids for s in axis_stroke(body))
             + tuple(Stroke(plane_patch(body, solids), "plane", True) for body in bodies if isinstance(body, Cut)),
             tools="Лінійка, циркуль, лекало"),
        *construction,
        Step("Проведіть лінії перетину",
             "Між багатогранниками лінія ламана: її ланки — відрізки. Для кривої поверхні сполучіть сусідні точки "
             "лекалом у порядку обходу; рушій згущує точки, доки хорда не стане меншою за 0,5% розміру кривої."),
        Step("Визначте видимість",
             "Ділянка невидима, якщо промінь від неї до спостерігача проходить крізь матеріал будь-якого тіла "
             "збірки. Площина нічого не закриває. Невидимі ділянки — штриховою."),
        Step("Оформіть креслення",
             "Залиште обриси, осі й лінії перетину. Допоміжні поверхні та лінії побудови тонкі; на чистовому "
             "кресленні їх стирають."),
    ]
    frames = drawing_steps(steps, task.scheme, extra)
    working = working_views(family, first, second, views + extra)
    curve_step, final = len(steps) - 3, len(steps) - 1
    paths = [(curve.points, curve.closed) for curve in curves if len(curve.points) > 1]
    for name, view in views + extra:
        outline = [stroke for body in solids for stroke in outline_strokes(body, view, solids)]
        visible = projected(paths, view, solids, "result")
        bare = projected(paths, view, [], "result")
        for index, frame in enumerate(frames):
            drawing = next(item for item in frame["views"] if item["id"] == name)
            if index == final:
                drawing["strokes"] = [s for s in drawing["strokes"] if s["role"] != "construction"]
                drawing["marks"] = [m for m in drawing["marks"] if m["role"] == "result"]
            shown = visible if index > curve_step else bare if index == curve_step else []
            if name not in working:
                drawing["strokes"] = [s for s in drawing["strokes"] if s["role"] != "construction"]
            traces = [] if index == final or name not in working else [
                stroke for start, trace, where in extras if start <= index
                for stroke in trace_strokes(trace, name, view, where, solids)]
            drawing["strokes"] = (sorted(outline, key=lambda s: not s["hidden"]) + traces + drawing["strokes"]
                                  + sorted(shown, key=lambda s: not s["hidden"]))
    residuals = [max(found[pair][1][0] for pair in pairs), max(found[pair][1][1] for pair in pairs)]
    checks = [{"kind": "surface_membership", "passed": True, "samples": sum(len(c.points) for c in curves),
               "max_first_residual_mm": residuals[0], "max_second_residual_mm": residuals[1]}]
    polyhedral_bodies = [b for b in bodies if isinstance(b, (Convex, Prismatic, Faced))]
    patches = [patch for i, a in enumerate(polyhedral_bodies) for b in polyhedral_bodies[i + 1:]
               for patch in contact_patches(a, b)]
    if patches:
        checks.append({"kind": "face_contact", "passed": True, "patches": patches,
                       "note": "Грані тіл прилягають одна до одної в одній площині: спільна латка — дотик, а не лінія "
                               "перетину. Лінією лишається її межа, де поверхня деталі ламається; шви суміщених "
                               "граней, що дивляться в один бік, не креслять."})
    if family is not None:
        checks.append(agreement(levels, first, second, found[(0, 1)][0], family))
    elif levels and len(bodies) == 2:
        checks.append(torus_agreement(levels, found[(0, 1)][0], first, second))
    if len(bodies) == 2 and isinstance(first, Convex) and isinstance(second, Convex):
        checks.append(edge_agreement(first, second, found[(0, 1)][0]))
    return {
        "outputs": {"curve_count": {"kind": "count", "exact": len(paths)},
                    "closed_count": {"kind": "count", "exact": sum(c.closed for c in curves)},
                    "isolated_count": {"kind": "count", "exact": sum(len(c.points) == 1 for c in curves)}},
        "checks": checks,
        "scene": {"scheme": task.scheme, "unit": "mm", "initial_step": len(frames) - 1,
                  "method": method_note(family, bodies),
                  "task": task.model_dump(),
                  "result": {"kind": "surface-intersection", "points": [],
                             "curves": [{"closed": c.closed, "points": [as_point(p) for p in c.points]}
                                        for c in curves]},
                  "steps": frames},
    }
