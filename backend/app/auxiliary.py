"""Textbook constructions for intersecting surfaces: auxiliary cutting planes and concentric spheres.

A plane cuts a sphere in a circle; a cylinder in a circle when it is perpendicular to the axis and
in generators when parallel to it; a cone in a circle when perpendicular to the axis and in
generators when it passes through the apex. A sphere centred on an axis cuts that body of
revolution in circles. A family of auxiliary surfaces that cuts both bodies only in such simple
lines turns the curve into points found with a compass and a ruler — and such a family exists for
every pair of these bodies:

* parallel planes, when every non-spherical axis is parallel or perpendicular to their normal in
  the way the table above allows — parallel axes, a sphere with anything, two cylinders;
* a pencil of planes through the line joining two apexes, or through an apex parallel to a
  cylinder's axis — two cones, or a cone and a cylinder in general position;
* concentric spheres about the point where two axes meet.

The family is chosen by these rules, never by a table of exercises. Its points are checked twice:
on both surfaces, and on the curve the tracer found independently.
"""
from dataclasses import dataclass
from math import acos, atan2, cos, pi, sin, sqrt, tau

import numpy as np

from .revolution import Solid, frame, unit

PARALLEL = 1e-9


@dataclass(frozen=True, eq=False)
class Circle:
    center: np.ndarray
    normal: np.ndarray
    radius: float

    def points(self, count=181):
        u, v = frame(self.normal)
        return [self.center + self.radius * (cos(t) * u + sin(t) * v) for t in np.linspace(0, tau, count)]


@dataclass(frozen=True, eq=False)
class Generator:
    start: np.ndarray
    end: np.ndarray

    def points(self, count=2):
        return [self.start, self.end]


@dataclass(frozen=True)
class Family:
    kind: str                 # "parallel", "pencil" or "spheres"
    origin: np.ndarray        # a point of every plane's line or normal; the spheres' centre
    direction: np.ndarray     # parallel: the common normal; pencil: the line every plane contains
    reason: str

    def surface(self, value):
        """The auxiliary plane (point, normal) or sphere (centre, radius) at a parameter value."""
        if self.kind == "parallel":
            return "plane", self.origin + value * self.direction, self.direction
        if self.kind == "spheres":
            return "sphere", self.origin, value
        u, v = frame(self.direction)
        inside = cos(value) * u + sin(value) * v
        return "plane", self.origin, unit(np.cross(self.direction, inside))

    def parameter(self, point):
        offset = np.asarray(point) - self.origin
        if self.kind == "parallel":
            return float(offset @ self.direction)
        if self.kind == "spheres":
            return float(np.linalg.norm(offset))
        u, v = frame(self.direction)
        return atan2(float(offset @ v), float(offset @ u)) % pi


def parallel(a, b):
    return float(np.linalg.norm(np.cross(a, b))) < PARALLEL


def across(a, b):
    return abs(float(a @ b)) < PARALLEL


def apex(solid):
    return solid.base + solid.height * solid.axis


def planes_cut_simply(solid, normal):
    """Whether every plane with this normal cuts the body in circles or generators."""
    if solid.kind in ("sphere", "polyhedron"):
        return True
    if solid.kind == "cylinder":
        return parallel(normal, solid.axis) or across(normal, solid.axis)
    return parallel(normal, solid.axis)


def pencil_cuts_simply(solid, point, direction):
    """Whether every plane through the line (point, direction) cuts the body simply."""
    if solid.kind in ("sphere", "polyhedron"):
        return True
    if solid.kind == "cylinder":
        return parallel(direction, solid.axis)
    offset = apex(solid) - point
    return float(np.linalg.norm(np.cross(offset, direction))) < PARALLEL * max(1.0, solid.scale)


def standing(normal):
    """How the planes show on the standard views: 2 level, 1 projecting, 0 general."""
    zeros = sum(abs(float(c)) < PARALLEL for c in normal)
    return 2 if zeros == 2 else 1 if zeros == 1 else 0


def families(first, second):
    """Families of auxiliary surfaces that cut both bodies simply, the textbook's choice first."""
    solids = (first, second)
    found = []
    # A plane cuts a polyhedron in straight lines whatever its direction, so only bodies of
    # revolution constrain the family; with none of them, level planes are the textbook choice.
    normals = [s.axis for s in solids if s.kind in ("cylinder", "cone")]
    if all(s.kind in ("sphere", "polyhedron") for s in solids) and "polyhedron" in (first.kind, second.kind):
        normals.append(np.array([0., 0., 1.]))
    if len(normals) == 2 and not parallel(*normals):
        normals.append(unit(np.cross(*normals)))
    if first.kind == second.kind == "sphere" and np.linalg.norm(second.base - first.base) > 1e-9:
        normals.append(unit(second.base - first.base))
    seen = []
    for normal in normals:
        normal = unit(normal)
        if any(parallel(normal, other) for other in seen):
            continue
        seen.append(normal)
        if all(planes_cut_simply(s, normal) for s in solids):
            found.append((standing(normal), Family(
                "parallel", np.zeros(3), normal, parallel_reason(solids, normal))))
    found.sort(key=lambda item: -item[0])
    ranked = [family for score, family in found if score > 0]
    general = [family for score, family in found if score == 0]
    meeting = axes_meet(first, second)
    if meeting is not None:
        ranked.append(Family("spheres", meeting, np.zeros(3),
                             "Осі тіл перетинаються, тому сфера з центром у їхній спільній точці перетинає "
                             "кожне тіло обертання по колах — це спосіб концентричних сфер."))
    cones = [s for s in solids if s.kind == "cone"]
    cylinders = [s for s in solids if s.kind == "cylinder"]
    line = None
    if len(cones) == 2 and np.linalg.norm(apex(cones[1]) - apex(cones[0])) > 1e-9:
        line = (apex(cones[0]), unit(apex(cones[1]) - apex(cones[0])),
                "Площини пучка проходять через пряму, що сполучає вершини конусів, тому перетинають "
                "обидва конуси по твірних.")
    elif len(cones) == 1 and cylinders:
        line = (apex(cones[0]), cylinders[0].axis,
                "Площини пучка проходять через вершину конуса паралельно осі циліндра, тому перетинають "
                "конус і циліндр по твірних.")
    if line and all(pencil_cuts_simply(s, line[0], line[1]) for s in solids):
        ranked.append(Family("pencil", line[0], line[1], line[2]))
    return ranked + general


def parallel_reason(solids, normal):
    names = {"sphere": "сферу по колу", "cylinder": None, "cone": "конус по колу",
             "polyhedron": "багатогранник по многокутнику"}
    parts = []
    for solid in solids:
        if solid.kind == "cylinder":
            parts.append("циліндр по колу" if parallel(normal, solid.axis) else "циліндр по двох твірних")
        else:
            parts.append(names[solid.kind])
    where = {2: "площини рівня", 1: "проєціювальні площини", 0: "площини загального положення"}[standing(normal)]
    return (f"Допоміжні {where} з нормаллю [{', '.join(f'{c:.4g}' for c in normal)}] перетинають "
            f"{parts[0]}, а {parts[1]}.")


def axes_meet(first, second):
    """The common point of two non-parallel coplanar axes, if both bodies have one."""
    if {first.kind, second.kind} & {"sphere", "polyhedron"}:
        return None
    a, b = first.axis, second.axis
    normal = np.cross(a, b)
    if np.linalg.norm(normal) < PARALLEL:
        return None
    gap = second.base - first.base
    if abs(float(gap @ normal)) > 1e-7 * max(first.scale, second.scale) * float(np.linalg.norm(normal)):
        return None
    along = float(np.cross(gap, b) @ normal / (normal @ normal))
    return first.base + along * a


def lines_on(solid, surface, tolerance):
    """The circles or generators an auxiliary plane or sphere cuts from a finite body."""
    kind, center, value = surface
    if solid.kind == "polyhedron":
        return ([Generator(a, b) for a, b in solid.section_segments(center, value)] if kind == "plane" else [])
    if solid.kind == "sphere":
        if kind == "plane":
            height = float((solid.base - center) @ value)
            return ([Circle(solid.base - height * value, value, sqrt(max(0.0, solid.radius ** 2 - height ** 2)))]
                    if abs(height) <= solid.radius + tolerance else [])
        gap = solid.base - center
        distance = float(np.linalg.norm(gap))
        if distance < 1e-12:
            return []
        normal = gap / distance
        offset = (value ** 2 - solid.radius ** 2 + distance ** 2) / (2 * distance)
        radius2 = value ** 2 - offset ** 2
        return [Circle(center + offset * normal, normal, sqrt(radius2))] if radius2 > 0 else []
    if kind == "sphere":
        along = float((center - solid.base) @ solid.axis)
        if solid.kind == "cylinder":
            if value <= solid.radius:
                return []
            shift = sqrt(value ** 2 - solid.radius ** 2)
            levels = [along - shift, along + shift]
        else:
            # Points of the cone at axial z satisfy rim(z)² + (z − along)² = value².
            slope = solid.radius / solid.height
            a = slope ** 2 + 1
            b = -2 * (slope ** 2 * solid.height + along)
            c = slope ** 2 * solid.height ** 2 + along ** 2 - value ** 2
            discriminant = b * b - 4 * a * c
            levels = [] if discriminant < 0 else [(-b - s * sqrt(discriminant)) / (2 * a) for s in (1, -1)]
        return [Circle(solid.base + z * solid.axis, solid.axis, solid.rim(z)) for z in levels
                if -tolerance <= z <= solid.height + tolerance and solid.rim(z) > tolerance]
    normal = value
    if parallel(normal, solid.axis):
        z = float((center - solid.base) @ solid.axis)
        if -tolerance <= z <= solid.height + tolerance and solid.rim(z) > tolerance:
            return [Circle(solid.base + z * solid.axis, solid.axis, solid.rim(z))]
        return []
    if solid.kind == "cylinder":
        distance = float((solid.base - center) @ normal)
        side = unit(np.cross(normal, solid.axis))
        return chord(solid.base - distance * normal, side, solid.radius, abs(distance), tolerance,
                     lambda foot: Generator(foot, foot + solid.height * solid.axis))
    # A plane through the apex meets the base plane in a line; where that line crosses the base
    # circle are the feet of the two generators. The foot of the perpendicular from the base
    # centre onto the cutting plane would be wrong: it leaves the base plane unless the cutting
    # plane contains the axis.
    side = unit(np.cross(normal, solid.axis))
    inward = np.cross(solid.axis, side)
    shift = float((center - solid.base) @ normal) / float(inward @ normal)
    return chord(solid.base + shift * inward, side, solid.radius, abs(shift), tolerance,
                 lambda foot: Generator(foot, apex(solid)))


def chord(middle, side, radius, distance, tolerance, make):
    """The one or two lines through the ends of a chord at `distance` from a circle's centre.

    A tangent level gives one line, not none: the extreme points of the curve sit on such levels.
    """
    if distance > radius + tolerance:
        return []
    half = sqrt(max(0.0, radius ** 2 - distance ** 2))
    if half <= tolerance:
        return [make(middle)]
    return [make(middle + s * half * side) for s in (-1, 1)]


def meet(first, second, tolerance):
    """Common points of two simple lines lying on one auxiliary surface."""
    if isinstance(first, Generator) and isinstance(second, Generator):
        return segments(first, second, tolerance)
    if isinstance(first, Circle) and isinstance(second, Circle):
        return circles(first, second, tolerance)
    line, ring = (first, second) if isinstance(first, Generator) else (second, first)
    return line_circle(line, ring, tolerance)


def segments(first, second, tolerance):
    d, e = first.end - first.start, second.end - second.start
    w = first.start - second.start
    a, b, c = d @ d, d @ e, e @ e
    gap = a * c - b * b
    if gap < 1e-14 * a * c:
        return []
    s = (b * (e @ w) - c * (d @ w)) / gap
    t = (a * (e @ w) - b * (d @ w)) / gap
    p, q = first.start + s * d, second.start + t * e
    if -1e-9 <= s <= 1 + 1e-9 and -1e-9 <= t <= 1 + 1e-9 and np.linalg.norm(p - q) <= tolerance:
        return [(p + q) / 2]
    return []


def line_circle(line, ring, tolerance):
    d = line.end - line.start
    offset = line.start - ring.center
    rate = float(d @ ring.normal)
    if abs(rate) > 1e-12 * float(np.linalg.norm(d)):
        s = -float(offset @ ring.normal) / rate
        p = line.start + s * d
        ok = -1e-9 <= s <= 1 + 1e-9 and abs(float(np.linalg.norm(p - ring.center)) - ring.radius) <= tolerance
        return [p] if ok else []
    if abs(float(offset @ ring.normal)) > tolerance:
        return []
    a, b, c = d @ d, 2 * (offset @ d), offset @ offset - ring.radius ** 2
    discriminant = b * b - 4 * a * c
    if discriminant < -tolerance * a:
        return []
    root = sqrt(max(0.0, discriminant))
    return [line.start + s * d for s in {(-b - root) / (2 * a), (-b + root) / (2 * a)} if -1e-9 <= s <= 1 + 1e-9]


def circles(first, second, tolerance):
    """Two circles on one auxiliary plane or sphere: the line of their planes meets both."""
    n, m = first.normal, second.normal
    line = np.cross(n, m)
    if np.linalg.norm(line) < PARALLEL:
        if abs(float((second.center - first.center) @ n)) > tolerance:
            return []
        gap = second.center - first.center
        distance = float(np.linalg.norm(gap))
        if distance < tolerance:
            # One circle cut from both bodies: it is itself the curve, as for two spheres.
            return (first.points(13)[:-1] if abs(first.radius - second.radius) <= tolerance
                    and first.radius > tolerance else [])
        along = (first.radius ** 2 - second.radius ** 2 + distance ** 2) / (2 * distance)
        height2 = first.radius ** 2 - along ** 2
        if height2 < -tolerance * first.radius:
            return []
        axis = gap / distance
        side = unit(np.cross(n, axis))
        height = sqrt(max(0.0, height2))
        return [first.center + along * axis + s * height * side for s in ((-1, 1) if height > 0 else (1,))]
    # A point of the line of the two planes, then the points of that line on the first circle.
    p, q = float(n @ first.center), float(m @ second.center)
    point = (p * np.cross(m, line) + q * np.cross(line, n)) / (line @ line)
    direction = unit(line)
    offset = point - first.center
    b = 2 * float(offset @ direction)
    c = float(offset @ offset) - first.radius ** 2
    discriminant = b * b - 4 * c
    if discriminant < -tolerance * first.radius:
        return []
    root = sqrt(max(0.0, discriminant))
    found = [point + s * direction for s in {(-b - root) / 2, (-b + root) / 2}]
    return [x for x in found if abs(float(np.linalg.norm(x - second.center)) - second.radius) <= tolerance]


def parameter_levels(family, curves, count=5):
    """Levels spanning each curve: its two extremes along the family and equal steps between.

    Per curve, because two branches can lie at different heights, and one span covering both
    would spend its levels in the empty gap between them. Levels shared by branches merge.
    """
    levels = []
    for curve in curves:
        values = [family.parameter(p) for p in curve.points]
        if family.kind == "pencil":
            ordered = sorted(values)
            gaps = [(ordered[(i + 1) % len(ordered)] - ordered[i]) % pi for i in range(len(ordered))]
            widest = int(np.argmax(gaps))
            low, span = ordered[(widest + 1) % len(ordered)], pi - gaps[widest]
            candidates = [(low + span * i / (count - 1)) % pi for i in range(count)]
        else:
            low, high = min(values), max(values)
            candidates = [low + (high - low) * i / (count - 1) for i in range(count)] if high > low else [low]
        scale = max(1e-9, max(values) - min(values)) if family.kind != "pencil" else 1.0
        for value in candidates:
            if not any(abs(value - other) <= 1e-3 * scale for other in levels):
                levels.append(value)
    return sorted(levels)


def construct(first, second, family, curves, residual, tolerance):
    """For each level: the auxiliary surface, the simple lines it cuts, and their common points."""
    levels = []
    for value in parameter_levels(family, curves):
        surface = family.surface(value)
        left = lines_on(first, surface, tolerance)
        right = lines_on(second, surface, tolerance)
        points = []
        for a in left:
            for b in right:
                for p in meet(a, b, tolerance):
                    if residual(p) <= tolerance and not any(np.linalg.norm(p - q) < tolerance for q in points):
                        points.append(p)
        levels.append({"value": value, "surface": surface, "lines": left + right, "first": left,
                       "second": right, "points": points})
    return levels
