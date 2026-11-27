"""Traces of lines and planes, and the rotation methods of descriptive geometry.

Traces are exact: a line meets a coordinate plane at a rational parameter, a plane meets an axis at
a rational coordinate, so both are computed in Fractions from the decimals as given. The rotation
methods move points rigidly; their results are floating point and checked by what a rigid motion
must preserve (lengths, areas) and by what the goal demands (a level or projecting position).
"""
from dataclasses import dataclass
from fractions import Fraction
from math import atan2, cos, hypot, pi, sin, sqrt

from .geometry import Point3, decimal

AXES = "xyz"
# Π₁ is z = 0 (horizontal), Π₂ is y = 0 (frontal), Π₃ is x = 0 (profile).
TRACE_PLANES = (("H", 2, "Π₁", "горизонтальний"), ("F", 1, "Π₂", "фронтальний"), ("P", 0, "Π₃", "профільний"))
QUADRANTS = {(True, True): "I", (False, True): "II", (False, False): "III", (True, False): "IV"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact_point(p: Point3) -> tuple[Fraction, ...]:
    return tuple(decimal(v) for v in p)


def as_point(values) -> Point3:
    return Point3(*(float(v) for v in values))


def fraction_text(value: Fraction) -> str:
    return f"{value.numerator}" if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


@dataclass(frozen=True)
class Trace:
    name: str          # H, F or P
    plane: str         # Π₁, Π₂, Π₃
    point: tuple[Fraction, ...] | None
    parameter: Fraction | None
    note: str


def line_traces(a: Point3, b: Point3) -> tuple[list[Trace], list[str]]:
    """Points where line AB pierces Π₁, Π₂, Π₃, and the quadrants (between Π₁ and Π₂) it crosses."""
    A, B = exact_point(a), exact_point(b)
    d = tuple(q - p for p, q in zip(A, B))
    require(any(d), "Точки A і B збігаються: вони не задають прямої.")
    traces = []
    for name, axis, plane, adjective in TRACE_PLANES:
        if d[axis] == 0:
            traces.append(Trace(name, plane, None, None,
                                f"Пряма паралельна {plane} ({AXES[axis]} = {fraction_text(A[axis])} стало): "
                                f"{adjective} слід не існує."))
            continue
        t = -A[axis] / d[axis]
        point = tuple(p + t * q for p, q in zip(A, d))
        traces.append(Trace(name, plane, point, t,
                            f"{adjective.capitalize()} слід {name}: {AXES[axis]} = 0 при t = {fraction_text(t)}, "
                            f"{name}({', '.join(fraction_text(v) for v in point)})."))
    # Quadrants are bounded by Π₁ and Π₂ only; the line changes quadrant at its H and F traces.
    cuts = sorted({t.parameter for t in traces[:2] if t.parameter is not None})
    probes = ([cuts[0] - 1] if cuts else [Fraction(0)]) + [(x + y) / 2 for x, y in zip(cuts, cuts[1:])] + \
             ([cuts[-1] + 1] if cuts else [])
    quadrants = []
    for t in probes:
        y, z = A[1] + t * d[1], A[2] + t * d[2]
        name = QUADRANTS[(y > 0, z > 0)] if y != 0 and z != 0 else None
        if name and name not in quadrants:
            quadrants.append(name)
    return traces, quadrants


@dataclass(frozen=True)
class PlaneTraces:
    normal: tuple[Fraction, ...]
    offset: Fraction                                  # n·p = offset
    vanishing: dict                                   # axis letter → point on that axis or None
    lines: dict                                       # h0, f0, p0 → (point, direction) exact, or None


def plane_traces(origin: Point3, normal: Point3) -> PlaneTraces:
    n = exact_point(normal)
    require(any(n), "Нормаль площини не може бути нульовою.")
    o = exact_point(origin)
    offset = sum(a * b for a, b in zip(n, o))
    vanishing = {}
    for axis in range(3):
        if n[axis] == 0:
            vanishing[AXES[axis]] = None
        else:
            point = [Fraction(0)] * 3
            point[axis] = offset / n[axis]
            vanishing[AXES[axis]] = tuple(point)
    lines = {}
    for name, axis in (("h0", 2), ("f0", 1), ("p0", 0)):
        # The trace lies in the coordinate plane where component `axis` is zero.
        others = [i for i in range(3) if i != axis]
        if all(n[i] == 0 for i in others):
            lines[name] = None  # the plane is parallel to this coordinate plane
            continue
        direction = [Fraction(0)] * 3
        i, j = others
        direction[i], direction[j] = -n[j], n[i]
        point = [Fraction(0)] * 3
        k = i if n[i] != 0 else j
        point[k] = offset / n[k]
        lines[name] = (tuple(point), tuple(direction))
    return PlaneTraces(n, offset, vanishing, lines)


def solve_on_plane(traces: PlaneTraces, given: dict) -> tuple[tuple[Fraction, ...], str]:
    """The missing coordinate of a point of the plane, exactly; refused where it is not determined."""
    missing = [axis for axis in AXES if given.get(axis) is None]
    require(len(missing) == 1, "Задайте рівно дві координати точки: третю визначає площина.")
    index = AXES.index(missing[0])
    n = traces.normal
    require(n[index] != 0,
            f"Площина паралельна осі {missing[0]}: усі точки з такими двома координатами лежать на ній або "
            f"жодна; координату {missing[0]} площина не визначає.")
    known = {axis: decimal(given[axis]) for axis in AXES if axis != missing[0]}
    rest = sum(n[AXES.index(axis)] * value for axis, value in known.items())
    value = (traces.offset - rest) / n[index]
    point = tuple(value if axis == missing[0] else known[axis] for axis in AXES)
    return point, missing[0]


# --- Rigid motions -----------------------------------------------------------------------------


def rotate(point: Point3, centre: Point3, axis: int, angle: float) -> Point3:
    """Rotate about the line through `centre` parallel to coordinate axis `axis`."""
    p = [point.x - centre.x, point.y - centre.y, point.z - centre.z]
    i, j = [k for k in range(3) if k != axis]
    c, s = cos(angle), sin(angle)
    p[i], p[j] = c * p[i] - s * p[j], s * p[i] + c * p[j]
    return Point3(centre.x + p[0], centre.y + p[1], centre.z + p[2])


def level_angle(dx: float, dy: float, target: float) -> float:
    """Smallest rotation turning the plan direction (dx, dy) parallel to the direction at `target`."""
    current = atan2(dy, dx)
    candidates = [target - current + k * pi for k in (-2, -1, 0, 1, 2)]
    return min(candidates, key=abs)


def distance(a: Point3, b: Point3) -> float:
    return sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def area(points) -> float:
    """Area of a planar polygon in space."""
    sx = sy = sz = 0.0
    for p, q in zip(points, (*points[1:], points[0])):
        sx += p.y * q.z - p.z * q.y
        sy += p.z * q.x - p.x * q.z
        sz += p.x * q.y - p.y * q.x
    return hypot(sx, sy, sz) / 2


def lengths(points):
    if len(points) == 2:
        return [distance(*points)]
    return [distance(p, q) for p, q in zip(points, (*points[1:], points[0]))]


def rotation_about_projecting(points, axis: str, through: Point3):
    """Rotate a segment about a projecting axis until it is a level line (true length).

    A vertical axis (⊥ Π₁) keeps every height: the plan turns until it is parallel to the x axis,
    the segment becomes frontal, and its frontal projection is true length. An axis ⊥ Π₂ keeps every
    depth: the elevation turns until horizontal, the segment becomes horizontal, the plan is true.
    """
    a, b = points
    index = 2 if axis == "vertical" else 1
    plane = (0, 1) if index == 2 else (0, 2)
    dx, dy = (getattr(b, AXES[k]) - getattr(a, AXES[k]) for k in plane)
    require(hypot(dx, dy) > 1e-12,
            "Відрізок паралельний осі обертання: його проєкція на площину обертання — точка, і обертання "
            "нічого не змінює. Виберіть іншу вісь.")
    angle = level_angle(dx, dy, 0.0)
    moved = tuple(rotate(p, through, index, angle) for p in points)
    return moved, angle


def plane_parallel(points, keep: str, place: tuple[float, float] | None):
    """Move a figure in a plane parallel to Π₁ (keep heights) or Π₂ (keep depths).

    The projection on the kept plane moves rigidly; the goal decides its new direction: a segment
    becomes a level line; a figure's level line becomes projecting, then a second move makes the
    figure level. Returns the moves in order.
    """
    index = 2 if keep == "top" else 1
    plane = (0, 1) if index == 2 else (0, 2)
    if len(points) == 2:
        dx, dy = (getattr(points[1], AXES[k]) - getattr(points[0], AXES[k]) for k in plane)
        require(hypot(dx, dy) > 1e-12, "Проєкція відрізка на площину переміщення — точка: переміщення "
                                       "нічого не дасть. Виберіть іншу площину.")
        angle = level_angle(dx, dy, 0.0)
        return [translate(tuple(rotate(p, points[0], index, angle) for p in points), points[0], place, plane)]
    return figure_moves(points, place)


def translate(points, anchor_before: Point3, place, plane):
    if place is None:
        # Beside the original, so both drawings stay readable.
        span = max(abs(getattr(p, AXES[plane[0]]) - getattr(anchor_before, AXES[plane[0]])) for p in points)
        shift = [0.0, 0.0, 0.0]
        shift[plane[0]] = -(span + 20.0)
    else:
        first = points[0]
        shift = [0.0, 0.0, 0.0]
        shift[plane[0]] = place[0] - getattr(first, AXES[plane[0]])
        shift[plane[1]] = place[1] - getattr(first, AXES[plane[1]])
    return tuple(Point3(p.x + shift[0], p.y + shift[1], p.z + shift[2]) for p in points)


def normal_of(points):
    sx = sy = sz = 0.0
    for p, q in zip(points, (*points[1:], points[0])):
        sx += p.y * q.z - p.z * q.y
        sy += p.z * q.x - p.x * q.z
        sz += p.x * q.y - p.y * q.x
    size = hypot(sx, sy, sz)
    require(size > 1e-9, "Вершини фігури лежать на одній прямій: площини немає.")
    return sx / size, sy / size, sz / size


def figure_moves(points, place):
    """Two plane-parallel moves bringing a flat figure to a horizontal position (true size in plan).

    First, in a plane parallel to Π₁, the plan turns until the figure's horizontals are perpendicular
    to Π₂: the figure becomes frontally projecting. Then, in a plane parallel to Π₂, its elevation —
    now a straight line — turns until horizontal: the figure is level and its plan is true size.
    """
    nx, ny, nz = normal_of(points)
    if hypot(nx, ny) < 1e-12:
        raise ValueError("Фігура вже горизонтальна: її план має натуральну величину, переміщення не потрібне.")
    # Horizontal direction in the figure plane: n × z = (ny, −nx, 0). Turn it parallel to y.
    first = tuple(rotate(p, points[0], 2, level_angle(ny, -nx, pi / 2)) for p in points)
    first = translate(first, points[0], place, (0, 1))
    nx, ny, nz = normal_of(first)
    # The figure is now ⊥ Π₂; its elevation direction is (nz, −nx) in (x, z). Make it horizontal.
    second = tuple(rotate(p, first[0], 1, level_angle(nz, -nx, 0.0)) for p in first)
    second = translate(second, first[0], None, (0, 2))
    return [first, second]


def revolution_into_level(points, about: str):
    """Rotate a flat figure about its horizontal (or frontal) through vertex 1 into a level plane.

    Each vertex turns in a plane perpendicular to that line; its radius is its true distance to the
    line, found by the right-triangle method. The figure lands in the level plane of the line, so the
    view on that plane shows its true size.
    """
    n = normal_of(points)
    index = 2 if about == "horizontal" else 1
    level = [0.0, 0.0, 0.0]
    level[index] = 1.0
    # Direction of the level line: n × e_index, lying in the figure and in the level plane.
    d = (n[1] * level[2] - n[2] * level[1], n[2] * level[0] - n[0] * level[2], n[0] * level[1] - n[1] * level[0])
    size = hypot(*d)
    require(size > 1e-12, "Фігура вже лежить у площині рівня: суміщення не потрібне.")
    d = tuple(c / size for c in d)
    # In the level plane, the direction perpendicular to the line.
    w = (level[1] * d[2] - level[2] * d[1], level[2] * d[0] - level[0] * d[2], level[0] * d[1] - level[1] * d[0])
    pivot = points[0]
    moved, radii = [], []
    for p in points:
        rel = (p.x - pivot.x, p.y - pivot.y, p.z - pivot.z)
        along = sum(a * b for a, b in zip(rel, d))
        foot = tuple(c + along * e for c, e in zip((pivot.x, pivot.y, pivot.z), d))
        offset = tuple(a - b for a, b in zip((p.x, p.y, p.z), foot))
        radius = hypot(*offset)
        # Keep the side the vertex already projects to on the level plane: the smaller rotation.
        side = sum(a * b for a, b in zip(offset, w))
        sign = 1.0 if side >= 0 else -1.0
        moved.append(Point3(*(f + sign * radius * e for f, e in zip(foot, w))))
        radii.append(radius)
    return tuple(moved), d, radii


def motion_checks(before, after, goal: str):
    """What a rigid motion must keep, and whether the goal position is reached."""
    gap = max(abs(x - y) for x, y in zip(lengths(before), lengths(after)))
    checks = [{"name": "lengths_preserved", "passed": gap < 1e-7, "residual_mm": gap,
               "note": "Обертання й переміщення не змінюють довжин."}]
    if len(before) > 2:
        drift = abs(area(before) - area(after))
        checks.append({"name": "area_preserved", "passed": drift < 1e-6 * max(1.0, area(before)),
                       "residual_mm2": drift, "note": "Площа фігури та сама."})
    if goal == "frontal":
        spread = max(p.y for p in after) - min(p.y for p in after)
    elif goal == "horizontal":
        spread = max(p.z for p in after) - min(p.z for p in after)
    else:
        spread = 0.0
    checks.append({"name": "level_position", "passed": spread < 1e-7, "residual_mm": spread,
                   "note": "Нове положення — рівня: відповідна координата всіх точок однакова, "
                           "тому проєкція на паралельну площину натуральна."})
    return checks
