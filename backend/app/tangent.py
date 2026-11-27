"""Tangent plane to a sphere, or to a vertical cylinder or cone, at a point of the surface.

A cylinder or cone with axis x or y is solved here in its own frame, where the axis is vertical; `locate`
then says every coordinate in the world (`frame`), and geometry_tasks carries the plane back.

The point is usually given by one projection: two coordinates, the third is found on the surface.
Where two points share that projection (front and back, or left and right) the side must be named;
the engine does not pick one. The plane is drawn as the textbook does, by two lines through the
point: the horizontal tangent to the parallel circle, and the generator (cylinder, cone) or the
frontal tangent (sphere). Independent checks look at the plane, not at the lines that built it.
"""
from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from typing import Literal

from .geometry import Point3, Vector3

TOLERANCE = 1e-9
Axis = Literal["x", "y", "z"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Surface:
    kind: Literal["sphere", "cylinder", "cone"]
    origin: Point3  # sphere: centre; cylinder and cone: centre of the base
    radius: float
    height: float | None = None

    def radius_at(self, z: float) -> float:
        """Radius of the parallel circle at height z (the sphere's included)."""
        o = self.origin
        if self.kind == "sphere":
            return sqrt(max(self.radius ** 2 - (z - o.z) ** 2, 0.0))
        if self.kind == "cylinder":
            return self.radius
        return self.radius * (1 - (z - o.z) / self.height)

    def residual(self, p: Point3) -> float:
        """Distance-like error of p from the surface, in millimetres."""
        o = self.origin
        if self.kind == "sphere":
            return abs(hypot(p.x - o.x, p.y - o.y, p.z - o.z) - self.radius)
        return abs(hypot(p.x - o.x, p.y - o.y) - self.radius_at(p.z))

    def normal(self, p: Point3) -> Vector3:
        o = self.origin
        if self.kind == "sphere":
            return Vector3(p.x - o.x, p.y - o.y, p.z - o.z)
        if self.kind == "cylinder":
            return Vector3(p.x - o.x, p.y - o.y, 0.0)
        slope = self.radius / self.height
        return Vector3(p.x - o.x, p.y - o.y, slope * self.radius_at(p.z))

    @property
    def apex(self) -> Point3:
        return Point3(self.origin.x, self.origin.y, self.origin.z + self.height)


def locate(surface: Surface, given: dict[str, float | None], side: Literal["max", "min"] | None,
           frame=None) -> Point3:
    """The surface point with the given coordinates; the missing one is solved, never assumed.

    With `frame` (a RoundBody whose axis is not z) the coordinates are local and every message says the
    world's: the name and value of each coordinate, and the side as the world sees it."""
    turned = frame is not None and frame.axis != "z"

    def said(axis, value):
        return frame.world_value(axis, value) if turned else (axis, value)

    missing = [axis for axis in "xyz" if given.get(axis) is None]
    require(len(missing) <= 1, "Задайте щонайменше дві координати точки: одна проєкція точки "
                               "на поверхні визначає її з точністю до вибору боку.")
    o = surface.origin
    if not missing:
        point = Point3(given["x"], given["y"], given["z"])
    else:
        axis = missing[0]
        if axis == "z":
            require(surface.kind != "cylinder",
                    "Висота точки на бічній поверхні вертикального циліндра за планом не визначається: "
                    "уся твірна проєктується в одну точку. Задайте z." if not turned else
                    f"Координата {said('z', 0)[0]} точки на бічній поверхні циліндра за проєкцією вздовж його осі "
                    f"не визначається: уся твірна проєктується в одну точку. Задайте {said('z', 0)[0]}.")
            rho = hypot(given["x"] - o.x, given["y"] - o.y)
            if surface.kind == "cone":
                require(rho <= surface.radius + TOLERANCE,
                        f"Точка ({given['x']:g}; {given['y']:g}) на плані лежить поза основою конуса." if not turned
                        else "Точка (" + "; ".join("{} = {:g}".format(*said(a, given[a])) for a in "xy")
                        + ") у проєкції вздовж осі лежить поза основою конуса.")
                point = Point3(given["x"], given["y"], o.z + surface.height * (1 - rho / surface.radius))
            else:
                square = surface.radius ** 2 - rho ** 2
                require(square >= -TOLERANCE, "Проєкція точки на плані лежить поза обрисом сфери.")
                point = Point3(given["x"], given["y"], solve_side(o.z, square, side, "z", said))
        else:
            z = given["z"]
            known = "y" if axis == "x" else "x"
            r = surface.radius_at(z)
            require(surface.kind == "sphere" or o.z - TOLERANCE <= z <= o.z + surface.height + TOLERANCE,
                    f"Висота z = {z:g} мм поза бічною поверхнею тіла." if not turned else
                    "Координата {} = {:g} мм поза бічною поверхнею тіла.".format(*said("z", z)))
            require(surface.kind != "sphere" or abs(z - o.z) <= surface.radius + TOLERANCE,
                    f"Висота z = {z:g} мм поза сферою.")
            offset = given[known] - (o.x if known == "x" else o.y)
            square = r * r - offset * offset
            require(square >= -TOLERANCE, "Пряма зв'язку при {} = {:g} мм не перетинає ".format(*said(known, given[known]))
                                          + f"паралель радіуса {r:g} мм: точки на поверхні немає.")
            value = solve_side(o.x if axis == "x" else o.y, square, side, axis, said)
            point = Point3(value, given["y"], z) if axis == "x" else Point3(given["x"], value, z)
    require(all(isfinite(v) for v in point), "Координати точки мають бути скінченними.")
    scale = max(1.0, surface.radius)
    shown = frame.to_world(point) if turned else point
    require(surface.residual(point) <= 1e-7 * scale,
            f"Точка ({shown.x:g}; {shown.y:g}; {shown.z:g}) не лежить на поверхні: відхилення "
            f"{surface.residual(point):.3g} мм.")
    if surface.kind != "sphere":
        require(surface.origin.z - TOLERANCE <= point.z <= surface.origin.z + surface.height + TOLERANCE,
                "Точка лежить на продовженні поверхні за межами тіла.")
        require(surface.kind != "cone" or point.z < surface.apex.z - TOLERANCE,
                "У вершині конуса дотичної площини немає: це особлива точка поверхні.")
    return point


def solve_side(center: float, square: float, side, axis: str, said=None) -> float:
    """`side` is local here; the caller has already turned the world's min/max for a reversed axis."""
    root = sqrt(max(square, 0.0))
    if root <= TOLERANCE:
        return center
    if side is None:
        name, low = said(axis, center - root) if said else (axis, center - root)
        _, high = said(axis, center + root) if said else (axis, center + root)
        low, high = sorted((low, high))
        raise ValueError(f"Заданій проєкції відповідають дві точки поверхні: {name} = {low:.6g} і "
                         f"{high:.6g} мм. Укажіть side=min або side=max.")
    return center + root if side == "max" else center - root


@dataclass(frozen=True)
class Tangent:
    point: Point3
    normal: Vector3  # unit
    lines: tuple[tuple[str, Vector3], ...]  # (name, unit direction) of the two defining lines
    checks: tuple[dict, ...]

    def equation(self) -> str:
        n, p = self.normal, self.point
        d = n.x * p.x + n.y * p.y + n.z * p.z
        terms = " ".join(f"{'+' if value >= 0 else '−'} {abs(value):.6g}·{axis}"
                         for value, axis in zip(n, "xyz") if abs(value) > TOLERANCE)
        return f"{terms.lstrip('+ ')} = {d:.6g}"


def tangent_plane(surface: Surface, point: Point3) -> Tangent:
    n = surface.normal(point)
    require(hypot(*n) > TOLERANCE, "Нормаль у цій точці не визначена.")
    n = n.unit()
    horizontal = n.cross(Vector3(0, 0, 1))
    if hypot(*horizontal) <= TOLERANCE:
        # The pole of a sphere: the tangent plane is horizontal, any two level lines span it.
        lines = (("h", Vector3(1, 0, 0)), ("f", Vector3(0, 1, 0)))
    elif surface.kind == "sphere":
        frontal = n.cross(Vector3(0, 1, 0))
        second = ("f", frontal.unit()) if hypot(*frontal) > TOLERANCE else ("p", n.cross(Vector3(1, 0, 0)).unit())
        lines = (("h", horizontal.unit()), second)
    elif surface.kind == "cylinder":
        lines = (("h", horizontal.unit()), ("l", Vector3(0, 0, 1)))
    else:
        lines = (("h", horizontal.unit()), ("l", point.to(surface.apex).unit()))
    checks = verify(surface, point, n, lines)
    return Tangent(point, n, lines, checks)


def verify(surface: Surface, point: Point3, n: Vector3, lines) -> tuple[dict, ...]:
    """Checks on the plane itself, each against a property that does not use its construction."""
    def plane_distance(q: Point3) -> float:
        return abs(n.dot(point.to(q)))

    spanned = n.cross(lines[0][1]).dot(lines[1][1])  # nonzero iff the two lines are not parallel
    checks = [
        {"name": "point_on_surface", "passed": surface.residual(point) < 1e-7, "residual_mm": surface.residual(point),
         "note": "Точка дотику лежить на поверхні."},
        {"name": "lines_span_plane", "passed": all(abs(n.dot(d)) < 1e-12 for _, d in lines) and abs(spanned) > 1e-6,
         "note": "Обидві прямі лежать у площині й перетинаються, тобто задають її."},
    ]
    o = surface.origin
    if surface.kind == "sphere":
        gap = abs(plane_distance(o) - surface.radius)
        checks.append({"name": "tangent_distance", "passed": gap < 1e-7, "residual_mm": gap,
                       "note": "Відстань від центра сфери до площини дорівнює радіусу."})
    elif surface.kind == "cylinder":
        gap = abs(plane_distance(o) - surface.radius)
        checks.append({"name": "tangent_distance", "passed": gap < 1e-7 and abs(n.z) < 1e-12, "residual_mm": gap,
                       "note": "Площина паралельна осі циліндра, а її відстань до осі дорівнює радіусу."})
    else:
        through_apex = plane_distance(surface.apex)
        gap = abs(plane_distance(o) - surface.radius * surface.height / hypot(surface.radius, surface.height))
        checks.append({"name": "tangent_distance", "passed": through_apex < 1e-7 and gap < 1e-7,
                       "residual_mm": max(through_apex, gap),
                       "note": "Площина проходить через вершину конуса, а центр основи віддалений від неї "
                               "на r·h/√(r²+h²) — як від кожної дотичної площини конуса."})
    return tuple(checks)


# --- Tangent planes given by a condition ------------------------------------------------------------
# Each condition is reduced to the contact points; the plane at a contact point is then the ordinary
# tangent plane, and its checks are the ordinary ones plus the condition itself.


def _unit(v: Vector3) -> Vector3:
    return v.unit()


def _offset(a: Point3, b: Point3) -> Vector3:
    return a.to(b)


def _turned(e1: Vector3, e2: Vector3, cosine: float) -> list[Vector3]:
    sine = sqrt(max(0.0, 1 - cosine * cosine))
    signs = (1.0,) if sine < 1e-12 else (1.0, -1.0)
    return [Vector3(*(cosine * a + s * sine * b for a, b in zip(e1, e2))) for s in signs]


def contacts_through_line(surface: Surface, a: Point3, b: Point3) -> list[Point3]:
    """Sphere: planes through line AB at distance R from the centre — two, one, or none.

    A cylinder's tangent plane is parallel to its axis and a cone's goes through its apex. A line parallel to
    the axis (through the apex) leaves the planes through one of its points; any other line fixes the only
    candidate plane, which is tangent only when it is at the right distance — one plane or none."""
    if surface.kind != "sphere":
        return _round_through_line(surface, a, b)
    d = _unit(_offset(a, b))
    w = _offset(surface.origin, a)
    across = Vector3(*(c - w.dot(d) * e for c, e in zip(w, d)))
    distance = hypot(*across)
    require(distance >= surface.radius - TOLERANCE,
            f"Пряма перетинає сферу (відстань від центра {distance:.4g} мм < R = {surface.radius:g} мм): "
            "дотичної площини через неї немає.")
    e1 = across.scaled(1 / distance)
    e2 = d.cross(e1)
    normals = _turned(e1, e2, min(1.0, surface.radius / distance))
    return [surface.origin.translated(n.scaled(surface.radius)) for n in normals]


def _round_through_line(surface: Surface, a: Point3, b: Point3) -> list[Point3]:
    d = _offset(a, b)
    size = hypot(*d)
    require(size > TOLERANCE, "Точки a і b прямої збігаються.")
    o, r = surface.origin, surface.radius
    if surface.kind == "cylinder":
        across = hypot(d.x, d.y)
        if across <= 1e-9 * size:
            return contacts_through_point(surface, a)
        n = Vector3(d.y / across, -d.x / across, 0.0)  # the plane through the line, parallel to the axis
        gap = n.dot(_offset(o, a))
        require(abs(abs(gap) - r) <= 1e-7 * max(1.0, r),
                f"Дотична площина циліндра паралельна його осі, а єдина така площина через пряму віддалена від осі "
                f"на {abs(gap):.6g} мм, не на R = {r:g} мм: дотичної площини через цю пряму немає. Через пряму, "
                "паралельну осі, їх дві.")
        return [Point3(o.x + n.x * gap, o.y + n.y * gap, o.z + surface.height / 2)]
    s = surface.apex
    if hypot(*_offset(s, a).cross(d)) <= 1e-9 * size * max(1.0, hypot(*_offset(s, a))):
        # The line goes through the apex: every plane through it and a tangent generator.
        if abs(d.z) <= 1e-9 * size:
            return contacts_parallel_line(surface, d)
        return contacts_through_point(surface, s.translated(d.scaled(-surface.height / d.z)))
    n = d.cross(_offset(s, a))  # the plane through the line and the apex
    m = Vector3(n.x, n.y, 0.0)
    require(hypot(*m) > TOLERANCE, "Площина через пряму й вершину паралельна основі: вона не дотикається конуса.")
    value = n.dot(_offset(s, o))
    contact = o.translated(m.scaled(-value / m.dot(m)))
    gap = hypot(contact.x - o.x, contact.y - o.y)
    require(abs(gap - r) <= 1e-7 * max(1.0, r),
            f"Дотична площина конуса проходить через вершину, а єдина площина через пряму й вершину перетинає площину "
            f"основи по прямій на відстані {gap:.6g} мм від центра, не R = {r:g} мм: дотичної площини через цю "
            "пряму немає. Через пряму, що проходить через вершину, їх дві.")
    return [contact]


def contacts_parallel(surface: Surface, normal: Vector3) -> list[Point3]:
    """Tangent planes parallel to a given plane. Sphere: the ends of the diameter along the normal. Cylinder: the
    plane must be parallel to the axis, then the ends of the base diameter along the normal. Cone: the only
    candidate goes through the apex; it is tangent when its trace on the base plane touches the base circle."""
    m = _unit(normal)
    o, r = surface.origin, surface.radius
    if surface.kind == "sphere":
        return [o.translated(m.scaled(sign * r)) for sign in (1, -1)]
    if surface.kind == "cylinder":
        require(abs(m.z) <= 1e-9, "Дотична площина циліндра паралельна його осі, а задана площина — ні: паралельної "
                                  "їй дотичної площини немає.")
        across = hypot(m.x, m.y)
        return [Point3(o.x + sign * r * m.x / across, o.y + sign * r * m.y / across, o.z + surface.height / 2)
                for sign in (1, -1)]
    s = surface.apex
    across = hypot(m.x, m.y)
    require(across > 1e-9, "Задана площина паралельна основі конуса: площина через вершину, паралельна їй, "
                           "дотикається конуса лише у вершині.")
    value = m.dot(_offset(s, o))
    contact = o.translated(Vector3(m.x, m.y, 0.0).scaled(-value / (across * across)))
    gap = hypot(contact.x - o.x, contact.y - o.y)
    require(abs(gap - r) <= 1e-7 * max(1.0, r),
            f"Дотична площина конуса проходить через вершину, а площина через вершину, паралельна заданій, перетинає "
            f"площину основи на відстані {gap:.6g} мм від центра, не R = {r:g} мм: паралельної їй дотичної площини "
            "немає.")
    return [contact]


def contacts_through_point(surface: Surface, p: Point3) -> list[Point3]:
    """Cylinder or cone with a vertical axis: tangent planes through a point outside the surface.

    A cylinder's tangent plane contains a generator, so it is vertical: the tangents from the point's
    plan to the base circle give it. A cone's contains the apex, so it holds the line SP; that line
    meets the base plane at Q, and the tangents from Q to the base circle give the generators.
    """
    require(surface.kind in ("cylinder", "cone"),
            "Через точку поза поверхнею рушій будує дотичні площини до циліндра й конуса; для сфери їх "
            "безліч — задайте ще пряму (through-line) або напрям (parallel-to-plane).")
    o = surface.origin
    if surface.kind == "cylinder":
        foot, level = Point3(p.x, p.y, o.z), p.z
    else:
        s = surface.apex
        require(abs(p.z - s.z) > TOLERANCE, "Точка на висоті вершини: пряма SP паралельна основі; такий випадок "
                                            "рушій не розв'язує.")
        t = (o.z - s.z) / (p.z - s.z)
        foot, level = Point3(s.x + t * (p.x - s.x), s.y + t * (p.y - s.y), o.z), o.z
    planar = Vector3(foot.x - o.x, foot.y - o.y, 0.0)
    distance = hypot(*planar)
    require(distance > surface.radius + TOLERANCE,
            "Точка всередині поверхні або на ній (для конуса — пряма SP перетинає основу): дотичної площини через "
            "неї не існує або вона єдина в самій точці; задайте точку поза тілом.")
    e1 = planar.scaled(1 / distance)
    e2 = Vector3(-e1.y, e1.x, 0.0)
    if surface.kind == "cylinder":
        level = min(max(level, o.z), o.z + surface.height)
        if abs(level - o.z) < TOLERANCE or abs(level - o.z - surface.height) < TOLERANCE:
            level = o.z + surface.height / 2
    return [Point3(o.x + surface.radius * n.x, o.y + surface.radius * n.y, level)
            for n in _turned(e1, e2, surface.radius / distance)]


def contacts_parallel_line(surface: Surface, d: Vector3) -> list[Point3]:
    """Cylinder or cone with a vertical axis: tangent planes parallel to a line of direction d.

    A cylinder's plane holds a generator and d, so its normal is across both: the contacts are the ends of the
    base diameter across d's plan. A cone's plane holds the apex, so it holds the line through S parallel to d;
    its trace Q on the base plane gives the tangents to the base circle — or, when d is parallel to the base, the
    tangents parallel to d.
    """
    require(surface.kind in ("cylinder", "cone"),
            "Дотичних площин сфери, паралельних прямій, безліч: кожна містить напрям прямої, а їхні точки дотику "
            "заповнюють велике коло, перпендикулярне до неї. Задайте пряму, через яку проходить площина "
            "(through-line), або площину, якій вона паралельна (parallel-to-plane).")
    size = hypot(*d)
    require(size > TOLERANCE, "Напрям прямої нульовий: задайте дві різні точки a і b.")
    o, r = surface.origin, surface.radius
    across = hypot(d.x, d.y)
    if surface.kind == "cylinder":
        require(across > 1e-9 * size, "Пряма паралельна осі циліндра: кожна його дотична площина їй паралельна — "
                                     "розв'язків безліч. Задайте ще точку, через яку проходить площина.")
        n = Vector3(-d.y / across, d.x / across, 0.0)
        level = o.z + surface.height / 2
        return [Point3(o.x + sign * r * n.x, o.y + sign * r * n.y, level) for sign in (1, -1)]
    s = surface.apex
    if abs(d.z) <= 1e-9 * size:
        n = Vector3(-d.y / across, d.x / across, 0.0)
        return [Point3(o.x + sign * r * n.x, o.y + sign * r * n.y, o.z) for sign in (1, -1)]
    t = (o.z - s.z) / d.z
    q = Point3(s.x + t * d.x, s.y + t * d.y, o.z)
    distance = hypot(q.x - o.x, q.y - o.y)
    require(distance >= r - TOLERANCE,
            f"Пряма через вершину, паралельна заданій, перетинає основу всередині кола (слід Q на відстані "
            f"{distance:.4g} мм < R = {r:g} мм від центра): вона проходить крізь конус, і дотичної площини, "
            "паралельної прямій, немає.")
    if distance <= r + TOLERANCE:
        return [q]
    return contacts_through_point(surface, q)


def condition_check(tangent: Tangent, condition: str, given) -> dict:
    n = tangent.normal
    if condition == "parallel-to-line":
        gap = abs(n.dot(_unit(given)))
        return {"name": "condition_parallel_line", "passed": gap < 1e-9, "residual": gap,
                "note": "Нормаль дотичної площини перпендикулярна до напряму прямої: площина їй паралельна."}
    if condition == "parallel-to-plane":
        m = _unit(given)
        gap = hypot(*n.cross(m))
        return {"name": "condition_parallel", "passed": gap < 1e-9, "residual": gap,
                "note": "Нормаль дотичної площини паралельна нормалі заданої площини."}
    points = given if isinstance(given, tuple) else (given,)
    gap = max(abs(n.dot(tangent.point.to(q))) for q in points)
    return {"name": "condition_contains", "passed": gap < 1e-7, "residual_mm": gap,
            "note": "Задана пряма (обидві її точки) чи точка лежить у дотичній площині."}
