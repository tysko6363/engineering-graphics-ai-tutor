"""A line through a given point fixed by conditions — the classic «пряма за умовами» tasks.

Every condition on a line through A restricts its direction d to a plane: parallel to a plane means
d ⟂ that plane's normal; perpendicular to a line means d ⟂ its direction; meeting a line m means d lies
in the plane through A and m; lying in a plane through A means d ⟂ its normal. Two such restrictions
fix d = n₁ × n₂ exactly, which is why everything here is rational: the inputs are decimals, the answer a
direction of Fractions. A condition «parallel to a line» fixes d alone. Dependent conditions leave a
whole pencil of lines and are reported as such; contradictory ones are refused with the reason.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm

from .geometry import Point3, decimal


def require(condition, message):
    if not condition:
        raise ValueError(message)


Vec = tuple[Fraction, Fraction, Fraction]


def exact(p: Point3) -> Vec:
    return tuple(decimal(v) for v in p)


def sub(a: Vec, b: Vec) -> Vec:
    return tuple(x - y for x, y in zip(a, b))


def dot(a: Vec, b: Vec) -> Fraction:
    return sum(x * y for x, y in zip(a, b))


def cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def primitive(v: Vec) -> Vec:
    """The same direction as the smallest integer vector: (−1200, 0, 0) → (−1, 0, 0)."""
    scale = lcm(*(c.denominator for c in v))
    whole = [int(c * scale) for c in v]
    common = gcd(*whole) or 1
    return tuple(Fraction(c // common) for c in whole)


def fraction_text(value: Fraction) -> str:
    return f"{value.numerator}" if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def text(v) -> str:
    return "(" + "; ".join(f"{float(c):.6g}" for c in v) + ")"


@dataclass(frozen=True)
class Condition:
    kind: str                 # parallel-plane | perpendicular-line | meets-line | parallel-line | in-plane
    normal: Vec | None = None
    point: Vec | None = None
    other: Vec | None = None  # second point of a line

    def describe(self) -> str:
        return {"parallel-plane": "паралельна площині", "perpendicular-line": "перпендикулярна до прямої",
                "meets-line": "перетинає пряму", "parallel-line": "паралельна прямій",
                "in-plane": "лежить у площині"}[self.kind]


def restriction(a: Vec, condition: Condition) -> Vec:
    """The normal of the plane of directions this condition leaves for a line through A."""
    if condition.kind in ("parallel-plane", "in-plane"):
        require(any(condition.normal), "Нормаль площини не може бути нульовою.")
        if condition.kind == "in-plane":
            require(dot(condition.normal, sub(a, condition.point)) == 0,
                    "Точка A не лежить у заданій площині: пряма через A в ній лежати не може.")
        return condition.normal
    direction = sub(condition.other, condition.point)
    require(any(direction), "Пряма умови задана двома однаковими точками.")
    if condition.kind == "perpendicular-line":
        return direction
    # meets-line: the plane through A and the line m.
    normal = cross(direction, sub(condition.point, a))
    require(any(normal), "Точка A лежить на прямій умови: «перетинає» виконується для будь-якої прямої через A, "
                         "задайте іншу умову.")
    return normal


@dataclass(frozen=True)
class Solution:
    a: Vec
    direction: Vec
    meets: tuple[Vec, ...]    # points where the result meets the lines of meets-line conditions
    checks: tuple[dict, ...]
    note: str


def solve(a: Vec, conditions: list[Condition]) -> Solution:
    parallel = [c for c in conditions if c.kind == "parallel-line"]
    others = [c for c in conditions if c.kind != "parallel-line"]
    if parallel:
        require(len(conditions) == 1, "Умова «паралельна прямій» сама визначає напрям; інші умови тоді зайві або "
                                      "суперечать їй. Залиште одну.")
        direction = sub(parallel[0].other, parallel[0].point)
        require(any(direction), "Пряма умови задана двома однаковими точками.")
        how = "напрям узято з прямої, якій шукана паралельна"
    else:
        require(len(others) == 2, "Пряму через точку визначають рівно дві умови (або одна «паралельна прямій»).")
        n1, n2 = (restriction(a, c) for c in others)
        direction = cross(n1, n2)
        require(any(direction), "Умови залежні: обидві залишають ту саму площину напрямів, тож розв'язків безліч "
                                "(пучок прямих). Потрібна ще одна незалежна умова.")
        how = ("кожна умова залишає площину можливих напрямів; напрям — перетин цих площин, векторний добуток "
               f"їхніх нормалей {text(n1)} × {text(n2)}")
    direction = primitive(direction)
    meets, checks = [], []
    for condition in conditions:
        checks.append(check(a, direction, condition))
        if condition.kind == "meets-line":
            meets.append(meeting(a, direction, condition))
    note = f"Пряма через A з напрямом {text(direction)}: {how}."
    return Solution(a, direction, tuple(meets), tuple(checks), note)


def meeting(a: Vec, d: Vec, condition: Condition) -> Vec:
    """Where the result meets line m; refused if they are parallel (no common point)."""
    e = sub(condition.other, condition.point)
    w = cross(d, e)
    require(any(w), "Знайдена пряма паралельна прямій умови «перетинає»: спільної точки немає, задача не має "
                    "розв'язку з цими умовами.")
    # a + t d = p + s e  →  t = ((p − a) × e)·(d × e) / |d × e|²
    t = dot(cross(sub(condition.point, a), e), w) / dot(w, w)
    return tuple(x + t * y for x, y in zip(a, d))


def check(a: Vec, d: Vec, condition: Condition) -> dict:
    """Each condition verified exactly on the answer, independently of how it was found."""
    if condition.kind in ("parallel-plane", "in-plane"):
        residual = dot(d, condition.normal)
        passed = residual == 0 and (condition.kind != "in-plane"
                                    or dot(condition.normal, sub(a, condition.point)) == 0)
    elif condition.kind == "perpendicular-line":
        residual = dot(d, sub(condition.other, condition.point))
        passed = residual == 0
    elif condition.kind == "parallel-line":
        residual = max(abs(c) for c in cross(d, sub(condition.other, condition.point)))
        passed = residual == 0
    else:
        e = sub(condition.other, condition.point)
        residual = dot(sub(condition.point, a), cross(d, e))  # coplanar ⇔ mixed product is zero
        passed = residual == 0 and any(cross(d, e))
    return {"name": f"condition_{condition.kind.replace('-', '_')}", "passed": passed, "exact": True,
            "residual": float(residual), "note": f"Пряма {condition.describe()}: перевірено в дробах."}


# --- A plane through a point fixed by conditions ------------------------------------------------------
# Each condition is a linear restriction on the plane's normal n: parallel to a line means n ⟂ its
# direction; perpendicular to a plane means n ⟂ that plane's normal; containing a line (through A) means
# n ⟂ the line's direction and ⟂ the offset from A to it — two restrictions at once. Perpendicular to a
# line fixes n alone. Two restrictions fix n = c₁ × c₂.


@dataclass(frozen=True)
class PlaneCondition:
    kind: str                 # parallel-line | perpendicular-plane | contains-line | perpendicular-line
    point: Vec | None = None
    other: Vec | None = None
    normal: Vec | None = None

    def describe(self) -> str:
        return {"parallel-line": "паралельна прямій", "perpendicular-plane": "перпендикулярна до площини",
                "contains-line": "містить пряму", "perpendicular-line": "перпендикулярна до прямої"}[self.kind]


def plane_restrictions(a: Vec, condition: PlaneCondition) -> list[Vec]:
    if condition.kind == "perpendicular-plane":
        require(any(condition.normal), "Нормаль площини умови не може бути нульовою.")
        return [condition.normal]
    direction = sub(condition.other, condition.point)
    require(any(direction), "Пряма умови задана двома однаковими точками.")
    if condition.kind == "parallel-line":
        return [direction]
    if condition.kind == "contains-line":
        offset = sub(condition.point, a)
        found = [direction]
        if any(cross(direction, offset)):
            found.append(offset)
        return found
    return [direction]


@dataclass(frozen=True)
class PlaneSolution:
    a: Vec
    normal: Vec
    offset: Fraction          # n·p = offset
    checks: tuple[dict, ...]
    note: str


def solve_plane(a: Vec, conditions: list[PlaneCondition]) -> PlaneSolution:
    fixed = [c for c in conditions if c.kind == "perpendicular-line"]
    if fixed:
        require(len(conditions) == 1, "Умова «перпендикулярна до прямої» сама визначає площину через A; інші умови "
                                      "тоді зайві або суперечать їй. Залиште одну.")
        normal = sub(fixed[0].other, fixed[0].point)
        require(any(normal), "Пряма умови задана двома однаковими точками.")
        how = "нормаль — напрям прямої, до якої площина перпендикулярна"
    else:
        restrictions = [r for c in conditions for r in plane_restrictions(a, c)]
        independent = [restrictions[0]]
        for r in restrictions[1:]:
            if len(independent) == 1 and any(cross(independent[0], r)):
                independent.append(r)
            elif len(independent) == 2 and dot(r, cross(*independent)) != 0:
                raise ValueError("Умови суперечливі: нормаль мала б бути перпендикулярною до трьох незалежних "
                                 "напрямів, а такої немає.")
        require(len(independent) == 2, "Умови залежні: вони дозволяють цілий пучок площин через A. Потрібна ще одна "
                                       "незалежна умова.")
        normal = cross(*independent)
        how = (f"кожна умова робить нормаль перпендикулярною до напряму; нормаль — їхній векторний добуток "
               f"{text(independent[0])} × {text(independent[1])}")
    normal = primitive(normal)
    offset = dot(normal, a)
    checks = tuple(plane_check(normal, offset, c) for c in conditions)
    note = f"Площина {equation(normal, offset)}: {how}."
    return PlaneSolution(a, normal, offset, checks, note)


def equation(normal: Vec, offset: Fraction) -> str:
    terms = [f"{fraction_text(c)}·{axis}" for c, axis in zip(normal, "xyz") if c]
    return " + ".join(terms).replace("+ -", "− ") + f" = {fraction_text(offset)}"


def plane_check(normal: Vec, offset: Fraction, condition: PlaneCondition) -> dict:
    if condition.kind == "perpendicular-plane":
        residual = dot(normal, condition.normal)
        passed = residual == 0
    elif condition.kind == "perpendicular-line":
        residual = max(abs(c) for c in cross(normal, sub(condition.other, condition.point)))
        passed = residual == 0
    elif condition.kind == "parallel-line":
        residual = dot(normal, sub(condition.other, condition.point))
        passed = residual == 0
    else:
        residual = max(abs(dot(normal, condition.point) - offset), abs(dot(normal, condition.other) - offset))
        passed = residual == 0
    return {"name": f"condition_{condition.kind.replace('-', '_')}", "passed": passed, "exact": True,
            "residual": float(residual), "note": f"Площина {condition.describe()}: перевірено в дробах."}


# --- Points on a line at a given distance ---------------------------------------------------------------


def rational_root(value: Fraction) -> Fraction | None:
    """√value when it is rational, else None."""
    from math import isqrt
    value = Fraction(value)
    top, bottom = isqrt(value.numerator), isqrt(value.denominator)
    return Fraction(top, bottom) if top * top == value.numerator and bottom * bottom == value.denominator else None


def _q(value):
    import sympy
    value = Fraction(value)
    return sympy.Rational(value.numerator, value.denominator)


def closed_point(point) -> list[str]:
    """Coordinates as exact closed forms: fractions, or square roots of rationals (SymPy)."""
    import sympy
    return [fraction_text(c) if isinstance(c, Fraction) else str(sympy.expand(sympy.radsimp(c))) for c in point]


def points_at_distance(p: Vec, q: Vec, distance: Fraction, centre: Vec | None = None,
                       plane: tuple[Vec, Fraction] | None = None):
    """Points of line PQ at `distance` from a point (sphere ∩ line: a quadratic) or from a plane (two planes ∩
    line: linear). Returns (points as floats, rational or not, explanation, exact closed forms). Every answer is
    exact: an irrational one is written with square roots, not rounded."""
    import sympy
    d = sub(q, p)
    require(any(d), "Пряма задана двома однаковими точками.")
    require(distance > 0, "Відстань має бути додатною.")
    if plane is not None:
        normal, offset = plane
        rate = dot(normal, d)
        require(rate != 0, "Пряма паралельна площині: усі її точки на однаковій відстані від неї.")
        size = rational_root(dot(normal, normal))
        base = offset - dot(normal, p)
        if size is not None:
            points = [tuple(x + (base + sign * distance * size) / rate * y for x, y in zip(p, d)) for sign in (1, -1)]
            return ([tuple(map(float, k)) for k in points], True,
                    "Точки на відстані від площини лежать на двох паралельних їй площинах; знайдено їхні перетини з "
                    "прямою.", [closed_point(k) for k in points])
        root = sympy.sqrt(_q(dot(normal, normal)))
        points = [tuple(_q(x) + (_q(base) + sign * _q(distance) * root) / _q(rate) * _q(y) for x, y in zip(p, d))
                  for sign in (1, -1)]
        return ([tuple(float(c) for c in k) for k in points], False,
                "Точки на відстані від площини лежать на двох паралельних їй площинах; |n| ірраціональний, тож "
                "координати записано точно з коренем.", [closed_point(k) for k in points])
    w = sub(p, centre)
    a, b, c = dot(d, d), 2 * dot(w, d), dot(w, w) - distance * distance
    discriminant = b * b - 4 * a * c
    require(discriminant >= 0, "Пряма проходить далі від точки, ніж задана відстань: таких точок немає.")
    root = rational_root(discriminant)
    if root is not None:
        ts = sorted({(-b - root) / (2 * a), (-b + root) / (2 * a)})
        points = [tuple(x + t * y for x, y in zip(p, d)) for t in ts]
    else:
        value = sympy.sqrt(_q(discriminant))
        ts = [(-_q(b) - value) / (2 * _q(a)), (-_q(b) + value) / (2 * _q(a))]
        points = [tuple(_q(x) + t * _q(y) for x, y in zip(p, d)) for t in ts]
    rational = root is not None
    return ([tuple(float(c) for c in k) for k in points], rational,
            "Точки на відстані від точки C лежать на сфері з центром C; її перетин із прямою — корені квадратного "
            "рівняння" + (" (раціональні)." if rational else " (ірраціональні, записано точно з коренем)."),
            [closed_point(k) for k in points])


# --- Equidistant points ------------------------------------------------------------------------------
# Points equidistant from two points lie on their bisector plane; from three points, the line through the
# circumcentre perpendicular to their plane; from two planes, their two bisector planes. A sought point is
# where such a locus meets the given line or plane — linear, so exact; the bisectors of planes whose normals
# have irrational length are kept exact with square roots.


def bisector(a: Vec, b: Vec) -> tuple[Vec, Fraction]:
    normal = sub(b, a)
    require(any(normal), "Точки A і B збігаються: рівновіддалених від них точок — увесь простір.")
    return normal, (dot(b, b) - dot(a, a)) / 2


def meet_line_plane(p: Vec, d: Vec, normal: Vec, offset: Fraction, what: str) -> Vec:
    rate = dot(normal, d)
    if rate == 0:
        require(dot(normal, p) != offset, f"Пряма лежить у {what}: розв'язків безліч.")
        raise ValueError(f"Пряма паралельна {what}: спільної точки немає.")
    t = (offset - dot(normal, p)) / rate
    return tuple(x + t * y for x, y in zip(p, d))


def equidistant_on_line(p: Vec, q: Vec, a: Vec, b: Vec) -> tuple[Vec, str]:
    d = sub(q, p)
    require(any(d), "Пряма задана двома однаковими точками.")
    normal, offset = bisector(a, b)
    point = meet_line_plane(p, d, normal, offset, "площині, рівновіддаленій від A і B")
    return point, ("Точки, рівновіддалені від A і B, утворюють площину через середину AB, перпендикулярну до неї; "
                   "шукана точка — перетин цієї площини з прямою.")


def circumcentre(a: Vec, b: Vec, c: Vec) -> tuple[Vec, str]:
    """The point of plane ABC equidistant from A, B and C: two bisector planes and the plane ABC meet in it."""
    n1, o1 = bisector(a, b)
    n2, o2 = bisector(a, c)
    n3 = cross(sub(b, a), sub(c, a))
    require(any(n3), "Точки A, B, C лежать на одній прямій: кола через них немає.")
    o3 = dot(n3, a)
    # Solve the 3×3 system by Cramer's rule, exactly.
    det = dot(n1, cross(n2, n3))
    point = tuple((o1 * x + o2 * y + o3 * z) / det for x, y, z in zip(cross(n2, n3), cross(n3, n1), cross(n1, n2)))
    return point, ("Точки, рівновіддалені від A і B, — площина-бісектор AB; від A і C — бісектор AC. Їхня пряма "
                   "перетину перпендикулярна до площини ABC і проходить через центр описаного кола.")


def equidistant_from_planes(p: Vec, q: Vec, planes) -> tuple[list[tuple[float, ...]], bool, str]:
    """Points of line PQ equidistant from two planes: the line meets each of the two bisector planes."""
    d = sub(q, p)
    require(any(d), "Пряма задана двома однаковими точками.")
    (n1, o1), (n2, o2) = planes
    s1, s2 = rational_root(dot(n1, n1)), rational_root(dot(n2, n2))
    rational = s1 is not None and s2 is not None
    found = []
    import sympy
    # Exact in both cases: rational lengths stay Fractions; irrational ones become square roots (SymPy).
    m1 = s1 if s1 is not None else sympy.sqrt(_q(dot(n1, n1)))
    m2 = s2 if s2 is not None else sympy.sqrt(_q(dot(n2, n2)))
    for sign in (1, -1):
        if rational:
            normal = tuple(x / s1 - sign * y / s2 for x, y in zip(n1, n2))
            offset = o1 / s1 - sign * o2 / s2
            if not any(normal):
                continue
            try:
                found.append(meet_line_plane(p, d, normal, offset, "бісекторній площині"))
            except ValueError:
                continue
        else:
            normal = [sympy.radsimp(_q(x) / m1 - sign * _q(y) / m2) for x, y in zip(n1, n2)]
            offset = sympy.radsimp(_q(o1) / m1 - sign * _q(o2) / m2)
            rate = sympy.simplify(sum(x * _q(y) for x, y in zip(normal, d)))
            if rate == 0 or all(sympy.simplify(c) == 0 for c in normal):
                continue
            t = (offset - sum(x * _q(y) for x, y in zip(normal, p))) / rate
            found.append(tuple(sympy.radsimp(_q(x) + t * _q(y)) for x, y in zip(p, d)))
    require(found, "Пряма паралельна обом бісекторним площинам: рівновіддалених точок на ній немає.")
    # Where the line crosses the planes' common line, both bisectors give the same point.
    unique = [k for i, k in enumerate(found)
              if all(max(abs(float(a) - float(b)) for a, b in zip(k, other)) > 1e-9 for other in found[:i])]
    return ([tuple(float(c) for c in k) for k in unique], rational,
            "Точки, рівновіддалені від двох площин, лежать на двох бісекторних площинах їхнього двогранного кута; "
            "шукані точки — перетини прямої з ними.", [closed_point(k) for k in unique])


# --- Loci on a sphere ---------------------------------------------------------------------------------
# The points of a sphere at a distance d from a point A lie on a second sphere (A, d): two spheres meet in a
# circle in their radical plane. At a distance d from a plane they lie on two planes parallel to it: each
# cuts the sphere in a circle. Every circle is given by centre, radius and the normal of its plane; the
# centre and the plane are exact, the radius is exact when it is a rational square root.


def sphere_circle(centre: Vec, radius: Fraction, normal: Vec, offset: Fraction):
    """The circle where the plane n·p = offset cuts the sphere, or None."""
    size_sq = dot(normal, normal)
    height = (offset - dot(normal, centre)) / size_sq      # in units of the normal
    gap_sq = height * height * size_sq
    left = radius * radius - gap_sq
    if left < 0:
        return None
    foot = tuple(c + height * n for c, n in zip(centre, normal))
    root = rational_root(left)
    # The radius is always exact: rational, or the square root of a rational in closed form (2*sqrt(21)).
    import sympy
    closed = sympy.sqrt(sympy.Rational(left.numerator, left.denominator))
    return {"centre": foot, "radius": root if root is not None else float(left) ** .5, "exact": True,
            "rational": root is not None, "radius_exact": str(closed), "normal": normal, "radius_squared": left,
            "centre_exact": [fraction_text(c) for c in foot]}


def sphere_points_from_point(centre: Vec, radius: Fraction, a: Vec, distance: Fraction):
    d = sub(a, centre)
    require(any(d), "Точка A — центр сфери: усі точки сфери на однаковій відстані R від неї.")
    # |p − c|² = R², |p − a|² = d²  ⇒  2(a − c)·p = R² − d² + |a|² − |c|²: the radical plane.
    offset = (radius * radius - distance * distance + dot(a, a) - dot(centre, centre)) / 2
    circle = sphere_circle(centre, radius, d, offset)
    require(circle is not None, "Сфера (A, d) не перетинає заданої сфери: таких точок немає.")
    return [circle], ("Точки на відстані d від A лежать на сфері з центром A радіуса d; дві сфери перетинаються по "
                      "колу в їхній радикальній площині, перпендикулярній до лінії центрів.")


def sphere_points_from_plane(centre: Vec, radius: Fraction, normal: Vec, offset: Fraction, distance: Fraction):
    size = rational_root(dot(normal, normal))
    if size is not None:
        circles = [c for c in (sphere_circle(centre, radius, normal, offset + sign * distance * size)
                               for sign in (1, -1)) if c is not None]
    else:
        # |n| is irrational: the parallel planes are n·p = offset ± d·|n|. Everything stays exact in Q(√|n|²):
        # the centres and the radii are written in closed form, decimals only for drawing.
        import sympy
        q = lambda value: sympy.Rational(Fraction(value).numerator, Fraction(value).denominator)
        size_sq = q(dot(normal, normal))
        length = sympy.sqrt(size_sq)
        circles = []
        for sign in (1, -1):
            shifted = q(offset) + sign * q(distance) * length
            height = sympy.radsimp((shifted - q(dot(normal, centre))) / size_sq)
            left = sympy.expand(q(radius) ** 2 - height ** 2 * size_sq)
            if left >= 0:
                foot = [sympy.radsimp(q(c) + height * q(n)) for c, n in zip(centre, normal)]
                closed = sympy.sqrt(left)
                circles.append({"centre": tuple(float(c) for c in foot), "radius": float(closed), "exact": True,
                                "rational": False, "radius_exact": str(sympy.simplify(closed)), "normal": normal,
                                "radius_squared": str(left), "centre_exact": [str(c) for c in foot]})
    require(circles, "Обидві площини на відстані d від заданої проходять повз сферу: таких точок немає.")
    return circles, ("Точки на відстані d від площини лежать на двох паралельних їй площинах; кожна ріже сферу по "
                     "колу з центром на перпендикулярі з центра сфери.")
