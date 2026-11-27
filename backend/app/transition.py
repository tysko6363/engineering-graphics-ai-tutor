"""Development of a transition piece between two contours by triangulation.

Two convex contours in parallel horizontal planes are joined by the lateral surface of their
convex hull. Every ruling of that surface joins points whose outward normals in plan coincide, so
the tangent plane is constant along it and the surface is developable: flat triangles (a polygon
edge with one point of the other contour), flat trapezoids (parallel edges) and pieces of oblique
cones (a polygon vertex with an arc). Only arcs are approximated, by chords, and the note says by
how much. Each triangle is laid out from its three true lengths, as with a compass on paper.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, hypot, pi, sin, sqrt

from .development import ARC_STEPS, DIVISIONS, GAP, Flat, base_outline, finite, require
from .geometry import Point2, Point3

ANGLE_TOLERANCE = 1e-9
LENGTH_TOLERANCE = 1e-7


@dataclass(frozen=True)
class Contour:
    z: float
    vertices: tuple[tuple[float, float], ...] = ()
    center: tuple[float, float] | None = None
    radius: float | None = None

    @property
    def round(self) -> bool:
        return self.center is not None


def convex_ring(contour: Contour, name: str) -> tuple[tuple[float, float], ...]:
    """Counter-clockwise vertices of a strictly convex polygon, or a refusal that says why not."""
    ring = contour.vertices
    finite(contour.z, *(value for point in ring for value in point))
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, (*ring[1:], ring[0]))) / 2
    require(abs(area) > LENGTH_TOLERANCE, f"Контур {name} вироджений: його площа дорівнює нулю.")
    if area < 0:
        ring = ring[::-1]
    for index, b in enumerate(ring):
        a, c = ring[index - 1], ring[(index + 1) % len(ring)]
        turn = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        require(turn > LENGTH_TOLERANCE,
                f"Контур {name} неопуклий або має три вершини на одній прямій (вершина {index + 1}). "
                "Тріангуляцію перехідника рушій будує лише між опуклими контурами.")
    return ring


def same_angle(a: float, b: float) -> bool:
    gap = abs(a - b) % (2 * pi)
    return min(gap, 2 * pi - gap) < ANGLE_TOLERANCE


class Side:
    """One contour, asked for the point (or edge) its tangent line with a given outward normal touches."""

    def __init__(self, contour: Contour, name: str):
        self.contour, self.z = contour, contour.z
        if contour.round:
            finite(contour.z, *contour.center, contour.radius)
            require(contour.radius > 0, f"Радіус контуру {name} має бути додатним.")
            self.ring, self.normals = (), []
        else:
            self.ring = convex_ring(contour, name)
            self.normals = [atan2(-(b[0] - a[0]), b[1] - a[1]) % (2 * pi)
                            for a, b in zip(self.ring, (*self.ring[1:], self.ring[0]))]

    def support(self, angle: float) -> tuple[Point3, Point3]:
        if self.contour.round:
            (cx, cy), r = self.contour.center, self.contour.radius
            point = Point3(cx + r * cos(angle), cy + r * sin(angle), self.z)
            return point, point
        for index, normal in enumerate(self.normals):
            if same_angle(normal, angle):
                a, b = self.ring[index], self.ring[(index + 1) % len(self.ring)]
                return Point3(*a, self.z), Point3(*b, self.z)
        best = max(self.ring, key=lambda p: p[0] * cos(angle) + p[1] * sin(angle))
        return Point3(*best, self.z), Point3(*best, self.z)


def distance(a: Point3, b: Point3) -> float:
    return sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def rulings(lower: Side, upper: Side, divisions: int = DIVISIONS):
    """The cyclic sequence of rulings; consecutive ones share exactly one end, i.e. bound one triangle.

    Starts at the shortest ruling: the seam goes where the cut is least.
    """
    angles = [*lower.normals, *upper.normals]
    if lower.contour.round or upper.contour.round:
        angles += [2 * pi * k / divisions for k in range(divisions)]
    merged: list[float] = []
    for angle in sorted(value % (2 * pi) for value in angles):
        if not any(same_angle(angle, seen) for seen in merged):
            merged.append(angle)
    sequence: list[tuple[Point3, Point3]] = []

    def push(ruling):
        if not sequence or sequence[-1] != ruling:
            sequence.append(ruling)

    def shorter(*options):
        return min(options, key=lambda ruling: distance(*ruling))

    supports = [(lower.support(angle), upper.support(angle)) for angle in merged]
    for index, ((lf, ll), (uf, ul)) in enumerate(supports):
        push((lf, uf))
        if lf != ll and uf != ul:
            # Parallel edges bound a flat trapezoid; its shorter diagonal splits it.
            push(shorter((ll, uf), (lf, ul)))
        push((ll, ul))
        (nf, _), (mf, _) = supports[(index + 1) % len(supports)]
        if ll != nf and ul != mf:
            # Both ends move along arcs: a quadrilateral between two chords, split the same way.
            push(shorter((nf, ul), (ll, mf)))
    if len(sequence) > 1 and sequence[-1] == sequence[0]:
        sequence.pop()
    require(len(sequence) >= 3, "Контури не утворюють поверхні: перехідник вироджений.")
    seam = min(range(len(sequence)), key=lambda i: (round(distance(*sequence[i]), 9), i))
    return sequence[seam:] + sequence[:seam]


def place(anchor: Point2, other: Point2, to_anchor: float, to_other: float,
          low: Point2, high: Point2) -> Point2:
    """Third vertex of a triangle from two sides, on the side the strip advances to."""
    base = hypot(other.x - anchor.x, other.y - anchor.y)
    along = (to_anchor ** 2 - to_other ** 2 + base ** 2) / (2 * base)
    square = to_anchor ** 2 - along ** 2
    require(square > -LENGTH_TOLERANCE * max(1.0, to_anchor ** 2),
            "Трикутник тріангуляції не існує: порушено нерівність трикутника.")
    height = sqrt(max(square, 0.0))
    ux, uy = (other.x - anchor.x) / base, (other.y - anchor.y) / base
    candidates = [Point2(anchor.x + ux * along - uy * sign * height, anchor.y + uy * along + ux * sign * height)
                  for sign in (1, -1)]
    # Seen from outside the sweep goes right; paper y points down, so "right of the upward ruling"
    # is a positive cross product.
    return max(candidates, key=lambda c: (high.x - low.x) * (c.y - low.y) - (high.y - low.y) * (c.x - low.x))


def crossing(a, b, c, d) -> bool:
    def orient(p, q, r):
        return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)
    scale = LENGTH_TOLERANCE * max(1.0, *(abs(v) for p in (a, b, c, d) for v in (p.x, p.y)))
    return (orient(a, b, c) * orient(a, b, d) < -scale * scale
            and orient(c, d, a) * orient(c, d, b) < -scale * scale)


def simple(ring) -> bool:
    edges = list(zip(ring, (*ring[1:], ring[0])))
    return not any(crossing(*edges[i], *edges[j]) for i in range(len(edges))
                   for j in range(i + 2, len(edges)) if not (i == 0 and j == len(edges) - 1))


def ring_area(ring) -> float:
    return abs(sum(a.x * b.y - b.x * a.y for a, b in zip(ring, (*ring[1:], ring[0])))) / 2


def triangle_area(a: Point3, b: Point3, c: Point3) -> float:
    w = a.to(b).cross(a.to(c))
    return sqrt(w.x ** 2 + w.y ** 2 + w.z ** 2) / 2


def true_outline(contour: Contour, offset: float):
    """A horizontal contour is already true size; draw it beside the development."""
    if contour.round:
        r = contour.radius
        return tuple(Point2(offset + r + r * cos(2 * pi * i / ARC_STEPS), r * sin(2 * pi * i / ARC_STEPS))
                     for i in range(ARC_STEPS))
    return base_outline(tuple(Point3(x, y, contour.z) for x, y in contour.vertices), offset)


def contour_points(contour: Contour) -> tuple[Point3, ...]:
    if contour.round:
        (cx, cy), r = contour.center, contour.radius
        return tuple(Point3(cx + r * cos(2 * pi * i / ARC_STEPS), cy + r * sin(2 * pi * i / ARC_STEPS), contour.z)
                     for i in range(ARC_STEPS))
    return tuple(Point3(x, y, contour.z) for x, y in contour.vertices)


@dataclass(frozen=True)
class Transition:
    lower: Contour
    upper: Contour
    flat: Flat
    sequence: tuple[tuple[Point3, Point3], ...]
    labels: dict
    table: tuple[dict, ...]
    checks: tuple[dict, ...]

    def silhouette(self, view, tolerance: float = 1e-7, place=lambda p: p):
        """Rulings bounding the projected surface: every point of it lies on one side of them. `place` carries a
        point of the piece's own frame into the world (contours in inclined planes)."""
        points = [view.project(place(p)) for ruling in self.sequence for p in ruling]
        points += [view.project(place(p)) for contour in (self.lower, self.upper) for p in contour_points(contour)]
        outline = []
        for a, b in self.sequence:
            pa, pb = view.project(place(a)), view.project(place(b))
            dx, dy = pb.x - pa.x, pb.y - pa.y
            size = hypot(dx, dy)
            if size < tolerance:
                continue
            sides = [(dx * (p.y - pa.y) - dy * (p.x - pa.x)) / size for p in points]
            if min(sides) > -tolerance or max(sides) < tolerance:
                outline.append((a, b))
        return outline


def strip(sequence, closed=True):
    """Lay the triangles out one by one; returns the paper ends of every ruling and the triangles.

    Closed: the strip runs round to the first ruling again (one piece with a seam). Open: it stops at the last
    ruling of `sequence` (one of several pieces)."""
    low2, high2 = [Point2(0.0, 0.0)], [Point2(0.0, -distance(*sequence[0]))]
    triangles, residual = [], 0.0
    for index, (low, high) in enumerate(sequence if closed else sequence[:-1]):
        new_low, new_high = sequence[(index + 1) % len(sequence)]
        a, b = low2[-1], high2[-1]
        if new_low == low:
            c = place(a, b, distance(low, new_high), distance(high, new_high), a, b)
            low2.append(a)
            high2.append(c)
            triangles.append((low, high, new_high))
            moved = (b, c, distance(high, new_high))
        else:
            require(new_high == high, "Сусідні твірні тріангуляції мусять мати спільний кінець.")
            c = place(b, a, distance(high, new_low), distance(low, new_low), a, b)
            low2.append(c)
            high2.append(b)
            triangles.append((low, high, new_low))
            moved = (a, c, distance(low, new_low))
        # Read every side back from the paper instead of trusting the construction.
        start, end, length = moved
        residual = max(residual, abs(hypot(end.x - start.x, end.y - start.y) - length),
                       abs(hypot(high2[-1].x - low2[-1].x, high2[-1].y - low2[-1].y)
                           - distance(new_low, new_high)))
    return low2, high2, triangles, residual


def split(sequence):
    """Pieces of a development that would overlap in one: the strip grows a triangle at a time and is cut at the
    ruling before the triangle that would make it cross itself. Returns (rulings, lower ends, upper ends, outline)
    for each piece; the last piece ends at the first ruling, closing the surface."""
    cyclic = sequence + [sequence[0]]
    pieces, start = [], 0
    while start < len(cyclic) - 1:
        end = start + 1
        best = None
        while end < len(cyclic):
            part = cyclic[start:end + 1]
            low2, high2, _, _ = strip(part, closed=False)
            outline = (*without_repeats(low2), *without_repeats(high2)[::-1])
            if not simple(outline):
                break
            best = (part, low2, high2, outline)
            end += 1
        require(best is not None, "Навіть один трикутник розгортки перехідника накладається сам на себе.")
        pieces.append(best)
        start += len(best[0]) - 1
    return pieces


def without_repeats(points):
    kept = [points[0]]
    for point in points[1:]:
        if hypot(point.x - kept[-1].x, point.y - kept[-1].y) > LENGTH_TOLERANCE:
            kept.append(point)
    return kept


def describe(contour: Contour) -> str:
    return "коло" if contour.round else f"{len(contour.vertices)}-кутник"


# The lesson and the development view ask for the same piece; build it once.
@lru_cache(maxsize=32)
def transition(lower: Contour, upper: Contour, divisions: int = DIVISIONS) -> Transition:
    require(abs(upper.z - lower.z) > LENGTH_TOLERANCE,
            "Контури перехідника мають лежати в різних горизонтальних площинах.")
    if upper.z < lower.z:
        lower, upper = upper, lower
    sequence = rulings(Side(lower, "нижній"), Side(upper, "верхній"), divisions)
    labels, lows, highs = {}, [], []
    for low, high in sequence:
        if low not in labels:
            lows.append(low)
            labels[low] = f"{len(lows)}"
        if high not in labels:
            highs.append(high)
            labels[high] = f"{len(highs)}′"
    low2, high2, triangles, residual = strip(sequence)
    ring = (*without_repeats(low2), *without_repeats(high2)[::-1])
    pieces = [(sequence + [sequence[0]], low2, high2, ring)] if simple(ring) else split(sequence)
    rings, folds, marks, seen, shift = [], [], [], set(), 0.0
    flat_area, surface_area = 0.0, sum(triangle_area(*t) for t in triangles)
    for rulings_of, lows2, highs2, outline in pieces:
        # Each piece is laid beside the previous one; a cut ruling is drawn on both pieces it bounds.
        left = min(p.x for p in outline) - shift if rings else 0.0  # the first piece stays where it was laid
        moved = [Point2(p.x - left, p.y) for p in outline]
        def put(p, left=left):
            return Point2(p.x - left, p.y)
        rings.append(tuple(moved))
        flat_area += ring_area(outline)
        folds += [(put(lows2[i]), put(highs2[i])) for i in range(1, len(rulings_of) - 1)]
        for index, (low, high) in enumerate(rulings_of):
            for point, at in ((low, lows2[index]), (high, highs2[index])):
                at = put(at)
                key = (labels[point], round(at.x, 6), round(at.y, 6))
                if key not in seen:
                    seen.add(key)
                    marks.append((labels[point], at))
        shift = max(p.x for p in moved) + GAP
    folds = tuple(folds)
    ring = rings[0]
    bottom = true_outline(lower, max(p.x for r in rings for p in r) + GAP)
    top = true_outline(upper, max(p.x for p in bottom) + GAP)
    table, listed = [], set()
    for low, high in sequence:
        name = f"{labels[low]}–{labels[high]}"
        if name not in listed:
            listed.add(name)
            table.append({"ruling": name, "plan_mm": hypot(high.x - low.x, high.y - low.y),
                          "height_mm": high.z - low.z, "true_mm": distance(low, high)})
    checks = (
        {"name": "development_lengths", "passed": residual < 1e-6, "residual_mm": residual,
         "note": "Кожну сторону кожного трикутника виміряно на розгортці й звірено з натуральною "
                 "довжиною в просторі."},
        {"name": "development_area", "passed": abs(flat_area - surface_area) < 1e-6 * max(1.0, surface_area),
         "flat_mm2": flat_area, "surface_mm2": surface_area,
         "note": "Площа розгортки дорівнює площі тріангульованої поверхні: розгортка її не розтягує."},
        {"name": "development_simple", "passed": True, "pieces": len(pieces),
         "note": "Контур розгортки не перетинає сам себе." if len(pieces) == 1 else
                 f"Одним шматком розгортка накладалася б сама на себе, тому її розрізано на {len(pieces)} частини "
                 "по твірних; жодна частина не перетинає сама себе, площі разом дорівнюють площі поверхні."},
    )
    arcs = []
    for contour, points, name in ((lower, lows, "нижнього"), (upper, highs, "верхнього")):
        if contour.round:
            drawn = sum(distance(a, b) for a, b in zip(points, (*points[1:], points[0])))
            exact = 2 * pi * contour.radius
            arcs.append(f"дуги {name} кола замінено {len(points)} хордами, тому лінія розгортки має "
                        f"{drawn:.4g} мм проти 2πr = {exact:.4g} мм (на {100 * (exact - drawn) / exact:.2g}% "
                        "коротша)")
    note = (f"Перехідник «{describe(lower)} → {describe(upper)}» розгорнуто способом тріангуляції. "
            f"Поверхню поділено на {len(triangles)} трикутників твірними, що з'єднують точки з однаковим "
            "напрямом дотичної в обох контурах: проти сторони багатокутника грань плоска, проти вершини "
            "з дугою — частина похилого конуса. Натуральну довжину кожної твірної знайдено способом "
            "прямокутного трикутника: катети — її довжина на плані й різниця висот контурів. Трикутники "
            "будуються циркулем за трьома сторонами послідовно від шва по найкоротшій твірній.")
    note += (" Наближення: " + "; ".join(arcs) + "." if arcs else
             " Обидва контури — багатокутники, тому всі грані плоскі, а розгортка точна.")
    lower_length = sum(hypot(b.x - a.x, b.y - a.y) for a, b in zip(low2, low2[1:]))
    if len(pieces) > 1:
        note += (f" Розгортка складається з {len(pieces)} частин: суцільна накладалася б сама на себе; частини "
                 "розрізано по спільних твірних, які позначено на обох.")
    flat = Flat("transition", (*rings, bottom, top), folds, tuple(marks), note, lower_length)
    return Transition(lower, upper, flat, tuple(sequence), labels, tuple(table), checks)
