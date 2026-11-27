"""Developments of the surfaces this engine already builds.

A development is a true-size flat drawing, not a projection, so it carries its own paper
coordinates instead of coming from a projector. Lengths are exact by construction: prism and
cylinder unroll to rectangles, a pyramid is a fan of triangles solved by the law of cosines,
and a cone is a circular sector. A sphere has no development and is refused.
"""
from dataclasses import dataclass, replace
from math import acos, atan2, cos, hypot, isfinite, pi, sin, sqrt

from .geometry import Point2, Point3

DIVISIONS = 12
ARC_STEPS = 96
GAP = 8.0


@dataclass(frozen=True)
class Flat:
    """Lateral development plus the true-size bases drawn beside it."""
    kind: str
    outline: tuple[tuple[Point2, ...], ...]
    folds: tuple[tuple[Point2, Point2], ...]
    marks: tuple[tuple[str, Point2], ...]
    note: str
    length: float
    cut: tuple[tuple[Point2, ...], ...] = ()
    checks: tuple[dict, ...] = ()

    def view(self):
        # With a cut line the answer is that line; the uncut outline stays as the given surface.
        outline = "given" if self.cut else "result"
        strokes = [{"role": outline, "closed": True, "points": list(path)} for path in self.outline]
        strokes += [{"role": "center", "closed": False, "points": [a, b]} for a, b in self.folds]
        strokes += [{"role": "result", "closed": False, "points": list(path)} for path in self.cut]
        return {"id": "development", "marks": [{"label": name, "role": "result", "at": at}
                                               for name, at in self.marks], "strokes": strokes}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(*values):
    require(all(isfinite(value) for value in values), "Розгортка потребує скінченних розмірів.")


def edge_lengths(points):
    ring = [*points, points[0]]
    return [hypot(b.x - a.x, b.y - a.y) for a, b in zip(ring, ring[1:])]


def base_outline(points, offset):
    """The horizontal base is already true size: take its own x and y, shifted aside."""
    low_x = min(p.x for p in points)
    low_y = min(p.y for p in points)
    return tuple(Point2(p.x - low_x + offset, p.y - low_y) for p in points)


def prism(points: tuple[Point3, ...], height: float) -> Flat:
    finite(height, *(value for p in points for value in (p.x, p.y)))
    require(height > 0, "Висота призми має бути додатною.")
    lengths = edge_lengths(points)
    require(all(length > 0 for length in lengths), "Сусідні вершини основи збігаються.")
    offsets = [0.0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    width = offsets[-1]
    rectangle = (Point2(0, 0), Point2(width, 0), Point2(width, -height), Point2(0, -height))
    folds = tuple((Point2(x, 0), Point2(x, -height)) for x in offsets[1:-1])
    marks = tuple((f"{i + 1}", Point2(x, 0)) for i, x in enumerate(offsets[:-1]))
    base = base_outline(points, width + GAP)
    return Flat("prism", (rectangle, base), folds, marks,
                f"Бічна поверхня прямої призми розгортається у прямокутник: ширина — периметр основи "
                f"{width:.4g} мм, висота — {height:.4g} мм. Відкладіть довжини сторін основи послідовно "
                "й проведіть лінії згину через позначені точки. Основа горизонтальна, тому її натуральна "
                "величина збігається з планом і накреслена поруч.", width)


def pyramid(points: tuple[Point3, ...], apex: Point3) -> Flat:
    finite(apex.x, apex.y, apex.z, *(value for p in points for value in (p.x, p.y, p.z)))
    slants = [hypot(hypot(p.x - apex.x, p.y - apex.y), p.z - apex.z) for p in points]
    require(all(length > 0 for length in slants), "Вершина піраміди лежить у площині основи.")
    lengths = edge_lengths(points)
    require(all(length > 0 for length in lengths), "Сусідні вершини основи збігаються.")
    angles = [0.0]
    for index, base in enumerate(lengths):
        first, second = slants[index], slants[(index + 1) % len(slants)]
        cosine = (first * first + second * second - base * base) / (2 * first * second)
        require(-1 <= cosine <= 1, "Бічна грань не існує: порушено нерівність трикутника. "
                                   "Перевірте розміри основи та висоту.")
        angles.append(angles[-1] + acos(cosine))
    require(angles[-1] < 2 * pi + 1e-9,
            "Сума кутів при вершині перевищує повний оберт: така розгортка накладається сама на себе.")
    fan = [Point2(0, 0)]
    for index, angle in enumerate(angles[:-1]):
        radius = slants[index]
        fan.append(Point2(radius * sin(angle), -radius * cos(angle)))
    radius = slants[0]
    fan.append(Point2(radius * sin(angles[-1]), -radius * cos(angles[-1])))
    folds = tuple((fan[0], point) for point in fan[2:-1])
    marks = tuple((f"{i + 1}", point) for i, point in enumerate(fan[1:-1]))
    marks += (("S", fan[0]),)
    width = max(point.x for point in fan) - min(point.x for point in fan)
    base = base_outline(points, max(point.x for point in fan) + GAP)
    return Flat("pyramid", (tuple(fan), base), folds, marks,
                f"Бічна поверхня піраміди розгортається у віяло трикутників зі спільною вершиною S. "
                f"Натуральні довжини бічних ребер: {', '.join(f'{v:.4g}' for v in slants)} мм. "
                "Кожний трикутник будується циркулем за трьома сторонами: двома сусідніми ребрами "
                "й стороною основи між ними. Кут при вершині не вимірюється транспортиром, "
                "а виходить із побудови.", width)


def cylinder(radius: float, height: float) -> Flat:
    finite(radius, height)
    require(radius > 0 and height > 0, "Радіус і висота циліндра мають бути додатними.")
    width = 2 * pi * radius
    rectangle = (Point2(0, 0), Point2(width, 0), Point2(width, -height), Point2(0, -height))
    step = width / DIVISIONS
    folds = tuple((Point2(step * i, 0), Point2(step * i, -height)) for i in range(1, DIVISIONS))
    marks = tuple((f"{i + 1}", Point2(step * i, 0)) for i in range(DIVISIONS))
    circle = tuple(Point2(width + GAP + radius + radius * cos(2 * pi * i / ARC_STEPS),
                          radius * sin(2 * pi * i / ARC_STEPS)) for i in range(ARC_STEPS))
    return Flat("cylinder", (rectangle, circle), folds, marks,
                f"Бічна поверхня циліндра розгортається у прямокутник: ширина — довжина кола "
                f"2πr = {width:.4g} мм, висота — {height:.4g} мм. Поділіть ширину на {DIVISIONS} "
                "рівних частин, щоб переносити точки з проєкцій по твірних. Торець — коло радіуса "
                f"{radius:.4g} мм поруч.", width)


def cone(radius: float, height: float) -> Flat:
    finite(radius, height)
    require(radius > 0 and height > 0, "Радіус і висота конуса мають бути додатними.")
    slant = sqrt(radius * radius + height * height)
    sweep = 2 * pi * radius / slant
    arc = tuple(Point2(slant * sin(sweep * i / ARC_STEPS), -slant * cos(sweep * i / ARC_STEPS))
                for i in range(ARC_STEPS + 1))
    sector = (Point2(0, 0), *arc)
    folds = tuple((Point2(0, 0), Point2(slant * sin(sweep * i / DIVISIONS),
                                        -slant * cos(sweep * i / DIVISIONS)))
                  for i in range(1, DIVISIONS))
    marks = (("S", Point2(0, 0)), ("1", arc[0]), (f"{DIVISIONS + 1}", arc[-1]))
    far = max(point.x for point in sector)
    circle = tuple(Point2(far + GAP + radius + radius * cos(2 * pi * i / ARC_STEPS),
                          radius * sin(2 * pi * i / ARC_STEPS)) for i in range(ARC_STEPS))
    return Flat("cone", (sector, circle), folds, marks,
                f"Бічна поверхня прямого конуса розгортається у круговий сектор: радіус дорівнює "
                f"натуральній довжині твірної √(r²+h²) = {slant:.4g} мм, центральний кут — "
                f"{sweep * 180 / pi:.4g}° за умови 2πr = Lφ. Поділіть сектор на {DIVISIONS} частин, "
                f"щоб переносити точки по твірних. Основа — коло радіуса {radius:.4g} мм поруч.", slant)


BUILDERS = {"prism": prism, "pyramid": pyramid, "cylinder": cylinder, "cone": cone}
UNDEVELOPABLE = {"sphere": "Сфера не є розгортною поверхнею: її не можна розкласти на площину "
                           "без розтягу. Умовну (наближену) розгортку клинами рушій будує лише на явний "
                           "запит: задайте approximate=true."}
GORES = 12


def sphere_gores(radius: float, count: int = GORES) -> Flat:
    """Conditional development of a sphere by gores (лунки), each replaced by a cylinder strip.

    A gore spans 360°/n of longitude. Laid out along its middle meridian, at arc length s = Rφ from
    the equator it is as wide as the parallel's own arc there, 2πR·cos φ / n. Both the area (4πR² in
    total) and every parallel's length come out exact; what stretches is the gore's edge, which is
    longer than the meridian arc πR. That excess is the approximation, and the note gives it.
    """
    finite(radius)
    require(radius > 0, "Радіус сфери має бути додатним.")
    require(3 <= count <= 48, "Кількість клинів — від 3 до 48.")
    width = 2 * pi * radius / count
    rows = ARC_STEPS
    phis = [-pi / 2 + pi * i / rows for i in range(rows + 1)]
    outline, folds, marks = [], [], []
    for k in range(count):
        middle = width * (k + 0.5)
        right = [Point2(middle + width / 2 * cos(phi), -radius * phi) for phi in phis]
        left = [Point2(middle - width / 2 * cos(phi), -radius * phi) for phi in reversed(phis)]
        outline.append(tuple(right + left[1:-1]))
        folds.append((Point2(middle, radius * pi / 2), Point2(middle, -radius * pi / 2)))
        marks.append((f"{k + 1}", Point2(middle, 0.0)))
    # Edge length of one gore: ∫ √(1 + (π/n · sin φ)²) R dφ over the meridian, by Simpson's rule.
    steps = 2000
    h = pi / steps
    f = [sqrt(1 + (pi / count * sin(-pi / 2 + h * i)) ** 2) for i in range(steps + 1)]
    edge = radius * h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))
    meridian = pi * radius
    flat_area = sum(abs(sum(a.x * b.y - b.x * a.y for a, b in zip(ring, (*ring[1:], ring[0])))) / 2
                    for ring in outline)
    note = (f"Умовна (наближена) розгортка сфери: {count} клинів по {360 / count:.4g}° довготи. Кожен клин "
            "замінено смугою циліндра, дотичного до сфери вздовж середнього меридіана. На відстані s = Rφ "
            f"від екватора ширина клина 2πR·cos φ / {count} — точна довжина дуги паралелі, тому площа "
            f"всіх клинів дорівнює 4πR² = {4 * pi * radius ** 2:.6g} мм². Спотворюється бічна кромка: "
            f"{edge:.4g} мм проти дуги меридіана πR = {meridian:.4g} мм (+{100 * (edge - meridian) / meridian:.2g}%). "
            "Що більше клинів, то менше спотворення. Сфера нерозгортна: точної розгортки не існує.")
    checks = (
        {"name": "gore_area", "passed": abs(flat_area - 4 * pi * radius ** 2) < 1e-3 * 4 * pi * radius ** 2,
         "flat_mm2": flat_area, "sphere_mm2": 4 * pi * radius ** 2,
         "note": "Площа клинів на папері звірена з площею сфери; кромка — ламана з 96 відрізків, тому "
                 "допуск 0,1% — похибка ламаної, а не способу."},
        {"name": "gore_edge_stretch", "passed": True, "edge_mm": edge, "meridian_mm": meridian,
         "stretch_percent": 100 * (edge - meridian) / meridian,
         "note": "Наближення названо: на скільки кромка клина довша за меридіан."},
    )
    return Flat("sphere-gores", tuple(outline), tuple(folds), tuple(marks), note, count * width, checks=checks)


# --- Cut line on the development ------------------------------------------------------------------
# A plane cuts each flat face along a straight segment, and a face develops isometrically, so every
# crossing keeps its fraction along the face edge it lies on. Round bodies are cut generator by
# generator: the point keeps its distance along its generator. Nothing is measured from a drawing.
EPSILON = 1e-9


def plane_value(plane, point) -> float:
    """Signed distance to the plane, in millimetres."""
    n, o = plane.normal, plane.origin
    size = sqrt(n.x * n.x + n.y * n.y + n.z * n.z)
    require(size > 0 and isfinite(size), "Нормаль січної площини має бути ненульовою.")
    return (n.x * (point.x - o.x) + n.y * (point.y - o.y) + n.z * (point.z - o.z)) / size


def distance3(a: Point3, b: Point3) -> float:
    return sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def face_cut(corners, paper, plane):
    """The segment a plane cuts from a convex flat face, carried onto the face's development."""
    values = [plane_value(plane, point) for point in corners]
    if sum(abs(v) < EPSILON for v in values) >= 3:
        return None, 0.0, 0.0  # The face lies in the plane: it is the section, not a line on it.
    hits = []
    for i, (a, b) in enumerate(zip(values, (*values[1:], values[0]))):
        j = (i + 1) % len(corners)
        if abs(a) < EPSILON:
            hits.append((corners[i], paper[i]))
        elif abs(b) >= EPSILON and a * b < 0:
            f = a / (a - b)
            p3, q3, p2, q2 = corners[i], corners[j], paper[i], paper[j]
            hits.append((Point3(p3.x + f * (q3.x - p3.x), p3.y + f * (q3.y - p3.y), p3.z + f * (q3.z - p3.z)),
                         Point2(p2.x + f * (q2.x - p2.x), p2.y + f * (q2.y - p2.y))))
    unique = []
    for hit in hits:
        if all(hypot(hit[1].x - u[1].x, hit[1].y - u[1].y) > EPSILON for u in unique):
            unique.append(hit)
    if len(unique) < 2:
        return None, 0.0, 0.0
    # Read the isometry back: the paper distance to every face corner is the spatial one.
    residual = max(abs(hypot(at.x - c2.x, at.y - c2.y) - distance3(point, c3))
                   for point, at in unique for c3, c2 in zip(corners, paper))
    on_plane = max(abs(plane_value(plane, point)) for point, _ in unique)
    return (unique[0][1], unique[1][1]), residual, on_plane


def chained(segments):
    """Join face segments into polylines: neighbouring faces share an end on their common edge."""
    def near(p, q):
        return hypot(p.x - q.x, p.y - q.y) < 1e-7

    paths = []
    for a, b in segments:
        for path in paths:
            if near(path[-1], a):
                path.append(b)
            elif near(path[-1], b):
                path.append(a)
            elif near(path[0], b):
                path.insert(0, a)
            elif near(path[0], a):
                path.insert(0, b)
            else:
                continue
            break
        else:
            paths.append([a, b])
    return tuple(tuple(path) for path in paths)


def finish(flat: Flat, paths, residual: float, on_plane: float, note: str) -> Flat:
    checks = (
        {"name": "cut_line_isometry", "passed": residual < 1e-6, "residual_mm": residual,
         "note": "Кожну точку лінії зрізу виміряно на розгортці: відстані до кутів її грані або до "
                 "основи її твірної дорівнюють просторовим."},
        {"name": "cut_line_on_plane", "passed": on_plane < 1e-6, "residual_mm": on_plane,
         "note": "Кожна перенесена точка лежить на січній площині."},
    )
    return replace(flat, kind=f"truncated-{flat.kind}", cut=tuple(paths), checks=checks,
                   note=f"{flat.note} {note}")


def faces_cut(flat: Flat, faces, plane, body: str) -> Flat:
    segments, residual, on_plane = [], 0.0, 0.0
    for corners, paper in faces:
        segment, error, off = face_cut(corners, paper, plane)
        if segment is not None:
            segments.append(segment)
            residual, on_plane = max(residual, error), max(on_plane, off)
    require(segments, "Січна площина не перетинає бічної поверхні: лінії зрізу на розгортці немає.")
    return finish(flat, chained(segments), residual, on_plane,
                  f"Лінію зрізу перенесено на розгортку {body}: на кожній грані площина дає відрізок, "
                  "його кінці лежать на ребрах. На кожному ребрі розгортки відкладіть від основи "
                  "натуральну відстань до точки зрізу (частка довжини ребра та сама, що в просторі) "
                  "і з'єднайте сусідні точки прямими в межах грані.")


def prism_cut(points: tuple[Point3, ...], height: float, plane) -> Flat:
    flat = prism(points, height)
    offsets = [0.0]
    for length in edge_lengths(points):
        offsets.append(offsets[-1] + length)
    faces = []
    for i, a in enumerate(points):
        b = points[(i + 1) % len(points)]
        faces.append(((a, b, Point3(b.x, b.y, b.z + height), Point3(a.x, a.y, a.z + height)),
                      (Point2(offsets[i], 0), Point2(offsets[i + 1], 0),
                       Point2(offsets[i + 1], -height), Point2(offsets[i], -height))))
    return faces_cut(flat, faces, plane, "призми")


def pyramid_cut(points: tuple[Point3, ...], apex: Point3, plane) -> Flat:
    flat = pyramid(points, apex)
    fan = flat.outline[0]
    faces = [((apex, a, points[(i + 1) % len(points)]), (fan[0], fan[i + 1], fan[i + 2]))
             for i, a in enumerate(points)]
    return faces_cut(flat, faces, plane, "піраміди")


def circle_angles(a: float, b: float, c: float) -> list[float]:
    """Angles in [0, 2π) where a·cos θ + b·sin θ = c."""
    size = hypot(a, b)
    if size < EPSILON or abs(c) > size:
        return []
    middle, spread = atan2(b, a), acos(max(-1.0, min(1.0, c / size)))
    return sorted({(middle + spread) % (2 * pi), (middle - spread) % (2 * pi)})


def round_cut(kind: str, origin: Point3, radius: float, height: float, plane, seam=None, looking="згори") -> Flat:
    """Cut line of a vertical cylinder or cone. The seam is the generator through (x0 + r, y0).

    A body with another axis is cut in its own frame; `seam` is then the seam's point of the base in world
    coordinates and `looking` says from where the generators run anticlockwise, so the note stays true."""
    flat = (cylinder if kind == "cylinder" else cone)(radius, height)
    apex = Point3(origin.x, origin.y, origin.z + height)
    slant = sqrt(radius * radius + height * height)
    sweep = 2 * pi * radius / slant
    length = height if kind == "cylinder" else slant

    def foot(theta):
        return Point3(origin.x + radius * cos(theta), origin.y + radius * sin(theta), origin.z)

    def head(theta):
        return apex if kind == "cone" else Point3(origin.x + radius * cos(theta), origin.y + radius * sin(theta), origin.z + height)

    def paper(theta, along):
        """`along` is the distance from the base up the generator."""
        if kind == "cylinder":
            return Point2(radius * theta, -along)
        # The sector is drawn apex down, i.e. turned half a revolution, so going round as seen
        # from outside runs leftwards on it.
        phi, rho = sweep * (1 - theta / (2 * pi)), slant - along
        return Point2(rho * sin(phi), -rho * cos(phi))

    def crossing(theta):
        low, high = plane_value(plane, foot(theta)), plane_value(plane, head(theta))
        if abs(low - high) < EPSILON:
            return None
        fraction = low / (low - high)
        if -EPSILON <= fraction <= 1 + EPSILON:
            return min(1.0, max(0.0, fraction)) * length
        return None

    n = plane.normal
    size = sqrt(n.x * n.x + n.y * n.y + n.z * n.z)
    a, b = n.x * radius / size, n.y * radius / size
    level = plane_value(plane, origin)
    contained = (kind == "cylinder" and abs(n.z) / size < EPSILON
                 or kind == "cone" and abs(plane_value(plane, apex)) < EPSILON)
    if contained:
        # The plane holds whole generators: a vertical plane through a cylinder, or a plane through
        # the apex of a cone. Those generators are the cut lines.
        thetas = circle_angles(a, b, -level)
        paths = [(paper(t, 0.0), paper(t, length)) for t in thetas]
        checked = [(t, along) for t in thetas for along in (0.0, length)]
    else:
        # Where the cut leaves the lateral surface through a base is found exactly, not from the grid.
        ends = circle_angles(a, b, -level)
        if kind == "cylinder":
            ends += circle_angles(a, b, -level - n.z * height / size)
        thetas = sorted({*(2 * pi * i / ARC_STEPS for i in range(ARC_STEPS + 1)), *ends})
        paths, run, checked = [], [], []
        for theta in thetas:
            along = crossing(theta)
            if along is None:
                if len(run) > 1:
                    paths.append(tuple(run))
                run = []
                continue
            run.append(paper(theta, along))
            checked.append((theta, along))
        if len(run) > 1:
            paths.append(tuple(run))
    require(paths, "Січна площина не перетинає бічної поверхні: лінії зрізу на розгортці немає.")
    residual = on_plane = 0.0
    for theta, along in checked:
        start, end = foot(theta), head(theta)
        point = Point3(*(s + (e - s) * along / length for s, e in zip(start, end)))
        at, reference = paper(theta, along), paper(theta, 0.0)
        on_plane = max(on_plane, abs(plane_value(plane, point)))
        residual = max(residual, abs(hypot(at.x - reference.x, at.y - reference.y) - distance3(start, point)))
    body = "циліндра" if kind == "cylinder" else "конуса"
    return finish(flat, paths, residual, on_plane,
                  f"Лінію зрізу перенесено на розгортку {body} по твірних. Шов — твірна через точку "
                  + (f"основи ({origin.x + radius:g}; {origin.y:g})" if seam is None else
                     f"основи ({seam.x:g}; {seam.y:g}; {seam.z:g})")
                  + f"; твірні йдуть проти годинникової стрілки, якщо дивитися {looking}. На кожній твірній від основи відкладіть натуральну "
                  "відстань до точки зрізу й з'єднайте точки лекалом. Точки, де лінія зрізу виходить "
                  "на основу, знайдено точно, а не з поділу кола.")
