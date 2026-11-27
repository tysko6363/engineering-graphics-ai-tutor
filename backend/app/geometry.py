"""Geometry in a right-handed Cartesian frame. Lengths are in millimetres."""
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from math import gcd, hypot, isfinite, lcm
from typing import Literal


@dataclass(frozen=True)
class Point2:
    x: float
    y: float


@dataclass(frozen=True)
class Vector3:
    x: float
    y: float
    z: float

    def __iter__(self):
        return iter((self.x, self.y, self.z))

    def dot(self, other: "Vector3") -> float:
        return sum(a * b for a, b in zip(self, other))

    def cross(self, other: "Vector3") -> "Vector3":
        return Vector3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def scaled(self, factor: float) -> "Vector3":
        return Vector3(*(component * factor for component in self))

    def unit(self) -> "Vector3":
        length = hypot(*self)
        if not length or not isfinite(length):
            raise ValueError("Вектор має бути скінченним і ненульовим.")
        return Vector3(*(component / length for component in self))


@dataclass(frozen=True)
class Point3:
    x: float
    y: float
    z: float

    def __iter__(self):
        return iter((self.x, self.y, self.z))

    def to(self, other: "Point3") -> Vector3:
        return Vector3(*(b - a for a, b in zip(self, other)))

    def translated(self, offset: Vector3) -> "Point3":
        return Point3(*(a + b for a, b in zip(self, offset)))


@dataclass(frozen=True)
class Segment:
    start: Point3
    end: Point3


@dataclass(frozen=True)
class Line:
    start: Point3
    through: Point3

    def __post_init__(self):
        if self.start == self.through:
            raise ValueError("Для прямої задайте дві різні точки.")


@dataclass(frozen=True)
class Plane:
    origin: Point3
    normal: Vector3

    def __post_init__(self):
        self.normal.unit()

    def basis(self) -> tuple[Vector3, Vector3]:
        normal = self.normal.unit()
        axis = min((Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1)),
                   key=lambda axis: abs(normal.dot(axis)))
        u = normal.cross(axis).unit()
        return u, normal.cross(u)

    def project(self, point: Point3) -> Point3:
        normal = self.normal.unit()
        return point.translated(normal.scaled(-self.origin.to(point).dot(normal)))

    def signed_value(self, point: Point3) -> Fraction:
        # Exact predicates for the decimal values carried by the API.
        return sum(
            (decimal(p) - decimal(o)) * decimal(n)
            for p, o, n in zip(point, self.origin, self.normal)
        )


@dataclass(frozen=True)
class Circle:
    plane: Plane
    radius: float

    def __post_init__(self):
        if not isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Радіус має бути скінченним і додатним.")


@dataclass(frozen=True)
class Polygon:
    """Boundary vertices in cyclic order."""
    vertices: tuple[Point3, ...]


@dataclass(frozen=True)
class Polyhedron:
    """Convex solid with an explicit vertex and edge list."""
    vertices: tuple[Point3, ...]
    edges: tuple[tuple[int, int], ...]
    faces: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class OrthographicView:
    right: Vector3
    down: Vector3

    def project(self, point: Point3) -> Point2:
        coordinates = Vector3(*point)
        return Point2(self.right.dot(coordinates), self.down.dot(coordinates))

    def project_segment(self, segment: Segment) -> tuple[Point2, Point2]:
        return self.project(segment.start), self.project(segment.end)


FRONT = OrthographicView(Vector3(-1, 0, 0), Vector3(0, 0, -1))
TOP = OrthographicView(Vector3(-1, 0, 0), Vector3(0, 1, 0))
RIGHT = OrthographicView(Vector3(0, -1, 0), Vector3(0, 0, -1))
# True isometry: each unit axis projects to the same length, 2/3 before the square root.
# Keeps the sheet convention of positive x to the left and z upwards.
_SQRT2, _SQRT6 = 2 ** .5, 6 ** .5
ISOMETRIC = OrthographicView(Vector3(-1 / _SQRT2, 1 / _SQRT2, 0),
                             Vector3(1 / _SQRT6, 1 / _SQRT6, -2 / _SQRT6))
# Rectangular dimetry (ГОСТ 2.317): the sight (1, √7, 1)/3 shortens x and z to 2√2/3 ≈ 0.94 and y
# to exactly half of that, √2/3 ≈ 0.47; the x axis falls 7°10′ and the y axis 41°25′ from horizontal.
_SQRT7 = 7 ** .5
DIMETRIC = OrthographicView(Vector3(-_SQRT7 / (2 * _SQRT2), 1 / (2 * _SQRT2), 0),
                            Vector3(1 / (6 * _SQRT2), _SQRT7 / (6 * _SQRT2), -8 / (6 * _SQRT2)))
AXONOMETRIC = {"isometric": ISOMETRIC, "dimetric": DIMETRIC}


def sight(view: OrthographicView) -> Vector3:
    """Unit direction the view looks along; the same one visibility.py uses for depth."""
    return view.down.cross(view.right)


def replace_plane(view: OrthographicView, axis: Vector3) -> OrthographicView:
    """Replace the plane paired with `view`, hinging the new one on `axis`.

    The new projection plane is perpendicular to the retained view's plane, so `axis` must lie
    in that plane. Distances to the retained plane are preserved and laid off along the retained
    line of sight, which is downwards on paper — the same sense in which Π₁ carries depth below
    the frontal view. Retaining the frontal view with axis −x reproduces the plan exactly, which
    is the case every true-length exercise uses. Retaining the plan instead yields the elevation
    hinged to the opposite side of its axis: lengths, shapes and angles are the same, the
    unfolding side is mirrored.
    """
    length = sum(component * component for component in axis) ** .5
    if not length:
        raise ValueError("Напрям нової осі проєкцій не може бути нульовим.")
    direction = sight(view)
    unit = axis.scaled(1 / length)
    if abs(unit.dot(direction)) > 1e-9:
        raise ValueError("Нова вісь проєкцій мусить лежати в площині збереженої проєкції. "
                         "Задайте напрям, перпендикулярний до напряму погляду цієї проєкції.")
    return OrthographicView(unit, direction)


AlignGoal = Literal["parallel", "perpendicular"]


def align_axes(view: OrthographicView, direction: Vector3,
               goal: AlignGoal) -> tuple[tuple[Vector3, AlignGoal], ...]:
    """Axes of the replacements that put the line of sight in the asked relation to `direction`.

    `parallel` ends with the sight along `direction`: a line projects as a point, and a plane
    shows its true size when `direction` is its normal. `perpendicular` ends with the sight across
    it: a line shows its true length, and a plane collapses into a line. Each axis comes back with
    the relation its own view achieves, so a caller can explain the chain instead of restating a
    table of classical rules.

    Those rules fall out of one computation. The first axis is the projection of `direction` onto
    the retained plane — along the projection of a line, across the projection of a plane's level
    line, which is the same vector. The second axis hinges on Π₄ and is perpendicular to the
    direction's trace there. Nothing is normalised: both axes are polynomial in the retained line
    of sight and in `direction`, so components stay rational and `replace_plane` takes the only
    square root.

    An empty result is the honest answer that the retained view already shows what was asked.
    """
    sightline = Vector3(*exact(sight(view)))
    target = Vector3(*exact(direction))
    if not any(target):
        raise ValueError("Напрям, за яким вибирається вісь заміни, не може бути нульовим.")
    along = sightline.dot(target)
    # The target's projection onto the retained plane; zero only when it is the line of sight.
    inside = Vector3(*(t * sightline.dot(sightline) - s * along for t, s in zip(target, sightline)))
    if goal == "perpendicular":
        if along == 0:
            return ()
        if not any(inside):
            raise ValueError("Напрям паралельний погляду збереженої проєкції: там він вироджується "
                             "в точку, а натуральну величину вже показують дві інші стандартні "
                             "проєкції. Заміна площин нічого не додає.")
        return ((reduced(inside), "perpendicular"),)
    if not any(sightline.cross(target)):
        return ()
    if along == 0:
        return ((reduced(target.cross(sightline)), "parallel"),)
    return ((reduced(inside), "perpendicular"),
            (reduced(target.cross(sightline.cross(target))), "parallel"))


def area_vector(vertices: tuple[Point3, ...]) -> Vector3:
    """Twice the oriented area of a closed polygon, exactly; zero when the figure has no area.

    The closed loop makes it independent of the origin, so for a planar polygon it is a normal of
    the figure's plane and its length is the true area — measured in space, not on a projection.
    """
    total = [Fraction(0), Fraction(0), Fraction(0)]
    corners = [exact(vertex) for vertex in vertices]
    for (ax, ay, az), (bx, by, bz) in zip(corners, corners[1:] + corners[:1]):
        total[0] += ay * bz - az * by
        total[1] += az * bx - ax * bz
        total[2] += ax * by - ay * bx
    return Vector3(*total)


def coplanar(vertices: tuple[Point3, ...], normal: Vector3) -> bool:
    """Exact test that every vertex satisfies the plane equation of the first one and `normal`."""
    first, *rest = [exact(vertex) for vertex in vertices]
    components = exact(normal)
    return all(sum((b - a) * n for a, b, n in zip(first, point, components)) == 0 for point in rest)


def rejection(origin: Point3, point: Point3, direction: Vector3) -> Vector3:
    """The part of origin→point perpendicular to `direction`, exactly. Zero on the line itself.

    Two of these on a common edge are the legs of a dihedral angle's linear angle, so the angle
    between them is the dihedral angle by definition rather than by a projection.
    """
    start, end, axis = exact(origin), exact(point), exact(direction)
    squared = sum(component * component for component in axis)
    if not squared:
        raise ValueError("Напрям для перпендикулярної складової не може бути нульовим.")
    span = tuple(b - a for a, b in zip(start, end))
    along = sum(a * b for a, b in zip(span, axis))
    return Vector3(*(s - a * along / squared for s, a in zip(span, axis)))


def exact(triple) -> tuple[Fraction, ...]:
    """Rational components: a Fraction passes through, a float keeps its decimal value."""
    return tuple(value if isinstance(value, Fraction) else decimal(value) for value in triple)


def reduced(vector: Vector3) -> Vector3:
    """The same direction with the smallest whole components, so a derived axis reads cleanly."""
    components = exact(vector)
    scale = reduce(lcm, (value.denominator for value in components))
    whole = [int(value * scale) for value in components]
    divisor = reduce(gcd, (abs(value) for value in whole)) or 1
    return Vector3(*(value // divisor for value in whole))
RECTANGLE_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))


def rectangular_solid(
    kind: Literal["prism", "pyramid"], origin: Point3, width: float, depth: float, height: float
) -> Polyhedron:
    if any(not isfinite(size) or size <= 0 for size in (width, depth, height)):
        raise ValueError("Розміри тіла мають бути скінченними й додатними.")
    def vertex(x: float, y: float, z: float) -> Point3:
        # Preserve decimal boundary coordinates such as 0.1 + 0.2 = 0.3.
        return Point3(*(float(decimal(a) + decimal(b)) for a, b in zip(origin, (x, y, z))))

    base = tuple(vertex(x, y, 0)
                 for x, y in ((0, 0), (width, 0), (width, depth), (0, depth)))
    if kind == "pyramid":
        apex = vertex(width / 2, depth / 2, height)
        return Polyhedron(base + (apex,), RECTANGLE_EDGES + tuple((i, 4) for i in range(4)),
                          ((0, 1, 2, 3),) + tuple((i, j, 4) for i, j in RECTANGLE_EDGES))
    if kind != "prism":
        raise ValueError("Невідомий тип тіла.")
    top_z = vertex(0, 0, height).z
    top = tuple(Point3(point.x, point.y, top_z) for point in base)
    edges = RECTANGLE_EDGES + tuple((i + 4, j + 4) for i, j in RECTANGLE_EDGES)
    faces = ((0, 1, 2, 3), (4, 5, 6, 7)) + tuple((i, j, j + 4, i + 4) for i, j in RECTANGLE_EDGES)
    return Polyhedron(base + top, edges + tuple((i, i + 4) for i in range(4)), faces)


def decimal(value: float) -> Fraction:
    return Fraction(str(value))


def interpolate(start: Point3, end: Point3, parameter: Fraction) -> tuple[Fraction, ...]:
    return tuple(decimal(a) + parameter * (decimal(b) - decimal(a)) for a, b in zip(start, end))


@dataclass(frozen=True)
class LinePlaneIntersection:
    kind: Literal["point", "parallel", "contained"]
    point: Point3 | None = None


def intersect_line_plane(line: Line, plane: Plane) -> LinePlaneIntersection:
    start_value = plane.signed_value(line.start)
    end_value = plane.signed_value(line.through)
    if start_value == end_value:
        return LinePlaneIntersection("contained" if start_value == 0 else "parallel")
    parameter = start_value / (start_value - end_value)
    point = Point3(*map(float, interpolate(line.start, line.through, parameter)))
    return LinePlaneIntersection("point", point)


@dataclass(frozen=True)
class Section:
    kind: Literal["empty", "point", "segment", "polygon", "face"]
    vertices: tuple[Point3, ...]

    @property
    def contour(self) -> Polygon | None:
        return Polygon(self.vertices) if len(self.vertices) >= 3 else None


def intersect_polyhedron_plane(solid: Polyhedron, plane: Plane) -> Section:
    values = tuple(plane.signed_value(point) for point in solid.vertices)
    hits = {tuple(map(decimal, point)) for point, value in zip(solid.vertices, values) if value == 0}
    for i, j in solid.edges:
        if values[i] * values[j] < 0:
            t = values[i] / (values[i] - values[j])
            hits.add(interpolate(solid.vertices[i], solid.vertices[j], t))

    # Dropping the strongest normal component is injective on the cutting
    # plane. The planar convex hull orders the boundary and removes redundant
    # collinear vertices without using angles or a floating-point tolerance.
    drop = max(range(3), key=lambda axis: abs(tuple(plane.normal)[axis]))
    axes = tuple(axis for axis in range(3) if axis != drop)
    ordered = convex_boundary(hits, *axes)
    points = tuple(Point3(*map(float, point)) for point in ordered)
    if len(set(points)) != len(points):
        raise ValueError("Вершини перерізу надто близькі для числової точності креслення.")
    if len(points) < 3:
        return Section(("empty", "point", "segment")[len(points)], points)
    supporting = all(value >= 0 for value in values) or all(value <= 0 for value in values)
    return Section("face" if supporting else "polygon", points)


def convex_boundary(
    points: set[tuple[Fraction, ...]], x: int, y: int
) -> list[tuple[Fraction, ...]]:
    sorted_points = sorted(points, key=lambda point: (point[x], point[y]))
    if len(sorted_points) < 3:
        return sorted_points

    def turn(a, b, c):
        return (b[x] - a[x]) * (c[y] - a[y]) - (b[y] - a[y]) * (c[x] - a[x])

    def half(sequence):
        boundary = []
        for point in sequence:
            while len(boundary) >= 2 and turn(boundary[-2], boundary[-1], point) <= 0:
                boundary.pop()
            boundary.append(point)
        return boundary

    return half(sorted_points)[:-1] + half(reversed(sorted_points))[:-1]
