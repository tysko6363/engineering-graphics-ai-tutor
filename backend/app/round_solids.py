"""Analytic sections of a sphere and finite cylinders and cones whose axis is parallel to a coordinate axis.

A body with axis x or y (or a negative one) is solved in its own frame, where the axis is vertical, and the
result is carried back. The frame is a signed permutation of the coordinates with determinant +1, so nothing
is rounded on the way: a section of a horizontal cylinder is as exact as one of a vertical cylinder.
"""
from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import cos, pi, sin, sqrt
from typing import Literal

from .geometry import OrthographicView, Plane, Point3, Vector3, decimal
from .polygonal import Boundary, SolidSection

SAMPLES = 128


# Local x, y, z of each axis direction in world coordinates: the body's axis is local z.
FRAMES = {
    "z": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "-z": ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "y": ((0, 0, 1), (1, 0, 0), (0, 1, 0)), "-y": ((0, 0, 1), (-1, 0, 0), (0, -1, 0)),
    "x": ((0, 1, 0), (0, 0, 1), (1, 0, 0)), "-x": ((0, 1, 0), (0, 0, -1), (-1, 0, 0)),
}


@dataclass(frozen=True)
class RoundBody:
    kind: Literal["sphere", "cylinder", "cone"]
    origin: Point3
    radius: float
    height: float | None = None
    axis: str = "z"

    def __post_init__(self):
        if self.radius <= 0 or (self.kind != "sphere" and (self.height is None or self.height <= 0)):
            raise ValueError("Радіус і висота мають бути додатними.")
        if self.kind == "sphere" and self.height is not None:
            raise ValueError("Для сфери задайте центр і радіус.")
        if self.axis not in FRAMES:
            raise ValueError("Вісь тіла задають напрямом осі координат: x, y, z, -x, -y або -z.")

    @property
    def direction(self) -> Vector3:
        return Vector3(*FRAMES[self.axis][2])

    def to_local(self, point: Point3) -> Point3:
        offset = self.origin.to(point)
        return self.origin.translated(Vector3(*(offset.dot(Vector3(*e)) for e in FRAMES[self.axis])))

    def to_world(self, point: Point3) -> Point3:
        offset = tuple(self.origin.to(point))
        frame = FRAMES[self.axis]
        return self.origin.translated(Vector3(*(sum(offset[i] * frame[i][k] for i in range(3)) for k in range(3))))

    def to_world_vector(self, v: Vector3) -> Vector3:
        frame = FRAMES[self.axis]
        return Vector3(*(sum(tuple(v)[i] * frame[i][k] for i in range(3)) for k in range(3)))

    def to_local_vector(self, v: Vector3) -> Vector3:
        return Vector3(*(v.dot(Vector3(*e)) for e in FRAMES[self.axis]))

    def world_axis(self, local: str) -> tuple[str, int]:
        """The world axis a local one runs along, and its sign."""
        row = FRAMES[self.axis]["xyz".index(local)]
        k = next(i for i in range(3) if row[i])
        return "xyz"[k], row[k]

    def world_value(self, local: str, value: float) -> tuple[str, float]:
        """A local coordinate said in the world: the axis it is and its value there."""
        name, sign = self.world_axis(local)
        return name, getattr(self.origin, name) + sign * (value - getattr(self.origin, local))

    def local_given(self, given: dict) -> dict:
        """A point given by some world coordinates, as local coordinates (a missing one stays missing)."""
        out = {}
        for local in "xyz":
            name, sign = self.world_axis(local)
            value = given.get(name)
            out[local] = None if value is None else getattr(self.origin, local) + sign * (value - getattr(self.origin, name))
        return out

    def local(self) -> "RoundBody":
        return RoundBody(self.kind, self.origin, self.radius, self.height)

    def local_plane(self, plane: Plane) -> Plane:
        return Plane(self.to_local(plane.origin),
                     Vector3(*(plane.normal.dot(Vector3(*e)) for e in FRAMES[self.axis])))


def circle(center: Point3, radius: float, u: Vector3, v: Vector3) -> Boundary:
    return Boundary(tuple(
        center.translated(u.scaled(radius * cos(2 * pi * i / SAMPLES)))
              .translated(v.scaled(radius * sin(2 * pi * i / SAMPLES)))
        for i in range(SAMPLES)
    ), True)


def along_axis(view: OrthographicView, axis: Vector3 = Vector3(0, 0, 1)) -> bool:
    """Whether the view looks along the axis. Testing the paper's down vector instead
    misreads an auxiliary view hinged on the elevation, whose down vector is horizontal too."""
    return abs(abs(view.down.cross(view.right).dot(axis)) - 1) <= 1e-12


def across(body: RoundBody, view: OrthographicView):
    """The paper direction across the axis when the axis runs along the other one, else None."""
    a = body.direction
    if abs(abs(view.down.dot(a)) - 1) <= 1e-12:
        return view.right
    if abs(abs(view.right.dot(a)) - 1) <= 1e-12:
        return view.down
    return None


def classical(body: RoundBody, view: OrthographicView) -> bool:
    """The two directions the exact single-contour outline below covers."""
    return body.kind == "sphere" or along_axis(view, body.direction) or across(body, view) is not None


def outline_strokes(body: RoundBody, view: OrthographicView) -> list[dict]:
    """Outline strokes in any view: the classical contour where it applies, otherwise end
    ellipses and tangent generators with the far halves dashed."""
    if classical(body, view):
        path = outline(body, view)
        return [{"role": "given", "closed": path.closed, "points": [view.project(p) for p in path.points]}]
    from .revolution import Solid, outline_strokes as general
    base = tuple(body.origin)
    top = tuple(body.origin.translated(body.direction.scaled(body.height)))
    solid = (Solid.cylinder if body.kind == "cylinder" else Solid.cone)(base, top, body.radius)
    return general(solid, view)


def outline(body: RoundBody, view: OrthographicView) -> Boundary:
    if body.kind == "sphere" or along_axis(view, body.direction):
        return circle(body.origin, body.radius, view.right, view.down)
    # Along the axis the outline is that circle; perpendicular to it the silhouette below
    # is exact. Other directions go through outline_strokes, which builds the end ellipses.
    side = across(body, view)
    if side is None:
        raise ValueError("Обрис круглого тіла будується лише вздовж його осі або перпендикулярно "
                         "до неї. Для похилого напряму погляду потрібні еліптичні дуги торців.")
    left = body.origin.translated(side.scaled(-body.radius))
    right = body.origin.translated(side.scaled(body.radius))
    height = body.direction.scaled(body.height)
    if body.kind == "cone":
        return Boundary((left, right, body.origin.translated(height)), True)
    return Boundary((left, right, right.translated(height), left.translated(height)), True)


def point_section(point: Point3) -> SolidSection:
    return SolidSection("point", (Boundary((point,)),), (point,))


def circular_section(center: Point3, radius: float, plane: Plane) -> SolidSection:
    path = circle(center, radius, *plane.basis())
    return SolidSection("circle", (path,), path.points[::SAMPLES // 4])


def sphere_section(body: RoundBody, plane: Plane) -> SolidSection:
    value = plane.signed_value(body.origin)
    norm2 = sum(decimal(n) ** 2 for n in plane.normal)
    radius2 = decimal(body.radius) ** 2 - value ** 2 / norm2
    if radius2 < 0:
        return SolidSection("empty", ())
    center = plane.project(body.origin)
    if radius2 == 0:
        return point_section(center)
    return circular_section(center, sqrt(float(radius2)), plane)


def round_section(body: RoundBody, plane: Plane) -> SolidSection:
    if body.kind == "sphere":
        return sphere_section(body, plane)
    if body.axis != "z":
        found = round_section(body.local(), body.local_plane(plane))
        return SolidSection(found.kind, tuple(Boundary(tuple(map(body.to_world, path.points)), path.closed)
                                              for path in found.boundaries),
                            tuple(map(body.to_world, found.guides)))

    # Choose u along the horizontal normal and v perpendicular to it. At
    # elevation z the plane fixes u, and the solid supplies v² <= r(z)²-u².
    # Both inequalities |u| <= r(z) are affine in z.
    with localcontext() as context:
        context.prec = 60
        nx, ny, nz = (Decimal(str(n)) for n in plane.normal)
        r = Decimal(str(body.radius))
        height = Decimal(str(body.height))
        d = sum(n * (Decimal(str(q)) - Decimal(str(p)))
                for n, q, p in zip((nx, ny, nz), plane.origin, body.origin))
        horizontal2 = nx*nx + ny*ny
        if not horizontal2:
            z = d / nz
            if z < 0 or z > height:
                return SolidSection("empty", ())
            center = body.origin.translated(Vector3(0, 0, float(z)))
            radius = r if body.kind == "cylinder" else r * (height - z) / height
            return circular_section(center, float(radius), plane) if radius else point_section(center)

        horizontal = horizontal2.sqrt()
        cone = body.kind == "cone"
        through_apex = cone and d == nz * height
        discriminant = (nz * height) ** 2 - r*r * horizontal2
        if through_apex and discriminant > 0:
            return point_section(body.origin.translated(Vector3(0, 0, float(height))))

        lo, hi = Decimal(0), height
        r_slope = -r / height if cone else Decimal(0)
        generator = through_apex and discriminant == 0
        vertical_tangent = not cone and not nz and d*d == r*r * horizontal2
        if not (generator or vertical_tangent):
            for sign in (-1, 1):
                constant = r * horizontal + sign * d
                slope = r_slope * horizontal - sign * nz
                if not slope:
                    if constant < 0:
                        return SolidSection("empty", ())
                elif slope > 0:
                    lo = max(lo, -constant / slope)
                else:
                    hi = min(hi, -constant / slope)
        if through_apex:
            # The exact apex belongs to the plane, regardless of rounding
            # of the irrational horizontal-normal magnitude.
            lo, hi = Decimal(0), height
        if lo > hi:
            return SolidSection("empty", ())

        ux, uy = nx / horizontal, ny / horizontal

        def at(z, sign):
            u = (d - nz*z) / horizontal
            radius = r * (height - z) / height if cone else r
            radicand = radius*radius - u*u
            v = Decimal(0) if generator or vertical_tangent else max(Decimal(0), radicand).sqrt()
            return body.origin.translated(Vector3(float(u*ux - sign*v*uy),
                                                 float(u*uy + sign*v*ux), float(z)))

        if lo == hi:
            return point_section(at(lo, 0))
        if generator or vertical_tangent:
            ends = (at(lo, 0), at(hi, 0))
            return SolidSection("segment", (Boundary(ends),), ends)
        if through_apex:
            vertices = (at(lo, 1), at(lo, -1), at(hi, 0))
            return SolidSection("triangle", (Boundary(vertices, True),), vertices)
        if not cone and not nz:
            vertices = (at(lo, 1), at(hi, 1), at(hi, -1), at(lo, -1))
            return SolidSection("rectangle", (Boundary(vertices, True),), vertices)

        levels = [lo + (hi - lo) * Decimal(str((1 - cos(pi * i / SAMPLES)) / 2))
                  for i in range(SAMPLES + 1)]
        upper = [at(z, 1) for z in levels]
        lower = [at(z, -1) for z in reversed(levels)]
        path = tuple(dict.fromkeys(upper + lower))
        guides = tuple(dict.fromkeys([upper[0], upper[SAMPLES//2], upper[-1],
                                      lower[0], lower[SAMPLES//2], lower[-1]]))
        kind = "ellipse" if not cone or discriminant > 0 else "parabola" if discriminant == 0 else "hyperbola"
        return SolidSection(kind, (Boundary(path, True),), guides)
