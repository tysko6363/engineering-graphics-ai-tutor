"""Finite solids of revolution with arbitrary axes, and one tracer for all of their intersections.

A sphere, cylinder or cone is a quadric bounded by planar end disks. Every boundary piece except
the sphere is ruled: the lateral surface of a cylinder or cone by its generators, an end disk by
parallel chords. A line meets a quadric where a quadratic vanishes and a plane where a linear
function does, so one routine — walk a ruled piece's line family and solve on each line — traces
any pair of these surfaces, a solid against a cutting plane, and the end curves where a body
passes through another's base. Only sphere against sphere or plane has no ruled piece, and that
is a circle in closed form.

The arithmetic is floating point. What makes a result trustworthy is the residual check every
traced point passes on both surfaces, not the formula that produced it.
"""
from dataclasses import dataclass
from functools import cached_property
from math import acos, atan2, cos, pi, sin, sqrt, tau
from typing import Literal

import numpy as np

from .geometry import Point2, Point3
from .contact import keep_creases, seamless
from .polyhedra import Convex, intersect_convex, section_convex
from .surface_intersection import Curve, stitch_curves

SOLIDS = ("sphere", "cylinder", "cone")
TINY = 1e-12
SAMPLES = 720


def unit(vector, message="Напрям не може бути нульовим."):
    vector = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length < 1e-9:
        raise ValueError(message)
    return vector / length


def frame(axis):
    """Two unit vectors completing `axis` to a right-handed orthonormal frame."""
    seed = np.eye(3)[int(np.argmin(np.abs(axis)))]
    u = unit(np.cross(axis, seed))
    return u, np.cross(axis, u)


@dataclass(frozen=True, eq=False)
class Solid:
    kind: Literal["sphere", "cylinder", "cone"]
    base: np.ndarray          # sphere: centre; cylinder and cone: centre of the base disk
    axis: np.ndarray          # unit; for a cone it points from the base to the apex
    radius: float
    height: float = 0.0

    @classmethod
    def sphere(cls, center, radius):
        if not radius > 0:
            raise ValueError("Радіус сфери має бути додатним.")
        return cls("sphere", np.asarray(center, dtype=float), np.array([0., 0., 1.]), float(radius))

    @classmethod
    def cylinder(cls, start, end, radius):
        return cls._axial("cylinder", start, end, radius)

    @classmethod
    def cone(cls, base, apex, radius):
        return cls._axial("cone", base, apex, radius)

    @classmethod
    def _axial(cls, kind, start, end, radius):
        start = np.asarray(start, dtype=float)
        delta = np.asarray(end, dtype=float) - start
        height = float(np.linalg.norm(delta))
        if height < 1e-9 or not radius > 0:
            raise ValueError("Тіло обертання потребує різних кінців осі й додатного радіуса.")
        return cls(kind, start, delta / height, float(radius), height)

    @cached_property
    def scale(self):
        return max(1.0, self.radius, self.height, float(np.abs(self.base).max()))

    @cached_property
    def frame(self):
        return frame(self.axis)

    def coordinates(self, point):
        """Axial coordinate from the base and distance from the axis."""
        offset = np.asarray(point, dtype=float) - self.base
        along = float(offset @ self.axis)
        return along, float(np.linalg.norm(offset - along * self.axis))

    def rim(self, along):
        """Radius of the cross-section at an axial coordinate."""
        return self.radius * (1 - along / self.height) if self.kind == "cone" else self.radius

    def implicit(self, point):
        """Negative inside the infinite quadric, zero on it; quadratic along every line."""
        if self.kind == "sphere":
            offset = np.asarray(point, dtype=float) - self.base
            return float(offset @ offset) - self.radius ** 2
        along, distance = self.coordinates(point)
        return distance ** 2 - self.rim(along) ** 2

    def residual(self, point):
        """Distance-like error of a point that should lie on the lateral surface."""
        if self.kind == "sphere":
            return abs(float(np.linalg.norm(np.asarray(point) - self.base)) - self.radius)
        along, distance = self.coordinates(point)
        slant = self.height / sqrt(self.height ** 2 + self.radius ** 2) if self.kind == "cone" else 1
        outside = max(0., -along, along - self.height)
        return abs(distance - self.rim(along)) * slant + outside

    def occludes(self, point, ray):
        """True when the forward sight ray runs through the interior of this finite solid."""
        return bool(self.occluded(np.asarray(point, dtype=float)[None], ray)[0])

    def contains(self, point):
        """Strictly inside the material, by more than rounding; a boundary point is not inside."""
        return bool(self.inside(np.asarray(point, dtype=float)[None])[0])

    def along_ray(self, points, ray):
        """Coefficients of the implicit function on point + t·ray, for many points at once.

        Written out per kind rather than sampled, so a whole outline is classified in one pass.
        """
        offset = points - self.base
        if self.kind == "sphere":
            a = np.full(len(points), float(ray @ ray))
            return a, 2 * offset @ ray, np.einsum("ij,ij->i", offset, offset) - self.radius ** 2
        along, rate = offset @ self.axis, float(ray @ self.axis)
        across = offset - along[:, None] * self.axis
        sideways = ray - rate * self.axis
        a = np.full(len(points), float(sideways @ sideways))
        b = 2 * across @ sideways
        c = np.einsum("ij,ij->i", across, across)
        if self.kind == "cylinder":
            return a, b, c - self.radius ** 2
        slope = (self.radius / self.height) ** 2
        rest = self.height - along
        return a - slope * rate ** 2, b + 2 * slope * rate * rest, c - slope * rest ** 2

    def occluded(self, points, ray, eps=1e-7):
        """Which points are hidden by this solid along the forward sight ray.

        A ray that grazes this very surface — along an outline, or down a generator when the body
        is seen along its axis — keeps the implicit function within rounding of zero, so its sign
        alone flickers. Occlusion therefore needs material: a chord of real length whose middle
        lies inside by more than rounding.
        """
        ray = np.asarray(ray, dtype=float)
        count = len(points)
        low, high = np.full(count, eps), np.full(count, np.inf)
        valid = np.ones(count, bool)
        if self.kind != "sphere":
            along, rate = (points - self.base) @ self.axis, float(ray @ self.axis)
            if abs(rate) < TINY:
                valid = (eps < along) & (along < self.height - eps)
            else:
                first, second = -along / rate, (self.height - along) / rate
                low, high = np.maximum(eps, np.minimum(first, second)), np.maximum(first, second)
        a, b, c = self.along_ray(points, ray)
        size = np.abs(a) + np.abs(b) + np.abs(c) + TINY
        discriminant = b * b - 4 * a * c
        quadratic_ = np.abs(a) > TINY * size
        root = np.sqrt(np.maximum(discriminant, 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            near = np.where(quadratic_, np.minimum((-b - root) / (2 * a), (-b + root) / (2 * a)), 0)
            far = np.where(quadratic_, np.maximum((-b - root) / (2 * a), (-b + root) / (2 * a)), 0)
            linear = np.where(np.abs(b) > TINY * size, -c / b, 0)
        inf = np.inf
        crossing = discriminant > 0
        # Up to two open intervals of t where the implicit function is negative.
        starts = np.stack([np.full(count, inf), np.full(count, inf)])
        ends = np.stack([np.full(count, -inf), np.full(count, -inf)])
        bowl = quadratic_ & (a > 0) & crossing
        starts[0, bowl], ends[0, bowl] = near[bowl], far[bowl]
        cap = quadratic_ & (a < 0)
        split = cap & crossing
        starts[0, split], ends[0, split] = -inf, near[split]
        starts[1, split], ends[1, split] = far[split], inf
        whole = (cap & ~crossing) | (~quadratic_ & (np.abs(b) <= TINY * size) & (c < 0))
        starts[0, whole], ends[0, whole] = -inf, inf
        rising = ~quadratic_ & (b > TINY * size)
        starts[0, rising], ends[0, rising] = -inf, linear[rising]
        falling = ~quadratic_ & (b < -TINY * size)
        starts[0, falling], ends[0, falling] = linear[falling], inf
        floor, depth = 1e-4 * self.scale, 1e-9 * self.scale ** 2
        hidden = np.zeros(count, bool)
        with np.errstate(invalid="ignore", over="ignore"):
            # An empty interval runs from +inf to -inf; its NaN middle compares false, as it should.
            for start, end in zip(starts, ends):
                start, end = np.maximum(low, start), np.minimum(high, end)
                length = end - start
                middle = start + np.minimum(np.where(np.isfinite(length), length, self.scale), self.scale) / 2
                value = a * middle ** 2 + b * middle + c
                hidden |= (length > floor) & (value < -depth)
        return hidden & valid

    def inside(self, points):
        """Which points are strictly inside the material, by more than rounding."""
        depth = 1e-9 * self.scale ** 2
        offset = points - self.base
        if self.kind == "sphere":
            return np.einsum("ij,ij->i", offset, offset) - self.radius ** 2 < -depth
        along = offset @ self.axis
        across = offset - along[:, None] * self.axis
        rim = self.radius * (1 - along / self.height) if self.kind == "cone" else self.radius
        margin = 1e-7 * self.scale
        return ((margin < along) & (along < self.height - margin)
                & (np.einsum("ij,ij->i", across, across) - rim ** 2 < -depth))

    def pieces(self, caps=True):
        lateral = [Lateral(self)]
        if not caps or self.kind == "sphere":
            return lateral
        ends = [Disk(self.base, -self.axis, self.radius)]
        if self.kind == "cylinder":
            ends.append(Disk(self.base + self.height * self.axis, self.axis, self.radius))
        return lateral + ends


def quadratic(function):
    """Exact coefficients of a function known to be quadratic, from three samples."""
    middle, ahead, behind = function(0.), function(1.), function(-1.)
    return (ahead + behind) / 2 - middle, (ahead - behind) / 2, middle


@dataclass(frozen=True, eq=False)
class Lateral:
    solid: Solid

    @property
    def ruled(self):
        return self.solid.kind != "sphere"

    span = (0.0, tau)
    periodic = True

    def line(self, angle):
        """The generator at `angle`: a point, a direction and the parameter range on the solid."""
        solid = self.solid
        u, v = solid.frame
        start = solid.base + solid.radius * (cos(angle) * u + sin(angle) * v)
        if solid.kind == "cylinder":
            return start, solid.axis, 0.0, solid.height
        return start, solid.base + solid.height * solid.axis - start, 0.0, 1.0

    def value(self, point):
        return self.solid.implicit(point)

    def holds(self, point, eps):
        if self.solid.kind == "sphere":
            return True
        along = self.solid.coordinates(point)[0]
        return -eps <= along <= self.solid.height + eps

    def residual(self, point):
        return self.solid.residual(point)


@dataclass(frozen=True, eq=False)
class Disk:
    center: np.ndarray
    normal: np.ndarray
    radius: float
    ruled = True
    periodic = False

    @property
    def span(self):
        return (-self.radius, self.radius)

    def line(self, offset):
        u, v = frame(self.normal)
        half = sqrt(max(0.0, self.radius ** 2 - offset ** 2))
        return self.center + offset * u - half * v, v, 0.0, 2 * half

    def value(self, point):
        return float((np.asarray(point) - self.center) @ self.normal)

    def holds(self, point, eps):
        offset = np.asarray(point) - self.center
        return float(np.linalg.norm(offset - (offset @ self.normal) * self.normal)) <= self.radius + eps

    def residual(self, point):
        offset = np.asarray(point) - self.center
        radial = float(np.linalg.norm(offset - (offset @ self.normal) * self.normal))
        return abs(float(offset @ self.normal)) + max(0.0, radial - self.radius)


@dataclass(frozen=True, eq=False)
class Cut:
    """An unbounded cutting plane: it bounds nothing and hides nothing."""
    origin: np.ndarray
    normal: np.ndarray
    exact_origin: tuple | None = None     # the decimals as given, for exact polyhedral sections
    exact_normal: tuple | None = None
    ruled = False

    def value(self, point):
        return float((np.asarray(point) - self.origin) @ self.normal)

    def holds(self, point, eps):
        return True

    def residual(self, point):
        return abs(self.value(point))


def trace(ruled, other, eps, samples=SAMPLES, chord=None):
    """Edges where the line family of `ruled` meets `other`, both clipped to their extents.

    Each line meets a quadric in at most two points, labelled by the sign in front of the root.
    A label stays continuous between events — a tangency, where both labels meet, or a clip at
    either piece's boundary — so a run of valid samples is one edge. Its ends are refined by
    bisection; at a tangency the root is taken as double, so the two labels close on one point.
    """
    low, high = ruled.span

    def solve(parameter, double=False, slack=eps):
        start, direction, first, last = ruled.line(parameter)
        a, b, c = quadratic(lambda s: other.value(start + s * direction))
        size = abs(a) + abs(b) + abs(c) + TINY
        if abs(a) <= 1e-10 * size:
            roots = [None if abs(b) <= TINY * size else -c / b, None]
            tangent = False
        else:
            discriminant = b * b - 4 * a * c
            tangent = discriminant < 0
            if tangent and not double:
                roots = [None, None]
            else:
                root = 0.0 if double else sqrt(discriminant)
                roots = [(-b - sign * root) / (2 * a) for sign in (1, -1)]
        points = []
        for value in roots:
            point = None if value is None else start + value * direction
            margin = slack / max(1e-9, float(np.linalg.norm(direction)))
            within = value is not None and first - margin <= value <= last + margin
            points.append(point if within and other.holds(point, slack) else None)
        return points, tangent

    grid = np.linspace(low, high, samples + 1)
    values = [solve(float(t)) for t in grid]
    limit = chord if chord else 0.005 * max(1.0, float(np.ptp(np.array(
        [p for points, _ in values for p in points if p is not None] or [[0, 0, 0]]), axis=0).max()))
    edges, isolated = [], []
    for label in (0, 1):
        run = []
        for index, (points, _) in enumerate(values):
            if points[label] is not None:
                if not run and index:
                    run.append(edge_end(solve, grid[index - 1], grid[index], label))
                run.append((float(grid[index]), points[label]))
                continue
            if run:
                run.append(edge_end(solve, grid[index], grid[index - 1], label))
                close(run, solve, label, limit, edges, isolated)
                run = []
        if run:
            close(run, solve, label, limit, edges, isolated)
    return edges, isolated


def close(run, solve, label, limit, edges, isolated):
    """Finish a run: densify it so no chord exceeds `limit`, or keep it as an isolated touch."""
    if len(run) < 2:
        isolated.append(run[0][1])
        return
    points = [run[0][1]]

    def fill(t0, p0, t1, p1, depth):
        if depth > 16 or float(np.linalg.norm(p1 - p0)) <= limit:
            points.append(p1)
            return
        middle = (t0 + t1) / 2
        found = solve(middle)[0][label]
        if found is None:
            points.append(p1)
            return
        fill(t0, p0, middle, found, depth + 1)
        fill(middle, found, t1, p1, depth + 1)

    for (t0, p0), (t1, p1) in zip(run, run[1:]):
        fill(t0, p0, t1, p1, 0)
    edges.append(points)


def edge_end(solve, outside, inside, label):
    """The boundary of a run, between an invalid and a valid parameter, as (parameter, point)."""
    outside, inside = float(outside), float(inside)
    # Refine against the exact extents: the sampling slack would otherwise push every clipped
    # end past the boundary, and two pieces meeting there would miss each other.
    if solve(inside, slack=0.0)[0][label] is None:
        return inside, solve(inside)[0][label]
    for _ in range(60):
        middle = (outside + inside) / 2
        if solve(middle, slack=0.0)[0][label] is None:
            outside = middle
        else:
            inside = middle
    points, _ = solve(inside, slack=0.0)
    if solve(outside)[1]:
        # The run ends at a tangency: both labels close on the double root, not √error apart.
        merged = solve(inside, double=True, slack=0.0)[0][label]
        return inside, merged if merged is not None else points[label]
    return inside, points[label]


def sphere_plane(solid, normal, offset):
    """Circle of a sphere with the plane normal·x = offset, or nothing."""
    normal = unit(normal)
    height = offset - float(solid.base @ normal)
    if abs(height) >= solid.radius:
        return []
    center = solid.base + height * normal
    radius = sqrt(solid.radius ** 2 - height ** 2)
    u, v = frame(normal)
    angles = np.linspace(0, tau, SAMPLES + 1)
    return [[center + radius * (cos(t) * u + sin(t) * v) for t in angles]]


def intersect(first, second, caps=True):
    """All curves where the boundaries of two bodies meet; a body may be a cutting plane.

    Returns the stitched curves and the largest residual of any point on each body.
    """
    eps = 1e-7 * max(scale_of(first), scale_of(second))
    exact = exact_pair(first, second)
    if exact is not None:
        return exact
    left = first.pieces(caps) if hasattr(first, "pieces") else [first]
    right = second.pieces(caps) if hasattr(second, "pieces") else [second]
    edges, isolated = [], []
    for a in left:
        for b in right:
            gridded = next(((x, y) for x, y in ((a, b), (b, a)) if hasattr(x, "surface_grid")), None)
            walked = None if gridded else walk(a, b)
            if gridded:
                # A torus or a general surface of revolution is not quadratic along lines: its own net of
                # parallels and meridians is walked instead.
                from .torus import contour
                alone = []
                found = contour(gridded[0].surface_grid, gridded[1], eps, alone)
            elif walked:
                found, alone = trace(*walked, eps)
            else:
                found, alone = spheres(a, b, eps), []
            edges += found
            isolated += alone
    edges = snap(edges, 1e-6 * max(scale_of(first), scale_of(second)))
    curves = stitch_curves([tuple(edge) for edge in edges],
                           {tuple(round(float(x), 7) for x in p): p for p in isolated})
    residuals = [max((surface_residual(body, p) for curve in curves for p in curve.points), default=0.0)
                 for body in (first, second)]
    tolerance = 1e-6 * max(scale_of(first), scale_of(second))
    if any(value > tolerance for value in residuals):
        raise ArithmeticError("Точка перетину не пройшла перевірку належності обом поверхням.")
    return curves, residuals


def snap(edges, tolerance):
    """Give ends that meet within `tolerance` one shared point, so stitching joins them exactly.

    Pieces traced separately — a lateral arc and the chord on an end disk — reach their common
    rim point by different refinements; rounding their coordinates would split a closed section
    whenever the two values fall on either side of a rounding boundary.
    """
    anchors = []
    result = []
    for edge in edges:
        edge = list(edge)
        for index in (0, -1):
            point = edge[index]
            match = next((anchor for anchor in anchors if np.linalg.norm(anchor - point) <= tolerance), None)
            if match is None:
                anchors.append(point)
            else:
                edge[index] = match
        result.append(edge)
    return result


def walk(a, b):
    """Which piece's lines to walk: a ruled lateral surface first, so a plane on the other side
    stays a linear equation; any ruled piece next; none when both are spheres or planes."""
    for piece, other in ((a, b), (b, a)):
        if isinstance(piece, Lateral) and piece.ruled:
            return piece, other
    for piece, other in ((a, b), (b, a)):
        if getattr(piece, "ruled", False):
            return piece, other
    return None


def spheres(a, b, eps):
    """Sphere against sphere or against a cutting plane: a circle in closed form."""
    sphere, other = (a, b) if isinstance(a, Lateral) else (b, a)
    solid = sphere.solid
    if isinstance(other, Cut):
        return sphere_plane(solid, other.normal, float(other.origin @ unit(other.normal)))
    if isinstance(other, Lateral) and other.solid.kind == "sphere":
        far = other.solid
        line = far.base - solid.base
        distance = float(np.linalg.norm(line))
        if distance < 1e-9:
            if abs(far.radius - solid.radius) < eps:
                raise ValueError("Сфери збігаються: спільна вся поверхня, кривої перетину немає.")
            return []
        normal = line / distance
        # The radical plane of the two spheres holds their common circle.
        offset = (solid.radius ** 2 - far.radius ** 2 + distance ** 2) / (2 * distance)
        return sphere_plane(solid, normal, offset + float(solid.base @ normal))
    return []


def scale_of(body):
    return body.scale if hasattr(body, "scale") else max(1.0, float(np.abs(body.origin).max()))


def exact_pair(first, second):
    """Two polyhedra, or a polyhedron and a plane, meet along exact segments: no tracing needed."""
    if isinstance(first, Convex) and isinstance(second, Convex):
        lines = intersect_convex(first, second)
        floats = [[np.array([float(c) for c in p]) for p in points] for points, _ in lines]
        pieces = [(a, b) for points in floats for a, b in zip(points, points[1:])]
        kept = keep_creases((first, second), pieces, max(first.scale, second.scale))
        if len(kept) < len(pieces):
            # Flush faces in one plane: their seams are not edges of the part; what remains is restitched.
            scale = max(first.scale, second.scale)
            curves = stitch_curves([tuple(s) for s in snap([list(s) for s in kept], 1e-6 * scale)], {})
            residuals = [max((surface_residual(b, p) for c in curves for p in c.points), default=0.0)
                         for b in (first, second)]
            return curves, residuals
    elif isinstance(first, Cut) and isinstance(second, Convex) or isinstance(first, Convex) and isinstance(second, Cut):
        body, cut = (first, second) if isinstance(first, Convex) else (second, first)
        lines = section_convex(body, cut.exact_origin, cut.exact_normal)
    elif (any(hasattr(body, "facets") or hasattr(body, "laterals") for body in (first, second))
          and all(isinstance(b, Convex) or hasattr(b, "facets") or hasattr(b, "laterals") for b in (first, second))):
        from .nonconvex import planar_intersection
        scale = max(first.scale, second.scale)
        segments = snap([list(s) for s in keep_creases((first, second), planar_intersection(first, second), scale)],
                        1e-6 * scale)
        curves = stitch_curves([tuple(s) for s in segments], {})
        residuals = [max((surface_residual(b, p) for c in curves for p in c.points), default=0.0) for b in (first, second)]
        return curves, residuals
    elif (any(hasattr(body, "facets") or hasattr(body, "laterals") for body in (first, second))
          and any(isinstance(b, Cut) for b in (first, second))):
        # A non-convex polyhedron: its faces are planar, so the section is segments face by face, stitched.
        from .nonconvex import section_planar as section_prismatic
        body, cut = (first, second) if isinstance(second, Cut) else (second, first)
        origin = cut.exact_origin if cut.exact_origin is not None else tuple(cut.origin)
        normal = cut.exact_normal if cut.exact_normal is not None else tuple(cut.normal)
        segments = snap([list(s) for s in section_prismatic(body, origin, normal)], 1e-6 * body.scale)
        curves = stitch_curves([tuple(s) for s in segments], {})
        residuals = [max((surface_residual(b, p) for c in curves for p in c.points), default=0.0) for b in (first, second)]
        return curves, residuals
    else:
        return None
    curves = [Curve(tuple(np.array([float(c) for c in p]) for p in points), closed) for points, closed in lines]
    residuals = [max((surface_residual(body, p) for c in curves for p in c.points), default=0.0)
                 for body in (first, second)]
    return curves, residuals


def surface_residual(body, point):
    """Distance of a point from the nearest boundary piece of a body."""
    if isinstance(body, (Cut, Convex)):
        return body.residual(point)
    return min(piece.residual(point) for piece in body.pieces(True))


def silhouette(solid, ray):
    """3D polylines whose projection along `ray` is the body's outline, end ellipses included.

    The outline generators of a cylinder lie where the axis and the sight span the tangent
    plane; those of a cone where the surface normal is perpendicular to the sight. A cone seen
    so steeply that the apex projects inside its base has none, and the base ellipse is all.
    """
    ray = unit(ray)
    angles = np.linspace(0, tau, SAMPLES + 1)
    if solid.kind == "sphere":
        u, v = frame(ray)
        return [([solid.base + solid.radius * (cos(t) * u + sin(t) * v) for t in angles], True)]
    u, v = frame(solid.axis)
    rims = [solid.base] + ([solid.base + solid.height * solid.axis] if solid.kind == "cylinder" else [])
    paths = [([center + solid.radius * (cos(t) * u + sin(t) * v) for t in angles], True) for center in rims]
    across = np.cross(solid.axis, ray)
    if solid.kind == "cylinder":
        if np.linalg.norm(across) < 1e-9:
            return paths[:1]
        side = unit(across)
        for sign in (-1, 1):
            start = solid.base + sign * solid.radius * side
            paths.append((list(np.linspace(start, start + solid.height * solid.axis, 181)), False))
        return paths
    apex = solid.base + solid.height * solid.axis
    su, sv, sa = float(u @ ray), float(v @ ray), float(solid.axis @ ray)
    planar = sqrt(su * su + sv * sv)
    if solid.height * planar > abs(solid.radius * sa):
        phase = atan2(sv, su)
        spread = acos(-solid.radius * sa / (solid.height * planar))
        for angle in (phase + spread, phase - spread):
            start = solid.base + solid.radius * (cos(angle) * u + sin(angle) * v)
            # Sampled, not two points: visibility is decided per piece, and a generator can pass
            # behind or through another body along its length.
            paths.append((list(np.linspace(start, apex, 181)), False))
    return paths


def projected(paths, view, solids, role="given"):
    """Project 3D polylines into a view, split where the material of any solid hides them.

    Each piece is classified by the sight ray cast from its start, a point on an analytic
    surface, never from a chord midpoint that could lie inside a solid. A piece lying inside
    another solid is dropped: bodies that pass through each other form one part, and its
    outline has no lines buried in material — neither solid nor dashed.
    """
    ray = np.asarray(tuple(view.down.cross(view.right)), dtype=float)
    right, down = (np.asarray(tuple(axis), dtype=float) for axis in (view.right, view.down))
    runs = []
    for points, closed in paths:
        if len(points) < 2:
            continue
        if len(points) == 2:
            points = straight(points[0], points[1], ray, solids)
        array = np.asarray(points, dtype=float)
        starts = array[:-1]
        buried = np.zeros(len(starts), bool)
        hidden = np.zeros(len(starts), bool)
        for solid in solids:
            buried |= solid.inside(starts)
            hidden |= solid.occluded(starts, ray)
        flat = [Point2(float(x), float(y)) for x, y in zip(array @ right, array @ down)]
        first = len(runs)
        previous = None
        for index in range(len(starts)):
            if buried[index]:
                previous = None
                continue
            if previous is not None and previous == hidden[index]:
                runs[-1]["points"].append(flat[index + 1])
            else:
                runs.append({"role": role, "closed": False, "hidden": bool(hidden[index]),
                             "points": [flat[index], flat[index + 1]]})
            previous = hidden[index]
        if closed and len(runs) - first == 1 and not buried.any():
            runs[first]["closed"] = True
    return runs


def straight(start, end, ray, solids, samples=64):
    """A straight edge sampled and split exactly where its visibility changes.

    Each change between samples is bisected and marked by two points, the last of one state and
    the first of the next, so a dashed run ends where the occluder's outline actually crosses.
    """
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)

    def state(t):
        point = (start + t * (end - start))[None]
        return (any(bool(s.inside(point)[0]) for s in solids),
                any(bool(s.occluded(point, ray)[0]) for s in solids))

    ts = [i / samples for i in range(samples + 1)]
    grid = start + np.outer(ts, end - start)
    buried = np.zeros(len(ts), bool)
    hidden = np.zeros(len(ts), bool)
    for solid in solids:
        buried |= solid.inside(grid)
        hidden |= solid.occluded(grid, ray)
    states = list(zip(buried.tolist(), hidden.tolist()))
    result = [0.0]
    for (t0, s0), (t1, s1) in zip(zip(ts, states), zip(ts[1:], states[1:])):
        if s0 != s1:
            low, high = t0, t1
            for _ in range(40):
                middle = (low + high) / 2
                low, high = (middle, high) if state(middle) == s0 else (low, middle)
            result += [low, high]
        result.append(t1)
    return [start + t * (end - start) for t in result]


def outline_strokes(solid, view, solids=None):
    """The outline of one body in any view, with hidden parts dashed."""
    ray = tuple(view.down.cross(view.right))
    paths = solid.silhouette(ray) if hasattr(solid, "silhouette") else silhouette(solid, ray)
    if getattr(solid, "kind", None) == "polyhedron" and solids:
        paths = seamless(paths, solid, solids)
    return projected(paths, view, solids or [solid])


def as_point(value):
    return Point3(*map(float, value))


def hits(line, body, caps=True):
    """Points where one line of a ruled piece meets a body, each clipped to both extents."""
    start, direction, first, last = line
    pieces = body.pieces(caps) if hasattr(body, "pieces") else [body]
    eps = 1e-7 * scale_of(body)
    found = []
    for piece in pieces:
        a, b, c = quadratic(lambda s: piece.value(start + s * direction))
        size = abs(a) + abs(b) + abs(c) + TINY
        if hasattr(piece, "line_roots"):
            roots = piece.line_roots(start, direction)
        elif abs(a) <= 1e-10 * size:
            roots = [] if abs(b) <= TINY * size else [-c / b]
        else:
            discriminant = b * b - 4 * a * c
            roots = [] if discriminant < 0 else [(-b - sign * sqrt(discriminant)) / (2 * a) for sign in (1, -1)]
        for value in roots:
            point = start + value * direction
            if first - 1e-9 <= value <= last + 1e-9 and piece.holds(point, eps) \
                    and not any(np.linalg.norm(point - other) < 1e-6 for other in found):
                found.append(point)
    return found
