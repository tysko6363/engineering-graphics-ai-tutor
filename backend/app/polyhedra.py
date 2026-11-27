"""Convex polyhedra in any position, exactly: hull, faces, sections and mutual intersection.

Vertices are kept as rationals, so faces, edges, the points where an edge pierces a face and the
segments where two faces meet are exact. Two convex boundaries meet along segments of face against
face, and every end of such a segment is an edge of one body piercing a face of the other — the
textbook method of edges. The two facts are checked against each other, not merely asserted.

For drawing and for the shared tracer the same body also answers in floating point: its faces are
ruled by chords like a cylinder's end disk, and its interior is the intersection of half-spaces.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

import numpy as np

from .geometry import convex_boundary, decimal

TINY = 1e-12


def exact(point):
    return tuple(value if isinstance(value, Fraction) else decimal(value) for value in point)


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@dataclass(frozen=True)
class Face:
    corners: tuple[tuple[Fraction, ...], ...]   # counter-clockwise seen from outside
    normal: tuple[Fraction, ...]                # outward, not normalised
    offset: Fraction                            # normal·x = offset on the face

    def inward(self, index):
        """Direction into the face from its edge `index`, in the face's plane."""
        start, end = self.corners[index], self.corners[(index + 1) % len(self.corners)]
        return cross(self.normal, sub(end, start))

    def clip(self, point, direction):
        """Parameter interval of point + t·direction inside this face's polygon, or None."""
        low, high = None, None
        for index, corner in enumerate(self.corners):
            w = self.inward(index)
            base, rate = dot(w, sub(point, corner)), dot(w, direction)
            if rate == 0:
                if base < 0:
                    return None
                continue
            bound = -base / rate
            if rate > 0:
                low = bound if low is None else max(low, bound)
            else:
                high = bound if high is None else min(high, bound)
        return low, high

    def holds(self, point):
        return all(dot(self.inward(i), sub(point, corner)) >= 0 for i, corner in enumerate(self.corners))


def hull(points):
    """Faces of the convex hull, exactly. A face is every supporting plane through three points."""
    points = list(dict.fromkeys(exact(p) for p in points))
    if len(points) < 4:
        raise ValueError("Тілу потрібно щонайменше чотири різні вершини не в одній площині.")
    faces = {}
    for i, j, k in combinations(range(len(points)), 3):
        normal = cross(sub(points[j], points[i]), sub(points[k], points[i]))
        if not any(normal):
            continue
        values = [dot(normal, sub(p, points[i])) for p in points]
        if all(v <= 0 for v in values):
            pass
        elif all(v >= 0 for v in values):
            normal = tuple(-c for c in normal)
        else:
            continue
        on = frozenset(index for index, v in enumerate(values) if v == 0)
        faces.setdefault(on, normal)
    # Coplanar points pass the supporting-plane test with every triple, so they would come back as
    # one flat face; a solid needs at least four.
    if len(faces) < 4:
        raise ValueError("Вершини лежать в одній площині: тіла немає.")
    result = []
    for on, normal in faces.items():
        drop = max(range(3), key=lambda axis: abs(normal[axis]))
        axes = [axis for axis in range(3) if axis != drop]
        loop = convex_boundary({points[i] for i in on}, *axes)
        area = (0, 0, 0)
        for a, b in zip(loop, loop[1:] + loop[:1]):
            area = tuple(x + y for x, y in zip(area, cross(a, b)))
        if dot(area, normal) < 0:
            loop = loop[::-1]
        result.append(Face(tuple(loop), normal, dot(normal, loop[0])))
    return result


class Convex:
    """A convex polyhedron: exact faces, plus the float interface every body in a scene shares."""

    kind = "polyhedron"

    def __init__(self, points, name="багатогранника"):
        self.faces = hull(points)
        self.name = name
        corners = list(dict.fromkeys(c for face in self.faces for c in face.corners))
        self.vertices = corners
        edges = set()
        for face in self.faces:
            for a, b in zip(face.corners, face.corners[1:] + face.corners[:1]):
                edges.add(tuple(sorted((a, b))))
        self.edges = sorted(edges)
        self.points = np.array([[float(c) for c in p] for p in corners])
        self.normals = np.array([[float(c) for c in face.normal] for face in self.faces])
        lengths = np.linalg.norm(self.normals, axis=1)
        self.normals /= lengths[:, None]
        self.offsets = np.array([float(face.offset) for face in self.faces]) / lengths
        self.scale = max(1.0, float(np.abs(self.points).max()), float(np.ptp(self.points, axis=0).max()))

    @classmethod
    def prism(cls, base, offset):
        base = [exact(p) for p in base]
        planar_convex(base)
        shift = exact(offset)
        normal = polygon_normal(base)
        if dot(normal, shift) == 0:
            raise ValueError("Бічне ребро призми лежить у площині основи: тіла немає.")
        return cls(base + [tuple(a + b for a, b in zip(p, shift)) for p in base], "призми")

    @classmethod
    def pyramid(cls, base, apex):
        base = [exact(p) for p in base]
        planar_convex(base)
        apex = exact(apex)
        if dot(polygon_normal(base), sub(apex, base[0])) == 0:
            raise ValueError("Вершина піраміди лежить у площині основи: тіла немає.")
        return cls(base + [apex], "піраміди")

    def pieces(self, caps=True):
        if not hasattr(self, "_facets"):
            self._facets = [Facet(face) for face in self.faces]
        return self._facets

    def residual(self, point):
        point = np.asarray(point, dtype=float)
        # The largest plane value is the distance to the boundary for points at or near it.
        return abs(float((self.normals @ point - self.offsets).max()))

    def inside(self, points):
        margin = 1e-7 * self.scale
        return np.all(np.asarray(points) @ self.normals.T - self.offsets < -margin, axis=1)

    def occluded(self, points, ray, eps=1e-7):
        """Hidden where the forward ray runs through the interior, an intersection of half-spaces."""
        points = np.asarray(points, dtype=float)
        ray = np.asarray(ray, dtype=float)
        start = points @ self.normals.T - self.offsets          # negative inside
        rate = self.normals @ ray
        low = np.full(len(points), eps)
        high = np.full(len(points), np.inf)
        valid = np.ones(len(points), bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            for index in range(len(self.faces)):
                if abs(rate[index]) < TINY:
                    valid &= start[:, index] < -1e-9 * self.scale
                    continue
                bound = -start[:, index] / rate[index]
                if rate[index] > 0:
                    high = np.minimum(high, bound)
                else:
                    low = np.maximum(low, bound)
        floor = 1e-4 * self.scale
        middle = low + np.minimum(high - low, self.scale) / 2
        deepest = (points + middle[:, None] * ray) @ self.normals.T - self.offsets
        return valid & (high - low > floor) & np.all(deepest < -1e-7 * self.scale, axis=1)

    def occludes(self, point, ray):
        return bool(self.occluded(np.asarray(point, dtype=float)[None], ray)[0])

    def contains(self, point):
        return bool(self.inside(np.asarray(point, dtype=float)[None])[0])

    def silhouette(self, ray):
        """Every edge; the visibility pass dashes the hidden ones and clips them exactly."""
        return [([np.array([float(c) for c in a]), np.array([float(c) for c in b])], False)
                for a, b in self.edges]

    def section_segments(self, point, normal):
        """Float segments where a plane cuts the faces, for the auxiliary-surface lesson."""
        found = []
        for face in self.faces:
            segment = face_plane(face, exact(point), exact(normal))
            if segment:
                found.append(tuple(np.array([float(c) for c in p]) for p in segment))
        return found


def planar_convex(base):
    if len(base) < 3:
        raise ValueError("Основа потребує щонайменше трьох вершин.")
    normal = polygon_normal(base)
    if not any(normal):
        raise ValueError("Вершини основи лежать на одній прямій або збігаються.")
    if any(dot(normal, sub(p, base[0])) != 0 for p in base):
        raise ValueError("Вершини основи не лежать в одній площині.")
    for a, b, c in zip(base, base[1:] + base[:1], base[2:] + base[:2]):
        if dot(cross(sub(b, a), sub(c, b)), normal) < 0:
            raise ValueError("Основа неопукла. Довільне положення підтримано для опуклих основ; "
                             "призму з неопуклою горизонтальною основою будує kind=poly-section.")


def polygon_normal(points):
    total = (0, 0, 0)
    for a, b in zip(points, points[1:] + points[:1]):
        total = tuple(x + y for x, y in zip(total, cross(a, b)))
    return total


def face_plane(face, origin, normal):
    """Exact segment where `face` meets the plane normal·(x − origin) = 0, or None."""
    direction = cross(face.normal, normal)
    if not any(direction):
        return None
    other = dot(normal, origin)
    # The point of both planes nearest the origin, from the two plane equations.
    base = add(scaled(cross(normal, direction), face.offset), scaled(cross(direction, face.normal), other))
    base = scaled(base, Fraction(1) / dot(direction, direction))
    interval = face.clip(base, direction)
    if interval is None or None in interval or interval[0] >= interval[1]:
        return None
    return add(base, scaled(direction, interval[0])), add(base, scaled(direction, interval[1]))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def scaled(a, k):
    return tuple(x * k for x in a)


def face_face(first, second):
    """Exact segment common to two faces, or None. Coplanar contact is not a crossing."""
    direction = cross(first.normal, second.normal)
    if not any(direction):
        return None
    base = add(scaled(cross(second.normal, direction), first.offset),
               scaled(cross(direction, first.normal), second.offset))
    base = scaled(base, Fraction(1) / dot(direction, direction))
    ranges = [face.clip(base, direction) for face in (first, second)]
    if any(r is None or None in r for r in ranges):
        return None
    low, high = max(r[0] for r in ranges), min(r[1] for r in ranges)
    if low >= high:
        return None
    return add(base, scaled(direction, low)), add(base, scaled(direction, high))


def intersect_convex(first, second):
    """Exact closed or open polylines where two convex boundaries meet."""
    segments = [s for a in first.faces for b in second.faces if (s := face_face(a, b))]
    return chain(segments)


def section_convex(body, origin, normal):
    """Exact polygon where a plane cuts a convex body."""
    return chain([s for face in body.faces if (s := face_plane(face, exact(origin), exact(normal)))])


def chain(segments):
    """Join exact segments sharing ends into polylines; equal rationals meet exactly."""
    adjacency = {}
    for index, (a, b) in enumerate(segments):
        adjacency.setdefault(a, []).append(index)
        adjacency.setdefault(b, []).append(index)
    unused = set(range(len(segments)))
    polylines = []

    def walk(start, index):
        points = [start]
        current = start
        while index is not None and index in unused:
            unused.discard(index)
            a, b = segments[index]
            current = b if a == current else a
            points.append(current)
            if current == start:
                break
            index = next((i for i in adjacency[current] if i in unused), None) if len(adjacency[current]) == 2 else None
        return points, current == start and len(points) > 2

    for point, incident in adjacency.items():
        if len(incident) != 2:
            for index in incident:
                if index in unused:
                    polylines.append(walk(point, index))
    while unused:
        index = min(unused)
        polylines.append(walk(segments[index][0], index))
    return polylines


def piercings(first, second, one_way=False):
    """Points where an edge of one body pierces a face of the other — the method of edges."""
    found = []
    pairs = ((first.edges, second.faces),) if one_way else ((first.edges, second.faces), (second.edges, first.faces))
    for edges, faces in pairs:
        for a, b in edges:
            direction = sub(b, a)
            for face in faces:
                rate = dot(face.normal, direction)
                if rate == 0:
                    continue
                t = (face.offset - dot(face.normal, a)) / rate
                if 0 <= t <= 1:
                    point = add(a, scaled(direction, t))
                    if face.holds(point) and point not in found:
                        found.append(point)
    return found


class Facet:
    """A face as a ruled patch for the shared tracer: chords across the polygon."""
    ruled = True
    periodic = False

    def __init__(self, face):
        self.face = face
        normal = np.array([float(c) for c in face.normal])
        self.normal = normal / np.linalg.norm(normal)
        self.corners = np.array([[float(c) for c in p] for p in face.corners])
        self.center = self.corners.mean(axis=0)
        seed = np.eye(3)[int(np.argmin(np.abs(self.normal)))]
        self.u = np.cross(self.normal, seed)
        self.u /= np.linalg.norm(self.u)
        self.v = np.cross(self.normal, self.u)
        along = (self.corners - self.center) @ self.u
        self.span = (float(along.min()), float(along.max()))
        nexts = np.roll(self.corners, -1, axis=0)
        self.inwards = np.cross(self.normal, nexts - self.corners)

    def line(self, offset):
        """The chord at `offset` along u, as start, direction v and its range."""
        start = self.center + offset * self.u
        low, high = -np.inf, np.inf
        for corner, inward in zip(self.corners, self.inwards):
            base, rate = float(inward @ (start - corner)), float(inward @ self.v)
            if abs(rate) < TINY:
                if base < 0:
                    return start, self.v, 0.0, 0.0
                continue
            bound = -base / rate
            low, high = (max(low, bound), high) if rate > 0 else (low, min(high, bound))
        if not low < high:
            return start, self.v, 0.0, 0.0
        return start, self.v, float(low), float(high)

    def value(self, point):
        return float((np.asarray(point) - self.center) @ self.normal)

    def holds(self, point, eps):
        offset = np.asarray(point) - self.corners
        return bool(np.all(np.einsum("ij,ij->i", offset, self.inwards) / np.linalg.norm(self.inwards, axis=1) >= -eps))

    def residual(self, point):
        offset = np.asarray(point) - self.corners
        outside = -np.einsum("ij,ij->i", offset, self.inwards) / np.linalg.norm(self.inwards, axis=1)
        return abs(self.value(point)) + max(0.0, float(outside.max()))
