"""Polyhedra that share a plane: touching faces and flush faces.

Two bodies drawn as one part meet along the edges of their union. Where faces of both lie in one plane the
face-by-face intersection also returns segments that are not edges at all: the outline of a flush overlap
(both faces outward the same way) is a seam inside one flat face. A segment is kept only if the union really
bends there, which a small circle around its midpoint, across it, decides: a flat union fills exactly one half
of it, antipodal samples disagree everywhere. Faces pressed against each other (outward opposite) are contact:
their common patch is reported, and its rim, where the union does bend, stays as the line of intersection.
"""
from math import pi

import numpy as np
from shapely.geometry import Point
from shapely.geometry import Polygon as Region

SAMPLES = 16


def frame(direction):
    seed = np.eye(3)[int(np.argmin(np.abs(direction)))]
    u = np.cross(direction, seed)
    u /= np.linalg.norm(u)
    return u, np.cross(direction, u)


def occupied(bodies, points):
    return np.any([np.asarray(body.inside(points), bool) for body in bodies], axis=0)


def crease(bodies, a, b, scale):
    """Does the union of the bodies bend along the segment a–b (an edge), or is it flat or empty there?"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.linalg.norm(b - a))
    if length < 1e-12 * scale:
        return False
    u, v = frame((b - a) / length)
    middle = (a + b) / 2
    radius = min(1e-3 * scale, length / 4)
    # Half-step offset: no sample lies in an axis plane, where faces usually are.
    angles = [(i + 0.5) * 2 * pi / SAMPLES for i in range(SAMPLES)]
    full = occupied(bodies, np.array([middle + radius * (np.cos(t) * u + np.sin(t) * v) for t in angles]))
    half = SAMPLES // 2
    if full.all() or not full.any():
        return False
    return not all(full[i] != full[i + half] for i in range(half))


def keep_creases(bodies, segments, scale):
    return [s for s in segments if crease(bodies, s[0], s[1], scale)]


def polygons(body):
    """Each face as (corners in floats, outward unit normal)."""
    found = []
    for piece in body.pieces():
        if hasattr(piece, "face"):
            corners = np.array([[float(c) for c in p] for p in piece.face.corners])
            normal = np.array([float(c) for c in piece.face.normal])
        else:
            corners, normal = piece.corners, piece.normal
        found.append((corners, normal / np.linalg.norm(normal)))
    return found


def contact_patches(first, second):
    """Patches where a face of one body lies on a face of the other, outward normals opposite."""
    scale = max(first.scale, second.scale)
    patches = []
    for corners, normal in polygons(first):
        u, v = frame(normal)
        flat = Region([(p @ u, p @ v) for p in corners])
        for other, other_normal in polygons(second):
            if float(normal @ other_normal) > -1 + 1e-9:
                continue
            if float(np.abs((other - corners[0]) @ normal).max()) > 1e-7 * scale:
                continue
            common = flat.intersection(Region([(p @ u, p @ v) for p in other]))
            if common.area <= 1e-9 * scale * scale:
                continue
            level = float(corners[0] @ normal)
            for part in getattr(common, "geoms", [common]):
                if part.geom_type != "Polygon" or part.area <= 1e-9 * scale * scale:
                    continue
                rim = [level * normal + x * u + y * v for x, y in list(part.exterior.coords)[:-1]]
                patches.append({"area_mm2": float(part.area), "normal": normal.tolist(),
                                "corners": [p.tolist() for p in rim]})
    return patches



def flush(first, second, point):
    """Does the point lie where faces of both bodies share a plane and an outward side (a seam, not an edge)?"""
    point = np.asarray(point, float)
    scale = max(first.scale, second.scale)
    tolerance = 1e-7 * scale
    for corners, normal in polygons(first):
        if abs(float((point - corners[0]) @ normal)) > tolerance:
            continue
        u, v = frame(normal)
        flat = Point(point @ u, point @ v)
        if not Region([(p @ u, p @ v) for p in corners]).buffer(tolerance).contains(flat):
            continue
        for other, other_normal in polygons(second):
            if (float(normal @ other_normal) > 1 - 1e-9 and abs(float((point - other[0]) @ other_normal)) <= tolerance
                    and Region([(p @ u, p @ v) for p in other]).buffer(tolerance).contains(flat)):
                return True
    return False


def seam_points(first, second, points, vertices):
    """Piercings that are only seam points of flush faces, not vertices of the line of intersection."""
    vertices = [np.asarray(v, float) for v in vertices]
    scale = max(first.scale, second.scale)
    return [p for p in points if flush(first, second, p)
            and not any(np.linalg.norm(np.asarray(p, float) - v) < 1e-6 * scale for v in vertices)]


def seamless(edges, body, solids):
    """Edges of a polyhedron with the stretches that are mere seams of flush faces removed.

    Only an edge lying in a face plane of another polyhedron can be a seam; along it the union is probed for a
    bend and every change is bisected, so a stretch ends where the other face's outline crosses the edge."""
    others = [s for s in solids if s is not body and getattr(s, "kind", None) == "polyhedron"]
    if not others:
        return edges
    union = [body] + others
    scale = max(s.scale for s in union)
    planes = [(corners[0], normal) for other in others for corners, normal in polygons(other)]
    found = []
    for path, closed in edges:
        a, b = (np.asarray(p, float) for p in path[:2]) if len(path) == 2 else (None, None)
        if a is None or not any(abs(float((a - o) @ n)) < 1e-7 * scale and abs(float((b - o) @ n)) < 1e-7 * scale
                                for o, n in planes):
            found.append((path, closed))
            continue
        step = 1e-4
        bends = lambda t: crease(union, a + max(0.0, t - step) * (b - a), a + min(1.0, t + step) * (b - a), scale)
        marks = np.linspace(0, 1, 33)
        states = [bends(t) for t in marks]
        cuts = [0.0]
        for (t0, s0), (t1, s1) in zip(zip(marks, states), zip(marks[1:], states[1:])):
            if s0 != s1:
                low, high = t0, t1
                for _ in range(40):
                    middle = (low + high) / 2
                    low, high = (middle, high) if bends(middle) == s0 else (low, middle)
                middle = (low + high) / 2
                # The change is where the edge crosses a face plane of the other body: snap to that exactly.
                exact = [float((o - a) @ n_) / float((b - a) @ n_) for o, n_ in planes
                         if abs(float((b - a) @ n_)) > 1e-12 * scale]
                near = min(exact, key=lambda t: abs(t - middle), default=middle)
                cuts.append(near if abs(near - middle) < 1e-3 else middle)
        cuts.append(1.0)
        for t0, t1 in zip(cuts, cuts[1:]):
            if t1 - t0 > 1e-9 and bends((t0 + t1) / 2):
                found.append(([a + t0 * (b - a), a + t1 * (b - a)], False))
    return found
