"""A prism over a non-convex base in any plane, the offset of its top in any direction (oblique allowed).

Its lateral faces are parallelograms, convex, so the shared `Facet` serves them. Its two bases are not
convex: a chord across one may leave and re-enter it, so a base is a patch whose chords span its bounding
box and whose `holds` asks whether a point lies in the polygon. The shared tracer then breaks a run
wherever the chord leaves the base, which is exactly where the curve must stop. For occlusion and the
interior the base is cut into triangles and the body into convex triangular prisms; a ray is hidden by the
body if it is hidden by any of them. Only the polygon's own edges are drawn — never the triangulation's.
"""
import numpy as np
from shapely import constrained_delaunay_triangles
from shapely.geometry import Point
from shapely.geometry import Polygon as Region

from .polyhedra import Convex, Facet, Face, exact, polygon_normal, sub, dot


def require(condition, message):
    if not condition:
        raise ValueError(message)


class BaseFacet:
    """A planar, possibly non-convex polygon as a ruled patch: chords across its bounding box."""
    ruled = True
    periodic = False

    def __init__(self, corners: np.ndarray, normal: np.ndarray):
        self.corners = corners
        self.normal = normal / np.linalg.norm(normal)
        self.center = corners.mean(axis=0)
        seed = np.eye(3)[int(np.argmin(np.abs(self.normal)))]
        self.u = np.cross(self.normal, seed)
        self.u /= np.linalg.norm(self.u)
        self.v = np.cross(self.normal, self.u)
        flat = self.flatten(corners)
        self.region = Region(flat)
        along, across = flat[:, 0], flat[:, 1]
        self.span = (float(along.min()), float(along.max()))
        self.reach = (float(across.min()) - 1.0, float(across.max()) + 1.0)

    def flatten(self, points):
        offset = np.asarray(points, dtype=float) - self.center
        return np.stack([offset @ self.u, offset @ self.v], axis=-1)

    def line(self, offset):
        start = self.center + offset * self.u
        return start, self.v, self.reach[0], self.reach[1]

    def value(self, point):
        return float((np.asarray(point) - self.center) @ self.normal)

    def holds(self, point, eps):
        x, y = self.flatten(point)
        here = Point(float(x), float(y))
        return bool(self.region.contains(here) or self.region.exterior.distance(here) <= eps)

    def residual(self, point):
        x, y = self.flatten(point)
        here = Point(float(x), float(y))
        outside = 0.0 if self.region.contains(here) else self.region.exterior.distance(here)
        return abs(self.value(point)) + outside


class Prismatic:
    """The prism body: exact vertices and edges for the lesson, float pieces for tracing and visibility."""
    kind = "polyhedron"
    name = "призми"

    def __init__(self, base, offset):
        base = [exact(p) for p in base]
        require(len(base) >= 3, "Основа потребує щонайменше трьох вершин.")
        normal = polygon_normal(base)
        require(any(normal), "Основа не має площі: вершини лежать на одній прямій, збігаються або контур перетинає "
                             "сам себе так, що його частини взаємно знищуються. Задайте простий багатокутник.")
        require(all(dot(normal, sub(p, base[0])) == 0 for p in base), "Вершини основи не лежать в одній площині.")
        shift = exact(offset)
        require(dot(normal, shift) != 0, "Бічне ребро лежить у площині основи: тіла немає.")
        top = [tuple(a + b for a, b in zip(p, shift)) for p in base]
        self.base, self.top, self.shift = base, top, shift
        self.vertices = base + top
        count = len(base)
        self.edges = sorted({tuple(sorted(pair)) for i in range(count) for pair in
                             ((base[i], base[(i + 1) % count]), (top[i], top[(i + 1) % count]), (base[i], top[i]))})
        self.points = np.array([[float(c) for c in p] for p in self.vertices])
        self.scale = max(1.0, float(np.abs(self.points).max()), float(np.ptp(self.points, axis=0).max()))
        lower = np.array([[float(c) for c in p] for p in base])
        upper = np.array([[float(c) for c in p] for p in top])
        n = np.array([float(c) for c in normal])
        self.bottom = BaseFacet(lower, n)
        require(self.bottom.region.is_valid and self.bottom.region.area > 1e-9,
                "Основа має бути простим багатокутником: сторони не перетинаються, вершини по порядку обходу.")
        self.upper = BaseFacet(upper, n)
        self.bottom.exact_corners, self.upper.exact_corners = base, top
        laterals = []
        for i in range(count):
            quad = (base[i], base[(i + 1) % count], top[(i + 1) % count], top[i])
            face_normal = polygon_normal(list(quad))
            laterals.append(Facet(Face(quad, face_normal, dot(face_normal, quad[0]))))
        self.laterals = laterals
        # Convex triangular prisms over a triangulation of the base, for the interior and for occlusion.
        flat_triangles = list(constrained_delaunay_triangles(self.bottom.region).geoms)
        self.cells = []
        for triangle in flat_triangles:
            corners = [self.bottom.center + x * self.bottom.u + y * self.bottom.v
                       for x, y in list(triangle.exterior.coords)[:3]]
            self.cells.append(Convex.prism([tuple(round(c, 9) for c in p) for p in corners], tuple(map(float, shift))))

    def pieces(self, caps=True):
        return [*self.laterals, self.bottom, self.upper]

    def residual(self, point):
        return min(piece.residual(point) for piece in self.pieces())

    def inside(self, points):
        points = np.asarray(points, dtype=float)
        found = np.zeros(len(points), bool)
        for cell in self.cells:
            found |= cell.inside(points)
        return found

    def contains(self, point):
        return bool(self.inside(np.asarray(point, dtype=float)[None])[0])

    def occluded(self, points, ray, eps=1e-7):
        points = np.asarray(points, dtype=float)
        hidden = np.zeros(len(points), bool)
        for cell in self.cells:
            hidden |= cell.occluded(points, ray, eps)
        return hidden

    def occludes(self, point, ray):
        return bool(self.occluded(np.asarray(point, dtype=float)[None], ray)[0])

    def silhouette(self, ray):
        """The polygon's own edges only; the visibility pass dashes the hidden ones."""
        return [([np.array([float(c) for c in a]), np.array([float(c) for c in b])], False) for a, b in self.edges]



def base_segments(facet: BaseFacet, corners_exact, origin, normal):
    """Where the plane normal·(x − origin) = 0 crosses a non-convex base: segments of their common line
    inside the polygon. The line is exact; clipping it to the polygon is done in floats."""
    from shapely.geometry import LineString
    from .polyhedra import add, cross, scaled
    from fractions import Fraction
    face_normal = polygon_normal(corners_exact)
    direction = cross(face_normal, normal)
    if not any(direction):
        return []
    offset = dot(face_normal, corners_exact[0])
    base = add(scaled(cross(normal, direction), offset), scaled(cross(direction, face_normal), dot(normal, origin)))
    base = scaled(base, Fraction(1) / dot(direction, direction))
    p = np.array([float(c) for c in base])
    d = np.array([float(c) for c in direction])
    d /= np.linalg.norm(d)
    reach = 4 * float(np.ptp(facet.corners, axis=0).max() + np.linalg.norm(p - facet.center))
    line = LineString(facet.flatten(np.array([p - reach * d, p + reach * d])))
    common = facet.region.intersection(line)
    parts = getattr(common, "geoms", [common])
    found = []
    for part in parts:
        if part.is_empty or part.geom_type != "LineString":
            continue
        (x0, y0), (x1, y1) = list(part.coords)[0], list(part.coords)[-1]
        a = facet.center + x0 * facet.u + y0 * facet.v
        b = facet.center + x1 * facet.u + y1 * facet.v
        found.append((a, b))
    return found


def section_prismatic(body: "Prismatic", origin, normal):
    """The section by a plane: exact segments on the lateral faces, clipped segments on the bases."""
    from .polyhedra import face_plane
    origin, normal = exact(origin), exact(normal)
    segments = []
    for facet in body.laterals:
        segment = face_plane(facet.face, origin, normal)
        if segment:
            segments.append(tuple(np.array([float(c) for c in p]) for p in segment))
    segments += base_segments(body.bottom, body.base, origin, normal)
    segments += base_segments(body.upper, body.top, origin, normal)
    # A plane through a vertex or along an edge only touches: no segment of length.
    return [s for s in segments if float(np.linalg.norm(s[1] - s[0])) > 1e-9 * body.scale]


# --- Face against face, for a non-convex prism with another polyhedron -----------------------------------
# Tracing along chords breaks down between two planar faces when the chords run parallel to the other face,
# so polyhedral pairs are intersected face by face: the line of the two planes, clipped to both polygons.


def frame_of(piece):
    """(centre, u, v, normal, polygon in (u, v)) of a planar piece, convex Facet or non-convex BaseFacet."""
    if isinstance(piece, BaseFacet):
        return piece.center, piece.u, piece.v, piece.normal, piece.region
    flat = [((c - piece.center) @ piece.u, (c - piece.center) @ piece.v) for c in piece.corners]
    return piece.center, piece.u, piece.v, piece.normal, Region(flat)


def intervals(frame, point, direction, reach):
    from shapely.geometry import LineString
    centre, u, v, _, region = frame
    a, b = point - reach * direction, point + reach * direction
    line = LineString([((a - centre) @ u, (a - centre) @ v), ((b - centre) @ u, (b - centre) @ v)])
    common = region.intersection(line)
    found = []
    for part in getattr(common, "geoms", [common]):
        if part.is_empty or part.geom_type != "LineString":
            continue
        ends = []
        for x, y in (list(part.coords)[0], list(part.coords)[-1]):
            q = centre + x * u + y * v
            ends.append(float((q - point) @ direction))
        found.append((min(ends), max(ends)))
    return found


def planar_intersection(first, second):
    """Segments where the faces of two polyhedra meet, float, each checked later on both bodies."""
    segments = []
    reach = 4 * max(first.scale, second.scale)
    for a in first.pieces():
        fa = frame_of(a)
        for b in second.pieces():
            fb = frame_of(b)
            direction = np.cross(fa[3], fb[3])
            size = float(np.linalg.norm(direction))
            if size < 1e-12:
                continue
            direction /= size
            # A point on both planes, the nearest to the first face's centre.
            m = np.array([fa[3], fb[3], direction])
            point = np.linalg.solve(m, np.array([fa[3] @ fa[0], fb[3] @ fb[0], direction @ fa[0]]))
            for s0, s1 in intervals(fa, point, direction, reach):
                for t0, t1 in intervals(fb, point, direction, reach):
                    low, high = max(s0, t0), min(s1, t1)
                    if high - low > 1e-9 * reach:
                        segments.append((point + low * direction, point + high * direction))
    return segments


# --- A polyhedron given by its faces ---------------------------------------------------------------------
# Vertices and faces (index loops, each a simple planar polygon, convex or not). The surface must be closed
# and consistently oriented: every edge shared by exactly two faces, traversed in opposite directions. Its
# interior is decided by casting a ray and counting crossings; occlusion by the intervals between crossings.


def triangles_of(facet: BaseFacet):
    flat = list(constrained_delaunay_triangles(facet.region).geoms)
    return [np.array([facet.center + x * facet.u + y * facet.v for x, y in list(t.exterior.coords)[:3]]) for t in flat]


def crossings(points, ray, triangles):
    """For each point, the parameters t where point + t·ray crosses the triangles (Möller–Trumbore)."""
    found = [[] for _ in range(len(points))]
    for triangle in triangles:
        a, b, c = triangle
        e1, e2 = b - a, c - a
        p = np.cross(ray, e2)
        det = float(e1 @ p)
        if abs(det) < 1e-14:
            continue
        s = points - a
        u = (s @ p) / det
        q = np.cross(s, e1)
        v = (q @ ray) / det
        t = (q @ e2) / det
        hit = (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1 + 1e-12)
        for index in np.nonzero(hit)[0]:
            found[index].append(float(t[index]))
    return found


class Faced:
    """A closed polyhedron by vertices and faces; non-convex allowed."""
    kind = "polyhedron"
    name = "багатогранника"

    def __init__(self, vertices, faces):
        exact_vertices = [exact(p) for p in vertices]
        require(len(faces) >= 4, "Замкнений багатогранник має щонайменше чотири грані.")
        used = {}
        for face in faces:
            require(len(face) >= 3 and len(set(face)) == len(face) and all(0 <= i < len(vertices) for i in face),
                    "Грань — щонайменше три різні номери вершин із наявних.")
            for a, b in zip(face, face[1:] + face[:1]):
                used[(a, b)] = used.get((a, b), 0) + 1
        for (a, b), count in used.items():
            require(count == 1 and used.get((b, a)) == 1,
                    f"Поверхня не замкнена або грані орієнтовано непослідовно: ребро {a}–{b} має належати рівно двом "
                    "граням, які проходять його в протилежних напрямах.")
        self.vertices = exact_vertices
        self.points = np.array([[float(c) for c in p] for p in exact_vertices])
        self.scale = max(1.0, float(np.abs(self.points).max()), float(np.ptp(self.points, axis=0).max()))
        self.edges = sorted({tuple(sorted((exact_vertices[a], exact_vertices[b]))) for a, b in used})
        self.facets = []
        volume = 0.0
        for face in faces:
            corners = [exact_vertices[i] for i in face]
            normal = polygon_normal(corners)
            require(any(normal), "Грань без площі: її вершини лежать на одній прямій.")
            require(all(dot(normal, sub(p, corners[0])) == 0 for p in corners), "Вершини грані не лежать в одній площині.")
            facet = BaseFacet(np.array([[float(c) for c in p] for p in corners]), np.array([float(c) for c in normal]))
            require(facet.region.is_valid and facet.region.area > 1e-12, "Грань має бути простим багатокутником.")
            facet.exact_corners = corners
            self.facets.append(facet)
            volume += float(np.array([float(c) for c in corners[0]]) @ np.array([float(c) for c in normal]))
        require(abs(volume) > 1e-9, "Багатогранник не має об’єму.")
        self.triangles = [t for facet in self.facets for t in triangles_of(facet)]
        # A ray in no special direction, so that it does not run along an edge or a face.
        probe = np.array([0.5784, 0.5762, 0.5779])
        self._probe = probe / np.linalg.norm(probe)

    def pieces(self, caps=True):
        return self.facets

    def residual(self, point):
        return min(facet.residual(point) for facet in self.facets)

    def inside(self, points):
        points = np.asarray(points, dtype=float)
        hits = crossings(points, self._probe, self.triangles)
        odd = np.array([len({round(t, 9) for t in found if t > 1e-9}) % 2 == 1 for found in hits], bool)
        # A point on the surface is not inside, by more than rounding or otherwise.
        near = np.array([self.residual(p) < 1e-7 * self.scale for p in points], bool)
        return odd & ~near

    def contains(self, point):
        return bool(self.inside(np.asarray(point, dtype=float)[None])[0])

    def occluded(self, points, ray, eps=1e-7):
        points = np.asarray(points, dtype=float)
        ray = np.asarray(ray, dtype=float)
        ray = ray / np.linalg.norm(ray)
        hits = crossings(points, ray, self.triangles)
        floor = 1e-4 * self.scale
        hidden = np.zeros(len(points), bool)
        for index, found in enumerate(hits):
            ts = sorted({round(t, 9) for t in found if t > eps * self.scale})
            for t0, t1 in zip(ts, ts[1:]):
                if t1 - t0 > floor and self.contains(points[index] + (t0 + t1) / 2 * ray):
                    hidden[index] = True
                    break
        return hidden

    def occludes(self, point, ray):
        return bool(self.occluded(np.asarray(point, dtype=float)[None], ray)[0])

    def silhouette(self, ray):
        return [([np.array([float(c) for c in a]), np.array([float(c) for c in b])], False) for a, b in self.edges]

    def section_segments(self, point, normal):
        return section_planar(self, point, normal)


Prismatic.section_segments = Faced.section_segments


def section_planar(body, origin, normal):
    """The section of any polyhedron by a plane: convex faces exactly, the others clipped in floats."""
    from .polyhedra import face_plane
    origin, normal = exact(origin), exact(normal)
    segments = []
    for piece in body.pieces():
        if isinstance(piece, BaseFacet):
            segments += base_segments(piece, piece.exact_corners, origin, normal)
        else:
            segment = face_plane(piece.face, origin, normal)
            if segment:
                segments.append(tuple(np.array([float(c) for c in p]) for p in segment))
    return [s for s in segments if float(np.linalg.norm(s[1] - s[0])) > 1e-9 * body.scale]
