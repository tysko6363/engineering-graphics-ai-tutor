"""Exact hidden-line clipping in the orthographic image plane."""
from fractions import Fraction

from .geometry import OrthographicView, Point2, Point3, Polyhedron, decimal


def cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def edge_intervals(solid: Polyhedron, view: OrthographicView):
    """For each edge, its parameter intervals [lo, hi] ⊂ [0, 1] with an occlusion flag, exactly.

    A projected triangle covers an interval of an edge wherever all three barycentric weights are
    nonnegative. It occludes only where its depth is strictly nearer. All four inequalities are affine
    in the edge parameter. Faces must be convex or provided as triangles; an open sheet of triangles is
    opaque from both sides.
    """
    toward = view.down.cross(view.right)
    points = []
    for p in solid.vertices:
        at = view.project(p)
        points.append((decimal(at.x), decimal(at.y), decimal(sum(a*b for a, b in zip(toward, p)))))
    triangles = []
    for face in solid.faces:
        for i in range(1, len(face) - 1):
            a, b, c = (points[j] for j in (face[0], face[i], face[i + 1]))
            area = cross(a, b, c)
            if area:
                triangles.append((a, b, c, area))

    for i, j in solid.edges:
        start, end = points[i], points[j]
        if start[:2] == end[:2]:
            continue
        hidden = []
        for a, b, c, area in triangles:
            def values(p):
                weights = (cross(b, c, p) / area, cross(c, a, p) / area, cross(a, b, p) / area)
                depth = sum(w * v[2] for w, v in zip(weights, (a, b, c))) - p[2]
                return (*weights, depth)

            lo, hi = Fraction(0), Fraction(1)
            for index, (left, right) in enumerate(zip(values(start), values(end))):
                if left < 0 and right < 0 or index == 3 and left <= 0 and right <= 0:
                    lo = hi
                    break
                if left < 0:
                    lo = max(lo, left / (left - right))
                elif right < 0:
                    hi = min(hi, left / (left - right))
            if lo < hi:
                hidden.append((lo, hi))
        cursor = Fraction(0)
        merged = []
        for lo, hi in sorted(hidden):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
            else:
                merged.append((lo, hi))
        for lo, hi in merged:
            if cursor < lo:
                yield (i, j), cursor, lo, False
            yield (i, j), lo, hi, True
            cursor = hi
        if cursor < 1:
            yield (i, j), cursor, Fraction(1), False


def projected_edges(solid: Polyhedron, view: OrthographicView):
    """Yield nonzero projected pieces with their occlusion flag (see `edge_intervals`)."""
    for (i, j), lo, hi, hidden in edge_intervals(solid, view):
        a, b = view.project(solid.vertices[i]), view.project(solid.vertices[j])

        def at(t):
            return Point2(*(float(decimal(u) + t * (decimal(v) - decimal(u))) for u, v in ((a.x, b.x), (a.y, b.y))))
        yield at(lo), at(hi), hidden
