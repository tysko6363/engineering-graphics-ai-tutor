"""A general surface of revolution about a vertical axis, given by its meridian polyline (r, z).

Its section by a plane is built the way it is drawn by hand: horizontal auxiliary planes cut the surface
along parallels (circles) and the cutting plane along a straight trace; their common points are on the
curve. Walking each meridian segment, the parallel's radius and height vary linearly, so the two
branches (±) are continuous until the trace becomes tangent to the parallel, where they meet; that
point is found by bisection, so the branches join into one closed or open curve. Each point is then
checked independently: on the plane, and at a distance from the axis that lies on the meridian.
"""
from dataclasses import dataclass
from math import hypot, sqrt

import numpy as np

from .geometry import Point3
from .surface_intersection import Curve, stitch_curves

SAMPLES = 96


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Meridian:
    centre: tuple[float, float]               # the axis: x, y
    profile: tuple[tuple[float, float], ...]  # (r, z) vertices

    def __post_init__(self):
        require(len(self.profile) >= 2, "Меридіан задається щонайменше двома точками (r, z).")
        require(all(r >= 0 for r, _ in self.profile), "Радіус меридіана r не може бути від'ємним.")
        require(all(hypot(b[0] - a[0], b[1] - a[1]) > 1e-9 for a, b in zip(self.profile, self.profile[1:])),
                "Сусідні точки меридіана збігаються.")

    def segments(self):
        return list(zip(self.profile, self.profile[1:]))

    def residual(self, point: Point3) -> float:
        """Distance in the meridian plane from the point's (ρ, z) to the profile polyline."""
        rho = hypot(point.x - self.centre[0], point.y - self.centre[1])
        best = float("inf")
        for (r0, z0), (r1, z1) in self.segments():
            dr, dz = r1 - r0, z1 - z0
            t = max(0.0, min(1.0, ((rho - r0) * dr + (point.z - z0) * dz) / (dr * dr + dz * dz)))
            best = min(best, hypot(rho - r0 - t * dr, point.z - z0 - t * dz))
        return best


def level_points(meridian: Meridian, normal, offset, r, z):
    """Common points of the parallel (radius r at height z) and the plane n·p = offset, as (−, +)."""
    nx, ny, nz = normal
    across = hypot(nx, ny)
    cx, cy = meridian.centre
    distance = (offset - nz * z - nx * cx - ny * cy) / across
    square = r * r - distance * distance
    if square < 0:
        return None
    foot = (cx + nx / across * distance, cy + ny / across * distance)
    half = sqrt(square)
    direction = (-ny / across, nx / across)
    return tuple(Point3(foot[0] + s * half * direction[0], foot[1] + s * half * direction[1], z) for s in (-1, 1))


def section(meridian: Meridian, normal, offset):
    """Curves of the section, the auxiliary levels used, and the largest residuals on both surfaces."""
    size = sqrt(sum(c * c for c in normal))
    require(size > 0, "Нормаль січної площини не може бути нульовою.")
    normal = tuple(c / size for c in normal)
    offset = offset / size
    if hypot(normal[0], normal[1]) < 1e-12:
        return level_section(meridian, normal, offset)
    edges = []
    for (r0, z0), (r1, z1) in meridian.segments():
        def at(t):
            r = r1 if t == 1 else r0 + t * (r1 - r0)
            z = z1 if t == 1 else z0 + t * (z1 - z0)
            return level_points(meridian, normal, offset, r, z)

        ts = [i / SAMPLES for i in range(SAMPLES + 1)]
        found = [at(t) for t in ts]
        run = []
        for index, (t, pair) in enumerate(zip(ts, found)):
            if pair is not None:
                if not run and index:
                    run.append((boundary(at, ts[index - 1], t), "edge"))
                run.append((t, pair))
                continue
            if run:
                run.append((boundary(at, t, ts[index - 1]), "edge"))
                edges += branches(run, at)
                run = []
        if run:
            edges += branches(run, at)
    curves = stitch_curves([tuple(edge) for edge in edges if len(edge) > 1], {})
    return curves


def boundary(at, outside, inside):
    for _ in range(60):
        middle = (outside + inside) / 2
        if at(middle) is None:
            outside = middle
        else:
            inside = middle
    return inside


def branches(run, at):
    """Turn a run of (t, pair) into the − branch and the + branch; a tangency end joins them."""
    entries = [(t, at(t)) if pair == "edge" else (t, pair) for t, pair in run]
    minus = [as_tuple(pair[0]) for _, pair in entries]
    plus = [as_tuple(pair[1]) for _, pair in entries]
    if run[0][1] == "edge":
        # At the tangency the two points coincide: start both branches from one point.
        plus[0] = minus[0]
    if run[-1][1] == "edge":
        plus[-1] = minus[-1]
    return [minus, plus]


def as_tuple(point: Point3):
    return np.array([point.x, point.y, point.z])


def level_section(meridian, normal, offset):
    """A horizontal plane cuts the surface along whole parallels: one circle where the meridian crosses it."""
    z = offset / normal[2]
    curves = []
    for (r0, z0), (r1, z1) in meridian.segments():
        if (z0 - z) * (z1 - z) > 0 or z0 == z1:
            continue
        t = (z - z0) / (z1 - z0)
        r = r0 + t * (r1 - r0)
        if r <= 1e-12 or any(abs(np.hypot(*(c.points[0][:2] - np.array(meridian.centre))) - r) < 1e-9 for c in curves):
            continue
        points = tuple(np.array([meridian.centre[0] + r * np.cos(a), meridian.centre[1] + r * np.sin(a), z])
                       for a in np.linspace(0, 2 * np.pi, 361))
        curves.append(Curve(points, True))
    return curves


def line_meets(profile, point, direction, low: float = -float("inf"), grazing: bool = False):
    """Parameters t > low where the line point + t·direction meets the surface of revolution about the z axis.

    `profile` is the meridian (r, z). On a belt ρ = r0 + s·Δr, z = z0 + s·Δz the height fixes s, so
    ρ² = r(s)² is quadratic in t; a flat ring is met where z is its height. A double root is a line touching
    the surface: kept only with `grazing`, since it does not pass into the material.
    """
    px, py, pz = (float(c) for c in point)
    dx, dy, dz = (float(c) for c in direction)
    hits = []
    for (r0, z0), (r1, z1) in zip(profile, profile[1:]):
        if abs(z1 - z0) < 1e-12:
            if abs(dz) < 1e-12:
                continue
            t = (z0 - pz) / dz
            rho = hypot(px + t * dx, py + t * dy)
            if t > low and min(r0, r1) - 1e-9 <= rho <= max(r0, r1) + 1e-9:
                hits.append(t)
            continue
        # s = (pz + t·dz − z0)/Δz = s0 + t·s1, r(s) = r0 + Δr·s = a + b·t.
        s0, s1 = (pz - z0) / (z1 - z0), dz / (z1 - z0)
        a, b = r0 + (r1 - r0) * s0, (r1 - r0) * s1
        qa = dx * dx + dy * dy - b * b
        qb = 2 * (px * dx + py * dy - a * b)
        qc = px * px + py * py - a * a
        if abs(qa) < 1e-12 * max(1.0, dx * dx + dy * dy + dz * dz):
            roots = [] if abs(qb) < 1e-12 else [-qc / qb]
        else:
            disc = qb * qb - 4 * qa * qc
            scale = 1e-9 * max(1.0, qb * qb)
            if disc < -scale or (disc <= scale and not grazing):
                continue
            root = sqrt(max(disc, 0.0))
            roots = [(-qb - root) / (2 * qa)] if disc <= scale else [(-qb - root) / (2 * qa), (-qb + root) / (2 * qa)]
        for t in roots:
            s = s0 + t * s1
            if t > low and -1e-9 <= s <= 1 + 1e-9 and a + b * t >= -1e-9:
                hits.append(t)
    return sorted(hits)


def ray_hits(meridian: Meridian, point, direction, eps: float = 1e-3):
    """Parameters t > eps where the ray crosses the surface; `eps` skips the surface the point lies on (a
    chord point of a traced curve sits within 1e-4 mm of it)."""
    cx, cy = meridian.centre
    return line_meets(meridian.profile, (point[0] - cx, point[1] - cy, point[2]), direction, eps)


def inside(meridian: Meridian, rho: float, z: float, tol: float = 1e-7) -> bool:
    """Strictly inside the solid bounded by a closed meridian (both ends on the axis); the surface is outside."""
    if meridian.residual(Point3(meridian.centre[0] + rho, meridian.centre[1], z)) < tol:
        return False
    crossings = 0
    for (r0, z0), (r1, z1) in meridian.segments():
        if (z0 > z) != (z1 > z) and rho < r0 + (z - z0) / (z1 - z0) * (r1 - r0):
            crossings += 1
    return crossings % 2 == 1


def hidden_at(meridian: Meridian, point, toward) -> bool:
    """Whether the ray to the viewer passes through the body after the point.

    A closed body hides the point only along a chord of real length whose middle is inside the material: a
    ray grazing the outline or running along a face seen edge-on does not. An open shell has no material, so
    any further crossing of the surface hides.
    """
    hits = ray_hits(meridian, point, toward)
    if meridian.profile[0][0] > 0 or meridian.profile[-1][0] > 0:
        return bool(hits)
    stops = [0.0, *hits, (hits[-1] if hits else 0.0) + 1.0]
    for t0, t1 in zip(stops, stops[1:]):
        t = (t0 + t1) / 2
        p = [float(c) + t * float(d) for c, d in zip(point, toward)]
        if inside(meridian, hypot(p[0] - meridian.centre[0], p[1] - meridian.centre[1]), p[2]):
            return True
    return False


def split_visibility(meridian: Meridian, points, toward, closed=False):
    """Runs of a curve on the surface as (points, hidden); each change is bisected on its chord."""
    pts = [np.asarray(p, float) for p in points]
    if closed and len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) > 1e-9:
        pts.append(pts[0])
    flags = [hidden_at(meridian, p, toward) for p in pts]
    runs, current = [], [pts[0]]
    for a, b, fa, fb in zip(pts, pts[1:], flags, flags[1:]):
        if fa != fb:
            lo, hi = 0.0, 1.0
            for _ in range(40):
                mid = (lo + hi) / 2
                if hidden_at(meridian, a + mid * (b - a), toward) == fa:
                    lo = mid
                else:
                    hi = mid
            cut = a + (lo + hi) / 2 * (b - a)
            current.append(cut)
            runs.append((current, fa))
            current = [cut]
        current.append(b)
    runs.append((current, flags[-1]))
    if closed and len(runs) > 1 and runs[0][1] == runs[-1][1]:
        # The seam of a closed curve is not a change of visibility: join the first and last runs.
        runs[0] = (runs[-1][0] + runs[0][0][1:], runs[0][1])
        runs.pop()
    return runs
