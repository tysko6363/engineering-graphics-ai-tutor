"""A general solid of revolution about any axis, given by its meridian polyline (r, h), as a body.

The meridian is a polyline, so the surface is a chain of cones, cylinders and flat rings joined along
parallels. It is not a quadric as a whole, so like the torus it is traced on its own net: θ around the
axis, t along the meridian (not periodic: from its first point to its last). The signed distance to the
meridian in the half-plane through the axis is the implicit function; the outline is in closed form
segment by segment, because along one cone segment the normal keeps its angle to the axis.
"""
from dataclasses import dataclass
from functools import cached_property
from math import acos, atan2, cos, sin, tau

import numpy as np

from . import meridian as meridians
from .revolution import frame, unit


@dataclass(frozen=True, eq=False)
class Revolved:
    base: np.ndarray            # the point of the axis where h = 0
    axis: np.ndarray            # unit
    profile: tuple              # ((r, h), ...)
    kind = "revolution"
    periodic = False

    @classmethod
    def make(cls, base, axis, profile):
        profile = tuple((float(r), float(h)) for r, h in profile)
        if len(profile) < 2:
            raise ValueError("Меридіан задається щонайменше двома точками (r, h).")
        if any(r < 0 for r, _ in profile):
            raise ValueError("Радіус меридіана r не може бути від'ємним.")
        if any(np.hypot(b[0] - a[0], b[1] - a[1]) < 1e-9 for a, b in zip(profile, profile[1:])):
            raise ValueError("Сусідні точки меридіана збігаються.")
        if max(r for r, _ in profile) < 1e-9:
            raise ValueError("Меридіан лежить на осі: поверхні немає.")
        return cls(np.asarray(base, dtype=float), unit(axis, "Вісь не може бути нульовою."), profile)

    @cached_property
    def frame(self):
        return frame(self.axis)

    @cached_property
    def scale(self):
        reach = max(max(r for r, _ in self.profile), max(abs(h) for _, h in self.profile))
        return max(1.0, reach, float(np.abs(self.base).max()))

    @cached_property
    def GRID(self):
        return (180, max(120, 24 * (len(self.profile) - 1)))

    @cached_property
    def lengths(self):
        steps = [np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(self.profile, self.profile[1:])]
        return np.concatenate([[0.0], np.cumsum(steps)]) / sum(steps)

    def at(self, theta, t):
        u, v = self.frame
        theta, t = np.broadcast_arrays(np.asarray(theta, dtype=float), np.asarray(t, dtype=float))
        r = np.interp(t, self.lengths, [p[0] for p in self.profile])
        h = np.interp(t, self.lengths, [p[1] for p in self.profile])
        radial = np.cos(theta)[..., None] * u + np.sin(theta)[..., None] * v
        return self.base + r[..., None] * radial + h[..., None] * self.axis

    def meridian(self, points):
        """(ρ, h) of points in the half-plane through the axis."""
        offset = np.asarray(points, dtype=float) - self.base
        h = offset @ self.axis
        rho = np.linalg.norm(offset - h[..., None] * self.axis, axis=-1)
        return rho, h

    def distance(self, points):
        """Signed distance to the surface in the meridian half-plane: negative inside the closed outline."""
        rho, h = self.meridian(points)
        best = np.full(np.shape(rho), np.inf)
        ring = list(self.profile)
        closed = ring + ([(0.0, ring[-1][1]), (0.0, ring[0][1])] if ring[-1][0] > 0 or ring[0][0] > 0 else [])
        for (r0, h0), (r1, h1) in zip(self.profile, self.profile[1:]):
            dr, dh = r1 - r0, h1 - h0
            t = np.clip(((rho - r0) * dr + (h - h0) * dh) / (dr * dr + dh * dh), 0, 1)
            best = np.minimum(best, np.hypot(rho - r0 - t * dr, h - h0 - t * dh))
        inside = np.zeros(np.shape(rho), bool)
        for (r0, h0), (r1, h1) in zip(closed, closed[1:] + closed[:1]):
            crosses = (h0 > h) != (h1 > h)
            with np.errstate(divide="ignore", invalid="ignore"):
                at = r0 + (h - h0) * (r1 - r0) / (h1 - h0)
            inside ^= crosses & (rho < at)
        return np.where(inside, -best, best)

    def residual(self, point):
        return abs(float(self.distance(np.asarray(point, dtype=float)[None])[0]))

    def implicit(self, point):
        return float(self.distance(np.asarray(point, dtype=float)[None])[0])

    def inside(self, points):
        return self.distance(points) < -1e-7 * self.scale

    def contains(self, point):
        return bool(self.inside(np.asarray(point, dtype=float)[None])[0])

    def occludes(self, point, ray):
        return bool(self.occluded(np.asarray(point, dtype=float)[None], ray)[0])

    def local(self, point):
        """Coordinates in the body's own frame: the axis is z, the base the origin."""
        u, v = self.frame
        offset = np.asarray(point, dtype=float) - self.base
        return float(offset @ u), float(offset @ v), float(offset @ self.axis)

    @cached_property
    def closed_profile(self):
        """The meridian closed along the axis, as `distance` closes it: the boundary of the material."""
        ring = list(self.profile)
        if ring[0][0] > 0:
            ring.insert(0, (0.0, ring[0][1]))
        if ring[-1][0] > 0:
            ring.append((0.0, ring[-1][1]))
        return tuple(ring)

    def occluded(self, points, ray, eps=1e-7):
        """Hidden if the forward ray runs through material for a real length.

        The ray meets each belt of the closed meridian at the roots of a quadratic, exactly; between
        consecutive meetings it is wholly inside or outside, so the middle of each chord decides. A ray grazing
        the outline gives a chord outside the material and does not hide.
        """
        points = np.asarray(points, dtype=float)
        hidden = np.zeros(len(points), bool)
        if not len(points):
            return hidden
        ray = unit(ray)
        u, v = self.frame
        direction = (float(ray @ u), float(ray @ v), float(ray @ self.axis))
        skip = 1e-4 * self.scale
        for index, point in enumerate(points):
            hits = meridians.line_meets(self.closed_profile, self.local(point), direction, skip)
            stops = [skip, *hits, (hits[-1] if hits else skip) + self.scale]
            middles = [point + (t0 + t1) / 2 * ray for t0, t1 in zip(stops, stops[1:])]
            hidden[index] = bool(self.inside(np.asarray(middles)).any())
        return hidden

    def silhouette(self, ray):
        """Parallels at the meridian's vertices, and on each segment the generators where its normal ⟂ the sight."""
        ray = unit(ray)
        u, v = self.frame
        angles = np.linspace(0, tau, 361)
        paths = [(list(self.at(angles, np.full_like(angles, t))), True)
                 for (r, _), t in zip(self.profile, self.lengths) if r > 1e-9]
        a, b, along = float(u @ ray), float(v @ ray), float(self.axis @ ray)
        size = np.hypot(a, b)
        for (r0, h0), (r1, h1), t0, t1 in zip(self.profile, self.profile[1:], self.lengths, self.lengths[1:]):
            dr, dh = r1 - r0, h1 - h0
            n_rho, n_h = dh, -dr
            if abs(n_rho) < 1e-12 or size < 1e-12:
                continue
            target = -n_h * along / n_rho
            if abs(target) > size:
                continue
            middle, spread = atan2(b, a), acos(max(-1.0, min(1.0, target / size)))
            for theta in (middle + spread, middle - spread):
                ts = np.linspace(t0, t1, 61)
                paths.append((list(self.at(np.full_like(ts, theta), ts)), False))
        return paths

    def pieces(self, caps=True):
        return [RevolvedSurface(self)]


@dataclass(frozen=True, eq=False)
class RevolvedSurface:
    body: Revolved
    ruled = False

    @property
    def surface_grid(self):
        return self.body

    def value(self, point):
        return float(self.body.distance(np.asarray(point, dtype=float)[None])[0])

    def holds(self, point, eps):
        return True

    def residual(self, point):
        return self.body.residual(point)

    def line_roots(self, start, direction):
        """Parameters where a line meets the surface: per belt of the meridian, the roots of a quadratic.

        A line touching the surface gives its double root once, so a point of tangency is not lost."""
        body = self.body
        u, v = body.frame
        direction = np.asarray(direction, dtype=float)
        local = (float(direction @ u), float(direction @ v), float(direction @ body.axis))
        roots = meridians.line_meets(body.profile, body.local(start), local, grazing=True)
        merged = []
        for t in roots:
            # A line through a vertex of the meridian meets both belts there: one point, not two.
            if not merged or abs(t - merged[-1]) > 1e-9 * max(1.0, abs(t)):
                merged.append(t)
        return merged


# --- The lesson: level planes perpendicular to the axis ------------------------------------------------
# A level plane cuts the solid of revolution along parallels — circles whose radii are read on the
# meridian. It cuts the other body simply only for some bodies: a plane along a straight line, a sphere
# along a circle, a cylinder or cone coaxial-parallel along a circle, a cylinder across the axis along two
# generators. Their common points in the level plane are points of the curve.


def span(body):
    """Lowest and highest level along the axis."""
    if hasattr(body, "span"):
        return body.span
    heights = [h for _, h in body.profile]
    return min(heights), max(heights)


def parallels(body: Revolved, h: float) -> list[float]:
    if hasattr(body, "parallels_at"):
        return body.parallels_at(h)
    radii = []
    for (r0, h0), (r1, h1) in zip(body.profile, body.profile[1:]):
        if h0 == h1 or (h0 - h) * (h1 - h) > 0:
            continue
        r = r0 + (h - h0) / (h1 - h0) * (r1 - r0)
        if r > 1e-9 and all(abs(r - other) > 1e-9 for other in radii):
            radii.append(r)
    return radii


def simple_section(body: Revolved, other, h: float):
    """The other body's section by the level plane at h, as ('line', p, d) / ('circle', c, R) items in 3D,
    or None when the family does not cut it simply."""
    from .revolution import Cut
    centre = body.base + h * body.axis
    a = body.axis
    if isinstance(other, Cut):
        n = other.normal
        direction = np.cross(n, a)
        if np.linalg.norm(direction) < 1e-12:
            return []  # a plane parallel to the level planes meets them nowhere or everywhere
        direction /= np.linalg.norm(direction)
        # A point on both planes: centre + s·w with w in the level plane, ⟂ direction.
        w = np.cross(a, direction)
        s = float((other.origin - centre) @ n) / float(w @ n)
        return [("line", centre + s * w, direction)]
    kind = getattr(other, "kind", "")
    if kind == "polyhedron":
        # Any polyhedron: the level plane cuts its faces along a polygon, drawn with a ruler.
        from .nonconvex import section_planar
        return [("segment", np.asarray(p, float), np.asarray(q, float)) for p, q in section_planar(other, centre, a)]
    if kind == "sphere":
        d = float((other.base - centre) @ a)
        if abs(d) > other.radius + 1e-9 * body.scale:
            return []
        # A level plane tangent to the sphere cuts it in a single point: a circle of radius zero.
        return [("circle", other.base - d * a, max(other.radius ** 2 - d * d, 0.0) ** .5)]
    if kind in ("cylinder", "cone") and np.linalg.norm(np.cross(other.axis, a)) < 1e-9:
        along = float((centre - other.base) @ other.axis)
        if not 0 <= along <= other.height:
            return []
        foot = other.base + along * other.axis
        return [("circle", foot + float((centre - foot) @ a) * a, other.rim(along))]
    if kind == "cylinder" and abs(float(other.axis @ a)) < 1e-9:
        delta = float((other.base - centre) @ a)
        if abs(delta) > other.radius + 1e-9 * body.scale:
            return []
        across = np.cross(a, other.axis)
        offset = max(other.radius ** 2 - delta ** 2, 0.0) ** .5
        foot = other.base - delta * a
        # Tangent to the cylinder, the level plane holds one generator, not two.
        signs = (1,) if offset < 1e-9 * body.scale else (1, -1)
        return [("line", foot + sign * offset * across, other.axis) for sign in signs]
    return None


def level_points(body: Revolved, other, h: float, holds):
    """Points of the curve on the level plane at h, the parallels' radii and the other section used."""
    section = simple_section(body, other, h)
    if section is None:
        return None
    centre = body.base + h * body.axis
    radii = parallels(body, h)
    points = []
    whole = []
    for radius in radii:
        for item in section:
            if item[0] in ("line", "segment"):
                if item[0] == "line":
                    _, p, d = item
                    length = None
                else:
                    _, p, q = item
                    length = float(np.linalg.norm(q - p))
                    d = (q - p) / length
                offset = p - centre
                along = float(offset @ d)
                foot = offset - along * d
                distance = float(np.linalg.norm(foot))
                if distance <= radius:
                    half = (radius ** 2 - distance ** 2) ** .5
                    for s in (-1, 1):
                        # On a side of the polygon only where the parallel crosses that side itself.
                        position = s * half - along
                        if length is None or -1e-9 * body.scale <= position <= length + 1e-9 * body.scale:
                            points.append(centre + foot + s * half * d)
            else:
                _, c, rho = item
                offset = c - centre
                gap = float(np.linalg.norm(offset))
                if gap < 1e-9 * body.scale and abs(radius - rho) < 1e-7 * body.scale:
                    # A coaxial body: the parallel and the circle coincide, the whole circle is the curve.
                    whole.append(radius)
                    u, v = body.frame
                    points += [centre + radius * (cos(t) * u + sin(t) * v) for t in np.linspace(0, tau, 9)[:-1]]
                    continue
                slack = 1e-9 * body.scale
                if gap < 1e-12 or gap > radius + rho + slack or gap < abs(radius - rho) - slack:
                    continue
                e = offset / gap
                along = (radius ** 2 - rho ** 2 + gap ** 2) / (2 * gap)
                half = max(radius ** 2 - along ** 2, 0.0) ** .5
                f = np.cross(body.axis, e)
                points += [centre + along * e + s * half * f for s in (-1, 1)]
    return {"height": h, "centre": centre, "radii": radii, "section": section, "whole": whole,
            "points": [p for p in points if holds(p)]}


# --- The lesson by concentric spheres --------------------------------------------------------------------
# When the axis of the solid of revolution meets the axis of a cylinder or cone, a sphere centred at the
# meeting point O cuts both bodies along circles in planes perpendicular to their own axes. On the view
# parallel to both axes each such circle is a straight line, so the points are where those lines cross.


def axes_meeting(body: Revolved, other):
    """The common point of the two axes, or None (parallel or skew)."""
    a, b = body.axis, other.axis
    normal = np.cross(a, b)
    if np.linalg.norm(normal) < 1e-9:
        return None
    w = other.base - body.base
    if abs(float(w @ normal)) > 1e-9 * body.scale * np.linalg.norm(normal):
        return None
    # body.base + t·a = other.base + s·b, solved in the plane of both axes.
    t = float(np.cross(w, b) @ normal) / float(normal @ normal)
    return body.base + t * a


def sphere_parallels(body: Revolved, centre_h: float, radius: float):
    """Heights and radii of the body's parallels lying on the sphere: the meridian against a circle."""
    if hasattr(body, "sphere_parallels_at"):
        return body.sphere_parallels_at(centre_h, radius)
    found = []
    for (r0, h0), (r1, h1) in zip(body.profile, body.profile[1:]):
        dr, dh = r1 - r0, h1 - h0
        a = dr * dr + dh * dh
        b = 2 * (r0 * dr + (h0 - centre_h) * dh)
        c = r0 * r0 + (h0 - centre_h) ** 2 - radius * radius
        disc = b * b - 4 * a * c
        if disc < 0:
            continue
        for t in {(-b - disc ** .5) / (2 * a), (-b + disc ** .5) / (2 * a)}:
            if -1e-12 <= t <= 1 + 1e-12:
                rho, h = r0 + t * dr, h0 + t * dh
                if rho > 1e-9 and all(abs(h - g) > 1e-9 or abs(rho - q) > 1e-9 for g, q in found):
                    found.append((h, rho))
    return found


def other_parallels(other, centre, radius):
    """Axial positions of the cylinder's or cone's circles on the sphere centred on its axis."""
    s0 = float((centre - other.base) @ other.axis)
    found = []
    if other.kind == "cylinder":
        left = radius ** 2 - other.radius ** 2
        if left >= 0:
            found = [s0 + sign * left ** .5 for sign in ((1,) if left < 1e-18 else (1, -1))]
    else:
        k = other.radius / other.height
        # (R(1 − s/H))² + (s − s0)² = ρ²
        a = k * k + 1
        b = -2 * other.radius * k - 2 * s0
        c = other.radius ** 2 + s0 * s0 - radius ** 2
        disc = b * b - 4 * a * c
        if disc >= 0:
            found = [(-b + sign * disc ** .5) / (2 * a) for sign in (1, -1)]
    return [s for s in found if -1e-9 <= s <= other.height + 1e-9]


def sphere_level(body: Revolved, other, centre, radius, holds):
    a, b = body.axis, other.axis
    centre_h = float((centre - body.base) @ a)
    mine = sphere_parallels(body, centre_h, radius)
    theirs = other_parallels(other, centre, radius)
    direction = np.cross(a, b)
    direction /= np.linalg.norm(direction)
    points = []
    for h, _ in mine:
        p1 = body.base + h * a
        for s in theirs:
            p2 = other.base + s * b
            # The line of both planes: a point solving a·x = a·p1, b·x = b·p2 in the plane of the axes.
            m = np.array([a, b, direction])
            foot = np.linalg.solve(m, np.array([a @ p1, b @ p2, direction @ centre]))
            gap = float(np.linalg.norm(foot - centre))
            if gap > radius:
                continue
            half = (radius ** 2 - gap ** 2) ** .5
            points += [foot + sign * half * direction for sign in ((1,) if half < 1e-12 else (1, -1))]
    return {"radius": radius, "centre": centre, "mine": mine, "theirs": theirs,
            "points": [p for p in points if holds(p)]}


def sphere_levels(body: Revolved, other, holds, count=8):
    centre = axes_meeting(body, other)
    if centre is None or getattr(other, "kind", "") not in ("cylinder", "cone"):
        return None
    reach = body.reach_from(centre) if hasattr(body, "reach_from") else max(
        float(np.linalg.norm(p - centre)) for p in body.at(np.linspace(0, tau, 13)[:, None],
                                                           body.lengths[None, :]).reshape(-1, 3))
    radii = np.linspace(0.02 * reach, reach, 60)
    levels = [level for level in (sphere_level(body, other, centre, r, holds) for r in radii) if level["points"]]
    if len(levels) > count:
        picks = np.linspace(0, len(levels) - 1, count).round().astype(int)
        levels = [levels[i] for i in sorted(set(picks))]
    return levels
