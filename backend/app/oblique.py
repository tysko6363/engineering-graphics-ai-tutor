"""Oblique cylinder and cone: a circular base and generators leaning to the top or apex.

The base lies in any plane; by default a horizontal one, the textbook case.

Each level section parallel to the base is a circle of the base's radius (cylinder) or shrinking
linearly to the apex (cone), centred on the line from the base centre to the top centre or apex. So
with s the height fraction above the base, the surface is |p − c(s)|² = r(s)², and c(s), r(s) are
linear in p: the surface is a quadric, quadratic along every line, and its lateral surface is ruled by
the generators. That is everything the shared tracer needs; only the axis is not perpendicular to
the base, which is exactly why these bodies are drawn and cut differently from right ones.
"""
from dataclasses import dataclass, field
from math import cos, sin, sqrt, tau

import numpy as np

from .revolution import Disk, Solid, unit

@dataclass(frozen=True, eq=False)
class Oblique(Solid):
    """`base` is the base centre, `axis` the base normal towards the top, `height` the distance of the
    top or apex from the base plane; `peak` is the top centre (cylinder) or the apex (cone)."""
    peak: np.ndarray = field(default=None)

    @classmethod
    def make(cls, kind, base, peak, radius, normal=(0.0, 0.0, 1.0)):
        base, peak = np.asarray(base, dtype=float), np.asarray(peak, dtype=float)
        normal = unit(normal, "Нормаль площини основи не може бути нульовою.")
        rise = float((peak - base) @ normal)
        if abs(rise) < 1e-9:
            raise ValueError("Верхній центр чи вершина лежить у площині основи: тіла немає. Для горизонтальної "
                             "основи вони мусять бути на іншій висоті.")
        if not radius > 0:
            raise ValueError("Радіус основи має бути додатним.")
        offset = peak - base
        if np.linalg.norm(offset - rise * normal) < 1e-9:
            raise ValueError("Вершина на перпендикулярі до основи з її центра: це прямий конус чи циліндр, "
                             "задайте його як cone або cylinder.")
        return cls(f"oblique-{kind}", base, normal * np.sign(rise), float(radius), abs(rise), peak=peak)

    @property
    def cone(self):
        return self.kind == "oblique-cone"

    def section(self, s):
        """Centre and radius of the level section at height fraction s (0 at the base)."""
        centre = self.base + np.multiply.outer(s, self.peak - self.base)
        radius = self.radius * (1 - s) if self.cone else self.radius + 0 * np.asarray(s, dtype=float)
        return centre, radius

    def fraction(self, points):
        return ((np.asarray(points, dtype=float) - self.base) @ self.axis) / self.height

    def implicit(self, point):
        point = np.asarray(point, dtype=float)
        centre, radius = self.section(self.fraction(point))
        offset = point - centre
        return float(offset @ offset - radius ** 2)

    def residual(self, point):
        point = np.asarray(point, dtype=float)
        s = float(self.fraction(point))
        centre, radius = self.section(s)
        planar = point - centre
        planar = planar - (planar @ self.axis) * self.axis
        outside = max(0.0, -s, s - 1) * self.height
        return abs(float(np.linalg.norm(planar)) - float(radius)) + outside

    def along_ray(self, points, ray):
        ray = np.asarray(ray, dtype=float)

        def value(t):
            p = points + t * ray
            centre, radius = self.section(self.fraction(p))
            offset = p - centre
            return np.einsum("ij,ij->i", offset, offset) - radius ** 2

        middle, ahead, behind = value(0.0), value(1.0), value(-1.0)
        return (ahead + behind) / 2 - middle, (ahead - behind) / 2, middle

    def inside(self, points):
        points = np.asarray(points, dtype=float)
        s = self.fraction(points)
        centre, radius = self.section(s)
        offset = points - centre
        depth = 1e-9 * self.scale ** 2
        margin = 1e-7 * self.scale / self.height
        return (margin < s) & (s < 1 - margin) & (np.einsum("ij,ij->i", offset, offset) - radius ** 2 < -depth)

    def contains(self, point):
        return bool(self.inside(np.asarray(point, dtype=float)[None])[0])

    @property
    def scale(self):
        return max(1.0, self.radius, self.height, float(np.abs(self.base).max()), float(np.abs(self.peak).max()))

    def rim(self, along):
        return self.radius * (1 - along / self.height) if self.cone else self.radius

    def base_point(self, angle):
        u, v = self.frame
        return self.base + self.radius * (cos(angle) * u + sin(angle) * v)

    def pieces(self, caps=True):
        lateral = [ObliqueLateral(self)]
        if not caps:
            return lateral
        ends = [Disk(self.base, -self.axis, self.radius)]
        if not self.cone:
            ends.append(Disk(self.peak, self.axis, self.radius))
        return lateral + ends

    def silhouette(self, ray):
        """Base (and top) circles and the outline generators: where the surface normal ⟂ the sight."""
        ray = unit(ray)
        angles = np.linspace(0, tau, 721)
        u, v = self.frame
        rims = [self.base] + ([] if self.cone else [self.peak])
        paths = [([centre + self.radius * (cos(t) * u + sin(t) * v) for t in angles], True) for centre in rims]

        def facing(t):
            q = self.base_point(t)
            tangent = -sin(t) * u + cos(t) * v
            generator = (self.peak - q) if self.cone else (self.peak - self.base)
            return float(np.cross(tangent, generator) @ ray)

        values = [facing(t) for t in angles]
        for t0, t1, f0, f1 in zip(angles, angles[1:], values, values[1:]):
            if f0 == 0 or f0 * f1 < 0:
                low, high = t0, t1
                for _ in range(60):
                    middle = (low + high) / 2
                    low, high = (middle, high) if facing(middle) * f0 > 0 else (low, middle)
                q = self.base_point((low + high) / 2)
                end = self.peak if self.cone else q + (self.peak - self.base)
                paths.append((list(np.linspace(q, end, 181)), False))
        return paths


@dataclass(frozen=True, eq=False)
class ObliqueLateral:
    solid: Oblique
    ruled = True
    periodic = True
    span = (0.0, tau)

    def line(self, angle):
        solid = self.solid
        start = solid.base_point(angle)
        end = solid.peak if solid.cone else start + (solid.peak - solid.base)
        return start, end - start, 0.0, 1.0

    def value(self, point):
        return self.solid.implicit(point)

    def holds(self, point, eps):
        s = float(self.solid.fraction(point))
        margin = eps / self.solid.height
        return -margin <= s <= 1 + margin

    def residual(self, point):
        return self.solid.residual(point)


def generator_length(solid: Oblique, angle: float) -> float:
    start, direction, _, _ = ObliqueLateral(solid).line(angle)
    return float(sqrt(direction @ direction))

