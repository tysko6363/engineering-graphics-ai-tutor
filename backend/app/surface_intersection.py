"""Finite cylinder lateral-surface intersections and geometric ray occlusion."""
from dataclasses import dataclass
from math import acos, asin, ceil, cos, pi, sin, sqrt, tau

import numpy as np

from .geometry import Point3

EPS = 1e-8


@dataclass(frozen=True)
class Cylinder:
    base: np.ndarray
    axis: np.ndarray
    radius: float
    height: float

    @classmethod
    def between(cls, start, end, radius):
        base = np.array(start, dtype=float)
        delta = np.asarray(end, dtype=float) - base
        length = float(np.linalg.norm(delta))
        if not np.isfinite(length) or length <= EPS or not np.isfinite(radius) or radius <= EPS:
            raise ValueError("Циліндр потребує різних центрів торців і додатного радіуса.")
        return cls(base, delta / length, radius, length)

    def contains_side(self, point):
        delta = point - self.base
        z = float(delta @ self.axis)
        return (-EPS <= z <= self.height + EPS
                and abs(np.linalg.norm(delta - z * self.axis) - self.radius) <= EPS)

    def occludes(self, point, ray):
        """True when the forward sight ray enters the interior of this finite solid."""
        delta = point - self.base
        z, dz = float(delta @ self.axis), float(ray @ self.axis)
        if abs(dz) < EPS:
            if not EPS < z < self.height - EPS:
                return False
            low, high = 0., float("inf")
        else:
            low, high = sorted((-z / dz, (self.height - z) / dz))
        p, d = delta - z * self.axis, ray - dz * self.axis
        a, b = float(d @ d), float(p @ d)
        c = float(p @ p) - self.radius**2
        if a < EPS**2:
            if c >= -EPS:
                return False
        else:
            discriminant = b*b - a*c
            if discriminant <= EPS**2:
                return False
            root = sqrt(discriminant)
            low, high = max(low, (-b-root)/a), min(high, (-b+root)/a)
        return high - max(low, EPS) > EPS


@dataclass(frozen=True)
class Curve:
    points: tuple[np.ndarray, ...]
    closed: bool


def _angles(value, sine):
    if not -1 - EPS <= value <= 1 + EPS:
        return ()
    value = min(1., max(-1., value))
    if sine:
        angle = asin(value)
        return angle % tau, (pi - angle) % tau
    angle = acos(value)
    return angle, (tau - angle) % tau


class PerpendicularCylinderIntersection:
    """Parameterize the second cylinder by generators and solve a quadratic on each."""

    def __init__(self, first: Cylinder, second: Cylinder):
        if abs(float(first.axis @ second.axis)) > 1e-10:
            raise ValueError("Цей метод підтримує лише взаємно перпендикулярні осі.")
        self.first, self.second = first, second
        self.u = first.axis
        self.v = np.cross(self.u, second.axis)
        delta = second.base - first.base
        self.offset = float(delta @ self.v)
        self.z0 = float(delta @ self.u)
        self.s0 = -float(delta @ second.axis)

    def ring(self, t):
        return self.second.base + self.second.radius * (cos(t)*self.u + sin(t)*self.v)

    def point(self, t, sign):
        r = self.second.radius
        q = self.offset + r*sin(t)
        discriminant = self.first.radius**2 - q*q
        tolerance = EPS * self.first.radius
        z = self.z0 + r*cos(t)
        if discriminant < -tolerance or not -EPS <= z <= self.first.height + EPS:
            return None
        s = self.s0 + sign*sqrt(discriminant if discriminant > tolerance else 0.)
        if not -EPS <= s <= self.second.height + EPS:
            return None
        point = self.ring(t) + s*self.second.axis
        if not self.first.contains_side(point) or not self.second.contains_side(point):
            raise ArithmeticError("Точка не пройшла перевірку обох поверхонь.")
        return point

    def breakpoints(self):
        r, R = self.second.radius, self.first.radius
        roots = [0., tau]
        for z in (0., self.first.height):
            roots.extend(_angles((z - self.z0)/r, False))
        offsets = [-R, R]
        for end in (0., self.second.height):
            square = R*R - (end - self.s0)**2
            if square >= 0:
                d = sqrt(square)
                offsets.extend((-d, d))
        for offset in offsets:
            roots.extend(_angles((offset - self.offset)/r, True))
        distinct = []
        for angle in sorted(roots):
            if not distinct or angle - distinct[-1] > 1e-12:
                distinct.append(angle)
        return distinct

    def curves(self):
        """Clip at analytic events, then join degree-two endpoints across the periodic seam."""
        breaks = self.breakpoints()
        edges = []
        isolated = {}
        key = point_key
        for sign in (-1, 1):
            for angle in breaks:
                if (p := self.point(angle, sign)) is not None:
                    isolated[key(p)] = p
            for lo, hi in zip(breaks, breaks[1:]):
                if self.point((lo+hi)/2, sign) is None:
                    continue
                count = max(2, ceil(360*(hi-lo)/tau))
                path = tuple(self.point(lo+(hi-lo)*i/count, sign) for i in range(count+1))
                if any(p is None for p in path):
                    raise ArithmeticError("Не вдалося обмежити гілку перетину.")
                edges.append(path)
        return stitch_curves(edges, isolated)

def point_key(p):
    return tuple(round(float(x), 7) for x in p)

def stitch_curves(edges, isolated):
    key = point_key
    adjacency = {}
    for i, path in enumerate(edges):
        for p in (path[0], path[-1]):
            adjacency.setdefault(key(p), []).append(i)
            isolated.pop(key(p), None)

    remaining = set(range(len(edges)))
    curves = []

    def walk(i, start):
        points = []
        current = start
        while i in remaining:
            remaining.remove(i)
            path = edges[i]
            if key(path[0]) != current:
                path = tuple(reversed(path))
            points.extend(path if not points else path[1:])
            current = key(path[-1])
            if current == start or len(adjacency[current]) != 2:
                break
            i = next((j for j in adjacency[current] if j in remaining), -1)
        return Curve(tuple(points), current == start)

    for start, incident in adjacency.items():
        if len(incident) != 2:
            for i in incident:
                if i in remaining:
                    curves.append(walk(i, start))
    while remaining:
        i = min(remaining)
        curves.append(walk(i, key(edges[i][0])))
    return curves + [Curve((point,), False) for point in isolated.values()]


def point3(value):
    return Point3(*map(float, value))
