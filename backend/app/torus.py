"""A torus with any axis — open (r < R), horn (r = R) or spindle (r > R) — as a body for the shared intersection and
visibility code.

The solid is every point within r of the core circle, so its signed distance is the distance to that circle minus r
for any r. For r ≥ R the parametrisation also runs through the inner «lemon», where R + r·cos φ < 0: those points
cross the axis and lie inside the material. Every use of the net — contour, outline, roots of a line — drops them.

A torus is quartic: a line meets it in up to four points, so the quadratic walk along generators
that serves quadrics does not apply. Its own net of parallels and meridians does instead: every
other surface is sampled over that periodic grid, the zero contour of its value is extracted cell by
cell, and each contour point is pulled by Newton's method onto both surfaces at once. As everywhere
in the tracer, a result is trusted because each point passes the residual check on both surfaces.

The outline in any direction is in closed form: on the parallel at angle θ the normal is
cos φ·e(θ) + sin φ·a, perpendicular to the sight where tan φ = −(e·s)/(a·s).
"""
from dataclasses import dataclass
from functools import cached_property
from math import pi, sin, sqrt, tau

import numpy as np

from .revolution import TINY, frame, unit

GRID = (240, 120)  # parallels around the axis, points around each meridian circle
SAMPLES = 720


@dataclass(frozen=True, eq=False)
class Torus:
    center: np.ndarray
    axis: np.ndarray      # unit
    major: float          # distance from the axis to the centre of the tube
    minor: float          # radius of the tube
    kind = "torus"

    @classmethod
    def ring(cls, center, axis, major, minor):
        if not (major > 0 and minor > 0):
            raise ValueError("Радіуси тора мають бути додатними.")
        return cls(np.asarray(center, dtype=float), unit(axis, "Вісь тора не може бути нульовою."),
                   float(major), float(minor))

    @property
    def closed(self):
        """The tube reaches the axis: a horn (r = R) or spindle (r > R) torus with no hole."""
        return self.minor >= self.major

    @cached_property
    def scale(self):
        return max(1.0, self.major + self.minor, float(np.abs(self.center).max()))

    @cached_property
    def frame(self):
        return frame(self.axis)

    # The interface the lessons of solids of revolution use (revolved.py): the axis starts at the centre,
    # parallels at a height, parallels on a sphere centred on the axis, and how far the surface reaches.
    @property
    def base(self):
        return self.center

    @property
    def span(self):
        return -self.minor, self.minor

    def parallels_at(self, h):
        """Radii of the parallels at height h along the axis: R ± √(r² − h²)."""
        if abs(h) >= self.minor:
            return [self.major] if abs(abs(h) - self.minor) < 1e-12 else []
        half = (self.minor ** 2 - h * h) ** .5
        # On a closed torus the inner parallel can cross the axis: then it is inside the lemon, not on the surface.
        return [radius for radius in (self.major + half, self.major - half) if radius > 1e-9]

    def sphere_parallels_at(self, centre_h, radius):
        """(height, radius) of the parallels lying on a sphere centred on the axis at centre_h.

        The meridian circle (ρ − R)² + h² = r² against the sphere's ρ² + (h − c)² = ρ_s²: their difference is
        linear, ρ = α + βh, and leaves a quadratic in h."""
        major, minor, c = self.major, self.minor, centre_h
        alpha, beta = (major ** 2 - minor ** 2 - c * c + radius ** 2) / (2 * major), c / major
        a, b, k = beta * beta + 1, 2 * alpha * beta - 2 * c, alpha * alpha + c * c - radius ** 2
        disc = b * b - 4 * a * k
        if disc < 0:
            return []
        found = []
        for h in {(-b - disc ** .5) / (2 * a), (-b + disc ** .5) / (2 * a)}:
            rho = alpha + beta * h
            if rho > 1e-9 and abs(h) <= minor + 1e-12:
                found.append((h, rho))
        return found

    def reach_from(self, point):
        return float(np.linalg.norm(np.asarray(point, dtype=float) - self.center)) + self.major + self.minor

    def at(self, theta, phi):
        """Points of the surface for arrays of angles: θ around the axis, φ around the tube."""
        u, v = self.frame
        theta, phi = np.asarray(theta, dtype=float), np.asarray(phi, dtype=float)
        radial = np.cos(theta)[..., None] * u + np.sin(theta)[..., None] * v
        reach = (self.major + self.minor * np.cos(phi))[..., None]
        return self.center + reach * radial + (self.minor * np.sin(phi))[..., None] * self.axis

    def distance(self, points):
        """Signed distance to the surface: negative inside the tube. Smooth off the core circle."""
        offset = np.asarray(points, dtype=float) - self.center
        along = offset @ self.axis
        across = np.linalg.norm(offset - along[..., None] * self.axis, axis=-1)
        return np.hypot(across - self.major, along) - self.minor

    def residual(self, point):
        return abs(float(self.distance(np.asarray(point, dtype=float)[None])[0]))

    def contains(self, point):
        return bool(self.inside(np.asarray(point, dtype=float)[None])[0])

    def inside(self, points):
        return self.distance(points) < -1e-7 * self.scale

    def occludes(self, point, ray):
        return bool(self.occluded(np.asarray(point, dtype=float)[None], ray)[0])

    def coefficients(self, points, ray):
        """The quartic (t⁴ … t⁰) of the implicit function on point + t·ray, for many points."""
        ray = unit(ray)
        q = np.asarray(points, dtype=float) - self.center
        rate = float(ray @ self.axis)
        across_ray = ray - rate * self.axis
        along = q @ self.axis
        across = q - along[:, None] * self.axis
        a, b, c = 1.0, 2 * q @ ray, np.einsum("ij,ij->i", q, q)
        a2, b2, c2 = float(across_ray @ across_ray), 2 * across @ across_ray, np.einsum("ij,ij->i", across, across)
        k = c + self.major ** 2 - self.minor ** 2
        four = 4 * self.major ** 2
        ones = np.ones(len(q))
        return np.stack([a * a * ones, 2 * a * b, b * b + 2 * a * k - four * a2,
                         2 * b * k - four * b2, k * k - four * c2], axis=1)

    def occluded(self, points, ray, eps=1e-7):
        """Hidden where the forward ray crosses the tube through material, not merely grazing it."""
        points = np.asarray(points, dtype=float)
        if not len(points):
            return np.zeros(0, bool)
        coefficients = self.coefficients(points, ray)
        roots = batched_roots(coefficients)
        ray = unit(ray)
        floor = 1e-4 * self.scale
        hidden = np.zeros(len(points), bool)
        for index, found in enumerate(roots):
            real = np.sort(found.real[np.abs(found.imag) <= 1e-7 * (1 + np.abs(found.real))])
            ends = [*real, np.inf]
            # Between consecutive crossings the ray is either in material or out of it; test middles.
            for start, end in zip([-np.inf, *real], ends):
                start, end = max(start, eps), end
                if end - start <= floor:
                    continue
                middle = start + min(end - start, self.scale) / 2
                if self.distance((points[index] + middle * ray)[None])[0] < -1e-7 * self.scale:
                    hidden[index] = True
                    break
        return hidden

    def silhouette(self, ray):
        return [run for path, closed in self._silhouette(ray) for run in self.on_surface(path, closed)]

    def on_surface(self, path, closed):
        """Runs of a parametric path that are on the boundary of the solid (the lemon of a closed torus dropped)."""
        if not self.closed:
            return [(path, closed)]
        keep = self.distance(np.asarray(path)) > -1e-7 * self.scale
        if keep.all():
            return [(path, closed)]
        runs, run = [], []
        for point, kept in zip(path, keep):
            if kept:
                run.append(point)
            elif run:
                runs.append(run)
                run = []
        if run:
            if closed and runs and keep[0]:
                runs[0] = run + runs[0]
            else:
                runs.append(run)
        return [(run, False) for run in runs if len(run) > 1]

    def _silhouette(self, ray):
        ray = unit(ray)
        u, v = self.frame
        rate = float(self.axis @ ray)
        thetas = np.linspace(0, tau, SAMPLES + 1)
        radial = np.cos(thetas)[:, None] * u + np.sin(thetas)[:, None] * v
        facing = radial @ ray
        if abs(rate) < 1e-12:
            # Seen side-on: the top and bottom parallels and the two meridians facing the viewer.
            paths = [(list(self.at(thetas, np.full_like(thetas, side))), True) for side in (pi / 2, -pi / 2)]
            phase = float(np.arctan2(float(v @ ray), float(u @ ray)))
            phis = np.linspace(0, tau, SAMPLES + 1)
            for theta in (phase + pi / 2, phase - pi / 2):
                paths.append((list(self.at(np.full_like(phis, theta), phis)), True))
            return paths
        phi = np.arctan(-facing / rate)
        return [(list(self.at(thetas, phi + shift)), True) for shift in (0.0, pi)]

    def pieces(self, caps=True):
        return [TorusSurface(self)]


def batched_roots(coefficients):
    """Roots of many quartics at once, as eigenvalues of their companion matrices."""
    leading = coefficients[:, :1]
    monic = coefficients[:, 1:] / leading
    count = len(coefficients)
    companion = np.zeros((count, 4, 4))
    companion[:, 0, :] = -monic
    companion[:, 1, 0] = companion[:, 2, 1] = companion[:, 3, 2] = 1
    return np.linalg.eigvals(companion)


@dataclass(frozen=True, eq=False)
class TorusSurface:
    torus: Torus
    ruled = False

    @property
    def surface_grid(self):
        return self.torus

    def value(self, point):
        return float(self.torus.distance(np.asarray(point, dtype=float)[None])[0])

    def holds(self, point, eps):
        return True

    def residual(self, point):
        return self.torus.residual(point)

    def line_roots(self, start, direction):
        """Parameters s where start + s·direction meets the torus (up to four)."""
        length = float(np.linalg.norm(direction))
        if length < TINY:
            return []
        coefficients = self.torus.coefficients(np.asarray(start, dtype=float)[None], direction)
        found = batched_roots(coefficients)[0]
        real = sorted(float(r.real) for r in found if abs(r.imag) <= 1e-7 * (1 + abs(r.real)))
        # Roots are in units of length along the unit ray; polish each on the exact distance.
        polished = []
        for t in real:
            for _ in range(8):
                point = start + (t / length) * direction
                value = self.value(point)
                step = 1e-6 * self.torus.scale
                slope = (self.value(start + ((t + step) / length) * direction)
                         - self.value(start + ((t - step) / length) * direction)) / (2 * step)
                if abs(slope) < 1e-12:
                    break
                t -= value / slope
            if not any(abs(t - other) < 1e-7 * self.torus.scale for other in polished):
                polished.append(t)
        # A closed torus's quartic also vanishes on the lemon inside the material: such a root is no crossing.
        return [t / length for t in polished
                if self.torus.residual(start + (t / length) * direction) < 1e-7 * self.torus.scale]


def gradient(function, point, step):
    return np.array([(function(point + step * e) - function(point - step * e)) / (2 * step) for e in np.eye(3)])


def project(point, functions, step, iterations=30):
    """Pull a point onto the common zero set of the functions by least-norm Newton steps."""
    point = np.asarray(point, dtype=float)
    for _ in range(iterations):
        values = np.array([f(point) for f in functions])
        jacobian = np.array([gradient(f, point, step) for f in functions])
        gram = jacobian @ jacobian.T
        if abs(np.linalg.det(gram)) < 1e-24:
            break
        delta = jacobian.T @ np.linalg.solve(gram, values)
        point = point - delta
        if float(np.linalg.norm(delta)) < 1e-13 * max(1.0, float(np.abs(point).max())):
            break
    return point


def touches(torus, other, eps, grid, values, periodic):
    """Points where `other` touches the surface without crossing it: no contour runs there.

    Marching squares sees only sign changes, so a tangency is a grid node whose |value| is the least of its
    eight neighbours of the same sign. Newton on the gradient of the value over (θ, φ) finds the stationary
    point; it is a touch only if the value there is zero to within eps as a distance (value / |∇value|).
    A loop smaller than a grid cell gives a stationary point of the opposite sign and is not recovered.
    Touching nodes next to each other on the grid are one line of tangency (a sphere inscribed in a torus
    touches it along a circle): returned as polylines, the lone ones as points.
    """
    rows, columns = values.shape
    found, nodes = [], []
    for i in range(rows):
        for j in range(columns):
            if not periodic and not 0 < j < columns - 1:
                continue
            around = [values[(i + di) % rows, (j + dj) % columns] for di in (-1, 0, 1) for dj in (-1, 0, 1)
                      if di or dj]
            here = values[i, j]
            if any((v > 0) != (here > 0) for v in around) or any(abs(v) < abs(here) for v in around):
                continue
            if abs(here) >= max(abs(v - here) for v in around):
                continue
            theta, phi = tau * i / rows, (tau * j / columns if periodic else j / (columns - 1))
            h = 1e-5

            def f(t, p):
                return float(other.value(torus.at(t, p)))

            for _ in range(40):
                f0 = f(theta, phi)
                gt = (f(theta + h, phi) - f(theta - h, phi)) / (2 * h)
                gp = (f(theta, phi + h) - f(theta, phi - h)) / (2 * h)
                tt = (f(theta + h, phi) - 2 * f0 + f(theta - h, phi)) / h ** 2
                pp = (f(theta, phi + h) - 2 * f0 + f(theta, phi - h)) / h ** 2
                tp = (f(theta + h, phi + h) - f(theta + h, phi - h) - f(theta - h, phi + h)
                      + f(theta - h, phi - h)) / (4 * h * h)
                det = tt * pp - tp * tp
                if abs(det) < 1e-300:
                    break
                dt, dp = (pp * gt - tp * gp) / det, (tt * gp - tp * gt) / det
                theta, phi = theta - dt, phi - dp
                if abs(dt) + abs(dp) < 1e-13:
                    break
            if not periodic and not 0 <= phi <= 1:
                continue
            point = np.asarray(torus.at(theta, phi), float)
            step = 1e-6 * torus.scale
            gradient = np.array([(other.value(point + step * e) - other.value(point - step * e)) / (2 * step)
                                 for e in np.eye(3)])
            size = float(np.linalg.norm(gradient))
            if size > 0 and abs(other.value(point)) / size < 10 * eps and other.holds(point, eps)                     and all(np.linalg.norm(point - q) > 1e-6 * torus.scale for q in found):
                found.append(point)
                nodes.append((i, j))
    index = {node: k for k, node in enumerate(nodes)}

    def neighbours(node):
        i, j = node
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                other_node = ((i + di) % rows, (j + dj) % columns if periodic else j + dj)
                if (di or dj) and other_node in index:
                    yield other_node

    points, lines, seen = [], [], set()
    for node in nodes:
        if node in seen:
            continue
        group, stack = [], [node]
        seen.add(node)
        while stack:
            current = stack.pop()
            group.append(current)
            for near in neighbours(current):
                if near not in seen:
                    seen.add(near)
                    stack.append(near)
        if len(group) < 3:
            points += [found[index[g]] for g in group]
            continue
        # Order the line by walking to the nearest unvisited node; it closes when its ends are neighbours.
        ends = [g for g in group if sum(1 for _ in neighbours(g)) == 1]
        current = ends[0] if ends else group[0]
        order, left = [current], set(group) - {current}
        while left:
            near = [n for n in neighbours(current) if n in left]
            if not near:
                break
            current = min(near, key=lambda n: np.linalg.norm(found[index[n]] - found[index[order[-1]]]))
            order.append(current)
            left.discard(current)
        line = [found[index[n]] for n in order]
        if not ends and order[0] in set(neighbours(order[-1])):
            line.append(line[0])
        lines.append(line)
    return points, lines


def contour(torus, other, eps, isolated=None):
    """Edges where `other` (any piece with value and holds) meets a surface parametrised over a grid.

    The surface gives `at(theta, phi)`, `distance(points)`, `scale` and `GRID`; θ always closes on itself,
    φ does too unless the surface says `periodic = False` (a meridian running from one end to the other).
    """
    rows, columns = getattr(torus, "GRID", GRID)
    periodic = getattr(torus, "periodic", True)
    thetas = np.linspace(0, tau, rows, endpoint=False)
    phis = np.linspace(0, tau, columns, endpoint=False) if periodic else np.linspace(0, 1, columns)
    grid = torus.at(thetas[:, None], phis[None, :])
    # Nodes of the net inside the material (the lemon of a closed torus) are no surface: cells touching them are
    # skipped, so the contour stops within a cell of the circle where the surface meets itself.
    buried = torus.distance(grid) < -1e-7 * torus.scale
    values = np.array([[other.value(p) for p in row] for row in grid])
    scale = np.abs(values).max() + TINY
    values = np.where(np.abs(values) < 1e-12 * scale, 1e-12 * scale, values)
    lines = []
    if isolated is not None:
        alone, lines = touches(torus, other, eps, grid, values, periodic)
        isolated += alone

    def node(i, j):
        return i % rows, (j % columns if periodic else j)

    # Marching squares on the periodic grid: crossings live on cell edges, keyed by their edge.
    def crossing(a, b):
        (i0, j0), (i1, j1) = node(*a), node(*b)
        f0, f1 = values[i0, j0], values[i1, j1]
        t = f0 / (f0 - f1)
        return grid[i0, j0] + t * (grid[i1, j1] - grid[i0, j0])

    def key(a, b):
        a, b = node(*a), node(*b)
        return (a, b) if a <= b else (b, a)

    links = {}
    points = {}
    for i in range(rows):
        for j in range(columns if periodic else columns - 1):
            corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            if any(buried[node(*c)] for c in corners):
                continue
            signs = [values[node(*c)] > 0 for c in corners]
            edges = [(corners[k], corners[(k + 1) % 4]) for k in range(4) if signs[k] != signs[(k + 1) % 4]]
            if not edges:
                continue
            for a, b in edges:
                points.setdefault(key(a, b), crossing(a, b))
            if len(edges) == 2:
                pairs = [edges]
            else:
                # A saddle: the centre value decides which crossings belong together.
                centre = sum(values[node(*c)] for c in corners) / 4
                # If the centre shares corner 0's sign, corners 1 and 3 are cut off, else 0 and 2.
                pairs = ([[edges[0], edges[1]], [edges[2], edges[3]]] if (centre > 0) == signs[0]
                         else [[edges[0], edges[3]], [edges[1], edges[2]]])
            for a, b in pairs:
                ka, kb = key(*a), key(*b)
                links.setdefault(ka, []).append(kb)
                links.setdefault(kb, []).append(ka)
    loops = []
    seen = set()
    # Open chains (a contour leaving through the open ends of φ) are walked from an end, not the middle.
    order = [k for k in links if len(links[k]) == 1] + [k for k in links if len(links[k]) != 1]
    for start in order:
        if start in seen:
            continue
        chain, current, previous = [start], start, None
        seen.add(start)
        while True:
            following = [k for k in links[current] if k != previous]
            nxt = following[0] if following else None
            if nxt is None or nxt == start:
                closed = nxt == start
                break
            if nxt in seen:
                closed = False
                break
            chain.append(nxt)
            seen.add(nxt)
            previous, current = current, nxt
        loops.append(([points[k] for k in chain], closed))
    step = 1e-6 * torus.scale
    functions = (lambda p: float(torus.distance(p[None])[0]), other.value)
    edges = []
    for raw, closed in loops:
        refined = [project(p, functions, step) for p in raw]
        if closed:
            refined.append(refined[0])
        edges += clip(refined, other, functions, step, eps)
    return edges + [line for line in lines if len(line) > 1]


def clip(path, other, functions, step, eps):
    """Split a refined contour where it leaves the other piece; ends are bisected to the boundary."""
    runs, run = [], []
    inside = [other.holds(p, eps) for p in path]
    for index, (point, held) in enumerate(zip(path, inside)):
        if held:
            if not run and index:
                run.append(boundary(path[index - 1], point, other, functions, step))
            run.append(point)
            continue
        if run:
            run.append(boundary(point, path[index - 1], other, functions, step))
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    if len(runs) > 1 and inside[0] and inside[-1] and np.allclose(path[0], path[-1]):
        # A closed loop cut open somewhere else: its first and last runs are one edge.
        runs[0] = runs.pop() + runs[0][1:]
    return [r for r in runs if len(r) > 1]


def boundary(outside, inside, other, functions, step):
    for _ in range(50):
        middle = project((outside + inside) / 2, functions, step, 6)
        if other.holds(middle, 0.0):
            inside = middle
        else:
            outside = middle
    return inside


def plane_levels(torus: Torus, cut, count=7):
    """Auxiliary planes perpendicular to the torus axis, each cutting it along two parallels.

    A level plane at height h above the torus centre meets the tube in circles of radii
    R ± √(r² − h²), and the cutting plane in one straight line; their common points lie on the curve.
    """
    normal, origin = cut.normal, cut.origin
    u, v = torus.frame
    levels = []
    for k in range(1, count + 1):
        h = torus.minor * sin(-pi / 2 + pi * k / (count + 1))
        centre = torus.center + h * torus.axis
        spread = sqrt(max(torus.minor ** 2 - h * h, 0.0))
        radii = [radius for radius in (torus.major + spread, torus.major - spread) if radius > 1e-9]
        # The line of the cutting plane inside the level plane: n·(centre + x u + y v) = n·origin.
        a, b = float(normal @ u), float(normal @ v)
        c = float(normal @ (origin - centre))
        points = []
        size = sqrt(a * a + b * b)
        line = None
        if size > 1e-12:
            foot = (c / (size * size)) * (a * u + b * v)
            direction = (-b * u + a * v) / size
            line = (centre + foot, direction)
            distance = abs(c) / size
            for radius in radii:
                if distance <= radius:
                    half = sqrt(radius * radius - distance * distance)
                    points += [centre + foot + sign * half * direction for sign in (-1, 1)]
        levels.append({"height": h, "centre": centre, "radii": radii, "line": line, "points": points})
    return levels


def describe_levels(levels):
    return [f"h = {level['height']:+.4g} мм: паралел{'і' if len(level['radii']) > 1 else 'ь'} R = "
            + " і ".join(f"{radius:.4g}" for radius in level["radii"]) + " мм" for level in levels]

