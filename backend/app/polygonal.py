"""Prisms and pyramids over simple, possibly concave polygons in XY."""
from dataclasses import dataclass

from shapely import constrained_delaunay_triangles, line_merge, union_all
from shapely.geometry import LineString, MultiLineString, Point, Polygon as PlanarPolygon

from .geometry import Plane, Point3, Polyhedron, decimal, intersect_polyhedron_plane


@dataclass(frozen=True)
class Boundary:
    points: tuple[Point3, ...]
    closed: bool = False


@dataclass(frozen=True)
class SolidSection:
    kind: str
    boundaries: tuple[Boundary, ...]
    guides: tuple[Point3, ...] = ()

    @property
    def vertices(self) -> tuple[Point3, ...]:
        return tuple(dict.fromkeys(point for path in self.boundaries for point in path.points))


def polygonal_body(
    base: tuple[Point3, ...], *, height: float | None = None, apex: Point3 | None = None
) -> tuple[Polyhedron, tuple[Polyhedron, ...]]:
    if len(base) < 3 or len({p.z for p in base}) != 1:
        raise ValueError("Задайте щонайменше три вершини основи на одній висоті.")
    xy = [(p.x, p.y) for p in base]
    polygon = PlanarPolygon(xy)
    if len(set(xy)) != len(xy) or not polygon.is_valid or polygon.area <= 0:
        raise ValueError("Задайте різні вершини простого багатокутника по порядку обходу.")
    if (height is None) == (apex is None) or (height is not None and height <= 0):
        raise ValueError("Задайте додатну висоту призми або вершину піраміди.")
    if apex is not None and apex.z <= base[0].z:
        raise ValueError("Вершина піраміди має бути вище площини основи.")
    indices = {point: i for i, point in enumerate(xy)}
    triangles = tuple(tuple(indices[point] for point in part.exterior.coords[:-1])
                      for part in constrained_delaunay_triangles(polygon).geoms)
    count = len(base)
    rim = tuple((i, (i + 1) % count) for i in range(count))
    if apex is not None:
        vertices = base + (apex,)
        edges = rim + tuple((i, count) for i in range(count))
        faces = triangles + tuple((i, j, count) for i, j in rim)
    else:
        z = float(decimal(base[0].z) + decimal(height))
        vertices = base + tuple(Point3(p.x, p.y, z) for p in base)
        edges = rim + tuple((i + count, j + count) for i, j in rim) + tuple((i, i + count) for i in range(count))
        faces = triangles + tuple(tuple(i + count for i in face) for face in triangles)
        faces += tuple((i, j, j + count, i + count) for i, j in rim)

    # Triangular cells cover the solid and share only boundary faces.
    cells = []
    local_rim = ((0, 1), (1, 2), (2, 0))
    for triangle in triangles:
        low = tuple(base[i] for i in triangle)
        if apex is not None:
            cells.append(Polyhedron(low + (apex,), local_rim + ((0, 3), (1, 3), (2, 3))))
        else:
            high = tuple(vertices[i + count] for i in triangle)
            cells.append(Polyhedron(low + high, local_rim + ((3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5))))
    return Polyhedron(vertices, edges, faces), tuple(cells)


def polygonal_section(body: Polyhedron, cells: tuple[Polyhedron, ...], plane: Plane) -> SolidSection:
    normal = tuple(plane.normal)
    drop = max(range(3), key=lambda axis: abs(normal[axis]))
    axes = [axis for axis in range(3) if axis != drop]
    known = {}
    pieces = []
    for cell in cells:
        section = intersect_polyhedron_plane(cell, plane)
        coordinates = []
        for vertex in section.vertices:
            values = tuple(vertex)
            key = tuple(values[i] for i in axes)
            known[key] = vertex
            coordinates.append(key)
        if len(coordinates) >= 3:
            pieces.append(PlanarPolygon(coordinates))
        elif len(coordinates) == 2:
            pieces.append(LineString(coordinates))
        elif coordinates:
            pieces.append(Point(coordinates[0]))

    def lift(point):
        if point in known:
            return known[point]
        coords = list(plane.origin)
        for axis, value in zip(axes, point):
            coords[axis] = value
        origin = tuple(plane.origin)
        coords[drop] -= sum(normal[i] * (coords[i] - origin[i]) / normal[drop] for i in axes)
        return Point3(*coords)

    def boundaries(part):
        if part.is_empty:
            return
        if isinstance(part, PlanarPolygon):
            yield Boundary(tuple(map(lift, part.exterior.coords[:-1])), True)
            for hole in part.interiors:
                yield Boundary(tuple(map(lift, hole.coords[:-1])), True)
        elif isinstance(part, (Point, LineString)):
            yield Boundary(tuple(map(lift, part.coords)))
        else:
            for member in part.geoms:
                yield from boundaries(member)

    merged = union_all(pieces)
    if isinstance(merged, MultiLineString):
        merged = line_merge(merged)
    paths = tuple(boundaries(merged.simplify(0)))
    if not paths:
        kind = "empty"
    elif len(paths) > 1:
        kind = "multiple"
    elif paths[0].closed:
        values = [plane.signed_value(point) for point in body.vertices]
        kind = "face" if min(values) >= 0 or max(values) <= 0 else "polygon"
    else:
        kind = "point" if len(paths[0].points) == 1 else "segment"
    return SolidSection(kind, paths)
