"""Material hatching by ГОСТ 2.306.

Hatching marks material, so it is generated from a closed region the engine has already proved,
never painted over an outline. Lines run at 45° with a uniform spacing between 1 and 10 mm,
holes stay clear, and a region narrower than 2 mm is filled solid as the standard allows.
"""
from math import ceil, cos, floor, hypot, isfinite, radians, sin

from shapely.geometry import LineString, Polygon

SPACING = 3.0
MIN_SPACING = 1.0
MAX_SPACING = 10.0
ANGLE = 45.0
OPPOSITE = 135.0
NARROW = 2.0
SHORTEST = 1e-6


def check(spacing: float, angle: float):
    if not isfinite(spacing) or not MIN_SPACING <= spacing <= MAX_SPACING:
        raise ValueError(f"Крок штрихування за стандартом від {MIN_SPACING:g} до {MAX_SPACING:g} мм.")
    if not isfinite(angle):
        raise ValueError("Кут штрихування має бути скінченним.")


def narrow(region: Polygon) -> bool:
    """A region thinner than 2 mm cannot hold distinguishable hatching."""
    box = region.minimum_rotated_rectangle
    points = list(getattr(box, "exterior", box).coords)[:-1] if region.area > 0 else []
    if len(points) < 4:
        return True
    sides = [hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:] + points[:1])]
    return min(sides) < NARROW


def hatch_region(region: Polygon, *, spacing: float = SPACING, angle: float = ANGLE):
    """Clipped 45° segments for one region, or its outline when it must be filled solid."""
    check(spacing, angle)
    if region.is_empty or region.area <= 0:
        return (), ()
    if not region.is_valid:
        raise ValueError("Область штрихування не є коректним замкненим контуром.")
    if narrow(region):
        return (), (tuple(region.exterior.coords),)
    along = (cos(radians(angle)), sin(radians(angle)))
    across = (-along[1], along[0])
    left, bottom, right, top = region.bounds
    corners = ((left, bottom), (left, top), (right, bottom), (right, top))
    offsets = [across[0] * x + across[1] * y for x, y in corners]
    reach = hypot(right - left, top - bottom) + spacing
    # Each line is centred level with the region along the hatch direction: centred on the origin, a region
    # farther from it than its own size was only partly reached.
    level = along[0] * (left + right) / 2 + along[1] * (bottom + top) / 2
    segments = []
    for index in range(floor(min(offsets) / spacing), ceil(max(offsets) / spacing) + 1):
        base = index * spacing
        middle = (across[0] * base + along[0] * level, across[1] * base + along[1] * level)
        ray = LineString([(middle[0] - along[0] * reach, middle[1] - along[1] * reach),
                          (middle[0] + along[0] * reach, middle[1] + along[1] * reach)])
        clipped = region.intersection(ray)
        for piece in getattr(clipped, "geoms", [clipped]):
            if piece.geom_type == "LineString" and piece.length > SHORTEST:
                ends = tuple(piece.coords)
                segments.append((ends[0], ends[-1]))
    return tuple(segments), ()


def regions(rings):
    """Group closed rings into polygons, nesting one level deep so holes stay clear."""
    shapes = []
    for ring in rings:
        if len(ring) < 3:
            continue
        polygon = Polygon(ring)
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError("Контур перерізу не замкнений або самоперетинається.")
        shapes.append(polygon)
    depth = [sum(other.contains(shape) for other in shapes if other is not shape) for shape in shapes]
    if any(level > 1 for level in depth):
        raise ValueError("Вкладеність контурів глибша за один рівень поки не підтримується.")
    built = []
    for shape, level in zip(shapes, depth):
        if level:
            continue
        holes = [other.exterior.coords for other, inner in zip(shapes, depth)
                 if inner == 1 and shape.contains(other)]
        built.append(Polygon(shape.exterior.coords, holes))
    return built


def hatch(rings, *, spacing: float = SPACING, angle: float = ANGLE):
    """Hatching for a set of closed rings. Returns parallel segments and solid fills."""
    check(spacing, angle)
    segments, solids = [], []
    for region in regions(rings):
        lines, filled = hatch_region(region, spacing=spacing, angle=angle)
        segments.extend(lines)
        solids.extend(filled)
    return tuple(segments), tuple(solids)


# What this module can annotate; coverage derives its capability token from this name.
MODES = {"material_hatching": hatch}
