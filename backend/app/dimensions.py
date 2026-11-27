"""Dimension primitives following ГОСТ 2.307 / ДСТУ, in paper millimetres.

Values are never measured off the drawing: the caller passes the exact size from the verified
model together with the paper points it corresponds to. This module only decides how the
extension lines, dimension line, solid arrowheads and the text sit around them.
"""
from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, isfinite, pi, radians, sin, tan

# ГОСТ 2.307: arrowheads 6–10 line widths long with a 20° included angle; the first dimension
# line at least 10 mm from the contour and parallel ones at least 7 mm apart; extension lines
# running 1–5 mm past the arrow; text at least 3.5 mm high.
ARROW = 4.0
INCLUDED = 20.0
FIRST_OFFSET = 10.0
STEP = 7.0
OVERRUN = 2.0
TEXT = 3.5
GAP = 1.0
SIGN = "⌀"


@dataclass(frozen=True)
class Primitive:
    points: tuple[tuple[float, float], ...]
    kind: str
    fill: bool = False


@dataclass(frozen=True)
class Dimension:
    value: float
    text: str
    lines: tuple[Primitive, ...]
    label: tuple[str, float, float, float, float]  # text, x, y, size, angle
    outside: bool
    extra: tuple = ()  # further labels of the same form: stacked deviations


DEVIATION = 2.5   # deviations are written smaller than the size itself (ГОСТ 2.307)


def stack_width(deviations, measure, size=TEXT):
    """Paper width the stacked deviations add after the size text, brackets included when a field is named."""
    width = max(measure(t, DEVIATION) for t in (deviations.get("upper"), deviations.get("lower")) if t) + GAP / 2
    return width + (2 * measure("(", size) if deviations.get("field") else 0.0)


def stacked(dimension, deviations, measure):
    """Write the deviations two-storey after the size text: upper above lower, in the smaller font, along the
    text's own direction (any angle). A field (H7) stays in the main text and the stack goes in brackets."""
    text, x, y, size, angle = dimension.label
    along = (cos(radians(angle)), -sin(radians(angle)))
    up = (-sin(radians(angle)), -cos(radians(angle)))
    cursor = measure(text, size) + GAP / 2

    def at(distance, rise):
        return x + along[0] * distance + up[0] * rise, y + along[1] * distance + up[1] * rise

    labels = []
    bracket = bool(deviations.get("field"))
    if bracket:
        labels.append(("(", *at(cursor, 0.0), size, angle))
        cursor += measure("(", size)
    upper, lower = deviations.get("upper"), deviations.get("lower")
    # Two storeys are centred on the size text; a single upper deviation is level with its top, a single
    # lower one stands on its baseline.
    if upper:
        labels.append((upper, *at(cursor, (DEVIATION - 0.2) if lower else size - DEVIATION), DEVIATION, angle))
    if lower:
        labels.append((lower, *at(cursor, -0.8 if upper else 0.0), DEVIATION, angle))
    cursor += max(measure(t, DEVIATION) for t in (upper, lower) if t)
    if bracket:
        labels.append((")", *at(cursor, 0.0), size, angle))
    return Dimension(dimension.value, text + "".join(t for t, *_ in labels), dimension.lines, dimension.label,
                     dimension.outside, tuple(labels))


def offset_for(index: int) -> float:
    """Distance from the contour to the index-th parallel dimension line."""
    if index < 0:
        raise ValueError("Номер розмірної лінії не може бути від'ємним.")
    return FIRST_OFFSET + STEP * index


def format_value(value: float, prefix: str = "") -> str:
    if not isfinite(value):
        raise ValueError("Розмір має бути скінченним числом.")
    if value <= 0:
        raise ValueError("Розмір має бути додатним.")
    # ГОСТ 2.307 writes the decimal separator as a comma.
    return prefix + f"{round(value, 4):g}".replace(".", ",")


def unit(start, end):
    span = hypot(end[0] - start[0], end[1] - start[1])
    if span <= 0:
        raise ValueError("Розмірна лінія потребує двох різних точок.")
    return ((end[0] - start[0]) / span, (end[1] - start[1]) / span), span


def arrowhead(tip, along) -> Primitive:
    """Solid triangle with its tip on the dimension line, opening back along `along`."""
    half = ARROW * tan(radians(INCLUDED / 2))
    base = (tip[0] + along[0] * ARROW, tip[1] + along[1] * ARROW)
    across = (-along[1], along[0])
    return Primitive((tip,
                      (base[0] + across[0] * half, base[1] + across[1] * half),
                      (base[0] - across[0] * half, base[1] - across[1] * half)), "arrow", True)


def place(text, width, size, middle, along, toward):
    """Text beside the dimension line: horizontal above it, vertical turned a quarter turn."""
    if abs(along[1]) <= abs(along[0]):
        return text, middle[0] - width / 2, middle[1] + toward[1] * GAP, size, 0.0
    return text, middle[0] + toward[0] * GAP, middle[1] + width / 2, size, 90.0


def linear(start, end, offset: float, value: float, measure, *, prefix: str = "",
           flip: bool = False, text_size: float = TEXT, suffix: str = "") -> Dimension:
    """A size between two paper points, its dimension line `offset` away on one side.

    `measure(text, size)` returns the paper width of the text, so this module needs no font
    handling. A span too short for the text between its arrows puts both arrows outside and the
    text past the second one, which is what ГОСТ 2.307 prescribes.
    """
    if offset < 0:
        raise ValueError("Відступ розмірної лінії не може бути від'ємним.")
    along, span = unit(start, end)
    away = (-along[1], along[0])
    if flip:
        away = (-away[0], -away[1])
    toward = (-away[0], -away[1])
    text = format_value(value, prefix) + suffix
    width = measure(text, text_size)

    def shifted(point, distance):
        return point[0] + away[0] * distance, point[1] + away[1] * distance

    first, second = shifted(start, offset), shifted(end, offset)
    middle = ((first[0] + second[0]) / 2, (first[1] + second[1]) / 2)
    lines = [Primitive((start, shifted(start, offset + OVERRUN)), "extension"),
             Primitive((end, shifted(end, offset + OVERRUN)), "extension")]
    outside = span < width + 2 * ARROW
    if outside:
        tail = ARROW + width + GAP
        lines.append(Primitive(((first[0] - along[0] * tail, first[1] - along[1] * tail),
                                (second[0] + along[0] * tail, second[1] + along[1] * tail)),
                               "dimension"))
        lines.append(arrowhead(first, (-along[0], -along[1])))
        lines.append(arrowhead(second, along))
        beyond = (second[0] + along[0] * (ARROW + GAP), second[1] + along[1] * (ARROW + GAP))
        label = place(text, width, text_size,
                      (beyond[0] + along[0] * width / 2, beyond[1] + along[1] * width / 2),
                      along, toward)
    else:
        lines.append(Primitive((first, second), "dimension"))
        lines.append(arrowhead(first, along))
        lines.append(arrowhead(second, (-along[0], -along[1])))
        label = place(text, width, text_size, middle, along, toward)
    return Dimension(value, text, tuple(lines), label, outside)


def diameter(center, radius_on_paper: float, value: float, measure, *,
             text_size: float = TEXT, angle: float = 0.0, suffix: str = "", text: str | None = None,
             avoid: tuple[float, ...] = ()) -> Dimension:
    """A diameter drawn through the centre at `angle` degrees (counter-clockwise on paper), arrows
    touching the circle from inside. Nested diameters on one centre take different angles so their
    texts do not overlap. `text` replaces the ⌀ value, as a thread designation does (M10). `avoid` holds the
    paper radii of other circles on the same centre: the text keeps clear of them, in the ring between them
    and this circle when it fits there, otherwise past the outermost one."""
    if radius_on_paper <= 0:
        raise ValueError("Радіус кола на папері має бути додатним.")
    along = (cos(radians(angle)), -sin(radians(angle)))
    left = (center[0] - along[0] * radius_on_paper, center[1] - along[1] * radius_on_paper)
    right = (center[0] + along[0] * radius_on_paper, center[1] + along[1] * radius_on_paper)
    text = (text if text is not None else format_value(value, SIGN)) + suffix
    width = measure(text, text_size)
    span = 2 * radius_on_paper
    inner = max((r for r in avoid if r < radius_on_paper), default=0.0)
    outer = max((r for r in avoid if r > radius_on_paper), default=radius_on_paper)
    ring = radius_on_paper - inner - ARROW - 2 * GAP
    outside = span < width + 2 * ARROW or (inner > 0 and ring < width)
    up = (along[1], -along[0]) if along[0] >= 0 else (-along[1], along[0])
    # Text always reads left to right: along a line drawn the other way it runs backwards along it.
    reads = along if along[0] >= 0 else (-along[0], -along[1])
    ahead = right if along[0] >= 0 else left
    if outside:
        # Past the outermost circle on this centre, so the text crosses none of them.
        clear = outer - radius_on_paper
        tail = ARROW + width + GAP + clear
        lines = (Primitive(((left[0] - along[0] * tail, left[1] - along[1] * tail),
                            (right[0] + along[0] * tail, right[1] + along[1] * tail)), "dimension"),
                 arrowhead(left, (-along[0], -along[1])), arrowhead(right, along))
        base = (ahead[0] + reads[0] * (ARROW + GAP + clear), ahead[1] + reads[1] * (ARROW + GAP + clear))
    else:
        lines = (Primitive((left, right), "dimension"),
                 arrowhead(left, along), arrowhead(right, (-along[0], -along[1])))
        start = inner + GAP if inner > 0 else -width / 2
        base = (center[0] + reads[0] * start, center[1] + reads[1] * start)
    anchor = (base[0] + up[0] * GAP, base[1] + up[1] * GAP)
    turn = angle if along[0] >= 0 else angle - 180
    return Dimension(value, text, lines, (text, anchor[0], anchor[1], text_size, turn), outside)


def radius(center, edge, value: float, measure, *, text_size: float = TEXT) -> Dimension:
    """A radius: one line from the centre to the arc with a single arrow on the arc."""
    along, span = unit(center, edge)
    text = format_value(value, "R")
    width = measure(text, text_size)
    lines = (Primitive((center, edge), "dimension"), arrowhead(edge, (-along[0], -along[1])))
    anchor = (center[0] + along[0] * GAP, center[1] + along[1] * GAP - GAP)
    return Dimension(value, text, lines, (text, anchor[0], anchor[1], text_size, 0.0),
                     span < width + ARROW)


def roughness(at, outward, text: str, measure, *, text_size: float = TEXT, reach: float = 18.0) -> Dimension:
    """Roughness sign (ГОСТ 2.309) on a leader shelf: the leader leaves the surface along its outward
    normal, the sign stands upright on the shelf with its tip touching it, the value above its arm.

    h is the text height and the long leg 2h; the legs open 60° apart, as the standard draws them.
    """
    ox, oy = outward
    size = hypot(ox, oy)
    ox, oy = (ox / size, oy / size) if size > 1e-9 else (0.6, -0.8)
    # The caller passes how far the view's outline and its overall dimensions reach in this direction.
    leader = reach
    knee = (at[0] + ox * leader, at[1] + oy * leader)
    h = text_size
    width = measure(text, text_size)
    direction = 1.0 if ox >= 0 else -1.0
    shelf_end = (knee[0] + direction * (width + 2 * h + 4), knee[1])
    tip = (min(knee[0], shelf_end[0]) + 2 + h * tan(radians(30)), knee[1])
    short = (tip[0] - h * tan(radians(30)), tip[1] - h)
    tall = (tip[0] + 2 * h * tan(radians(30)), tip[1] - 2 * h)
    arm = (tall[0] + width + 1, tall[1])
    lines = (Primitive((at, knee), "leader"), Primitive((knee, shelf_end), "leader"),
             Primitive((short, tip, tall), "roughness"), Primitive((tall, arm), "roughness"))
    return Dimension(0.0, text, lines, (text, tall[0] + 0.5, tall[1] - GAP, text_size, 0.0), False)


def angular(vertex, first, second, value: float, measure, *, radius: float = 12.0,
            text_size: float = TEXT, samples: int = 48) -> Dimension:
    """An angle (ГОСТ 2.307): an arc centred on the vertex between the two sides, arrows at its ends,
    the value in degrees beside its middle. `value` comes from the model; it fixes which way the arc
    sweeps, so an angle over 180° is drawn the long way round."""
    if not 0 < value < 360:
        raise ValueError("Кут має бути між 0° і 360°.")
    start = atan2(first[1] - vertex[1], first[0] - vertex[0])
    end = atan2(second[1] - vertex[1], second[0] - vertex[0])
    sweep = radians(value)
    turn = 1.0 if abs(((start + sweep - end + pi) % (2 * pi)) - pi) < 1e-6 else -1.0
    arc = tuple((vertex[0] + radius * cos(start + turn * sweep * i / samples),
                 vertex[1] + radius * sin(start + turn * sweep * i / samples)) for i in range(samples + 1))
    finish = start + turn * sweep
    along_start = (-sin(start) * turn, cos(start) * turn)
    along_end = (sin(finish) * turn, -cos(finish) * turn)
    text = f"{round(value, 2):g}°".replace(".", ",")
    width = measure(text, text_size)
    middle = start + turn * sweep / 2
    centre = (vertex[0] + (radius + GAP + text_size / 2) * cos(middle),
              vertex[1] + (radius + GAP + text_size / 2) * sin(middle))
    lines = (Primitive(arc, "dimension"), arrowhead(arc[0], along_start), arrowhead(arc[-1], along_end))
    return Dimension(value, text, lines, (text, centre[0] - width / 2, centre[1] + text_size / 2, text_size, 0.0),
                     radius * sweep < width + 2 * ARROW)


def leader_note(at, outward, text: str, measure, *, text_size: float = TEXT, reach: float = 14.0) -> Dimension:
    """A size on a leader shelf (ГОСТ 2.307): chamfers «2×45°» and radii «R5» where a dimension line has no room."""
    ox, oy = outward
    size = hypot(ox, oy)
    ox, oy = (ox / size, oy / size) if size > 1e-9 else (0.6, -0.8)
    knee = (at[0] + ox * reach, at[1] + oy * reach)
    width = measure(text, text_size)
    direction = 1.0 if ox >= 0 else -1.0
    end = (knee[0] + direction * (width + 2), knee[1])
    left = min(knee[0], end[0])
    lines = (arrowhead(at, (ox, oy)), Primitive((at, knee), "leader"), Primitive((knee, end), "leader"))
    return Dimension(0.0, text, lines, (text, left + 1, knee[1] - GAP, text_size, 0.0), False)


def arc_length(center, radius_on_paper: float, start: float, sweep: float, value: float, measure, *,
               offset: float = 4.0, text_size: float = TEXT, samples: int = 48) -> Dimension:
    """Arc length (ГОСТ 2.307): a dimension arc concentric with the measured one, radial extension lines,
    the value under the sign ⌒. Angles are on paper, in radians, counter-clockwise from +x."""
    outer = radius_on_paper + offset
    arc = tuple((center[0] + outer * cos(start + sweep * i / samples), center[1] + outer * sin(start + sweep * i / samples))
                for i in range(samples + 1))
    ends = [(center[0] + radius_on_paper * cos(a), center[1] + radius_on_paper * sin(a)) for a in (start, start + sweep)]
    tips = [arc[0], arc[-1]]
    lines = [Primitive(arc, "dimension")]
    for end, tip, angle in zip(ends, tips, (start, start + sweep)):
        lines.append(Primitive((end, (center[0] + (outer + OVERRUN) * cos(angle), center[1] + (outer + OVERRUN) * sin(angle))),
                               "extension"))
    sign = 1.0 if sweep >= 0 else -1.0
    lines.append(arrowhead(tips[0], (-sin(start) * sign, cos(start) * sign)))
    finish = start + sweep
    lines.append(arrowhead(tips[1], (sin(finish) * sign, -cos(finish) * sign)))
    text = "⌒" + format_value(value)
    width = measure(text, text_size)
    middle = start + sweep / 2
    anchor = (center[0] + (outer + GAP + text_size / 2) * cos(middle) - width / 2,
              center[1] + (outer + GAP + text_size / 2) * sin(middle) + text_size / 2)
    return Dimension(value, text, tuple(lines), (text, anchor[0], anchor[1], text_size, 0.0), False)


def thread_arc(center, radius_on_paper: float, samples: int = 48) -> Primitive:
    """Three quarters of a circle (ГОСТ 2.311): the thin line of the thread on the end view.

    The gap is in the first quadrant and its ends stay off the centre lines.
    """
    start, sweep = radians(100), radians(270)
    return Primitive(tuple((center[0] + radius_on_paper * cos(start + sweep * i / samples),
                            center[1] - radius_on_paper * sin(start + sweep * i / samples))
                           for i in range(samples + 1)), "thread")




def thin_circle(center, radius_on_paper: float, samples: int = 64) -> Primitive:
    """A whole thin circle: the inner diameter of a spline on the end view (ГОСТ 2.409)."""
    return Primitive(tuple((center[0] + radius_on_paper * cos(2 * pi * i / samples),
                            center[1] + radius_on_paper * sin(2 * pi * i / samples))
                           for i in range(samples + 1)), "thread")


# --- Form and position tolerances, ГОСТ 2.308 -----------------------------------------------------------
# The sign of each characteristic is drawn as lines, not taken from a font: not every font has them.
FRAME = 7.0


def tolerance_symbol(kind: str, centre, size: float = 4.0) -> tuple[Primitive, ...]:
    x, y, h = centre[0], centre[1], size / 2

    def ring(radius, steps=24):
        return tuple((x + radius * cos(2 * pi * i / steps), y + radius * sin(2 * pi * i / steps))
                     for i in range(steps + 1))

    def seg(*points):
        return Primitive(tuple(points), "tolerance")

    shapes = {
        "straightness": (seg((x - h, y), (x + h, y)),),
        "flatness": (seg((x - h, y + h * .5), (x + h * .4, y + h * .5), (x + h, y - h * .5), (x - h * .4, y - h * .5),
                         (x - h, y + h * .5)),),
        "roundness": (seg(*ring(h * .8)),),
        "cylindricity": (seg(*ring(h * .6)), seg((x - h, y + h), (x - h * .2, y - h)), seg((x + h * .2, y + h), (x + h, y - h))),
        "parallelism": (seg((x - h * .7, y + h), (x - h * .1, y - h)), seg((x + h * .1, y + h), (x + h * .7, y - h))),
        "perpendicularity": (seg((x - h, y + h), (x + h, y + h)), seg((x, y + h), (x, y - h))),
        "angularity": (seg((x + h, y + h), (x - h, y + h), (x + h, y - h * .3)),),
        "position": (seg(*ring(h * .6)), seg((x - h, y), (x + h, y)), seg((x, y - h), (x, y + h))),
        "concentricity": (seg(*ring(h * .45)), seg(*ring(h * .85))),
        "symmetry": (seg((x - h * .6, y - h * .6), (x + h * .6, y - h * .6)), seg((x - h, y), (x + h, y)),
                     seg((x - h * .6, y + h * .6), (x + h * .6, y + h * .6))),
        "runout": (seg((x - h * .6, y + h), (x + h * .6, y - h)),
                   Primitive(((x + h * .6, y - h), (x + h * .1, y - h * .5), (x + h * .55, y - h * .35)), "tolerance", True)),
    }
    if kind not in shapes:
        raise ValueError(f"Невідомий вид допуску «{kind}».")
    return shapes[kind]


def tolerance_frame(at, outward, kind: str, value: str, datum: str | None, measure,
                    *, text_size: float = TEXT, reach: float = 22.0, datums=None, modifier: str | None = None,
                    projected: str | None = None) -> list[Dimension]:
    """A tolerance frame on a leader whose arrow touches the surface; cells: sign, value, datum."""
    ox, oy = outward
    size = hypot(ox, oy)
    ox, oy = (ox / size, oy / size) if size > 1e-9 else (0.6, -0.8)
    knee = (at[0] + ox * reach, at[1] + oy * reach)
    direction = 1.0 if ox >= 0 else -1.0
    system = list(datums) if datums else ([datum] if datum else [])
    # A material modifier sits in the value cell, circled, right after the value.
    tail = f" {projected}" if projected else ""
    value_width = measure(value, text_size) + 3 + (text_size + 1 if modifier else 0) + (measure(tail, text_size) if tail else 0)
    widths = [FRAME, value_width] + [FRAME] * len(system)
    total = sum(widths)
    left = knee[0] if direction > 0 else knee[0] - total
    top, bottom = knee[1] - FRAME / 2, knee[1] + FRAME / 2
    lines = [Primitive((at, knee), "leader"), arrowhead(at, (ox, oy)),
             Primitive(((left, top), (left + total, top), (left + total, bottom), (left, bottom), (left, top)), "tolerance")]
    cursor = left
    for width in widths[:-1]:
        cursor += width
        lines.append(Primitive(((cursor, top), (cursor, bottom)), "tolerance"))
    lines += tolerance_symbol(kind, (left + FRAME / 2, knee[1]))
    if modifier:
        centre = (left + FRAME + value_width - text_size / 2 - 1 - (measure(tail, text_size) if tail else 0), knee[1])
        lines.append(Primitive(tuple((centre[0] + text_size * .55 * cos(2 * pi * i / 24),
                                      centre[1] + text_size * .55 * sin(2 * pi * i / 24)) for i in range(25)),
                               "tolerance"))
    result = [Dimension(0.0, value, tuple(lines), (value, left + FRAME + 1.5, knee[1] + text_size / 2 - .3,
                                                  text_size, 0.0), False)]
    if modifier:
        result.append(Dimension(0.0, modifier, (), (modifier, centre[0] - text_size * .33,
                                                    knee[1] + text_size / 2 - .5, text_size * .8, 0.0), False))
    if tail:
        result.append(Dimension(0.0, tail, (), (tail, centre[0] + text_size * .55, knee[1] + text_size / 2 - .3,
                                                text_size, 0.0), False))
    for index, label in enumerate(system):
        x = left + FRAME + value_width + FRAME * index
        result.append(Dimension(0.0, label, (), (label, x + 1.8, knee[1] + text_size / 2 - .3, text_size, 0.0), False))
    return result


def datum_mark(at, outward, label: str, *, text_size: float = TEXT, reach: float = 21.5) -> Dimension:
    """A datum: a blackened triangle standing on the surface, a line out to a square with the letter."""
    ox, oy = outward
    size = hypot(ox, oy)
    ox, oy = (ox / size, oy / size) if size > 1e-9 else (0.0, -1.0)
    across = (-oy, ox)
    half = 2.0
    apex = (at[0] + ox * 3.5, at[1] + oy * 3.5)
    triangle = Primitive(((at[0] + across[0] * half, at[1] + across[1] * half), apex,
                          (at[0] - across[0] * half, at[1] - across[1] * half)), "tolerance", True)
    corner = (at[0] + ox * max(reach, 3.5 + FRAME), at[1] + oy * max(reach, 3.5 + FRAME))
    box = ((corner[0] - FRAME / 2, corner[1] - FRAME / 2), (corner[0] + FRAME / 2, corner[1] - FRAME / 2),
           (corner[0] + FRAME / 2, corner[1] + FRAME / 2), (corner[0] - FRAME / 2, corner[1] + FRAME / 2))
    centre = corner
    square = Primitive((*box, box[0]), "tolerance")
    lines = (triangle, Primitive((apex, (centre[0] - ox * FRAME / 2, centre[1] - oy * FRAME / 2)), "tolerance"),
             square)
    return Dimension(0.0, label, lines, (label, centre[0] - text_size * .3, centre[1] + text_size / 2 - .3,
                                         text_size, 0.0), False)


# What this module can annotate; coverage derives its capability tokens from these names.
BUILDERS = {"dimensions": linear, "diameter": diameter, "radius": radius, "roughness": roughness,
            "thread": thread_arc, "angular_dimensions": angular, "form_tolerance": tolerance_frame,
            "arc_dimensions": arc_length}
