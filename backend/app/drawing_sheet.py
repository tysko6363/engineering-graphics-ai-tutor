"""Physical sheet layout shared by the vector renderers. All coordinates are millimetres."""
from dataclasses import dataclass, field
from functools import lru_cache
from html import escape
from io import BytesIO
from math import atan2, cos, degrees, hypot, isfinite, pi, radians, sin
from pathlib import Path
import os
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from . import dimensions

MM = 72 / 25.4
SIZES = {"A4": (210, 297), "A3": (297, 420), "A2": (420, 594), "A1": (594, 841)}


@dataclass(frozen=True)
class Placement:
    """Where a view sits on the sheet and whether it shares the projection bands.

    An aligned view keeps the common width, height and depth of the orthographic set. An
    unaligned one occupies its cell with its own bounds, so two of them cannot share a cell.
    """
    title: str
    subscript: str
    column: str
    row: str
    aligned: bool = True


VIEWS = {
    "front": Placement("Фронтальна проєкція", "₂", "main", "main"),
    "top": Placement("Горизонтальна проєкція", "₁", "main", "top"),
    "right": Placement("Профільна проєкція", "₃", "side", "main"),
    "section": Placement("Розріз A–A", "", "side", "top", aligned=False),
    "isometric": Placement("Ізометрія", "", "side", "top", aligned=False),
    "dimetric": Placement("Диметрія", "", "side", "top", aligned=False),
    # Replaced projection planes. The grid holds four cells, so Π₅ shares the plan's cell and a
    # sheet showing both is refused rather than drawn on top of itself.
    "aux1": Placement("Додаткова проєкція Π₄", "₄", "side", "top", aligned=False),
    "aux2": Placement("Додаткова проєкція Π₅", "₅", "main", "top", aligned=False),
    # A development is a true-size flat drawing in its own paper coordinates, not a projection.
    "development": Placement("Розгортка", "", "side", "top", aligned=False),
}
VIEW_TITLES = {name: item.title for name, item in VIEWS.items()}


def goal_views(objective: dict, fallback) -> list[str]:
    """Views for a scene whose goal produced new planes, chosen so no two share a cell.

    The result lives on the new planes, so they claim their cells first; every standard view whose
    cell stays free is kept, the retained one before the others. Π₅ shares the plan's cell, so a
    double replacement from the plan drops the plan rather than drawing on top of it.
    """
    chain = [f"aux{index}" for index in range(1, objective["replacements"] + 1)]
    if not chain:
        return list(fallback)
    taken = {(VIEWS[name].column, VIEWS[name].row) for name in chain}
    order = [objective["base"], *(n for n in ("front", "top", "right") if n != objective["base"])]
    return [name for name in order if (VIEWS[name].column, VIEWS[name].row) not in taken] + chain
SCALES = (1, 2, 5, 10, 20, 50, 100)
Positive = Annotated[float, Field(ge=0.1, le=2, allow_inf_nan=False)]
Margin = Annotated[float, Field(ge=5, le=40, allow_inf_nan=False)]
Caption = Annotated[str, Field(max_length=96)]


class SheetOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: Literal["coursework", "construction", "custom"] = "coursework"
    format: Literal["A4", "A3", "A2", "A1"] = "A4"
    orientation: Literal["landscape", "portrait"] = "landscape"
    scale: str = "1:1"
    title: Caption = "Інженерна графіка"
    student: Caption = ""
    group: Caption = ""
    helpers: bool | None = None
    dimensions: bool = True
    views: Annotated[list[Literal[tuple(VIEWS)]], Field(min_length=1, max_length=len(VIEWS))] = Field(
        default_factory=lambda: ["front", "top", "right"])
    left: Margin = 20
    top: Margin = 5
    right: Margin = 5
    bottom: Margin = 5
    title_position: Literal["bottom-right", "bottom-left"] = "bottom-right"
    main_width: Positive = .5
    thin_width: Positive = .18
    hidden_pattern: Literal["short", "long"] = "short"
    label_style: Literal["projection", "original"] = "projection"
    dxf: bool = Field(default=False, description="Also return the sheet as AutoCAD R12 DXF text (sheet mm).")
    title_block: Literal["training", "form1"] = Field(
        default="training", description="training: the short coursework stamp; form1: ГОСТ 2.104 form 1, "
                                        "185×55 mm with every column.")
    designation: Caption = Field(default="", description="form1: document designation (графа 2).")
    material: Caption = Field(default="", description="form1: material designation (графа 3).")
    organization: Caption = Field(default="", description="form1: department or organisation (графа 9).")
    checker: Caption = ""
    approver: Caption = ""
    mass: Caption = ""
    sheet_number: Annotated[int, Field(ge=1, le=999)] = 1
    sheets: Annotated[int, Field(ge=1, le=999)] = 1
    specification: Literal["on-drawing", "separate"] = Field(
        default="on-drawing", description="An assembly's specification: simplified above the title block, or a "
                                          "separate A4 document by ГОСТ 2.106 form 1 with title block form 2.")

    def factor(self):
        valid = {f"1:{n}": 1/n for n in SCALES} | {f"{n}:1": n for n in SCALES}
        if self.scale not in valid:
            raise ValueError("Виберіть масштаб 1:1 або збільшення чи зменшення у 2, 5, 10, 20, 50 або 100 разів.")
        return valid[self.scale]


@dataclass
class Line:
    points: list[tuple[float, float]]
    kind: str
    width: float
    dash: tuple = ()
    view: str | None = None
    circle: tuple[float, float, float] | None = None
    # ГОСТ 2.307 arrowheads are solid, so a primitive may be filled rather than stroked.
    fill: bool = False


@dataclass
class Label:
    text: str
    x: float
    y: float
    size: float
    angle: float = 0


@dataclass
class Sheet:
    width: float
    height: float
    lines: list[Line] = field(default_factory=list)
    labels: list[Label] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    omitted: int = 0
    scale: float = 1
    dimensions: dict = field(default_factory=dict)


@lru_cache
def font():
    paths = [os.environ.get("TUTOR_DRAWING_FONT", ""), "C:/Windows/Fonts/segoeui.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for path in paths:
        if path and Path(path).is_file():
            pdfmetrics.registerFont(TTFont("TutorSheet", path))
            return "TutorSheet"
    raise ValueError("Встановіть Segoe UI або DejaVu Sans і задайте TUTOR_DRAWING_FONT.")


def text_width(value, size):
    return pdfmetrics.stringWidth(value, font(), size * MM) / MM


def segment_hits(a, b, rect):
    lo, hi = 0., 1.
    for origin, end, minimum, maximum in zip(a, b, rect[:2], rect[2:]):
        d = end - origin
        if not d:
            if not minimum <= origin <= maximum:
                return False
            continue
        left, right = sorted(((minimum-origin)/d, (maximum-origin)/d))
        lo, hi = max(lo, left), min(hi, right)
        if lo > hi:
            return False
    return True


def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def place_label(name, p, panel, occupied, obstacles):
    size = 2.7
    width = text_width(name, size)
    x, y = p
    for gap in (1.5, 3, 5, 8, 12):
        for ox, oy in ((gap, -gap), (-width-gap, -gap), (gap, gap+size),
                       (-width-gap, gap+size), (-width/2, -gap), (-width/2, gap+size)):
            px, py = x+ox, y+oy
            box = (px-.55, py-size-.35, px+width+.55, py+.7)
            if not (panel[0] <= box[0] <= box[2] <= panel[2] and panel[1] <= box[1] <= box[3] <= panel[3]):
                continue
            if any(intersects(box, other) for other in occupied) or any(segment_hits(a, b, box) for a,b in obstacles):
                continue
            target = (min(max(x, box[0]), box[2]), min(max(y, box[1]), box[3]))
            if gap >= 3 and any(segment_hits(p, target, other) for other in occupied):
                continue
            occupied.append(box)
            return Label(name, px, py, size), target if gap >= 3 else None
    return None, None


def short_label(label, view):
    if len(label) > 24:
        label = label[:24]
    if label.startswith("P") and label[1:-1].isdigit() and label[-1:] in ("A", "B"):
        label = str(int(label[1:-1])) + ("′" if label[-1] == "B" else "")
    return label + VIEWS[view].subscript


def pair(data):
    if isinstance(data, dict):
        result = float(data["x"]), float(data["y"])
    else:
        result = float(data.x), float(data.y)
    if any(not isfinite(n) or abs(n) > 1e8 for n in result):
        raise ValueError("Некоректні координати проєкції.")
    return result


# Below this there is no room for an arrowhead and its text clearance inside the panel.
MIN_OFFSET = 5.0


def overall(model_points, drawn, panel, sheet, scale, circle=None):
    """Overall width and height of one view, plus a diameter the engine already proved exact.

    Sizes come from the model coordinates, which are millimetres; only the placement uses the
    paper positions. A dimension with no room inside its panel is counted as omitted, never
    squeezed on top of the drawing.
    """
    produced = []
    model_x, model_y = [x for x, _ in model_points], [y for _, y in model_points]
    paper_x, paper_y = [x for x, _ in drawn], [y for _, y in drawn]
    left, _, _, bottom = panel

    def room_for(available):
        if available >= dimensions.FIRST_OFFSET:
            return dimensions.FIRST_OFFSET
        return available if available >= MIN_OFFSET else None

    for size, start, end, available, flip in (
            (max(model_x) - min(model_x), (min(paper_x), max(paper_y)), (max(paper_x), max(paper_y)),
             bottom - 2 - max(paper_y), False),
            (max(model_y) - min(model_y), (min(paper_x), max(paper_y)), (min(paper_x), min(paper_y)),
             min(paper_x) - left - 2, True)):
        if size <= 1e-9:
            continue
        offset = room_for(available)
        if offset is None:
            sheet.omitted += 1
            continue
        produced.append(dimensions.linear(start, end, offset, size, text_width, flip=flip))
    if circle:
        center, radius_on_paper, value = circle
        if radius_on_paper > dimensions.GAP:
            produced.append(dimensions.diameter(center, radius_on_paper, value, text_width))
        else:
            sheet.omitted += 1
    return produced


# Diameters sharing a view take these angles in turn, so nested circles keep readable texts.
DIAMETER_ANGLES = (45, 135, 0, 90, 60, 120, 30, 150)
SIDES = {"below": (0.0, 1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0), "above": (0.0, -1.0)}


def feature_notes(notes, transform, drawn, panel, sheet, model_circles=()):
    """Primitives and labels of the model's own annotations on one view.

    The values were computed and checked by the CAD engine; here they are only placed. A size placed
    outside the panel is counted as omitted rather than drawn over another view.
    """
    xs, ys = [x for x, _ in drawn], [y for _, y in drawn]
    angles = iter(DIAMETER_ANGLES)
    produced = []
    s = sheet.scale

    def point(value):
        return transform(tuple(map(float, value)))

    stacked = {}

    def reach(at, outward, beyond):
        """From a point to clear of the view's outline and of its overall dimensions, along `outward`.

        Marks leaving the view the same way stack outwards one frame height apart instead of overlapping.
        """
        ox, oy = outward
        size = hypot(ox, oy)
        if size < 1e-9:
            return beyond + 10
        side = ("down" if oy > 0 else "up") if abs(oy) >= abs(ox) else ("right" if ox > 0 else "left")
        layer = stacked.get(side, 0)
        stacked[side] = layer + 1
        beyond += layer * (dimensions.FRAME + 2)
        ox, oy = ox / size, oy / size
        gaps = []
        if abs(ox) > 1e-9:
            gaps.append(((max(xs) - at[0]) if ox > 0 else (at[0] - min(xs))) / abs(ox))
        if abs(oy) > 1e-9:
            gaps.append(((max(ys) - at[1]) if oy > 0 else (at[1] - min(ys))) / abs(oy))
        # Overall sizes sit below and to the left: going that way, step past them too.
        overall = 16.0 if (oy > 0.5 or ox < -0.5) else 0.0
        return max(0.0, min(gaps)) + beyond + overall

    def concentric(note):
        """Paper radii of the other dimensioned circles on this note's centre."""
        def radius(other):
            return other["radius"] if other["kind"] == "diameter" else other["major"]
        own = radius(note) * s
        centre = point(note["center"])
        drawn_circles = tuple(r for c, r in model_circles
                              if max(abs(a - b) for a, b in zip(c, centre)) < 1e-6 and abs(r - own) > 1e-6)
        return tuple(radius(other) * s for other in notes if other is not note
                     and other["kind"] in ("diameter", "thread", "spline") and other.get("center") is not None
                     and max(abs(a - b) for a, b in zip(other["center"], note["center"])) < 1e-6
                     and abs(radius(other) - radius(note)) > 1e-9) + drawn_circles

    def within(dimension, measure):
        """Whether the dimension's text box lies inside the view's drawn extent, 1 mm in from its edge."""
        text, x, y, size, turn = dimension.label
        reads = (cos(radians(turn)), -sin(radians(turn)))
        up = (reads[1], -reads[0])
        width = measure(text, size)
        corners = [(x + reads[0] * a + up[0] * b, y + reads[1] * a + up[1] * b) for a in (0, width) for b in (0, size)]
        return all(min(xs) + 1 <= cx <= max(xs) - 1 and min(ys) + 1 <= cy <= max(ys) - 1 for cx, cy in corners)

    for note in notes:
        kind = note["kind"]
        if kind == "diameter":
            stack = note.get("deviations")
            measure, suffix = text_width, note.get("suffix", "")
            if stack:
                # The stack is placed after the text; the main text reserves its width so the arrows give way.
                extra = dimensions.stack_width(stack, text_width)
                measure = lambda t, size, extra=extra: text_width(t, size) + (extra if t.startswith(dimensions.SIGN) else 0)
                suffix = stack.get("field", "")
            first = next(angles, 0)
            # A text put past the circles may run into the part's outline: another angle that keeps the whole
            # text inside the view's extent is taken instead; when none does, the first one stays.
            for turn in (first, *(a for a in DIAMETER_ANGLES if a != first)):
                dimension = dimensions.diameter(point(note["center"]), note["radius"] * s, note["value"], measure,
                                                angle=turn, suffix=suffix, avoid=concentric(note))
                if not dimension.outside or within(dimension, measure):
                    break
            else:
                dimension = dimensions.diameter(point(note["center"]), note["radius"] * s, note["value"], measure,
                                                angle=first, suffix=suffix, avoid=concentric(note))
            produced.append((dimensions.stacked(dimension, stack, text_width) if stack else dimension, False))
        elif kind == "thread":
            centre = point(note["center"])
            thin = note["major"] if note["internal"] else note["minor"]
            produced.append((dimensions.Dimension(0.0, "", (dimensions.thread_arc(centre, thin * s),), None, False),
                             False))
            if note.get("text") is not None:  # a library item's thread is named in the specification, not here
                produced.append((dimensions.diameter(centre, note["major"] * s, 2 * note["major"], text_width,
                                                     angle=next(angles, 0), text=note["text"],
                                                     avoid=concentric(note)), False))
        elif kind == "spline":
            # ГОСТ 2.409: the inner diameter is a full thin circle on the end view, not a thread's three quarters.
            centre = point(note["center"])
            produced.append((dimensions.Dimension(0.0, "", (dimensions.thin_circle(centre, note["minor"] * s),),
                                                  None, False), False))
            if note.get("pitch"):
                # An involute spline's pitch circle is dash-dotted (ГОСТ 2.409), drawn as a centre line.
                pitch = dimensions.thin_circle(centre, note["pitch"] * s)
                produced.append((dimensions.Dimension(0.0, "", (dimensions.Primitive(pitch.points, "center"),),
                                                      None, False), False))
            # The designation stands on the shelf of a leader from the outer diameter.
            outward = (0.5 ** .5, -(0.5 ** .5))
            at = (centre[0] + note["major"] * s * outward[0], centre[1] + note["major"] * s * outward[1])
            produced.append((dimensions.leader_note(at, outward, note["text"], text_width,
                                                    reach=reach(at, outward, 6.0)), False))
        elif kind in ("thread_end", "slot", "conventional"):  # ГОСТ 2.315: slots and conventional signs are solid lines
            line = dimensions.Primitive((point(note["start"]), point(note["end"])), "thread_end")
            produced.append((dimensions.Dimension(0.0, "", (line,), None, False), False))
        elif kind == "center_line":
            line = dimensions.Primitive((point(note["start"]), point(note["end"])), "center")
            produced.append((dimensions.Dimension(0.0, "", (line,), None, False), False))
        elif kind == "thread_line":
            line = dimensions.Primitive((point(note["start"]), point(note["end"])), "thread")
            produced.append((dimensions.Dimension(0.0, "", (line,), None, False), note["internal"]))
        elif kind == "angle":
            vertex, first, second = point(note["vertex"]), point(note["first"]), point(note["second"])
            shorter = min(hypot(first[0] - vertex[0], first[1] - vertex[1]),
                          hypot(second[0] - vertex[0], second[1] - vertex[1]))
            produced.append((dimensions.angular(vertex, first, second, note["value"], text_width,
                                                radius=max(6.0, min(15.0, 0.6 * shorter))), False))
        elif kind == "linear" and note.get("side") == "away":
            # Aligned with a profile side, offset outwards from the material.
            start, end = point(note["start"]), point(note["end"])
            along, _ = dimensions.unit(start, end)
            default = (-along[1], along[0])
            away = tuple(note["away"])
            flip = default[0] * away[0] + default[1] * away[1] < 0
            produced.append((dimensions.linear(start, end, note.get("offset", dimensions.FIRST_OFFSET * 0.8),
                                               note["value"], text_width, flip=flip), False))
        elif kind == "linear":
            start, end = point(note["start"]), point(note["end"])
            side = note.get("side", "below")
            wanted = SIDES[side]
            along, _ = dimensions.unit(start, end)
            default = (-along[1], along[0])
            flip = default[0] * wanted[0] + default[1] * wanted[1] < 0
            edge = {"below": max(ys) - start[1], "above": start[1] - min(ys),
                    "left": start[0] - min(xs), "right": max(xs) - start[0]}[side]
            # The overall sizes already hold the first line below and to the left.
            row = note.get("row", 0) + (1 if side in ("below", "left") else 0)
            if note.get("local"):
                # An item drawn beside others is dimensioned off itself, not off the edge of the whole view.
                edge, row = 0.0, note.get("row", 0)
            offset = max(edge, 0.0) + dimensions.offset_for(row)
            outermost = (start[0] + wanted[0] * (offset + 6), start[1] + wanted[1] * (offset + 6))
            if not (panel[0] <= outermost[0] <= panel[2] and panel[1] <= outermost[1] <= panel[3]):
                sheet.omitted += 1
                continue
            dimension = dimensions.linear(start, end, offset, note["value"], text_width, flip=flip,
                                          prefix=note.get("prefix", ""), suffix=note.get("suffix", ""))
            if note.get("boxed"):
                dimension = boxed(dimension)
            produced.append((dimension, False))
        elif kind == "form_tolerance":
            at = point(note["at"])
            parts = dimensions.tolerance_frame(at, tuple(note["outward"]), note["characteristic"],
                                                   note["value"], note.get("datum"), text_width,
                                                   reach=reach(at, note["outward"], 8.0), datums=note.get("datums"),
                                                   modifier=note.get("modifier"), projected=note.get("projected"))
            for part in parts:
                produced.append((part, False))
            # A common zone: one frame, a leader with an arrow to every face that shares it.
            knee = parts[0].lines[0].points[1]
            for item in note.get("common", []):
                target = point(item["at"])
                direction = (target[0] - knee[0], target[1] - knee[1])
                size = hypot(*direction) or 1.0
                produced.append((dimensions.Dimension(0.0, "", (
                    dimensions.Primitive((knee, target), "leader"),
                    dimensions.arrowhead(target, (-direction[0] / size, -direction[1] / size))), None, False), False))
        elif kind == "balloon":
            produced.append((None, note))
        elif kind == "text":
            # A caption of the sheet (a title over an image, a formula, the literature): left baseline at `at`,
            # or centred on it; underlined like the titles of the guide's sample sheet.
            at, size = point(note["at"]), note.get("size", 3.5)
            width = text_width(note["text"], size)
            x = at[0] - width / 2 if note.get("center") else at[0]
            lines = ((dimensions.Primitive(((x, at[1] + 1.2), (x + width, at[1] + 1.2)), "extension"),)
                     if note.get("underline") else ())
            produced.append((dimensions.Dimension(0.0, note["text"], lines, (note["text"], x, at[1], size, 0.0),
                                                  False), False))
        elif kind == "table":
            # A table in paper millimetres from its top-left corner: rows of cells, a cell spanning columns as
            # [text, span]; thin grid lines, texts centred in their cells.
            x0, y0 = point(note["at"])
            widths, height, size = note["widths"], note.get("height", 5.0), note.get("size", 2.5)
            grid, texts = [], []
            for r, row in enumerate(note["rows"]):
                top, column = y0 + r * height, 0
                for cell in row:
                    text, span = (cell, 1) if isinstance(cell, str) else (cell[0], cell[1])
                    left = x0 + sum(widths[:column])
                    right = left + sum(widths[column:column + span])
                    grid += [((left, top), (right, top)), ((left, top + height), (right, top + height)),
                             ((left, top), (left, top + height)), ((right, top), (right, top + height))]
                    if text:
                        texts.append((text, (left + right) / 2 - text_width(text, size) / 2,
                                      top + height / 2 + size * 0.35, size, 0.0))
                    column += span
            first = texts[0] if texts else ("", x0, y0, size, 0.0)
            produced.append((dimensions.Dimension(0.0, first[0], tuple(dimensions.Primitive(g, "extension")
                                                                       for g in grid),
                                                  first, False, tuple(texts[1:])), False))
        elif kind == "leader_note":
            at = point(note["at"])
            # A leader beside an item stays short; one of a part clears the whole outline.
            produced.append((dimensions.leader_note(at, tuple(note["outward"]), note["text"], text_width,
                                                    reach=8.0 if note.get("local") else reach(at, note["outward"], 6.0)),
                             False))
        elif kind == "arc_length":
            centre, first, last = point(note["center"]), point(note["start"]), point(note["end"])
            start = atan2(first[1] - centre[1], first[0] - centre[0])
            finish = atan2(last[1] - centre[1], last[0] - centre[0])
            sweep = (finish - start + pi) % (2 * pi) - pi
            produced.append((dimensions.arc_length(centre, note["radius"] * s, start, sweep, note["value"],
                                                   text_width), False))
        elif kind == "datum":
            at = point(note["at"])
            produced.append((dimensions.datum_mark(at, tuple(note["outward"]), note["label"],
                                                   reach=reach(at, note["outward"], 8.0)), False))
        elif kind == "roughness":
            at = point(note["at"])
            produced.append((dimensions.roughness(at, tuple(note["outward"]), note["text"], text_width,
                                                  reach=reach(at, note["outward"], 6.0)), False))
    return produced


def form_one(line, title, options, x0, y0):
    """ГОСТ 2.104 form 1: 185×55 mm, eleven 5 mm rows; changes and signatures on the left (7, 10, 23,
    15, 10 mm), designation 120×15, name 70×25, literal, mass, scale, sheet, sheets, material and
    organisation fields. Outer and main dividing lines are thick, the grid thin."""
    thick, thin = options.main_width, options.thin_width

    def seg(a, b, c, d, width):
        line([(x0 + a, y0 + b), (x0 + c, y0 + d)], "title", width)

    seg(0, 0, 185, 0, thick)
    seg(0, 0, 0, 55, thick)
    seg(185, 0, 185, 55, thick)
    seg(0, 55, 185, 55, thick)
    seg(65, 0, 65, 55, thick)
    for x in (7, 17, 40, 55):
        seg(x, 0, x, 30 if x in (7,) else 55, thick if x != 7 else thick)
    for y in (5, 10, 15, 20, 35, 40, 45, 50):
        seg(0, y, 65, y, thin)
    seg(0, 25, 65, 25, thick)
    seg(0, 30, 65, 30, thick)
    seg(65, 15, 185, 15, thick)
    seg(65, 40, 185, 40, thick)
    seg(135, 15, 135, 55, thick)
    seg(135, 20, 185, 20, thick)
    seg(135, 35, 185, 35, thick)
    for x in (140, 145):
        seg(x, 20, x, 35, thin)
    seg(150, 15, 150, 35, thick)
    seg(167, 15, 167, 35, thick)
    seg(155, 35, 155, 40, thick)
    small = 2.5
    for x, width, text in ((0, 7, "Зм."), (7, 10, "Арк."), (17, 23, "№ докум."), (40, 15, "Підпис"),
                           (55, 10, "Дата")):
        title(text, x0 + x + .6, y0 + 29, width - 1, small)
    for row, (role, name) in enumerate((("Розроб.", options.student), ("Перевір.", options.checker),
                                        ("Т.контр.", ""), ("Н.контр.", ""), ("Затв.", options.approver))):
        y = y0 + 34 + 5 * row
        title(role, x0 + .6, y, 16, small)
        if name:
            title(name, x0 + 17.6, y, 22, small)
    title("Літ.", x0 + 137, y0 + 19, 12, small)
    title("Маса", x0 + 153, y0 + 19, 13, small)
    title("Масштаб", x0 + 168, y0 + 19, 16, small)
    title(options.mass, x0 + 152, y0 + 29, 14, 3.5)
    title(options.scale, x0 + 170, y0 + 29, 14, 3.5)
    title(f"Аркуш {options.sheet_number}", x0 + 137, y0 + 39, 17, small)
    title(f"Аркушів {options.sheets}", x0 + 157, y0 + 39, 27, small)
    if options.designation:
        title(options.designation, x0 + 70, y0 + 10, 110, 5)
    title(options.title, x0 + 68, y0 + 30, 64, 5)
    if options.material:
        title(options.material, x0 + 68, y0 + 49, 64, 3.5)
    organisation = options.organization or (f"Група {options.group}" if options.group else "")
    if organisation:
        title(organisation, x0 + 137, y0 + 49, 46, 3.5)


def boxed(dimension):
    """A theoretically exact dimension (ГОСТ 2.308): its value in a rectangular frame."""
    text, x, y, size, angle = dimension.label
    width = text_width(text, size)
    if angle:
        corners = ((x - size - .6, y + .8), (x + .8, y + .8), (x + .8, y - width - .8), (x - size - .6, y - width - .8))
    else:
        corners = ((x - .8, y + .8), (x + width + .8, y + .8), (x + width + .8, y - size - .6), (x - .8, y - size - .6))
    frame = dimensions.Primitive((*corners, corners[0]), "dimension")
    return dimensions.Dimension(dimension.value, dimension.text, (*dimension.lines, frame), dimension.label,
                                dimension.outside, dimension.extra)


def position_balloons(notes, transform, drawn):
    """Position numbers (ГОСТ 2.109): a dot on the part, a leader to a shelf outside the view, the number
    on it. Shelves stand in a column right of the view, in the order of their points, 9 mm apart."""
    if not notes:
        return []
    xs, ys = [x for x, _ in drawn], [y for _, y in drawn]
    column = max(xs) + 14
    placed = []
    previous = None
    for note in sorted(notes, key=lambda n: transform(tuple(map(float, n["at"])))[1]):
        at = transform(tuple(map(float, note["at"])))
        y = at[1] if previous is None else max(at[1], previous + 9)
        previous = y
        text = str(note["number"])
        width = text_width(text, 5)
        dot = dimensions.Primitive(tuple((at[0] + .7 * cos(2 * pi * i / 12), at[1] + .7 * sin(2 * pi * i / 12))
                                         for i in range(13)), "leader", True)
        lines = (dot, dimensions.Primitive((at, (column, y)), "leader"),
                 dimensions.Primitive(((column, y), (column + width + 3, y)), "leader"))
        placed.append(dimensions.Dimension(0.0, text, lines, (text, column + 1.5, y - 1, 5.0, 0.0), False))
    return placed


def specification_table(line, title, rows, x_right, y_bottom, thick, thin):
    """A specification (ГОСТ 2.106, simplified) above the title block: position, designation, name,
    quantity, note. Returns its height."""
    widths = (10, 55, 60, 15, 45)
    height = 8 * (len(rows) + 1)
    x0, y0 = x_right - sum(widths), y_bottom - height
    line([(x0, y0), (x_right, y0), (x_right, y_bottom), (x0, y_bottom), (x0, y0)], "title", thick)
    cursor = x0
    for width in widths[:-1]:
        cursor += width
        line([(cursor, y0), (cursor, y_bottom)], "title", thin)
    for k in range(1, len(rows) + 1):
        line([(x0, y0 + 8 * k), (x_right, y0 + 8 * k)], "title", thick if k == 1 else thin)
    heads = ("Поз.", "Позначення", "Найменування", "Кільк.", "Примітка")
    for row_index, cells in enumerate([heads, *rows]):
        cursor = x0
        for width, value in zip(widths, cells):
            if value:
                title(str(value), cursor + 1.2, y0 + 8 * row_index + 5.5, width - 2, 3 if row_index else 2.8)
            cursor += width
    return height


# ГОСТ 2.106 form 1: columns Формат, Зона, Поз., Позначення, Найменування, Кільк., Примітка; a 15 mm header
# and 8 mm rows on A4 with the title block of ГОСТ 2.104 form 2 (185×40).
SPEC_COLUMNS = ((6, "Формат"), (6, "Зона"), (8, "Поз."), (70, "Позначення"), (63, "Найменування"), (10, "Кільк."),
                (22, "Примітка"))


def form_two(line, title, options, x0, y0, name):
    """ГОСТ 2.104 form 2, the first sheet of a text document: 185×40 mm. Left the changes (two rows) and the
    signatures (five rows) in columns 7, 10, 23, 15, 10; right the designation 120×15, the name 70×25, and
    literal 15, sheet 15, sheets 20 over the organisation 50×15."""
    thick, thin = options.main_width, options.thin_width

    def seg(a, b, c, d, width):
        line([(x0 + a, y0 + b), (x0 + c, y0 + d)], "title", width)

    for a, b, c, d in ((0, 0, 185, 0), (0, 0, 0, 40), (185, 0, 185, 40), (0, 40, 185, 40), (65, 0, 65, 40),
                       (65, 15, 185, 15), (135, 15, 135, 40), (135, 20, 185, 20), (135, 25, 185, 25),
                       (150, 15, 150, 25), (165, 15, 165, 25), (0, 10, 65, 10), (0, 15, 65, 15)):
        seg(a, b, c, d, thick)
    for x in (7, 17, 40, 55):
        seg(x, 0, x, 15 if x == 7 else 40, thick)
    for y in (5, 20, 25, 30, 35):
        seg(0, y, 65, y, thin)
    for x in (140, 145):
        seg(x, 20, x, 25, thin)
    small = 2.5
    for x, width, text in ((0, 7, "Зм."), (7, 10, "Арк."), (17, 23, "№ докум."), (40, 15, "Підпис"),
                           (55, 10, "Дата")):
        title(text, x0 + x + .6, y0 + 14, width - 1, small)
    for row, (role, person) in enumerate((("Розроб.", options.student), ("Перевір.", options.checker), ("", ""),
                                          ("Н.контр.", ""), ("Затв.", options.approver))):
        y = y0 + 19 + 5 * row
        if role:
            title(role, x0 + .6, y, 16, small)
        if person:
            title(person, x0 + 17.6, y, 22, small)
    title("Літ.", x0 + 139, y0 + 19, 10, small)
    title("Аркуш", x0 + 151, y0 + 19, 13, small)
    title("Аркушів", x0 + 166, y0 + 19, 18, small)
    title("1", x0 + 156, y0 + 24, 8, 3.5)
    title("1", x0 + 173, y0 + 24, 10, 3.5)
    if options.designation:
        title(options.designation, x0 + 70, y0 + 10, 110, 5)
    title(name, x0 + 68, y0 + 29, 64, 5)
    title("Специфікація", x0 + 68, y0 + 36, 64, 3.5)
    organisation = options.organization or (f"Група {options.group}" if options.group else "")
    if organisation:
        title(organisation, x0 + 137, y0 + 34, 46, 3.5)


def specification_sheet(scene, options: SheetOptions):
    """The specification of an assembly as its own document (ГОСТ 2.106 form 1) on A4 portrait.

    Sections in the standard's order: documentation (the assembly drawing, when it has a designation), details,
    standard items; each heading underlined in the name column. More rows than one sheet holds are refused:
    the continuation sheets (form 2a) are not drawn."""
    rows = scene.get("specification") or []
    if not rows:
        raise ValueError("Специфікацію креслять лише для складального креслення: у сцені немає деталей.")
    width, height = SIZES["A4"]
    sheet = Sheet(width, height, scale=1)
    left, top_edge, right, bottom = 20.0, 5.0, width - 5.0, height - 5.0

    def line(points, kind, line_width, dash=()):
        sheet.lines.append(Line(list(points), kind, line_width, dash, None, None))

    def title(value, x, y, maximum, size=3.5):
        value = "".join(c if c.isprintable() else " " for c in value)
        if text_width(value, size) > maximum:
            raise ValueError(f"Текст «{value}» задовгий для графи специфікації.")
        sheet.labels.append(Label(value, x, y, size))

    entries = []
    if options.designation:
        entries += [("heading", "Документація"),
                    ("row", (options.format, "", "", f"{options.designation} СК", "Складальне креслення", "", ""))]
    sections = (("Деталі", [r for r in rows if not r.get("standard")]),
                ("Стандартні вироби", [r for r in rows if r.get("standard")]))
    for heading, items in sections:
        if not items:
            continue
        entries.append(("heading", heading))
        for r in items:
            # A standard item has no document of its own: its ГОСТ designation is written as its name.
            standard = bool(r.get("standard"))
            name = (r["designation"] or r["name"]) if standard else r["name"]
            # The format of each detail drawing is not known here, so the column stays empty.
            entries.append(("row", ("", "", str(r["position"]),
                                    "" if standard else r["designation"], name, str(r["quantity"]), "")))
    header, row_height = 15.0, 8.0
    table_bottom = bottom - 40
    capacity = int((table_bottom - top_edge - header) // row_height)
    # A blank line before each heading but the first, as ГОСТ 2.106 lays the sections out.
    needed = len(entries) + sum(1 for k, (kind, _) in enumerate(entries) if kind == "heading" and k)
    if needed > capacity:
        raise ValueError(f"Специфікація має {needed} рядків, а перший аркуш форми 1 вміщує {capacity}; "
                         "аркуші продовження (форма 2а) рушій не креслить.")
    line([(left, top_edge), (right, top_edge), (right, bottom), (left, bottom), (left, top_edge)], "frame",
         options.main_width)
    x0 = right - 185
    cursor = x0
    for column, _ in SPEC_COLUMNS[:-1]:
        cursor += column
        line([(cursor, top_edge), (cursor, table_bottom)], "title", options.main_width)
    line([(x0, top_edge + header), (right, top_edge + header)], "title", options.main_width)
    y = top_edge + header
    while y + row_height <= table_bottom + 1e-9:
        y += row_height
        line([(x0, y), (right, y)], "title", options.thin_width)
    cursor = x0
    for column, text in SPEC_COLUMNS:
        # The narrow columns carry their heading turned along the column, as the form does.
        if column < 9:
            sheet.labels.append(Label(text, cursor + column / 2 + 1, top_edge + header - 1.5, 2.5, 90))
        else:
            size = 3.5 if column > 12 else 2.5
            title(text, cursor + (column - text_width(text, size)) / 2, top_edge + header / 2 + 1.5, column - 1, size)
        cursor += column
    y = top_edge + header
    name_left = x0 + sum(c for c, _ in SPEC_COLUMNS[:4])
    for k, (kind, value) in enumerate(entries):
        if kind == "heading" and k:
            y += row_height
        baseline = y + row_height - 2.2
        if kind == "heading":
            text_w = text_width(value, 3.5)
            middle = name_left + SPEC_COLUMNS[4][0] / 2
            title(value, middle - text_w / 2, baseline, SPEC_COLUMNS[4][0] - 2, 3.5)
            line([(middle - text_w / 2, baseline + .8), (middle + text_w / 2, baseline + .8)], "title",
                 options.thin_width)
        else:
            cursor = x0
            for (column, _), cell in zip(SPEC_COLUMNS, value):
                if cell:
                    title(str(cell), cursor + 1, baseline, column - 1.5, 3.5 if column > 9 else 2.5)
                cursor += column
        y += row_height
    form_two(line, title, options, x0, table_bottom, options.title)
    return sheet


def build_sheet(scene, options: SheetOptions):
    s = options.factor()
    if scene.get("unit", "mm") != "mm":
        raise ValueError("Аркуш потребує координат у міліметрах.")
    width, height = SIZES[options.format]
    # ГОСТ 2.305 п. 6.2: with no front view a section along the front plane stands in its place, aligned with
    # the plan under it, instead of taking the profile's cell.
    view_places = dict(VIEWS)
    if "section" in options.views and "front" not in options.views:
        view_places["section"] = Placement(VIEWS["section"].title, "", "main", "main")
    if options.orientation == "landscape":
        width, height = height, width
    sheet = Sheet(width, height, scale=s)
    task = scene.get("task", {})
    cone = task.get("kind") == "round-section" and task.get("solid") == "cone"
    section_radius = None
    if cone:
        radius, height_model = float(task["radius"]), float(task["height"])
        sheet.dimensions.update(height=height_model, diameter=2*radius)
        plane = task.get("plane")
        if plane and scene.get("result", {}).get("kind") == "circle":
            normal = plane["normal"]
            if not normal["x"] and not normal["y"] and normal["z"]:
                z = float(plane["origin"]["z"])-float(task["origin"]["z"])
                if 0 < z < height_model:
                    section_radius = radius*(1-z/height_model)
                    sheet.dimensions.update(section_height=z, section_diameter=2*section_radius)
    if scene.get("preferred_views") and "views" not in options.model_fields_set:
        options = options.model_copy(update={"views":scene["preferred_views"]})
    if len(set(options.views)) != len(options.views):
        raise ValueError("Кожну проєкцію можна вибрати один раз.")
    frames = scene.get("steps", [])
    if not frames:
        raise ValueError("Спочатку обчисліть задачу.")
    final = {view["id"]: view for view in frames[-1]["views"] if view["id"] in options.views}
    if set(final) != set(options.views):
        raise ValueError("У розв’язку відсутня одна з вибраних проєкцій.")
    helpers = options.helpers if options.helpers is not None else (
        options.profile == "construction" or scene.get("task", {}).get("kind") == "sphere-cylinder")
    by_view = {}
    points = {}
    for name, view in final.items():
        strokes = [line for line in view["strokes"] if line["role"] != "construction"]
        if helpers:
            for frame in reversed(frames):
                earlier = next((v for v in frame["views"] if v["id"] == name), None)
                auxiliary = [line for line in (earlier or {}).get("strokes", []) if line["role"] == "construction"]
                if auxiliary:
                    strokes = strokes + auxiliary
                    break
        # The letters of a section are its designation (ГОСТ 2.305), not a helper: always on the sheet.
        marks = [m for m in view["marks"] if helpers or m["role"]!="annotation" or m["label"]=="l"
                 or m.get("designation")]
        by_view[name] = strokes, marks
        points[name] = [pair(p) for line in strokes for p in line["points"]] + [pair(m["at"]) for m in marks]
        # Images drawn by notes alone (conventional joints) need room on the view like the parts; they stay out of
        # its overall sizes.
        points[name] += [(float(q[0]), float(q[1])) for n in scene.get("annotations", [])
                         if n.get("extent") and n.get("view") == name
                         for q in (n["box"] if "box" in n else (n["start"], n["end"]))]

    # Align the common x of plan/elevation and z of elevation/profile without changing scale.
    aligned = [name for name in final if view_places[name].aligned]
    free = [name for name in final if not view_places[name].aligned]
    cell = lambda name: (view_places[name].column, view_places[name].row)
    for occupied_cell in {cell(name) for name in final}:
        clash = [name for name in final if cell(name) == occupied_cell]
        if len(clash) > 1:
            raise ValueError("Проєкції " + ", ".join(VIEW_TITLES[name] for name in clash) +
                             " займають те саме місце на аркуші. Виберіть одну з них.")
    x_values = [x*s for n in aligned if view_places[n].column == "main" for x, y in points[n]]
    y_values = [x*s for n in aligned if view_places[n].column == "side" for x, y in points[n]]
    z_values = [y*s for n in aligned if view_places[n].row == "main" for x, y in points[n]]
    t_values = [y*s for n in aligned if view_places[n].row == "top" for x, y in points[n]]
    bounds = lambda values: (min(values, default=0), max(values, default=0))
    x, side, z, top = map(bounds, (x_values, y_values, z_values, t_values))
    first = scene.get("scheme") != "third-angle"
    horizontal = (["side", "main"] if first else ["main", "side"])
    vertical = (["main", "top"] if first else ["top", "main"])
    hb = {"main": x, "side": side}
    vb = {"main": z, "top": top}
    own = {name: (bounds([x*s for x, y in points[name]]), bounds([y*s for x, y in points[name]]))
           for name in free}
    active_h = {view_places[name].column for name in final}
    active_v = {view_places[name].row for name in final}
    left, top_edge, right, bottom = options.left, options.top, width-options.right, height-options.bottom
    illustration=scene.get("illustration")
    # ГОСТ 2.104 form 1 is 55 mm tall and must fit 185 mm between the frame lines.
    form1 = options.title_block == "form1"
    if form1 and right - left < 185 - 1e-9:
        raise ValueError("Основний напис форми 1 має ширину 185 мм і не вміщується в рамку цього аркуша.")
    if form1 and options.sheets < options.sheet_number:
        raise ValueError("Номер аркуша не може перевищувати кількість аркушів.")
    band_top = bottom-(55 if form1 else 26)

    def arrange(order, active, sizes, start, end, padding):
        widths = {k: max(22, sizes[k][1]-sizes[k][0])+padding for k in active}
        used = sum(widths.values()) + 5*(len(active)-1)
        if used > end-start:
            raise ValueError("Креслення не вміщується за заданого масштабу. Виберіть більший аркуш, іншу орієнтацію або менший масштаб.")
        cursor = start + (end-start-used)/2
        positions = {}
        for k in order:
            if k in active:
                positions[k] = cursor, cursor+widths[k]
                cursor += widths[k]+5
        return positions

    def span(cell, axis, band):
        """Widest claim on a cell: the shared projection band or an unaligned view's own bounds."""
        sharing = [own[name][axis] for name in free
                   if (view_places[name].column, view_places[name].row)[axis] == cell]
        return max([band, *sharing], key=lambda pair: pair[1]-pair[0])

    # Feature sizes stack beyond the overall ones; each extra row needs a dimension step on each side.
    # Sizes placed off an item itself (`local`) stay near it: they need one step of room at the view's edge, not a
    # stack of rows beyond the overall sizes.
    every_linear = [n for n in scene.get("annotations", []) if n.get("kind") == "linear"]
    linear_notes = [n for n in every_linear if not n.get("local")]
    extra = 2 * dimensions.STEP * (max((n.get("row", 0) for n in linear_notes), default=-1) + 2) \
        if linear_notes else 2 * dimensions.STEP if every_linear else 0
    # Frames, datums and roughness signs stand off the outline past the overall sizes: room on each side.
    if any(n.get("kind") in ("form_tolerance", "datum", "roughness", "leader_note", "arc_length", "spline")
           and not n.get("local") for n in scene.get("annotations", [])):
        extra = max(extra, 2 * 26)
    specification = scene.get("specification") or []
    # ГОСТ 2.106 groups the rows under section headings: details, then standard items.
    table_rows = []
    # With only details the heading would say nothing; it appears once standard items join them.
    grouped = any(row.get("standard") for row in specification)
    for row in specification:
        heading = "Стандартні вироби" if row.get("standard") else "Деталі"
        if grouped and (not table_rows or table_rows[-1][-1] != heading):
            table_rows.append(("", "", heading, "", "", heading))
        table_rows.append((row["position"], row["designation"], row["name"], row["quantity"], row["material"], heading))
    table_rows = [row[:5] for row in table_rows]
    table_height = 8 * (len(table_rows) + 1) if specification and options.specification == "on-drawing" else 0
    # Position shelves stand in a column to the right of the view: they need width, not height.
    extra_h = max(extra, 2 * 22) if any(n.get("kind") == "balloon" for n in scene.get("annotations", [])) else extra
    columns = arrange(horizontal, active_h, {k: span(k, 0, b) for k, b in hb.items()}, left+3, right-3, 21+extra_h)
    rows = arrange(vertical, active_v, {k: span(k, 1, b) for k, b in vb.items()},
                   top_edge+4+(8 if illustration else 0), band_top-3-table_height, 25+extra)

    view_id = None
    def line(points, kind, width, dash=(), circle=None):
        sheet.lines.append(Line(list(points), kind, width, dash, view_id, circle))

    def title(value, x, y, maximum, size=3):
        value = "".join(c if c.isprintable() else " " for c in value)
        if text_width(value, size) > maximum:
            raise ValueError("Текст основного напису задовгий для відведеного поля.")
        sheet.labels.append(Label(value, x, y, size))

    line([(left, top_edge),(right, top_edge),(right,bottom),(left,bottom),(left,top_edge)], "frame", options.main_width)
    if illustration:
        title("НАВЧАЛЬНА СХЕМА ЗА ПРИПУЩЕННЯМИ",left+3,top_edge+4,right-left-6,2.8)
        title("Розташування інтерпретовано за рисунком; точний варіант не підтверджено.",left+3,top_edge+7.5,right-left-6,2.4)
    stamp_width = 185. if form1 else min(111., right-left-64)
    stamp_left = right-stamp_width if options.title_position == "bottom-right" else left
    stamp_right = stamp_left+stamp_width
    if form1:
        form_one(line, title, options, stamp_left, band_top)
    else:
        line([(stamp_left,bottom),(stamp_left,band_top),(stamp_right,band_top),(stamp_right,bottom)], "title", options.main_width)
        for offset in (9, 17):
            line([(stamp_left, band_top+offset),(stamp_right,band_top+offset)], "title", options.thin_width)
        title(options.title, stamp_left+2, band_top+6, stamp_width-4, 3.5)
        title("Студент: " + options.student, stamp_left+2, band_top+14, stamp_width-4)
        title(f"{options.format}   {options.scale}   Арк. 1   Група: {options.group}", stamp_left+2, band_top+23, stamp_width-4)
    if specification and options.specification == "on-drawing":
        specification_table(line, title, table_rows, stamp_right, band_top, options.main_width, options.thin_width)
    # The control ruler goes beside the stamp, or above it when the stamp takes the whole width.
    beside = (stamp_left - left if options.title_position == "bottom-right" else right - stamp_right) >= 62
    ruler_x = (left+4 if options.title_position == "bottom-right" else stamp_right+4) if beside else stamp_left+4
    ruler_y = bottom-6 if beside else band_top-4
    line([(ruler_x,ruler_y),(ruler_x+50,ruler_y)], "calibration", .3)
    for offset in range(0, 51, 10):
        line([(ruler_x+offset,ruler_y-1.4),(ruler_x+offset,ruler_y+1.4)], "calibration", .25)
    title("Контроль: 50 мм", ruler_x, ruler_y-3, 54, 2.7)
    title("Друк 100%", ruler_x, ruler_y-8, 54, 2.7)

    def mapping(name):
        place = view_places[name]
        a, b = columns[place.column]
        c, d = rows[place.row]
        horizontal_bounds, vertical_bounds = own.get(name, (hb[place.column], vb[place.row]))
        origin_x = (a+b-sum(horizontal_bounds))/2
        origin_y = (c+d-sum(vertical_bounds))/2
        return (a,c,b,d), lambda p: (origin_x+p[0]*s, origin_y+p[1]*s)

    mapped_marks = {}
    occupied_by_view = {}
    circles = {}
    # Every exact circle of each view, on paper: a diameter's text keeps clear of the model's own circles too.
    model_circles = {}
    for name,(strokes, marks) in by_view.items():
        view_id = name
        panel, transform = mapping(name)
        title(VIEW_TITLES[name], panel[0]+2, panel[1]+4, panel[2]-panel[0]-4, 2.8)
        obstacles = []
        mapped_marks[name] = {m["label"]: transform(pair(m["at"])) for m in marks}
        for stroke in sorted(strokes, key=lambda item: not item.get("hidden", False)):
            path = [transform(pair(p)) for p in stroke["points"]]
            if stroke["closed"] and path:
                path.append(path[0])
            if len(path) < 2:
                continue
            kind = "hidden" if stroke.get("hidden") else stroke["role"]
            dash = ((2.8,1.1) if options.hidden_pattern=="short" else (4,1.5)) if kind=="hidden" else (
                (5,1.2,1,1.2) if kind=="center" else ())
            thickness = options.main_width if kind in ("given","result") else options.thin_width
            if kind not in {"given","result","hidden","plane","center","construction","hatch"}:
                raise ValueError("Невідомий тип лінії креслення.")
            circle = None
            if task.get("kind")=="cad" and stroke.get("circle"):
                spec = stroke["circle"]
                center=transform(pair(spec))
                r=float(spec["radius"])*s
                if 0<r<max(width,height) and all(abs(hypot(x-center[0],y-center[1])-r)<1e-6 for x,y in path):
                    circle=(*center,r)
            if cone and name == "top" and stroke["closed"] and kind in ("given","result"):
                r = radius if kind == "given" else section_radius
                if r is not None and len(path)>10:
                    center = tuple(sum(p[i] for p in path[:-1])/(len(path)-1) for i in (0,1))
                    if all(abs(hypot(x-center[0],y-center[1])-r*s)<1e-6 for x,y in path):
                        circle = (*center,r*s)
            if cone and name != "top" and kind == "result" and section_radius is not None and len(path)>2:
                center_x = (max(p[0] for p in path)+min(p[0] for p in path))/2
                y = path[0][1]
                path = [(center_x-section_radius*s,y),(center_x+section_radius*s,y)]
            line(path, kind, thickness, dash, circle)
            if circle:
                model_circles.setdefault(name, []).append(((circle[0], circle[1]), circle[2]))
            # The outer circle the engine proved exactly is the one worth dimensioning.
            if circle and (name not in circles or circle[2] > circles[name][1]):
                circles[name] = ((circle[0], circle[1]), circle[2], 2*circle[2]/s)
            if kind != "construction":
                obstacles.extend(zip(path, path[1:]))
        occupied = [(panel[0],panel[1],panel[2],panel[1]+6), (panel[0],panel[3]-6,panel[2],panel[3])]
        occupied_by_view[name] = occupied
        grouped = {}
        for mark in marks:
            pos = mapped_marks[name][mark["label"]]
            grouped.setdefault(tuple(round(value, 5) for value in pos), []).append(mark)
        for pos, group in grouped.items():
            if not helpers and all(m["role"] == "construction" for m in group):
                continue
            names = list(dict.fromkeys(short_label(m["label"], name) if options.label_style == "projection" and m["role"]!="annotation"
                                       else m.get("text", m["label"])[:24] for m in group))
            text = "=".join(names)
            label, target = place_label(text, pos, panel, occupied, obstacles)
            if label is None and len(names) > 1:
                label, target = place_label(names[0], pos, panel, occupied, obstacles)
                if label is not None:
                    sheet.omitted += len(names)-1
            if label is None:
                sheet.omitted += len(names)
            else:
                sheet.labels.append(label)
                if target:
                    line([pos,target], "leader", options.thin_width)
            line([(pos[0]-.42,pos[1]),(pos[0]+.42,pos[1])], "mark", options.thin_width)
            line([(pos[0],pos[1]-.42),(pos[0],pos[1]+.42)], "mark", options.thin_width)
        # A section designation is drawn thick but is no part of the object: it never enters the overall sizes.
        model_points = [pair(p) for stroke in strokes if stroke["role"] in ("given","result")
                        and not stroke.get("designation") for p in stroke["points"]] + [pair(m["at"]) for m in marks if m["role"] in ("given","result")]
        # A circle sampled to 0.025 mm misses its extremes by up to that: the exact ones come from its centre.
        for stroke in strokes:
            if stroke.get("circle") and stroke["role"] in ("given", "result"):
                centre, r = pair(stroke["circle"]), float(stroke["circle"]["radius"])
                model_points += [(centre[0] + dx, centre[1] + dy) for dx, dy in ((r, 0), (-r, 0), (0, r), (0, -r))]
        # A standard item drawn alone carries its table sizes; its box (a hexagon's corners) is not one of them.
        item_drawing = any(n.get("item") for n in scene.get("annotations", []))
        if options.dimensions and model_points and not item_drawing:
            drawn = [transform(point) for point in model_points]
            # A circle the model itself dimensions is not given a second, automatic diameter.
            own_circles = any(n.get("view") == name and n.get("kind") in ("diameter", "thread", "spline")
                              for n in scene.get("annotations", []))
            for dimension in overall(model_points, drawn, panel, sheet, s,
                                     None if own_circles else circles.get(name)):
                for shape in dimension.lines:
                    sheet.lines.append(Line([*shape.points], shape.kind,
                                            options.thin_width, (), name, None, shape.fill))
                text, x, y, size, angle = dimension.label
                sheet.labels.append(Label(text, x, y, size, angle))
        notes = [note for note in scene.get("annotations", []) if note.get("view") == name]
        if notes and model_points:
            drawn = [transform(point) for point in model_points]
            placed = feature_notes(notes, transform, drawn, panel, sheet, model_circles.get(name, ()))
            balloons = [note for dimension, note in placed if dimension is None]
            placed = [(dimension, hidden) for dimension, hidden in placed if dimension is not None]
            placed += [(dimension, False) for dimension in position_balloons(balloons, transform, drawn)]
            for dimension, hidden in placed:
                for shape in dimension.lines:
                    dash = ((2.8, 1.1) if options.hidden_pattern == "short" else (4, 1.5)) if hidden else (
                        (5, 1.2, 1, 1.2) if shape.kind == "center" else ())
                    # The end of a thread is a solid main line (ГОСТ 2.311); every other note line is thin.
                    width = options.main_width if shape.kind == "thread_end" else options.thin_width
                    sheet.lines.append(Line([*shape.points], shape.kind, width, dash, name, None,
                                            shape.fill))
                if dimension.label:
                    text, x, y, size, angle = dimension.label
                    sheet.labels.append(Label(text, x, y, size, angle))
                for text, x, y, size, angle in dimension.extra:
                    sheet.labels.append(Label(text, x, y, size, angle))
    view_id = None
    if scene.get("rest_roughness"):
        # ГОСТ 2.309: the roughness of all other surfaces goes in the top right corner, followed by
        # the sign in brackets meaning "the rest".
        text = f"{scene['rest_roughness']} (√)"
        width_text = text_width(text, 3.5)
        x0, y0 = right - width_text - 14, top_edge + 12
        h = 3.5
        tip = (x0, y0)
        short, tall = (x0 - h * 0.577, y0 - h), (x0 + 2 * h * 0.577, y0 - 2 * h)
        line([short, tip, tall], "roughness", options.thin_width)
        line([tall, (tall[0] + width_text + 1, tall[1])], "roughness", options.thin_width)
        sheet.labels.append(Label(text, tall[0] + .5, tall[1] - 1, 3.5))
    if helpers and "front" in mapped_marks:
        for name, coordinate in (("top",0),("right",1)):
            for key, p in mapped_marks.get(name, {}).items():
                if any(m["label"]==key and m["role"]=="annotation" for m in by_view[name][1]):
                    continue
                a = mapped_marks["front"].get(key)
                if a and abs(a[coordinate]-p[coordinate]) < 1e-5:
                    if not any(segment_hits(a,p,box) for boxes in occupied_by_view.values() for box in boxes[2:]):
                        line([a,p], "guide", options.thin_width)
    # The same immutable sheet primitives drive the vector export and hand transfer.
    sheet.steps = [
        {"title": "Рамка й основний напис", "tool": "Лінійка, косинець", "kinds": ["frame","title","calibration"],
         "check": "Звірте поля від країв аркуша, прямі кути рамки й контрольний відрізок 50 мм."},
        {"title": "Контури та осі", "tool": "Лінійка, косинець, циркуль або лекало", "kinds": ["given","center"],
         "check": "Звірте крайні точки з координатами. Для кола перевірте сталий радіус циркулем."},
        {"title": "Перенесення та опорні точки", "tool": "Косинець і твердий олівець", "kinds": ["construction","guide","mark","leader"],
         "check": "Звірте однаковий горизонтальний відступ у фронтальному вигляді й вигляді зверху, а висоту — у фронтальному й профільному."},
        {"title": "Перетини та розміри", "tool": "Лекало, лінійка, олівець", "kinds": ["result","hidden","plane","dimension","extension","arrow","hatch","thread","thread_end","roughness","tolerance"],
         "check": "Проведіть криву лекалом через опорні точки. Невидимі ділянки виконайте штрихами. Звірте габарит з урахуванням масштабу."},
    ]
    return sheet


def svg(sheet):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{sheet.width}mm" height="{sheet.height}mm" viewBox="0 0 {sheet.width} {sheet.height}">',
             '<rect width="100%" height="100%" fill="white"/>']
    for i,line in enumerate(sheet.lines):
        path = " ".join(f"{x:.6f},{y:.6f}" for x,y in line.points)
        dash = f' stroke-dasharray="{",".join(map(str,line.dash))}"' if line.dash else ""
        paint = 'fill="#111" stroke="none"' if line.fill else f'stroke="#111" stroke-width="{line.width}" fill="none"'
        attrs = f'data-line="{i}" data-kind="{line.kind}" {paint}{dash}'
        if line.circle:
            x,y,r = line.circle
            parts.append(f'<circle cx="{x:.6f}" cy="{y:.6f}" r="{r:.6f}" {attrs}/>')
        elif line.fill:
            parts.append(f'<polygon points="{path}" {attrs}/>')
        else:
            parts.append(f'<polyline points="{path}" {attrs}/>')
    for label in sheet.labels:
        turn = f' transform="rotate({-label.angle:.4f} {label.x:.6f} {label.y:.6f})"' if label.angle else ""
        parts.append(f'<text x="{label.x:.6f}" y="{label.y:.6f}" font-size="{label.size}"{turn}'
                     f' font-family="Segoe UI, DejaVu Sans, sans-serif">{escape(label.text)}</text>')
    return "".join(parts) + "</svg>"


def _draw_label(canvas, text, size):
    """Text at the origin. The diameter sign is drawn as a circle with a slash (ГОСТ 2.307), not taken from the
    font: Segoe UI has no U+2300 and printed it as a box. It keeps the advance the font measured for it, so the
    layout computed with text_width still holds."""
    x = 0.0
    for index, piece in enumerate(text.split(dimensions.SIGN)):
        if index:
            advance = pdfmetrics.stringWidth(dimensions.SIGN, font(), size)
            radius = 0.3 * size
            centre = (x + advance / 2, 0.36 * size)
            canvas.saveState()
            canvas.setLineWidth(0.06 * size)
            canvas.setDash([])
            canvas.circle(centre[0], centre[1], radius)
            canvas.line(centre[0] - 0.45 * size * 0.6, centre[1] - 0.45 * size,
                        centre[0] + 0.45 * size * 0.6, centre[1] + 0.45 * size)
            canvas.restoreState()
            x += advance
        if piece:
            canvas.drawString(x, 0, piece)
            x += pdfmetrics.stringWidth(piece, font(), size)


def pdf(sheet):
    output = BytesIO()
    canvas = Canvas(output, pagesize=(sheet.width*MM, sheet.height*MM), pageCompression=1)
    canvas.setViewerPreference("PrintScaling", "None")
    for line in sheet.lines:
        canvas.setLineWidth(line.width*MM)
        canvas.setDash([length*MM for length in line.dash])
        if line.circle:
            x,y,r = line.circle
            canvas.circle(x*MM,(sheet.height-y)*MM,r*MM)
            continue
        path = canvas.beginPath()
        x,y = line.points[0]
        path.moveTo(x*MM,(sheet.height-y)*MM)
        for x,y in line.points[1:]:
            path.lineTo(x*MM,(sheet.height-y)*MM)
        if line.fill:
            path.close()
            canvas.drawPath(path, stroke=0, fill=1)
        else:
            canvas.drawPath(path)
    for label in sheet.labels:
        canvas.setFont(font(), label.size*MM)
        canvas.saveState()
        canvas.translate(label.x*MM,(sheet.height-label.y)*MM)
        if label.angle:
            canvas.rotate(label.angle)
        _draw_label(canvas, label.text, label.size*MM)
        canvas.restoreState()
    canvas.showPage()
    canvas.save()
    return output.getvalue()


def manual(sheet):
    result, previous = [], None
    ordered = sorted(enumerate(sheet.lines), key=lambda item: item[1].kind != "center")
    for step in sheet.steps:
        operations = []
        for index,line in ordered:
            if line.kind not in step["kinds"]:
                continue
            points = line.points
            paths = [points] if line.circle or len(points)>8 else list(map(list,zip(points,points[1:])))
            for j,path in enumerate(paths):
                a,b = path[0],path[-1]
                dx,dy = b[0]-a[0],b[1]-a[1]
                length = 2*pi*line.circle[2] if line.circle else sum(hypot(x[0]-y[0],x[1]-y[1]) for x,y in zip(path,path[1:]))
                if length<1e-7:
                    continue
                op_id = f"{index}.{j}"
                if line.circle:
                    x,y,r = line.circle
                    tool = "Циркуль"
                    instruction = f"Позначте центр ({x:.3f}; {y:.3f}) мм. Розкрийте циркуль на {r:.3f} мм і проведіть повне коло."
                elif len(path)==2:
                    tool = "Косинець" if min(abs(dx),abs(dy))<1e-7 else "Лінійка"
                    offsets = [f"{abs(d):.3f} мм {direction}" for d,direction in
                               ((dx,"вправо" if dx>0 else "вліво"),(dy,"вниз" if dy>0 else "вгору")) if abs(d)>1e-7]
                    instruction = (f"Позначте початок ({a[0]:.3f}; {a[1]:.3f}) мм. "
                                   f"Від нього відкладіть {' і '.join(offsets)}. З’єднайте ці точки.")
                    if line.kind=="guide":
                        instruction += " Це лінія зв’язку: не обводьте її основною лінією."
                    if line.dash:
                        instruction += " Рисуйте зі штрихами й проміжками " + "/".join(map(str,line.dash)) + " мм."
                else:
                    tool = "Лекало"
                    instruction = "Відкладіть наведені опорні точки в указаному порядку. Сумістіть лекало з кількома сусідніми точками та проведіть плавну ділянку."
                operations.append({"id":op_id,"after":previous,"line_id":index,"kind":line.kind,
                    "view":VIEW_TITLES.get(line.view,"Аркуш / між виглядами"),
                    "start":a,"end":b,"points":path,"vertices":len(path),"circle":line.circle,"width":line.width,
                    "length":round(length,6),"approximate":len(path)>2 and not line.circle,
                    "model_length":round(length/sheet.scale,6) if line.view and line.kind in ("given","result","hidden") else None,
                    "angle":round(degrees(atan2(-dy,dx))%360,6) if len(path)==2 else None,
                    "tool":tool,"instruction":instruction})
                previous = op_id
        result.append({**step,"lines":operations})
    return result


# --- DXF ------------------------------------------------------------------------------------------
# AutoCAD R12 ASCII: the oldest DXF every CAD still reads. Coordinates are sheet millimetres with
# y up, so the drawing keeps its print scale. Each line kind is a layer with a ГОСТ 2.303 line type,
# and text is in code page 1251, declared in the header, so Cyrillic is stored as is. A character
# outside it, such as a subscript digit, is written as \U+XXXX. Encode the result with DXF_ENCODING.
DXF_ENCODING = "cp1251"
DXF_LAYERS = {
    "given": ("CONTINUOUS", 7), "result": ("CONTINUOUS", 1), "hidden": ("DASHED", 8),
    "center": ("CENTER", 5), "construction": ("CONTINUOUS", 9), "plane": ("CONTINUOUS", 3),
    "hatch": ("CONTINUOUS", 8), "frame": ("CONTINUOUS", 7), "dimension": ("CONTINUOUS", 4),
    "thread": ("CONTINUOUS", 8), "roughness": ("CONTINUOUS", 4), "leader": ("CONTINUOUS", 4),
    "tolerance": ("CONTINUOUS", 4), "thread_end": ("CONTINUOUS", 7),
}
DXF_LINETYPES = {"CONTINUOUS": ("Solid line", []), "DASHED": ("Dashed __ __", [3.0, -1.5]),
                 "CENTER": ("Center ____ _ ____", [12.0, -2.0, 1.0, -2.0])}


# Readers decode \U+XXXX in R12 text unevenly, so the common drawing symbols get plain equivalents:
# subscript digits become digits (A₂ → A2), primes become apostrophes, ⌀ the AutoCAD code %%c.
DXF_PLAIN = {**{chr(0x2080 + d): str(d) for d in range(10)}, "′": "'", "″": "''", "Π": "П", "⌀": "%%c"}


def dxf_text(text):
    text = "".join(DXF_PLAIN.get(char, char) for char in text)

    def kept(char):
        try:
            char.encode(DXF_ENCODING)
        except UnicodeEncodeError:
            return False
        return ord(char) >= 32
    return "".join(char if kept(char) else f"\\U+{ord(char):04X}" for char in text)


def dxf_layer(kind):
    return kind.upper().replace(" ", "_") if kind else "0"


def dxf(sheet):
    out = []

    def put(code, value):
        out.append(f"{code}\n{value}")

    def number(value):
        return f"{value:.6f}"

    kinds = sorted({line.kind for line in sheet.lines} | {"text"})
    put(0, "SECTION"); put(2, "HEADER")
    put(9, "$ACADVER"); put(1, "AC1009")
    put(9, "$DWGCODEPAGE"); put(3, "ANSI_1251")
    put(9, "$EXTMIN"); put(10, number(0)); put(20, number(0))
    put(9, "$EXTMAX"); put(10, number(sheet.width)); put(20, number(sheet.height))
    put(0, "ENDSEC")
    put(0, "SECTION"); put(2, "TABLES")
    put(0, "TABLE"); put(2, "LTYPE"); put(70, len(DXF_LINETYPES))
    for name, (description, pattern) in DXF_LINETYPES.items():
        put(0, "LTYPE"); put(2, name); put(70, 0); put(3, description); put(72, 65)
        put(73, len(pattern)); put(40, number(sum(abs(v) for v in pattern)))
        for element in pattern:
            put(49, number(element))
    put(0, "ENDTAB")
    put(0, "TABLE"); put(2, "LAYER"); put(70, len(kinds))
    for kind in kinds:
        linetype, colour = DXF_LAYERS.get(kind, ("CONTINUOUS", 7))
        put(0, "LAYER"); put(2, dxf_layer(kind)); put(70, 0); put(62, colour); put(6, linetype)
    put(0, "ENDTAB")
    put(0, "ENDSEC")
    put(0, "SECTION"); put(2, "ENTITIES")
    for line in sheet.lines:
        layer = dxf_layer(line.kind)
        if line.circle:
            x, y, r = line.circle
            put(0, "CIRCLE"); put(8, layer); put(10, number(x)); put(20, number(sheet.height - y)); put(40, number(r))
            continue
        points = [(x, sheet.height - y) for x, y in line.points]
        if line.fill and 3 <= len(points) <= 4:
            # SOLID orders its corners as a zigzag: 1, 2, 4, 3.
            corners = points + [points[-1]] * (4 - len(points))
            put(0, "SOLID"); put(8, layer)
            for code, (x, y) in zip((10, 11, 12, 13), (corners[0], corners[1], corners[3], corners[2])):
                put(code, number(x)); put(code + 10, number(y))
            continue
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            put(0, "LINE"); put(8, layer)
            put(10, number(x0)); put(20, number(y0)); put(11, number(x1)); put(21, number(y1))
    for label in sheet.labels:
        put(0, "TEXT"); put(8, "TEXT"); put(10, number(label.x)); put(20, number(sheet.height - label.y))
        put(40, number(label.size)); put(1, dxf_text(label.text))
        if label.angle:
            put(50, number(label.angle))
    put(0, "ENDSEC")
    put(0, "EOF")
    return "\n".join(out) + "\n"
