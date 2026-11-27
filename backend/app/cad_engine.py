"""Declarative millimetre CAD graph. Model topology stays in OpenCascade."""
import re
from base64 import b64encode
from io import BytesIO
from math import acos, ceil, cos, degrees, hypot, inf, pi, sin
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .geometry_tasks import XYZ
from .hatching import hatch_region

Number = Annotated[float, Field(ge=-1000, le=1000, allow_inf_nan=False)]
Size = Annotated[float, Field(ge=.01, le=1000, allow_inf_nan=False)]
Name = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,31}$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Polygon(Strict):
    kind: Literal["polygon"]
    vertices: Annotated[list[tuple[Number, Number]], Field(min_length=3, max_length=48)]


class Circle(Strict):
    kind: Literal["circle"]
    center: tuple[Number, Number]
    radius: Size


class Extrude(Strict):
    id: Name
    op: Literal["extrude"]
    profile: Annotated[Polygon | Circle, Field(discriminator="kind")]
    z: Number = Field(description="Start of the extrusion along its axis (a z, or an x or y for those axes).")
    height: Size
    axis: Literal["x", "y", "z"] = Field(default="z", description="Direction of the extrusion: z — profile in (x, y); "
                                                                  "x — profile in (y, z); y — profile in (x, z).")


class Revolve(Strict):
    id: Name
    op: Literal["revolve"]
    profile: Polygon
    center: tuple[Number, Number]


class Boolean(Strict):
    id: Name
    op: Literal["union", "cut", "intersection"]
    left: Name
    right: Name


class Finish(Strict):
    id: Name
    op: Literal["fillet", "chamfer"]
    source: Name
    edge_near: XYZ
    size: Size
    size2: Size | None = Field(default=None, description="chamfer only: the second leg of an unequal chamfer.")


class Fastener(Strict):
    """A standard fastener from the ГОСТ tables: hexagon bolt, socket head screw, stud, hexagon nut, washer."""
    id: Name
    op: Literal["fastener"]
    kind: Literal["bolt", "screw", "cheese_screw", "countersunk_screw", "stud", "nut", "slotted_nut", "low_slotted_nut",
                  "castle_nut", "washer", "spring_washer"]
    size: Annotated[int, Field(description="Nominal thread diameter, mm: bolt 6–48, screw 3–36, stud, nut, washer 3–48, "
                                           "spring_washer (ГОСТ 6402-70) 2–48, slotted_nut (ГОСТ 5918-73) 4–39, "
                                           "low_slotted_nut (ГОСТ 5919-73 version 1) 6–48, castle_nut (ГОСТ 5919-73 "
                                           "version 2, low, round crown) 12–48, cheese_screw (ГОСТ 1491-80, slotted "
                                           "cheese head) and countersunk_screw (ГОСТ 17475-80, slotted 90° head) "
                                           "2–20 (the sizes of the ГОСТ tables).")]
    chamfered: bool = Field(default=False, description="Draw chamfers: c = P × 45° at rod ends, 30° from ⌀0,95S on "
                                                       "the hexagons — the relations of coursework drawings.")
    extended_thread: bool = Field(default=False, description="cheese_screw / countersunk_screw: the extended thread "
                                                             "length b of the standard instead of the normal one.")
    proportions: Literal["gost", "course", "relative"] = Field(
        default="gost", description="Bolt, stud, nut, washer: sizes from the current ГОСТ tables (gost), from the "
                                    "coursework guide's tables М16–М24 (course: nut М16 13, not 14,8), or its "
                                    "relations of d for simplified joints (relative: 0,7d, 0,8d, 0,15d, 2,2d, 2d). "
                                    "Ask the user which — never pick it for them.")
    series: Literal["normal", "light", "heavy", "extra_heavy"] = Field(
        default="normal", description="spring_washer only: type Н (normal), Л (light), Т (heavy), ОТ (extra_heavy).")
    length: Size | None = Field(default=None, description="Bolt, screw, stud: length from the standard series "
                                                          "(a stud's without its screwed-in end).")
    base: XYZ = Field(description="Centre of the bearing face (under the head; for a stud the face of the part it "
                                  "is screwed into; for a countersunk screw the flat top of its head, flush with the "
                                  "part, l counted from it), on the axis.")
    up: bool = Field(default=True, description="The fastener extends along +z from base (a bolt's head below it).")
    pitch: float | None = Field(default=None, description="Thread pitch, mm: omitted for the coarse one; the fine "
                                                          "pitch of the standard is written in the designation.")
    screwed: Literal[1, 1.25, 1.6, 2, 2.5] = Field(default=1, description="Stud: the screwed end in diameters — 1 "
                                                                           "(ГОСТ 22032, steel), 1.25 (22034, cast "
                                                                           "iron), 1.6 (22036), 2 (22038), 2.5 (22040).")
    simplified: bool = Field(default=False, description="Simplified representation of ГОСТ 2.315-68 for assembly "
                                                        "drawings: thread over the whole shank, no thread end line. "
                                                        "Clearances between shank and hole stay as modelled.")
    axis: Literal["x", "y", "z"] = Field(default="z", description="The axis the item lies along; `up` then means "
                                                                  "+axis. Built along z and turned about `base`.")


class Bearing(Strict):
    """A single-row radial ball bearing, ГОСТ 8338-75 (light series 200–230, medium 300–330), axis along z."""
    id: Name
    op: Literal["bearing"]
    number: Annotated[int, Field(description="Designation of the basic type: 205, 310 … (light 200–230, medium "
                                             "300–330, bores 10–150 mm).")]
    base: XYZ = Field(description="Centre of one face of the bearing, on the axis.")
    up: bool = Field(default=True, description="The bearing extends along +axis from base.")
    axis: Literal["x", "y", "z"] = Field(default="z", description="The axis the item lies along; `up` then means "
                                                                  "+axis. Built along z and turned about `base`.")


class Pin(Strict):
    """A cylindrical pin ГОСТ 3128-70 or a cotter pin ГОСТ 397-79, from the tables of the standards."""
    id: Name
    op: Literal["pin"]
    kind: Literal["pin", "cotter"]
    size: Annotated[float, Field(description="pin: diameter d 0,6–50 (no 1,5/1,6, 30/32); cotter: nominal diameter d0 "
                                             "= the hole, 0,6–20 (0,6 0,8 1 1,2 1,6 2 2,5 3,2 4 5 6,3 8 10 13 16 20).")]
    length: Size = Field(description="Length l from the series of the standard for that size.")
    base: XYZ = Field(description="pin: centre of one end face; cotter: the point on its axis where the eye bears on "
                                  "the part (the eye lies on the other side), on the axis.")
    up: bool = Field(default=True, description="The pin, or the cotter's legs, extend along +axis from base.")
    execution: Literal[1, 2, 3] = Field(default=1, description="pin only: version 1 (accuracy A), 2 (B), 3 (C) — "
                                                               "the designation only; end chamfers are not modelled.")
    axis: Literal["x", "y", "z"] = Field(default="z", description="The axis the item lies along; `up` then means "
                                                                  "+axis. Built along z and turned about `base`.")


# Items taken from a library of standards: named by their designation, standard by default, left out when asking
# whether a cylinder of a designed part is a hole.
LIBRARY = (Fastener, Bearing, Pin)


def _in_assembly(spec, name: str) -> bool:
    """Whether a feature is a listed part of an assembly — where ГОСТ 2.315 draws a slot as one line — rather than
    an item drawn alone or a constructive image beside the joints."""
    return any(p.feature == name and p.listed for p in spec.parts)


def turned(axis: str, base, point):
    """A point of an item built along z, turned about `base` so that +z becomes +axis (a rigid rotation)."""
    bx, by, bz = base
    x, y, z = point[0] - bx, point[1] - by, point[2] - bz
    if axis == "x":
        x, z = z, -x
    elif axis == "y":
        y, z = z, -y
    return (x + bx, y + by, z + bz)


def turned_shape(cq, axis: str, base, shape):
    if axis == "z":
        return shape
    start = cq.Vector(*base)
    pivot = (0, 1, 0) if axis == "x" else (1, 0, 0)
    return shape.rotate(start, start + cq.Vector(*pivot), 90 if axis == "x" else -90)
Feature = Annotated[Extrude | Revolve | Boolean | Finish | Fastener | Bearing | Pin, Field(discriminator="op")]


# --- Annotations: feature sizes, tolerances, threads, roughness ---------------------------------------
# Every value comes from the spec and is confirmed on the built B-rep: a dimensioned hole must exist
# as a cylindrical face of that radius on that axis, a roughness mark must sit on a face. The sheet only
# places what arrives here; it never measures. Coordinates are those of the view strokes:
# top (−X, Y), front (−X, −Z), right (−Y, −Z).
VIEW_OF = {"top": lambda p: (-p[0], p[1]), "front": lambda p: (-p[0], -p[2]), "right": lambda p: (-p[1], -p[2])}


class DiameterNote(Strict):
    kind: Literal["diameter"]
    feature: Name = Field(description="An extrude with a circle profile: a hole (cut) or a boss.")
    tolerance: str | None = Field(default=None, description="Tolerance field such as H7, h6, js9.")
    upper: float | None = Field(default=None, description="Upper deviation, mm, instead of a field.")
    lower: float | None = Field(default=None, description="Lower deviation, mm.")
    fit: str | None = Field(default=None, pattern=r"^[A-Z]{1,2}\d{1,2}/[a-z]{1,2}\d{1,2}$",
                            description="A fit such as H7/f7 on an assembly: the cylinder must be a face of two parts.")


class PositionNote(Strict):
    kind: Literal["position"]
    features: Annotated[list[Name], Field(min_length=1, max_length=8)]
    axis: Literal["x", "y"]
    base: Literal["min", "max"] = Field(default="min", description="The part's edge the sizes start from.")
    chain: bool = Field(default=False, description="Chain (each from the previous) instead of from the base.")
    exact: bool = Field(default=False, description="Theoretically exact dimensions (boxed), as position tolerances "
                                                   "of these features refer to them.")


class HeightNote(Strict):
    """The axial extent of a circle extrude's cylinder (a hole's depth, a boss's height) or of a polygon extrude's
    side walls (a pocket's depth, a step's height), read on the built part."""
    kind: Literal["height"]
    feature: Name


class CompleteNote(Strict):
    """Dimension the whole part: every extrude that survives on it gets its size, its position from the base edges
    and its height, each checked on the model like the notes it expands to. The blank (the extrude whose profile
    spans the part) is left to the overall dimensions. A feature that cannot be fixed this way — a polygon without a
    side parallel to an axis — is refused by name, not passed silently."""
    kind: Literal["complete"]
    base: Literal["min", "max"] = "min"


class ThreadNote(Strict):
    kind: Literal["thread"]
    feature: Name
    nominal: Size
    pitch: Size | None = None
    left: bool = False
    depth: Size | None = Field(default=None, description="A blind tapped hole: the threaded length from its open "
                                                         "end, shorter than the drilled one (ГОСТ 10549 undercut).")


class RoughnessNote(Strict):
    kind: Literal["roughness"]
    ra: Size
    at: XYZ = Field(description="A point on the face, mm.")
    view: Literal["front", "top", "right"] = "front"


class EdgeNote(Strict):
    """Length of one side of an extruded polygon profile, dimensioned along the side (slots, steps)."""
    kind: Literal["edge"]
    feature: Name
    edge: Annotated[int, Field(ge=0, le=47, description="Side from vertex `edge` to the next one, 0-based.")]


class AngleNote(Strict):
    """The interior angle of an extruded polygon profile at one vertex."""
    kind: Literal["angle"]
    feature: Name
    vertex: Annotated[int, Field(ge=0, le=47)]


FORM = ("straightness", "flatness", "roundness", "cylindricity")
RELATED = ("parallelism", "perpendicularity", "angularity", "position", "concentricity", "symmetry", "runout")
PLANAR = ("flatness", "parallelism", "perpendicularity", "angularity", "symmetry")
ROUND = ("roundness", "cylindricity", "concentricity", "runout", "position")


class FormToleranceNote(Strict):
    """A form or position tolerance (ГОСТ 2.308) of the face through `at`."""
    kind: Literal["form-tolerance"]
    characteristic: Literal["straightness", "flatness", "roundness", "cylindricity", "parallelism",
                            "perpendicularity", "angularity", "position", "concentricity", "symmetry", "runout"]
    value: Annotated[float, Field(gt=0, le=10, description="Tolerance, mm.")]
    at: XYZ
    view: Literal["front", "top", "right"] = "front"
    datum: Annotated[str, Field(pattern=r"^[A-Z]$")] | None = None
    datums: Annotated[list[Annotated[str, Field(pattern=r"^[A-Z]$")]], Field(max_length=3)] = Field(
        default_factory=list, description="A datum system, primary first (A, B, C); instead of datum.")
    modifier: Literal["M", "L", "P"] | None = Field(
        default=None, description="Ⓜ maximum or Ⓛ least material condition, or Ⓟ projected tolerance zone (then "
                                  "`projected` is its length): only for a hole or shaft, only for orientation and "
                                  "location tolerances.")
    projected: Size | None = Field(default=None, description="Length of the projected tolerance zone, mm (with P).")
    common: Annotated[list[XYZ], Field(max_length=4)] = Field(
        default_factory=list, description="Further faces sharing one common zone with the face at `at` (CZ): each a "
                                          "point on its face, of the same kind of surface.")


class DatumNote(Strict):
    """A datum feature: the face through `at`, labelled with a capital letter."""
    kind: Literal["datum"]
    label: Annotated[str, Field(pattern=r"^[A-Z]$")]
    at: XYZ
    view: Literal["front", "top", "right"] = "front"


class KeywayNote(Strict):
    """A keyway for a parallel key (ГОСТ 23360-78) on a shaft: `shaft` is the circle extrude of the shaft,
    `slot` the rectangular extrude cut out of it. Width and depth are checked against the table for the
    shaft's diameter; the sizes b and d − t1 are put on the view along the shaft's axis. With `hub` the circle is
    the bore of a hub and the slot goes outwards from it: depth t2, the size d + t2."""
    kind: Literal["keyway"]
    shaft: Name
    slot: Name
    hub: bool = Field(default=False, description="The keyway of the hub: `shaft` is the bore, checked against t2.")


class SplineNote(Strict):
    """A straight-sided spline shaft (ГОСТ 1139-80) drawn by convention (ГОСТ 2.409): `shaft` is the circle
    extrude of the outer diameter D; the teeth are not modelled. z × d × D must be a row of the standard, b comes
    from it. Along the axis: the thin circle d and the designation; on the front view the thin lines of d over
    the toothed length and its thin boundary. `low`/`high` bound that length, by default the whole shaft."""
    kind: Literal["spline"]
    shaft: Name
    teeth: Annotated[int, Field(ge=6, le=20)]
    inner: Size
    centering: Literal["d", "D", "b"] = "d"
    fields: dict[Literal["d", "D", "b"], Annotated[str, Field(pattern=r"^[a-z]{1,2}\d{1,2}$")]] | None = Field(
        default=None, description="Shaft tolerance fields of d, D and b, as f7, a11, f9: all three or none.")
    low: float | None = None
    high: float | None = None


class InvoluteSplineNote(Strict):
    """An involute spline shaft (ГОСТ 6033-80) drawn by convention (ГОСТ 2.409): `shaft` is the circle extrude of
    the nominal diameter D; the teeth are not modelled. Along the axis: the dash-dotted pitch circle d = mz, the
    thin root circle and the designation; on the front view the pitch and root lines over the toothed length.
    `centering` is by the flanks (field such as 9g) or by D (an ISO 286 shaft field such as g6)."""
    kind: Literal["involute-spline"]
    shaft: Name
    module: Annotated[float, Field(gt=0)]
    teeth: Annotated[int, Field(ge=6, le=82)]
    centering: Literal["flanks", "D"] = "flanks"
    field: str | None = Field(default=None, description="Shaft field: 9g by the flanks, g6 by D.")
    low: float | None = None
    high: float | None = None


class ChamferNote(Strict):
    """The chamfer made by a `chamfer` finish, written «c×45°» on a leader."""
    kind: Literal["chamfer"]
    feature: Name
    view: Literal["front", "top", "right"] = "front"


class FilletNote(Strict):
    """The radius of a `fillet` finish on a leader; with arc=true also its arc length, on the view along the
    fillet's axis."""
    kind: Literal["fillet"]
    feature: Name
    view: Literal["front", "top", "right"] = "front"
    arc: bool = False


class ItemNote(Strict):
    """The constructive drawing of one library fastener (the sheet's output, axis z, a rod pointing up): its sizes
    from the ГОСТ table — l, b (b1 of a stud), the head's height and width, S across flats on the plan, a washer's
    thickness and d2 — and the thread named on the ¾ arc of the end view. Each value is checked on the built solid."""
    kind: Literal["item"]
    item: Name


class ConventionalNote(Strict):
    """The conventional image of a fastener's joint by ГОСТ 2.315 table 1 (column «умовне»), drawn at `at` (the
    joint's lowest point, on the side view): the joined parts as outlines and the fastener as one solid line with
    its signs — a bolt's or a cylindrical head's «T», a countersunk head's «Y», a nut's «X», a stud's slanted tick
    where its screwed end leaves the part. Washers and the plan signs of черт. 2 are not drawn."""
    kind: Literal["conventional"]
    fastener: Name
    plate: Size = Field(description="Thickness of each joined part, mm.")
    at: XYZ
    scale: Annotated[float, Field(gt=0, le=1)] = Field(
        default=1.0, description="A conventional image shows signs, not sizes: it may be drawn smaller.")


Cell = str | tuple[str, Annotated[int, Field(ge=1, le=40)]]


class TextNote(Strict):
    """A caption on the side view (a title over an image, a formula, the literature line), `at` its left baseline
    or its centre, in model millimetres on the plane y = const of the view."""
    kind: Literal["text"]
    at: XYZ
    text: Annotated[str, Field(min_length=1, max_length=240)]
    size: Annotated[float, Field(ge=1.8, le=10)] = 3.5
    center: bool = False
    underline: bool = False


class TableNote(Strict):
    """A table of given values on the side view, top-left corner at `at`: rows of cells, a cell spanning columns as
    [text, span]; widths of the columns and the row height in sheet millimetres (the sheet at 1:1)."""
    kind: Literal["table"]
    at: XYZ
    rows: Annotated[list[Annotated[list[Cell], Field(min_length=1, max_length=40)]], Field(min_length=1, max_length=12)]
    widths: Annotated[list[Annotated[float, Field(gt=0, le=200)]], Field(min_length=1, max_length=40)]
    height: Annotated[float, Field(ge=3, le=15)] = 5.0
    size: Annotated[float, Field(ge=1.8, le=7)] = 2.5


class SizeNote(Strict):
    """A linear size between two points of the side view; its value is their distance on that view — a size of
    geometry already built, never typed in."""
    kind: Literal["size"]
    start: XYZ
    end: XYZ
    side: Literal["left", "right", "above", "below"] = "right"
    row: Annotated[int, Field(ge=0, le=4)] = 0
    prefix: Annotated[str, Field(max_length=3)] = ""
    suffix: Annotated[str, Field(max_length=6)] = ""


class LabelNote(Strict):
    """A leader with a shelf from a point of the side view (ГОСТ 2.307): chamfers «2,5×45°», radii «R2,2»."""
    kind: Literal["label"]
    at: XYZ
    toward: tuple[float, float] = Field(description="Direction of the leader on the sheet, (right, down).")
    text: Annotated[str, Field(min_length=1, max_length=24)]


class ThreadArcNote(Strict):
    """The thread of a hole or rod seen along its axis on the side view (an axis-y element): ¾ of the thin circle
    (ГОСТ 2.311) — the thin major circle of a hole, the thin minor circle of a rod."""
    kind: Literal["thread-arc"]
    center: XYZ
    nominal: Size
    internal: bool = True


Note = Annotated[DiameterNote | PositionNote | HeightNote | ThreadNote | RoughnessNote | EdgeNote | AngleNote |
                 FormToleranceNote | DatumNote | ChamferNote | FilletNote | KeywayNote | SplineNote |
                 InvoluteSplineNote | CompleteNote | ItemNote | ConventionalNote | TextNote | TableNote | SizeNote |
                 LabelNote | ThreadArcNote, Field(discriminator="kind")]




class PartRef(Strict):
    """One part of an assembly: a solid of the feature graph, with its specification row (ГОСТ 2.106)."""
    feature: Name
    name: Annotated[str, Field(max_length=40)] = Field(
        default="", description="Required for a designed part; a library fastener gets its ГОСТ designation.")
    designation: Annotated[str, Field(max_length=40)] = ""
    material: Annotated[str, Field(max_length=40)] = ""
    quantity: Annotated[int, Field(ge=1, le=999)] = 1
    standard: bool | None = Field(default=None, description="A standard item (bolt, screw, pin, washer): listed "
                                                             "under «Стандартні вироби» and left uncut in a section "
                                                             "(ГОСТ 2.305). Library fasteners are standard by default.")
    listed: bool = Field(default=True, description="False: drawn on the sheet (a constructive image of an item "
                                                   "beside the joints) but not a part of the assembly — no "
                                                   "specification row, no position number.")


class SectionStep(Strict):
    """One plane of a stepped section (ГОСТ 2.305): y = const over the band of x up to `x_to`."""
    y: Number
    x_to: Number | None = Field(default=None, description="Where this plane's band ends along x; the last "
                                                          "band runs to the end of the part and omits it.")


class BrokenSection(Strict):
    """A broken section (ГОСТ 2.305): the plane y = const up to x_at, then a plane through the vertical axis at
    (x_at, y) turned by `angle` degrees from +x toward +y; the turned figure is rotated into the first plane."""
    y: Number
    x_at: Number
    angle: Annotated[float, Field(ge=-80, le=80)]


class JointsSheet(Strict):
    """The coursework sheet of threaded joints, expanded by the engine into parts: a bolt joint of two plates δ, a
    stud screwed into a body through a cover δ, a slotted screw through a cover δ into a body; section A–A.
    As the assignment asks, the bolt and screw joints are simplified (ГОСТ 2.315: no chamfers, thread over the
    shank, the slot one line) and the stud joint constructive (chamfers of ГОСТ 10549, the nut's 30° arcs).
    Lengths not given are the course formula L = δ₁ + δ₂ + m + s + 0,25d (stud: δ + m + s + 0,25d) with the table
    heights m and s, rounded up to the standard's series. Holes: ГОСТ 11284 by `hole_row`; tapped sockets: thread to
    b₁ + 0,25d and drill to b₁ + 0,5d (course relations), the undercut checked against a of ГОСТ 10549."""
    kind: Literal["threaded-joints"]
    size: Annotated[int, Field(description="d of the bolt, stud, nuts and washers (variant), mm.")]
    plate: Size = Field(description="δ₁ = δ₂, the thickness of each joined plate, mm.")
    screwed: Literal[1, 1.25, 1.6, 2, 2.5] = Field(description="The stud's screwed end L1 in d (ГОСТ 22032 … 22040).")
    screw: Literal["cheese_screw", "countersunk_screw"] = "cheese_screw"
    screw_size: int = 16
    screw_length: Size = 45
    bolt_length: Size | None = None
    stud_length: Size | None = None
    hole_row: Literal[1, 2, 3] = 2
    proportions: Literal["gost", "course"] | None = Field(
        default=None, description="The user's choice, asked before drawing: gost — every size from the current "
                                  "ГОСТ tables; course — the guide's tables М16–М24 for the constructive stud joint "
                                  "and its relations of d (0,7d, 0,8d, 0,15d, 2,2d) for the simplified ones.")
    conventional: bool = Field(default=True, description="Add the conventional images of the three joints "
                                                         "(ГОСТ 2.315 table 1, column «умовне») under them.")
    items: bool = Field(default=True, description="Add the constructive images of the bolt, stud, screw, nut and "
                                                  "washer with their sizes above the joints (not in the "
                                                  "specification). Needs an A2 sheet at 1:1.")
    guide: bool = Field(default=True, description="Everything the guide's sample sheet holds: titles over the items, "
                                                  "the tables of sizes by dн, chamfer and radius leaders, the sizes "
                                                  "of the joints, the stud's socket drilled and tapped, the relations "
                                                  "for simplified joints, the table of variants and the literature. "
                                                  "Needs an A1 sheet at 1:1.")


class CadSpec(Strict):
    template: JointsSheet | None = Field(
        default=None, description="A ready sheet: give only the template (e.g. {kind: threaded-joints, size: 20, plate: "
                                  "16, screwed: 2}) and leave features out — the engine expands it.")
    features: Annotated[list[Feature], Field(min_length=1, max_length=80)]
    output: Name
    section_y: Number | None = None
    section_steps: Annotated[list[SectionStep], Field(max_length=6)] = Field(
        default_factory=list,
        description="A stepped section: parallel planes y = const, each over a band of x in ascending order. "
                    "Instead of section_y. The transitions between the planes are not drawn.")
    section_broken: BrokenSection | None = Field(
        default=None, description="A broken section: y = const up to x_at, then a plane turned by angle about the "
                                  "vertical axis there. Instead of section_y and section_steps.")

    scheme: Literal["first-angle", "third-angle"] = "first-angle"
    annotations: Annotated[list[Note], Field(max_length=120)] = Field(
        default_factory=list,
        description="Sizes of individual features (diameter with tolerance, position from a base or in a "
                    "chain, height), metric threads and roughness. Each is checked on the built part.")
    rest_roughness: Size | None = Field(default=None, description="Ra for all other surfaces, the corner sign.")
    parts: Annotated[list[PartRef], Field(max_length=30)] = Field(
        default_factory=list,
        description="Assembly drawing: the solids that are separate parts, already in place. They may touch but "
                    "not overlap; each gets a position number on a leader and a row of the specification.")

    @model_validator(mode="before")
    @classmethod
    def _expand_template(cls, data):
        if isinstance(data, dict) and data.get("template") is not None:
            if data.get("features") or data.get("parts"):
                raise ValueError("Шаблон template розгортається сам: не задавайте разом із ним features і parts.")
            sheet = JointsSheet.model_validate(data["template"])
            data = {**data, **threaded_joints(sheet)}
        return data

    def model_post_init(self, _):
        steps = self.section_steps
        if self.section_broken is not None:
            if self.section_y is not None or steps:
                raise ValueError("Ламаний розріз задається сам: без section_y і section_steps.")
            if abs(self.section_broken.angle) < 1:
                raise ValueError("Кут ламаного розрізу менший за 1°: це простий розріз section_y.")
        if not steps:
            return
        if self.section_y is not None:
            raise ValueError("Задайте або section_y, або section_steps — не обидва.")
        if len(steps) < 2:
            raise ValueError("Ступінчастий розріз має щонайменше дві площини; одна — це section_y.")
        if any(s.x_to is None for s in steps[:-1]) or steps[-1].x_to is not None:
            raise ValueError("Кожна площина, крім останньої, закінчується в x_to; остання йде до кінця деталі.")
        ends = [s.x_to for s in steps[:-1]]
        if any(b <= a for a, b in zip(ends, ends[1:])):
            raise ValueError("Межі x_to площин ступінчастого розрізу мають зростати.")
        if any(a.y == b.y for a, b in zip(steps, steps[1:])):
            raise ValueError("Сусідні площини ступінчастого розрізу збігаються: це одна площина.")


def section_bands(spec):
    """(x from, x to, y) for each cutting plane parallel to the front; none without a section. The turned
    plane of a broken section is not among them."""
    if spec.section_broken is not None:
        return [(-inf, spec.section_broken.x_at, spec.section_broken.y)]
    if spec.section_steps:
        ends = [-inf] + [s.x_to for s in spec.section_steps[:-1]] + [inf]
        return [(ends[i], ends[i + 1], s.y) for i, s in enumerate(spec.section_steps)]
    return [(-inf, inf, spec.section_y)] if spec.section_y is not None else []


def section_at(spec, x):
    """The y of the cutting plane over x, or None."""
    return next((y for lo, hi, y in section_bands(spec) if lo <= x <= hi), None)


def _kernel():
    try:
        import cadquery as cq
    except ImportError:
        raise ValueError("CAD недоступний: встановіть додатковий пакет проєкту [cad].") from None
    return cq


def _polygon(points):
    from shapely.geometry import Polygon as Region
    polygon = Region(points)
    if not polygon.is_valid or polygon.area < 1e-7 or len(set(points)) != len(points):
        raise ValueError("Профіль має бути простим багатокутником із різними вершинами.")


def build_all(spec):
    """Every solid of the feature graph, by id."""
    cq = _kernel()
    shapes, metrics = {}, []
    for f in spec.features:
        if f.id in shapes:
            raise ValueError(f"Ідентифікатор {f.id} повторюється.")
        try:
            if isinstance(f, Extrude):
                # XZ has its normal along −y: a negative extrusion goes along +y from y = f.z.
                plane, origin, sense = {"z": ("XY", (0, 0, f.z), 1), "x": ("YZ", (f.z, 0, 0), 1),
                                        "y": ("XZ", (0, f.z, 0), -1)}[f.axis]
                wp = cq.Workplane(plane, origin=origin)
                if isinstance(f.profile, Circle):
                    wp = wp.moveTo(*f.profile.center).circle(f.profile.radius)
                else:
                    _polygon(f.profile.vertices)
                    wp = wp.polyline(f.profile.vertices).close()
                shape = wp.extrude(sense * f.height).val()
            elif isinstance(f, Revolve):
                _polygon(f.profile.vertices)
                if min(x for x,_ in f.profile.vertices)<0:
                    raise ValueError("Профіль обертання задається парами (радіус, z), радіус не може бути від’ємним.")
                shape = (cq.Workplane("XZ", origin=(*f.center,0)).polyline(f.profile.vertices)
                         .close().revolve(360,(0,0),(0,1)).val())
            elif isinstance(f, Fastener):
                from . import fasteners
                fasteners.check(f.kind, f.size, f.length, f.pitch, f.series)
                if f.screwed != 1:
                    fasteners.require(f.kind == "stud", "Довжину вкручуваного кінця screwed задають лише для шпильки.")
                if f.proportions != "gost":
                    fasteners.require(f.kind in ("bolt", "stud", "nut", "washer"), "proportions course/relative — лише "
                                      "для болта, шпильки, гайки й шайби: методичка інших не дає.")
                    if f.proportions == "course":
                        fasteners._course(f.size)
                if f.simplified and f.chamfered:
                    raise ValueError("Спрощене зображення ГОСТ 2.315 фасок не має: задайте simplified або chamfered.")
                if f.extended_thread:
                    fasteners.require(f.kind in fasteners.SLOTTED_SCREWS, "Подовжену різьбу extended_thread задають "
                                      "лише для гвинтів ГОСТ 1491-80 і 17475-80.")
                shape = turned_shape(cq, f.axis, (f.base.x, f.base.y, f.base.z),
                                     fasteners.solid(cq, f.kind, f.size, f.length, (f.base.x, f.base.y, f.base.z), f.up,
                                                     f.pitch, f.screwed, f.series, f.chamfered,
                                                     slot_cut=not _in_assembly(spec, f.id),
                                                     proportions=f.proportions))
            elif isinstance(f, Pin):
                from . import pins
                pins.check(f.kind, f.size, f.length, f.execution)
                shape = turned_shape(cq, f.axis, (f.base.x, f.base.y, f.base.z),
                                     pins.solid(cq, f.kind, f.size, f.length, (f.base.x, f.base.y, f.base.z), f.up))
            elif isinstance(f, Bearing):
                from . import bearings
                shape = turned_shape(cq, f.axis, (f.base.x, f.base.y, f.base.z),
                                     bearings.solid(cq, f.number, (f.base.x, f.base.y, f.base.z), f.up))
            elif isinstance(f, Finish):
                base = shapes[f.source]
                p = cq.Vertex.makeVertex(f.edge_near.x, f.edge_near.y, f.edge_near.z)
                candidates = sorted([(p.distance(e), i, e) for i,e in enumerate(base.Edges())])
                if not candidates or candidates[0][0]>1e-5 or (
                        len(candidates)>1 and candidates[1][0]-candidates[0][0]<1e-5):
                    raise ValueError("Задайте однозначну точку на ребрі, подалі від спільних вершин.")
                shape = (base.fillet(f.size,[candidates[0][2]]) if f.op=="fillet"
                         else base.chamfer(f.size,f.size2,[candidates[0][2]]))
            else:
                a,b = shapes[f.left],shapes[f.right]
                if f.op=="union":
                    shape=a.fuse(b)
                elif f.op=="cut":
                    shape=a.cut(b)
                    if a.Volume()-shape.Volume()<1e-7:
                        raise ValueError("Різальний інструмент не видаляє матеріал.")
                else:
                    shape=a.intersect(b)
            shape = shape.clean()
            volume = shape.Volume()
            if not shape.isValid() or not shape.Solids() or volume<1e-7:
                raise ValueError("Операція не створила дійсний об’єм.")
        except KeyError as error:
            raise ValueError(f"{f.id}: посилання на ще не побудований об’єкт {error}.") from None
        except ValueError as error:
            raise ValueError(f"{f.id}: {error}") from None
        except Exception:
            raise ValueError(f"{f.id}: OpenCascade відхилив операцію {f.op}; перевірте профіль та розміри.") from None
        shapes[f.id] = shape
        metrics.append({"id":f.id,"operation":f.op,"volume_mm3":volume,"solids":len(shape.Solids())})
    return shapes, metrics


def build(spec):
    shapes, metrics = build_all(spec)
    if spec.output not in shapes:
        raise ValueError("Вихідний об’єкт не знайдено.")
    if spec.parts:
        return assemble(spec, shapes), metrics
    return shapes[spec.output], metrics


def assemble(spec, shapes):
    """The parts of an assembly as one compound, after checking that no two of them share material."""
    cq = _kernel()
    names = [part.feature for part in spec.parts]
    missing = [name for name in names if name not in shapes]
    if missing:
        raise ValueError("Деталей складання немає серед операцій: " + ", ".join(missing) + ".")
    if len(set(names)) != len(names):
        raise ValueError("Одна деталь складання вказана двічі.")
    solids = [shapes[name] for name in names]
    # A threaded fastener is screwed into a hole of the minor diameter: by convention its shank is drawn at the
    # nominal one, so along the thread the two share material. The check uses the fastener's core (the minor
    # diameter), which allows exactly the thread's engagement and nothing more.
    from . import fasteners as library
    cores = []
    for name, solid in zip(names, solids):
        f = next((f for f in spec.features if f.id == name and isinstance(f, Fastener)), None)
        cores.append(turned_shape(cq, f.axis, (f.base.x, f.base.y, f.base.z),
                                  library.core(cq, f.kind, f.size, f.length, (f.base.x, f.base.y, f.base.z), f.up,
                                               f.pitch, f.screwed))
                     if f is not None and f.kind in library.RODS else solid)
    for i in range(len(solids)):
        for j in range(i + 1, len(solids)):
            common = cores[i].intersect(cores[j])
            volume = common.Volume() if common.Solids() else 0.0
            if volume > 1e-6:
                raise ValueError(f"Деталі {names[i]} і {names[j]} проникають одна в одну (спільний об’єм "
                                 f"{volume:.4g} мм³): таке складання неможливе. Дотик дозволено.")
    return cq.Compound.makeCompound(solids)


def resolved_parts(spec):
    """Parts with library fasteners filled in: their ГОСТ designation as the name, standard unless said otherwise."""
    from . import fasteners
    from . import bearings
    from . import pins
    library = {f.id: f for f in spec.features if isinstance(f, LIBRARY)}
    parts = []
    for part in spec.parts:
        fastener = library.get(part.feature)
        name = part.name or (bearings.designation(fastener.number) if isinstance(fastener, Bearing) else
                             pins.designation(fastener.kind, fastener.size, fastener.length, fastener.execution)
                             if isinstance(fastener, Pin) else
                             fasteners.designation(fastener.kind, fastener.size, fastener.length, fastener.pitch,
                                                   fastener.screwed, fastener.series, fastener.extended_thread)
                             if fastener else "")
        if not name:
            raise ValueError(f"Деталь {part.feature}: задайте найменування name.")
        standard = part.standard if part.standard is not None else fastener is not None
        parts.append(part.model_copy(update={"name": name, "standard": standard}))
    return parts


def ordered_parts(spec):
    """Parts as the specification lists them: details first, then standard items (ГОСТ 2.106). Items drawn only as
    images (listed=False) are left out."""
    parts = [p for p in resolved_parts(spec) if p.listed]
    return [p for p in parts if not p.standard] + [p for p in parts if p.standard]


def balloons(spec, shapes):
    """For each part, a point on a face turned to the viewer and not hidden by another part (ГОСТ 2.109: the
    position goes where the part is seen). The front view is tried first, then the plan; a part seen in neither
    keeps the centre of its box on the front view, as before. Points are sampled over each face, since a face's
    centroid falls into its own hole, and no two parts share an anchor."""
    import numpy as np
    cq = _kernel()
    others = {part.feature: [shapes[o.feature] for o in spec.parts if o.feature != part.feature] for part in spec.parts}
    # The viewer of each view: the normal a visible face turns towards it, and the ray from a point to it.
    viewers = (("front", lambda n: n.y < -0.5, lambda c, box: [cq.Vector(c.x, y, c.z) for y in
                                                          np.linspace(c.y - 1e-3, box.ymin - 200, 60)]),
               ("top", lambda n: n.z > 0.5, lambda c, box: [cq.Vector(c.x, c.y, z) for z in
                                                          np.linspace(c.z + 1e-3, box.zmax + 200, 60)]))
    taken = []

    def candidates(face):
        yield face.Center()
        u0, u1, v0, v1 = face._uvBounds()
        for a in (.5, .25, .75, .1, .9):
            for b in (.5, .25, .75, .1, .9):
                yield face.positionAt(u0 + (u1 - u0) * a, v0 + (v1 - v0) * b)

    def free(view, at):
        return all(v != view or max(abs(a - b) for a, b in zip(at, other)) > 3 for v, other in taken)

    points = []
    for number, part in enumerate(ordered_parts(spec), 1):
        solid = shapes[part.feature]
        everything = cq.Compound.makeCompound([solid, *others[part.feature]]).BoundingBox()
        found = None
        for view, facing, ray in viewers:
            for face in sorted(solid.Faces(), key=lambda f: -f.Area()):
                for centre in candidates(face):
                    # A sampled point off the trimmed face (in a hole) is not on the part.
                    if face.distance(cq.Vertex.makeVertex(*centre.toTuple())) > 1e-4:
                        continue
                    try:
                        normal = face.normalAt(centre)
                    except Exception:
                        continue
                    if not facing(normal):
                        continue
                    if any(other.isInside(q) for other in others[part.feature] for q in ray(centre, everything)):
                        continue
                    at = VIEW_OF[view]((centre.x, centre.y, centre.z))
                    if free(view, at):
                        found = view, at
                        break
                if found:
                    break
            if found:
                break
        if found is None:
            box = solid.BoundingBox()
            found = "front", VIEW_OF["front"](((box.xmin + box.xmax) / 2, box.ymin, (box.zmin + box.zmax) / 2))
        taken.append(found)
        points.append({"kind": "balloon", "view": found[0], "number": number, "at": found[1]})
    return points


def _sample(edge):
    # Exact endpoints for segments; chord error <= 0.025 mm for supported OCCT curves.
    if edge.geomType()=="LINE":
        return [edge.startPoint(),edge.endPoint()]
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection
    samples=GCPnts_QuasiUniformDeflection(edge._geomAdaptor(),.025)
    if not samples.IsDone() or not 2<=samples.NbPoints()<=2500:
        raise ValueError("Криву не вдалося безпечно дискретизувати для аркуша.")
    from cadquery import Vector
    return [Vector(samples.Value(i)) for i in range(1,samples.NbPoints()+1)]


def _points(stroke):
    return [(p["x"], p["y"]) for p in stroke["points"]]


def _stroke(points, role="given", hidden=False):
    return {"role":role,"hidden":hidden,"closed":False,"points":[{"x":float(x),"y":float(y)} for x,y in points]}


def project(shape, direction, right, show_hidden=True):
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    from OCP.BRepLib import BRepLib
    cq=_kernel()
    hlr=HLRBRep_Algo()
    hlr.Add(shape.wrapped)
    hlr.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(),gp_Dir(*direction),gp_Dir(*right))))
    hlr.Update()
    hlr.Hide()
    result=HLRBRep_HLRToShape(hlr)
    strokes=[]
    for hidden, groups in [(True,(result.HCompound,result.OutLineHCompound)),
                           (False,(result.VCompound,result.OutLineVCompound))]:
        if hidden and not show_hidden:
            continue
        for get in groups:
            edges=get()
            if edges.IsNull():
                continue
            BRepLib.BuildCurves3d_s(edges)
            for edge in cq.Shape.cast(edges).Edges():
                p=[(v.x,-v.y) for v in _sample(edge)]
                if len(p)>=2:
                    stroke=_stroke(p,hidden=hidden)
                    if edge.geomType()=="CIRCLE":
                        radius=edge.radius()
                        if abs(edge.Length()-2*pi*radius)<1e-6:
                            center=edge.arcCenter()
                            stroke["circle"]={"x":center.x,"y":-center.y,"radius":radius}
                    strokes.append(stroke)
    def key(stroke):
        if circle:=stroke.get("circle"):
            return "circle",tuple(round(circle[k],7) for k in ("x","y","radius"))
        path=tuple((round(p["x"],7),round(p["y"],7)) for p in stroke["points"])
        return "path",min(path,path[::-1])
    unique={}
    for stroke in strokes:
        # Visible projections supersede identical hidden projections.
        unique[key(stroke)]=stroke
    return sorted(unique.values(),key=lambda stroke:not stroke["hidden"])


# ГОСТ 2.306: adjacent parts of an assembly are hatched in opposite directions, then with another spacing.
PATTERNS = ((45.0, 3.0), (135.0, 3.0), (45.0, 1.6), (135.0, 1.6), (60.0, 3.0), (120.0, 3.0))


def cut_section(shape, y, parts=None, turn=None):
    """A section by y = const, or a stepped one by bands [(x from, x to, y), …] drawn as one plane.

    `turn` = (x_at, angle) makes it broken: past x_at the plane through the vertical axis at (x_at, y) turned by
    the angle. Its figure is rotated about that axis into y = const (ГОСТ 2.305); the elements behind the turned
    plane are drawn as they project onto the front, not turned — the standard's own rule. An assembly is cut the
    same way, part by part, each turned figure hatched with its part's pattern."""
    from shapely.geometry import Polygon as Region
    cq=_kernel()
    b=shape.BoundingBox()
    bands=y if isinstance(y,list) else [(-inf,inf,y)]
    for _,_,level in bands:
        if not b.ymin+1e-6<level<b.ymax-1e-6:
            raise ValueError("Площина A–A має проходити всередині деталі.")
    x0,x1,z0,z1=b.xmin-1,b.xmax+1,b.zmin-1,b.zmax+1
    pieces=[]
    for lo,hi,level in bands:
        lo,hi=max(lo,x0),min(hi,x1)
        if hi-lo<=1e-9:
            raise ValueError("Смуга площини ступінчастого розрізу лежить поза деталлю.")
        pieces.append((lo,hi,level))
    breaks=[hi for _,hi,_ in pieces[:-1]]+([turn[0]] if turn is not None else [])
    if breaks:
        # ГОСТ 2.305 draws no line where the planes step; one would be lost if a real edge stood there.
        # Hidden edges too: a hole's wall, hidden in the front view, is what the section shows.
        edges=project(shape,(0,1,0),(-1,0,0),True)
        for x in breaks:
            if any(all(abs(px+x)<1e-6 for px,_ in _points(s)) for s in edges):
                raise ValueError(f"Перехід між площинами розрізу x = {x:g} мм лежить на ребрі деталі: зсуньте його, "
                                 "щоб межа ступеня не сховала справжню лінію.")
    def plane_of(lo,hi,level):
        return cq.Face.makeFromWires(cq.Wire.makePolygon([(lo,level,z0),(hi,level,z0),(hi,level,z1),(lo,level,z1)],close=True))
    planes=[plane_of(*p) for p in pieces]
    faces=[f for plane in planes for f in shape.intersect(plane).Faces()]
    turned=[]
    wedge=slanted=None
    if turn is not None:
        x_at,angle=turn
        level=pieces[0][2]
        c,s=cos(angle*pi/180),sin(angle*pi/180)
        reach=2*max(b.xlen,b.ylen)+2
        far=(x_at+reach*c,level+reach*s)
        slanted=cq.Face.makeFromWires(cq.Wire.makePolygon([(x_at,level,z0),(far[0],far[1],z0),(far[0],far[1],z1),
                                                             (x_at,level,z1)],close=True))
        hinge=(cq.Vector(x_at,level,0),cq.Vector(x_at,level,1))
        def rotated(solid):
            # Rotated by −angle about the vertical axis through (x_at, level): the turned plane lands on y = level.
            return [f.rotate(*hinge,-angle) for f in solid.intersect(slanted).Faces()]
        turned=rotated(shape)
        if not turned:
            raise ValueError("Повернута площина ламаного розрізу не перетинає деталь.")
        faces+=turned
        # What lies behind the turned plane, past the bend: the half-space on the far side of it seen along the
        # sight, cut to x ≥ x_at, where the first plane's band ends.
        wedge=cq.Solid.makeBox(reach,reach,z1-z0,cq.Vector(x_at,level-reach,z0)).rotate(*hinge,angle).intersect(
            cq.Solid.makeBox(reach,2*reach,z1-z0,cq.Vector(x_at,level-reach,z0)))
    if not faces:
        raise ValueError("Площина A–A не утворила площу матеріалу.")
    # Look from +Y toward -Y as in front. Keep the material behind the cut, band by band.
    boxes=[cq.Solid.makeBox(hi-lo,level-b.ymin+1,z1-z0,cq.Vector(lo,b.ymin-1,z0)) for lo,hi,level in pieces]
    clip=boxes[0]
    for box in boxes[1:]:
        clip=clip.fuse(box)
    def steps_hidden(strokes):
        return [s for s in strokes if not any(all(abs(px+x)<1e-6 for px,_ in _points(s)) for x in breaks)]
    def behind(solids):
        """The elements past the bend behind the turned plane, projected straight (ГОСТ 2.305): the lines of the
        slanted cut itself are dropped, its figure being drawn turned."""
        if wedge is None:
            return []
        pieces_behind=[solid.intersect(wedge) for solid in solids]
        pieces_behind=[p for p in pieces_behind if p.Volume()>1e-9]
        if not pieces_behind:
            return []
        cut_lines=[[(-p.x,-p.z) for p in _sample(e)] for solid in solids for f in solid.intersect(slanted).Faces()
                   for e in f.Edges()]
        def near(point,line):
            for (ax,ay),(bx,by) in zip(line,line[1:]):
                dx,dy=bx-ax,by-ay
                t=max(0.0,min(1.0,((point[0]-ax)*dx+(point[1]-ay)*dy)/(dx*dx+dy*dy or 1)))
                if hypot(point[0]-ax-t*dx,point[1]-ay-t*dy)<.05:
                    return True
            return False
        found=project(cq.Compound.makeCompound(pieces_behind),(0,1,0),(-1,0,0),False)
        return steps_hidden([s for s in found if not all(any(near(p,line) for line in cut_lines) for p in _points(s))])
    strokes=steps_hidden(project(shape.intersect(clip),(0,1,0),(-1,0,0),False))
    if turned and not parts:
        strokes+=steps_hidden(project(cq.Compound.makeCompound(turned),(0,1,0),(-1,0,0),False))
        strokes+=behind([shape])
    def ring(w):
        from OCP.BRep import BRep_Tool
        from OCP.BRepTools import BRepTools_WireExplorer
        chain=BRepTools_WireExplorer(w.wrapped)
        points=[]
        while chain.More():
            edge=chain.Current()
            segment=_sample(cq.Edge(edge))
            start=cq.Vector(BRep_Tool.Pnt_s(chain.CurrentVertex()))
            if (segment[0]-start).Length>(segment[-1]-start).Length:
                segment.reverse()
            points.extend((-p.x,-p.z) for p in segment[:-1])
            chain.Next()
        return points
    if parts:
        # Standard items are not cut lengthwise (ГОСТ 2.305): drawn whole, never hatched.
        cut=[part for part,standard in parts if not standard]
        whole=[part for part,standard in parts if standard]
        kept=cq.Compound.makeCompound([part.intersect(clip) for part in cut]+whole)
        strokes=steps_hidden(project(kept,(0,1,0),(-1,0,0),False))
        if turn is not None:
            figures=[f for part in cut for f in rotated(part)]
            if figures:
                strokes+=steps_hidden(project(cq.Compound.makeCompound(figures),(0,1,0),(-1,0,0),False))
            strokes+=behind(cut)
    owned=([(face,PATTERNS[i%len(PATTERNS)]) for i,(part,standard) in enumerate(parts) if not standard
            for face in [f for plane in planes for f in part.intersect(plane).Faces()]
            + (rotated(part) if turn is not None else [])]
           if parts else [(face,PATTERNS[0]) for face in faces])

    for face,(angle,spacing) in owned:
        outer=face.outerWire()
        region=Region(ring(outer),[ring(w) for w in face.innerWires()])
        if not region.is_valid or abs(region.area-face.Area())>max(1e-6,.03*sum(w.Length() for w in face.Wires())):
            raise ValueError("Не вдалося перевірити замкнені області штрихування A–A.")
        segments,solids=hatch_region(region,angle=angle,spacing=spacing)
        strokes.extend(_stroke(ends,"hatch") for ends in segments)
        strokes.extend(_stroke(ring,"hatch") for ring in solids)
    return strokes,sum(f.Area() for f in faces)


def solve_cad(spec):
    shape,metrics=build(spec)
    b=shape.BoundingBox()
    def view(id,strokes):
        return {"id":id,"strokes":strokes,"marks":[]}
    def frame(title, text, views):
        return {"title":title,"explanation":text,"guides":False,
                "paper":{"tools":"Лінійка, косинець, циркуль","instructions":[text,
                    "Відкрийте готовий аркуш для точних початкових і кінцевих координат кожної операції."]},"views":views}
    front=view("front",project(shape,(0,1,0),(-1,0,0)))
    top=view("top",project(shape,(0,0,1),(-1,0,0)))
    side=view("right",project(shape,(-1,0,0),(0,-1,0)))
    frames=[frame("Фронтальні обриси","Нанесіть видимі ребра суцільною лінією, закриті — штриховою.",[front]),
            frame("Перенесення ширини й висоти","Сумістіть ширину з планом і висоту з правим профілем.",[front,top,side])]
    area=None
    bands=section_bands(spec)
    if bands:
        assembly=[(build_all(spec)[0][p.feature],p.standard) for p in resolved_parts(spec)] if spec.parts else None
        broken=spec.section_broken
        cut,area=cut_section(shape,bands if spec.section_steps or broken else spec.section_y,assembly,
                             (broken.x_at,broken.angle) if broken else None)
        # The cutting line on the plan, paper x = −model x: from the end of the part through each step.
        x0,x1=-b.xmax-3,-b.xmin+3
        path=[]
        for lo,hi,y in reversed(bands):
            path+= [(max(-hi,x0),y),(min(-lo,x1),y)]
        sight=[(0.0,1.0),(0.0,1.0)]
        if broken:
            # On the plan (paper x = −model x) the turned plane leaves (x_at, y) at the mirrored angle; it runs to
            # 3 mm past the part, where the outline of the part's bounding box is crossed.
            c,s=cos(broken.angle*pi/180),sin(broken.angle*pi/180)
            room=[(edge-broken.x_at)/c for edge in (b.xmin,b.xmax) if c and (edge-broken.x_at)/c>0]
            room+=[(edge-broken.y)/s for edge in (b.ymin,b.ymax) if s and (edge-broken.y)/s>0]
            reach=min(room)+3
            path=[(-(broken.x_at+reach*c),broken.y+reach*s),(-broken.x_at,broken.y),path[-1]]
            sight[0]=(s,c)
        # ГОСТ 2.303: an open line — thick strokes 8 mm long (the least it allows) at both ends and across each
        # bend, no line between them; the ends start 1 mm off the contour, short of the overall sizes at 10 mm.
        def thick(points):
            return {**_stroke(points,"given"),"designation":True}
        def along(a,b):
            d=hypot(b[0]-a[0],b[1]-a[1])
            return ((b[0]-a[0])/d,(b[1]-a[1])/d)
        stroke=8
        section_trace=[]
        ends=[]
        for end,inner in ((path[0],path[1]),(path[-1],path[-2])):
            out=along(inner,end)
            start=(end[0]-2*out[0],end[1]-2*out[1])
            tip=(start[0]+stroke*out[0],start[1]+stroke*out[1])
            section_trace.append(thick([start,tip]))
            ends.append((tip[0]-2*out[0],tip[1]-2*out[1]))
        for before,bend,after in zip(path,path[1:],path[2:]):
            a,c_=along(before,bend),along(bend,after)
            half=stroke/2
            section_trace.append(thick([(bend[0]-half*a[0],bend[1]-half*a[1]),bend,
                                        (bend[0]+half*c_[0],bend[1]+half*c_[1])]))
        for (x,y),(nx,ny) in zip(ends,sight):
            # The arrow square to its stroke, pointing along the sight.
            px,py=-ny,nx
            section_trace.extend([_stroke([(x+6*nx,y+6*ny),(x,y)],"center"),
                                  _stroke([(x+1.4*nx+px,y+1.4*ny+py),(x,y),(x+1.4*nx-px,y+1.4*ny-py)],"center")])
        traced_top={**top,"strokes":[*top["strokes"],*section_trace],
                    # Both ends carry the same letter (ГОСТ 2.305); the labels differ only as keys.
                    "marks":[{"label":label,"text":"A","role":"annotation","designation":True,
                              "at":{"x":x+6*nx,"y":y+6*ny}}
                             for (x,y),(nx,ny),label in zip(ends,sight,("A","A′"))]}
        text=(f"Ламаний розріз: площина y = {broken.y:g} мм до x = {broken.x_at:g} мм і площина, повернута на "
              f"{broken.angle:g}° навколо вертикальної осі там. Похилу фігуру повертають до суміщення з першою "
              "площиною (ГОСТ 2.305); лінію згину не зображають." if broken else
              f"Розріз за площиною y = {spec.section_y:g} мм." if not spec.section_steps else
              "Ступінчастий розріз за площинами y = "+", ".join(f"{s.y:g}" for s in spec.section_steps)
              +" мм, суміщеними в одну: переходи між площинами не зображають (ГОСТ 2.305).")
        frames.append(frame("Розріз A–A",f"{text} Штрихуйте лише матеріал; порожнини залиште білими.",
                            [front,traced_top,side,view("section",cut)]))
        if spec.template is not None:
            # A sheet of the guide is a lesson: drawn the way it is drawn by hand, group by group, on the one view
            # it has. The front, plan and profile of the whole sheet would teach nothing.
            frames=[frame(title,text,[view("section",strokes)])
                    for title,text,strokes in joints_lesson(spec,build_all(spec)[0])]
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    writer=STEPControl_Writer()
    stream=BytesIO()
    if writer.Transfer(shape.wrapped,STEPControl_AsIs)!=IFSelect_RetDone or writer.WriteStream(stream)!=IFSelect_RetDone:
        raise ValueError("OpenCascade не вдалося сформувати STEP.")
    if stream.getbuffer().nbytes>3*1024*1024:
        raise ValueError("Модель завелика для передавання STEP через віджет.")
    step=b64encode(stream.getbuffer()).decode("ascii")
    notes,note_checks,rest=annotate(spec,shape)
    # Threads of library fasteners, drawn by convention on the side view — in the section when there is one,
    # where the uncut fastener is not hidden by the parts around it.
    from . import fasteners as library
    used={p.feature for p in spec.parts} if spec.parts else {spec.output}
    side="section" if section_bands(spec) else "front"
    built=build_all(spec)[0] if any(isinstance(f,Fastener) and f.id in used for f in spec.features) else {}
    for f in spec.features:
        if isinstance(f,Fastener) and f.id in used:
            base=(f.base.x,f.base.y,f.base.z)
            thin,ends=library.thread_marks(f.kind,f.size,f.length,base,f.up,f.pitch,f.screwed,f.simplified,
                                           f.extended_thread,f.proportions)
            if f.chamfered and f.kind in library.RODS:
                # ГОСТ 2.311: the chamfer circle of a threaded rod is not drawn on the view along its axis.
                end_view=END_VIEW[f.axis][0]
                notes=[*notes,{"kind":"suppress_circle","view":end_view,
                               "center":VIEW_OF[end_view](turned(f.axis,base,base)),
                               "radius":f.size/2-library.chamfer_size(f.size,f.pitch,f.proportions)}]
            if f.kind in library.SLOTTED_SCREWS and _in_assembly(spec,f.id):
                # ГОСТ 2.315 п. 7: on an assembly the slot is one solid line, along the axis on the side view and at
                # 45° on the view along it — there only when the head faces that viewer.
                along,across,facing=library.slot_marks(f.kind,f.size,base,f.up)
                side_view,side_paper=(side,VIEW_OF["front"]) if f.axis!="y" else ("top",VIEW_OF["top"])
                notes=[*notes,{"kind":"slot","view":side_view,"start":side_paper(turned(f.axis,base,along[0])),
                               "end":side_paper(turned(f.axis,base,along[1]))}]
                end_view,eye=END_VIEW[f.axis]
                if facing==eye:
                    notes=[*notes,{"kind":"slot","view":end_view,
                                   "start":VIEW_OF[end_view](turned(f.axis,base,across[0])),
                                   "end":VIEW_OF[end_view](turned(f.axis,base,across[1]))}]
            # The thread lines go on a view parallel to the axis: the front (or its section) for x and z, the plan
            # for y; the ¾ arc on the view along the axis, when the end facing the viewer is seen.
            view,paper=(side,VIEW_OF["front"]) if f.axis!="y" else ("top",VIEW_OF["top"])
            turn=lambda q,f=f,base=base,paper=paper:paper(turned(f.axis,base,q))
            notes=[*notes,*({"kind":"thread_line","view":view,"internal":False,"start":turn(a),"end":turn(b)}
                            for a,b in thin),
                   *({"kind":"thread_end","view":view,"start":turn(a),"end":turn(b)} for a,b in ends)]
            arcs=end_threads(spec,f,used,built)
            if any(isinstance(n,ItemNote) and n.item==f.id for n in spec.annotations):
                # Drawn alone, the item names its thread on the end view, as a part's thread is.
                from .tolerances import COARSE
                fine=f.pitch is not None and f.pitch!=COARSE[f.size]
                for arc in arcs:
                    arc["text"]=(f"M{f.size}"+(f"×{f.pitch:g}" if fine else "")).replace(".",",")
            notes=[*notes,*arcs]
    # ГОСТ 2.311: a chamfer of a threaded rod or hole is not drawn on the view along the axis.
    hidden_circles=[n for n in notes if n["kind"]=="suppress_circle"]
    notes=[n for n in notes if n["kind"]!="suppress_circle"]
    if hidden_circles:
        def kept(stroke,view):
            circle=stroke.get("circle")
            return not circle or not any(n["view"]==view and abs(circle["radius"]-n["radius"])<1e-6
                                         and abs(circle["x"]-n["center"][0])<1e-6
                                         and abs(circle["y"]-n["center"][1])<1e-6 for n in hidden_circles)
        for shown in frames:
            for drawn in shown["views"]:
                drawn["strokes"]=[s for s in drawn["strokes"] if kept(s,drawn["id"])]
    specification=None
    if spec.parts:
        shapes,_=build_all(spec)
        notes=[*notes,*balloons(spec,shapes)]
        specification=[{"position":i,"designation":p.designation,"name":p.name,"quantity":p.quantity,
                        "material":p.material,"standard":p.standard} for i,p in enumerate(ordered_parts(spec),1)]
        note_checks=[*note_checks,{"name":"assembly_no_overlap","passed":True,"parts":len(spec.parts),
                                   "note":"Жодні дві деталі не мають спільного об’єму; дотик дозволено."}]
        note_checks=[*note_checks,*cotter_checks(spec,used)]
    result={"kind":"cad","bounds_mm":[b.xmin,b.ymin,b.zmin,b.xmax,b.ymax,b.zmax],
            "volume_mm3":shape.Volume(),"section_area_mm2":area,"features":metrics}
    return {"scene":{"unit":"mm","scheme":spec.scheme,"task":{"kind":"cad","spec":spec.model_dump()},
                     "result":result,"steps":frames,"initial_step":len(frames)-1,
                     **({"annotations":notes} if notes else {}),**({"rest_roughness":rest} if rest else {}),
                     **({"specification":specification} if specification else {}),
                     **({"preferred_views":["section"],"sheet_defaults":joints_sheet_defaults(spec.template)}
                        if spec.template is not None else {})},
            "outputs":{"cad":{"exact":result}},"cad_step":step,
            "checks":[{"valid_brep":True,"solid_count":len(shape.Solids())},*note_checks]}


def annotated_demo():
    """A flange with a toleranced bore, two tapped holes, positions from a base, a height and roughness."""
    return CadSpec.model_validate({"features":[
        {"id":"base","op":"extrude","z":0,"height":8,"profile":{"kind":"polygon","vertices":[[-30,-20],[30,-20],[30,20],[-30,20]]}},
        {"id":"boss","op":"extrude","z":8,"height":18,"profile":{"kind":"circle","center":[0,0],"radius":13}},
        {"id":"joined","op":"union","left":"base","right":"boss"},
        {"id":"bore","op":"extrude","z":-1,"height":28,"profile":{"kind":"circle","center":[0,0],"radius":5}},
        {"id":"cut1","op":"cut","left":"joined","right":"bore"},
        {"id":"tapL","op":"extrude","z":-1,"height":10,"profile":{"kind":"circle","center":[-22,-12],"radius":2.5}},
        {"id":"cut2","op":"cut","left":"cut1","right":"tapL"},
        {"id":"tapR","op":"extrude","z":-1,"height":10,"profile":{"kind":"circle","center":[22,-12],"radius":2.5}},
        {"id":"part","op":"cut","left":"cut2","right":"tapR"}],
        "output":"part",
        "annotations":[
            {"kind":"diameter","feature":"bore","tolerance":"H7"},
            {"kind":"diameter","feature":"boss"},
            {"kind":"thread","feature":"tapL","nominal":6},
            {"kind":"thread","feature":"tapR","nominal":6},
            {"kind":"position","features":["tapL","tapR"],"axis":"x","base":"min","chain":True},
            {"kind":"position","features":["tapL"],"axis":"y","base":"min"},
            {"kind":"height","feature":"boss"},
            {"kind":"roughness","ra":1.6,"at":{"x":0,"y":10,"z":26},"view":"front"},
            {"kind":"roughness","ra":3.2,"at":{"x":30,"y":0,"z":4},"view":"front"}],
        "rest_roughness":6.3})


def angled_demo():
    """A plate with a bevelled corner and a rectangular slot: an angle and side lengths."""
    return CadSpec.model_validate({"features":[
        {"id":"plate","op":"extrude","z":0,"height":10,"profile":{"kind":"polygon",
         "vertices":[[-40,-25],[40,-25],[40,10],[25,25],[-40,25]]}},
        {"id":"slot","op":"extrude","z":-1,"height":12,"profile":{"kind":"polygon",
         "vertices":[[-30,-8],[-5,-8],[-5,8],[-30,8]]}},
        {"id":"part","op":"cut","left":"plate","right":"slot"}],"output":"part",
        "annotations":[{"kind":"angle","feature":"plate","vertex":3},{"kind":"edge","feature":"plate","edge":2},
                       {"kind":"edge","feature":"slot","edge":0},{"kind":"edge","feature":"slot","edge":1}]})


def toleranced_demo():
    """The flange of annotated_demo with datums and form and position tolerances."""
    spec = annotated_demo().model_dump()
    spec["annotations"] = [
        {"kind": "datum", "label": "A", "at": {"x": 0, "y": 10, "z": 0}, "view": "front"},
        {"kind": "datum", "label": "B", "at": {"x": 5, "y": 0, "z": 13}, "view": "front"},
        {"kind": "form-tolerance", "characteristic": "flatness", "value": 0.02, "at": {"x": -20, "y": 0, "z": 8}},
        {"kind": "form-tolerance", "characteristic": "parallelism", "value": 0.05, "at": {"x": 0, "y": 9, "z": 26},
         "datum": "A"},
        {"kind": "form-tolerance", "characteristic": "perpendicularity", "value": 0.03,
         "at": {"x": 13, "y": 0, "z": 18}, "datum": "A"},
        {"kind": "form-tolerance", "characteristic": "runout", "value": 0.04, "at": {"x": 0, "y": -13, "z": 18},
         "datum": "B", "view": "top"}]
    return CadSpec.model_validate(spec)


def finished_demo():
    """A block with a fillet (radius and arc length) and a chamfer."""
    return CadSpec.model_validate({"features": [
        {"id": "block", "op": "extrude", "z": 0, "height": 20,
         "profile": {"kind": "polygon", "vertices": [[-30, -20], [30, -20], [30, 20], [-30, 20]]}},
        {"id": "round", "op": "fillet", "source": "block", "edge_near": {"x": 30, "y": 20, "z": 10}, "size": 6},
        {"id": "bevel", "op": "chamfer", "source": "round", "edge_near": {"x": 0, "y": -20, "z": 20}, "size": 3}],
        "output": "bevel",
        "annotations": [{"kind": "chamfer", "feature": "bevel", "view": "right"},
                        {"kind": "fillet", "feature": "round", "view": "top", "arc": True}]})


def assembly_demo():
    """A plate, a bushing on it and a cover: three parts touching, none overlapping."""
    return CadSpec.model_validate({"features": [
        {"id": "plate", "op": "extrude", "z": 0, "height": 10,
         "profile": {"kind": "polygon", "vertices": [[-40, -25], [40, -25], [40, 25], [-40, 25]]}},
        {"id": "boss", "op": "extrude", "z": 10, "height": 30, "profile": {"kind": "circle", "center": [0, 0], "radius": 15}},
        {"id": "bore", "op": "extrude", "z": 9, "height": 32, "profile": {"kind": "circle", "center": [0, 0], "radius": 8}},
        {"id": "bushing", "op": "cut", "left": "boss", "right": "bore"},
        {"id": "cover", "op": "extrude", "z": 40, "height": 6,
         "profile": {"kind": "polygon", "vertices": [[-22, -22], [22, -22], [22, 22], [-22, 22]]}}],
        "output": "plate",
        "parts": [{"feature": "plate", "name": "Плита", "designation": "ІГ.02.001", "material": "Сталь 3"},
                  {"feature": "bushing", "name": "Втулка", "designation": "ІГ.02.002", "material": "Бронза"},
                  {"feature": "cover", "name": "Кришка", "designation": "ІГ.02.003"}]})


def standard_demo():
    """assembly_demo with a bolt through it, marked standard, cut by section A–A."""
    spec = assembly_demo().model_dump()
    spec["section_y"] = 0
    spec["features"] += [
        {"id": "bolt", "op": "extrude", "z": -1, "height": 48, "profile": {"kind": "circle", "center": [0, 0], "radius": 4}},
        {"id": "drilled", "op": "cut", "left": "plate", "right": "bolt"},
        {"id": "pierced", "op": "cut", "left": "cover", "right": "bolt"}]
    spec["parts"] = [{"feature": "drilled", "name": "Плита", "designation": "ІГ.02.001", "material": "Сталь 3"},
                     {"feature": "bushing", "name": "Втулка", "designation": "ІГ.02.002", "material": "Бронза"},
                     {"feature": "pierced", "name": "Кришка", "designation": "ІГ.02.003"},
                     {"feature": "bolt", "name": "Болт М8×48 ГОСТ 7798-70", "standard": True}]
    return CadSpec.model_validate(spec)


def fastened_demo():
    """standard_demo with the bolt, washer and nut taken from the ГОСТ library."""
    spec = assembly_demo().model_dump()
    spec["section_y"] = 0
    spec["features"] += [
        {"id": "hole", "op": "extrude", "z": -1, "height": 60, "profile": {"kind": "circle", "center": [0, 0], "radius": 5.5}},
        {"id": "drilled", "op": "cut", "left": "plate", "right": "hole"},
        {"id": "pierced", "op": "cut", "left": "cover", "right": "hole"},
        {"id": "bolt", "op": "fastener", "kind": "bolt", "size": 10, "length": 60, "base": {"x": 0, "y": 0, "z": 0}},
        {"id": "washer", "op": "fastener", "kind": "washer", "size": 10, "base": {"x": 0, "y": 0, "z": 46}},
        {"id": "nut", "op": "fastener", "kind": "nut", "size": 10, "base": {"x": 0, "y": 0, "z": 48}}]
    spec["parts"] = [{"feature": "drilled", "name": "Плита", "designation": "ІГ.02.001"},
                     {"feature": "bushing", "name": "Втулка", "designation": "ІГ.02.002"},
                     {"feature": "pierced", "name": "Кришка", "designation": "ІГ.02.003"},
                     {"feature": "bolt"}, {"feature": "washer"}, {"feature": "nut"}]
    return CadSpec.model_validate(spec)


def sheet_note(spec, note):
    """A caption, table, size, leader or thread arc on the side view (the section when there is one). Captions and
    tables carry `extent` and their box, so the sheet makes room for them as for the parts."""
    from .tolerances import thread
    view = "section" if section_bands(spec) else "front"
    paper = lambda p: VIEW_OF["front"]((p.x, p.y, p.z))
    if isinstance(note, TextNote):
        at = paper(note.at)
        from .drawing_sheet import text_width
        width = text_width(note.text, note.size)
        left = at[0] - width / 2 if note.center else at[0]
        return {"kind": "text", "view": view, "at": at, "text": note.text, "size": note.size, "center": note.center,
                "underline": note.underline, "extent": True,
                "box": [(left, at[1] - note.size), (left + width, at[1] + 2)]}
    if isinstance(note, TableNote):
        columns = len(note.widths)
        for row in note.rows:
            spans = sum(1 if isinstance(c, str) else c[1] for c in row)
            if spans != columns:
                raise ValueError(f"Рядок таблиці займає {spans} колонок, а колонок {columns}.")
        at = paper(note.at)
        return {"kind": "table", "view": view, "at": at, "rows": [[c if isinstance(c, str) else list(c) for c in row]
                                                                   for row in note.rows],
                "widths": list(note.widths), "height": note.height, "size": note.size, "extent": True,
                "box": [at, (at[0] + sum(note.widths), at[1] + note.height * len(note.rows))]}
    if isinstance(note, SizeNote):
        a, b = paper(note.start), paper(note.end)
        value = round(hypot(b[0] - a[0], b[1] - a[1]), 6)
        if value < 1e-6:
            raise ValueError("Розмір між збіжними точками.")
        return {"kind": "linear", "view": view, "start": a, "end": b, "value": value, "side": note.side,
                "row": note.row, "local": True, "item": True, **({"prefix": note.prefix} if note.prefix else {}),
                **({"suffix": note.suffix} if note.suffix else {})}
    if isinstance(note, LabelNote):
        return {"kind": "leader_note", "view": view, "at": paper(note.at), "outward": list(note.toward),
                "text": note.text, "local": True}
    found = thread(note.nominal)
    return {"kind": "thread", "view": view, "center": paper(note.center), "major": found.nominal / 2,
            "minor": found.minor / 2, "internal": note.internal, "text": None}


def conventional_image(spec, note):
    """Lines of a ConventionalNote on the side view (the section when there is one). Each carries `extent`, so the
    sheet makes room for it as for the parts."""
    from . import fasteners as library
    f = next((g for g in spec.features if g.id == note.fastener and isinstance(g, Fastener)), None)
    if f is None or f.kind not in ("bolt", "stud", "screw", "cheese_screw", "countersunk_screw"):
        raise ValueError(f"{note.fastener}: умовне зображення будується для болта, шпильки чи гвинта (op fastener).")
    if f.axis != "z":
        raise ValueError(f"{f.id}: умовне зображення — лише для кріплення з віссю z.")
    view = "section" if section_bands(spec) else "front"
    x, y, z0 = note.at.x, note.at.y, note.at.z
    k = note.scale
    d, t = f.size * k, note.plate * k
    w = max(1.5 * d, 12.0)
    paper = VIEW_OF["front"]
    lines = []

    def line(a, b, kind="conventional"):
        lines.append({"kind": kind, "view": view, "start": paper((a[0], y, a[1])), "end": paper((b[0], y, b[1])),
                      "extent": True})

    def box(bottom, height):
        for a, b in (((x - w, bottom), (x + w, bottom)), ((x + w, bottom), (x + w, bottom + height)),
                     ((x + w, bottom + height), (x - w, bottom + height)), ((x - w, bottom + height), (x - w, bottom))):
            line(a, b)

    def cross(cz, size):
        line((x - size, cz - size), (x + size, cz + size))
        line((x - size, cz + size), (x + size, cz - size))

    # The lower part: a plate δ for a bolt, a body deep enough for the screwed end of a stud or a screw.
    depth = (library.screwed_end(f.size, f.screwed) * k if f.kind == "stud"
             else f.length * k - t if f.kind != "bolt" else 0)
    lower = t if f.kind == "bolt" else max(t, depth + 0.5 * d)
    top = z0 + lower + t
    box(z0, lower)
    box(z0 + lower, t)
    reach = 0.4 * d
    if f.kind == "bolt":
        line((x, z0 - reach), (x, top + 2 * reach))
        line((x - d / 2, z0 - reach), (x + d / 2, z0 - reach))  # «T»: the head
        line((x - 0.35 * d, top + 0.12 * d), (x + 0.35 * d, top + 0.12 * d))  # the washer: a short bar
        cross(top + reach, 0.3 * d)  # «X»: the nut
    elif f.kind == "stud":
        line((x, top - t - depth), (x, top + 2 * reach))
        line((x - 0.25 * d, top - t - 0.15 * d), (x + 0.25 * d, top - t + 0.15 * d))  # the screwed end's tick
        line((x - 0.35 * d, top + 0.12 * d), (x + 0.35 * d, top + 0.12 * d))
        cross(top + reach, 0.3 * d)
    else:
        line((x, top), (x, top - f.length * k))
        if f.kind == "countersunk_screw":  # «Y»: the countersunk head
            line((x, top), (x - d / 2, top + d / 2))
            line((x, top), (x + d / 2, top + d / 2))
        else:
            line((x, top), (x, top + reach))
            line((x - d / 2, top + reach), (x + d / 2, top + reach))
    # Under the image, the sign of the fastener seen along its axis, as the sample sheet of the guide shows it
    # (after ГОСТ 2.315 черт. 2): a diamond with a cross for a bolt or stud with its nut, a circle with a slanted
    # cross for a slotted screw.
    from math import cos as _cos, pi, sin as _sin
    centre, r = z0 - 0.4 * d - d, 0.6 * d
    if f.kind in ("bolt", "stud"):
        corners = [(x, centre + r), (x + r, centre), (x, centre - r), (x - r, centre)]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            line(a, b)
        line((x - r, centre), (x + r, centre))
        line((x, centre - r), (x, centre + r))
    else:
        ring = [(x + r * _cos(2 * pi * i / 24), centre + r * _sin(2 * pi * i / 24)) for i in range(25)]
        for a, b in zip(ring, ring[1:]):
            line(a, b)
        reach45 = r * 0.7071
        line((x - reach45, centre - reach45), (x + reach45, centre + reach45))
        line((x - reach45, centre + reach45), (x + reach45, centre - reach45))
    return lines


def end_view_dimensions(spec, f):
    """The view along an item's axis beside an assembly (an item with axis y, seen on the front view or the
    section): across flats S and the circumscribed ⌀D* of a hexagon, the outer ⌀ of a washer or a round head —
    from the tables, checked against the built solid's extent on that view."""
    from math import cos, radians
    from . import fasteners as library
    view = "section" if section_bands(spec) else "front"
    x, z = f.base.x, f.base.z
    front = VIEW_OF["front"]
    box = build_all(spec)[0][f.id].BoundingBox()
    notes, expected = [], {}

    def size(a, b, value, side, prefix="", suffix="", row=0):
        notes.append({"kind": "linear", "view": view, "start": front(a), "end": front(b), "value": value,
                      "side": side, "item": True, "local": True, "row": row, **({"prefix": prefix} if prefix else {}),
                      **({"suffix": suffix} if suffix else {})})

    if f.kind in ("bolt", "nut"):
        s = library.hex_dims(f.size, f.proportions)[0]
        corner = s / cos(radians(30))
        # turned(): the local y of the hexagon (its flats) becomes −z, so the flats are horizontal on this view.
        # S from the ends of the flats outwards, clear of the corners; D* a reference size (ГОСТ 2.307 п. 1.6) to
        # a tenth, as the guide's table writes it.
        size((x - corner / 4, 0, z - s / 2), (x - corner / 4, 0, z + s / 2), s, "right", row=1)
        size((x + corner / 2, 0, z - s / 2), (x - corner / 2, 0, z - s / 2), round(corner, 1), "below", "⌀", "*")
        expected.update(S_mm=s, D_mm=round(corner, 3))
        width, height = corner, s
    else:
        outer = (library.washer_dims(f.size, f.proportions)[1] if f.kind == "washer" else
                 library.CHEESE[f.size][0] if f.kind == "cheese_screw" else library.COUNTERSUNK[f.size][0])
        size((x + outer / 2, 0, z - outer / 2), (x - outer / 2, 0, z - outer / 2), outer, "below", "⌀")
        expected["D_mm"] = outer
        width = height = outer
    # A slot across a round head trims its box in one direction: a round item is checked by its larger extent.
    seen = (box.xlen, box.zlen) if f.kind in ("bolt", "nut") else (max(box.xlen, box.zlen),) * 2
    if abs(seen[0] - width) > 1e-3 or abs(seen[1] - height) > 1e-3:
        raise ValueError(f"{f.id}: розміри з таблиці не збігаються з видом уздовж осі ({box.xlen:g} × {box.zlen:g}).")
    return notes, {"name": "item_dimensions", "passed": True, "feature": f.id, "view": "along the axis", **expected}


def item_dimensions(spec, note, shape):
    """Linear dimensions of a library fastener drawn alone, and the check that they bound the built solid."""
    from . import fasteners as library
    f = next((g for g in spec.features if g.id == note.item and isinstance(g, Fastener)), None)
    if f is None:
        raise ValueError(f"{note.item}: конструктивне зображення будується лише для op fastener.")
    beside = any(p.feature == f.id and not p.listed for p in spec.parts)
    if not beside and (spec.output != f.id or spec.parts):
        raise ValueError(f"{f.id}: конструктивне зображення — окреме креслення виробу (output = «{f.id}» без "
                         "parts) або зображення поруч зі складанням (деталь parts з listed: false).")
    if beside and f.axis == "y":
        return end_view_dimensions(spec, f)
    if f.axis != "z" or (f.kind in library.RODS and not f.up):
        raise ValueError(f"{f.id}: для конструктивного зображення вісь — z, стрижень — угору (up = true).")
    x, y, z = f.base.x, f.base.y, f.base.z
    front, top = VIEW_OF["front"], VIEW_OF["top"]
    side_view = "section" if beside and section_bands(spec) else "front"
    box = (build_all(spec)[0][f.id] if beside else shape).BoundingBox()
    notes, expected = [], {}
    # Beside an assembly the sizes stand off the item itself, not off the edge of the whole view.
    local = {"local": True} if beside else {}

    def axial(low, high, at, side, row=0):
        notes.append({"kind": "linear", "view": side_view, "start": front((at, y, low)), "end": front((at, y, high)),
                      "value": round(high - low, 6), "side": side, "row": row, "item": True, **local})

    def across(width, level, side, prefix=""):
        notes.append({"kind": "linear", "view": side_view, "start": front((x + width / 2, y, level)),
                      "end": front((x - width / 2, y, level)), "value": width, "side": side, "item": True,
                      **({"prefix": prefix} if prefix else {}), **local})

    def flats(width):
        notes.append({"kind": "linear", "view": "top", "start": top((x, y - width / 2, 0)),
                      "end": top((x, y + width / 2, 0)), "value": width, "side": "left", "item": True, **local})

    size = f.size
    if f.kind in library.RODS:
        tip = z + f.length
        axial(z, tip, x - size / 2, "right", 1)
        thread = library.thread_length(f.kind, size, f.length, f.extended_thread, f.proportions)
        if thread < f.length - library.head_depth(f.kind, size) - 1e-9:  # threaded all along: l says it already
            axial(tip - thread, tip, x - size / 2, "right")
        expected["l_mm"] = f.length
        if beside:
            # The thread named on the side view as on the guide's sheet (M20 over the rod's end).
            across(size, tip, "above", "M")
        if f.kind == "stud":
            buried = library.screwed_end(size, f.screwed)
            axial(z - buried, z, x + size / 2, "left")
            expected["b1_mm"] = buried
            low = z - buried
        elif f.kind == "countersunk_screw":
            diameter, _ = library.COUNTERSUNK[size]
            across(diameter, z, "below")
            expected["D_mm"] = diameter
            low = z
        else:
            head = {"bolt": lambda: library.hex_dims(size, f.proportions)[1], "screw": lambda: library.SCREW[size][1],
                    "cheese_screw": lambda: library.CHEESE[size][1]}[f.kind]()
            axial(z - head, z, x + size / 2, "left")
            expected["k_mm"] = head
            if f.kind == "bolt":
                flats(library.hex_dims(size, f.proportions)[0])
                expected["S_mm"] = library.hex_dims(size, f.proportions)[0]
            else:
                diameter = library.CHEESE[size][0] if f.kind == "cheese_screw" else library.SCREW[size][0]
                across(diameter, z - head, "below")
                expected["D_mm"] = diameter
            low = z - head
        expected["b_mm"] = thread
        extent = (low, tip)
    elif f.kind in library.NUTS:
        height = library.nut_height(f.kind, size, f.proportions)
        across_flats = {"nut": lambda: library.hex_dims(size, f.proportions)[0], "slotted_nut": lambda: library.SLOTTED[size][0]}.get(
            f.kind, lambda: library.LOW[size][0])()
        start = z if f.up else z - height
        axial(start, start + height, x - across_flats / 2, "right")
        flats(across_flats)
        expected.update(m_mm=height, S_mm=across_flats)
        extent = (start, start + height)
    else:
        if f.kind == "washer":
            _, outer, thickness = library.washer_dims(size, f.proportions)
        else:
            bore, width, thickness = library.spring(size, f.series)
            outer = bore + 2 * width
        start = z if f.up else z - thickness
        axial(start, start + thickness, x - outer / 2, "right")
        across(outer, start, "below")
        expected.update(s_mm=thickness, outer_mm=outer)
        extent = (start, start + thickness)
    passed = abs(box.zmin - extent[0]) < 1e-6 and abs(box.zmax - extent[1]) < 1e-6
    if not passed:
        raise ValueError(f"{f.id}: розміри з таблиці не збігаються з побудованим виробом (z {box.zmin:g}…{box.zmax:g}).")
    return notes, {"name": "item_dimensions", "passed": True, "feature": f.id, **expected,
                   "note": "Розміри — з таблиць стандарту; осьова протяжність звірена з побудованим тілом. Фаски "
                           "(якщо chamfered) — співвідношення навчальних креслень, їх не розмірено."}


def cotter_checks(spec, used):
    """For each low slotted or castle nut of the assembly, whether a cotter pin of the size ГОСТ 5919-73 recommends
    for it is among the parts — asked only when the assembly has cotter pins at all."""
    from . import fasteners
    from . import pins
    cotters = [f for f in spec.features if isinstance(f, Pin) and f.kind == "cotter" and f.id in used]
    if not cotters:
        return []
    found = []
    for f in spec.features:
        if isinstance(f, Fastener) and f.id in used and f.kind in ("low_slotted_nut", "castle_nut"):
            wanted = fasteners.recommended_cotter(f.kind, f.size)
            given = [(c.size, c.length) for c in cotters]
            # The standard calls the size recommended, so a mismatch is reported, not refused.
            found.append({"name": "cotter_matches_nut", "passed": wanted in given, "advisory": True, "feature": f.id,
                          "recommended": pins.designation("cotter", *wanted),
                          "note": "Рекомендований шплінт — з табл. 1 ГОСТ 5919-73; положення шплінта щодо прорізу "
                                  "не перевіряється, лише відсутність спільного об’єму з іншими деталями."})
    return found


# The view along each axis and where its viewer stands (the HLR projector looks from +direction).
END_VIEW = {"z": ("top", 1), "y": ("front", 1), "x": ("right", -1)}


def end_threads(spec, f, used, solids):
    """ГОСТ 2.311 on the view along a library item's axis: the thin ¾ arc of the minor diameter on a rod's end, of
    the major one in a nut's free bore — only when the ray from that end to the viewer meets no other part. A bolt
    in a nut fills its bore: then the bolt's thread is the one seen."""
    from . import fasteners as library
    if f.kind in ("washer", "spring_washer"):
        return []
    cq = _kernel()
    view, eye = END_VIEW[f.axis]
    sign = 1 if f.up else -1
    base = (f.base.x, f.base.y, f.base.z)
    half, inner = f.size / 2, library.minor(f.size, f.pitch) / 2
    if f.kind in library.NUTS:
        height = library.nut_height(f.kind, f.size, f.proportions)
        # The ray starts at the far face of the nut, so a rod in the bore is met on the way.
        near = f.base.z + (sign * height if sign == eye else 0)
        start = f.base.z + (0 if sign == eye else sign * height)
        candidates = [(near, start, True)]
    else:
        tip = f.base.z + sign * f.length
        buried = f.base.z - sign * library.screwed_end(f.size, f.screwed) if f.kind == "stud" else None
        candidates = [(tip, tip, False)] if sign == eye else ([(buried, buried, False)] if buried is not None else [])
    others = [solids[name] for name in used if name != f.id and name in solids]
    around = cq.Compound.makeCompound(others) if others else None
    found = []
    for near, start, internal in candidates:
        if around is not None:
            box = around.BoundingBox()
            reach = max(box.xlen, box.ylen, box.zlen) + abs(start) + 10
            ray = (cq.Workplane("XY", origin=(f.base.x, f.base.y, start + eye * 1e-3)).circle(inner * 0.5)
                   .extrude(eye * reach).val())
            common = turned_shape(cq, f.axis, base, ray).intersect(around)
            if common.Solids() and common.Volume() > 1e-6:
                continue
        centre = VIEW_OF[view](turned(f.axis, base, (f.base.x, f.base.y, near)))
        found.append({"kind": "thread", "view": view, "center": centre, "major": half,
                      "minor": inner, "internal": internal, "text": None})
    return found


def bearing_demo(bore_radius: float = 26, number: int = 205):
    """A housing with a bore ⌀52, a shaft ⌀25 and the bearing 205 (ГОСТ 8338-75) between them, section A–A."""
    return CadSpec.model_validate({"features": [
        {"id": "block", "op": "extrude", "z": 0, "height": 25,
         "profile": {"kind": "polygon", "vertices": [[-40, -40], [40, -40], [40, 40], [-40, 40]]}},
        {"id": "bore", "op": "extrude", "z": -1, "height": 27,
         "profile": {"kind": "circle", "center": [0, 0], "radius": bore_radius}},
        {"id": "housing", "op": "cut", "left": "block", "right": "bore"},
        {"id": "shaft", "op": "extrude", "z": -10, "height": 50, "profile": {"kind": "circle", "center": [0, 0], "radius": 12.5}},
        {"id": "bearing", "op": "bearing", "number": number, "base": {"x": 0, "y": 0, "z": 5}}],
        "output": "housing", "section_y": 0,
        "parts": [{"feature": "housing", "name": "Корпус"}, {"feature": "shaft", "name": "Вал"}, {"feature": "bearing"}]})


def crosswise_demo():
    """A block with a hole along x and a bolt M10×80 through it, washer and nut on the far side, section A–A."""
    return CadSpec.model_validate({"features": [
        {"id": "block", "op": "extrude", "z": 0, "height": 40,
         "profile": {"kind": "polygon", "vertices": [[-30, -20], [30, -20], [30, 20], [-30, 20]]}},
        {"id": "hole", "op": "extrude", "axis": "x", "z": -31, "height": 62,
         "profile": {"kind": "circle", "center": [0, 20], "radius": 5.5}},
        {"id": "body", "op": "cut", "left": "block", "right": "hole"},
        {"id": "bolt", "op": "fastener", "kind": "bolt", "size": 10, "length": 80, "axis": "x",
         "base": {"x": -30, "y": 0, "z": 20}},
        {"id": "washer", "op": "fastener", "kind": "washer", "size": 10, "axis": "x", "base": {"x": 30, "y": 0, "z": 20}},
        {"id": "nut", "op": "fastener", "kind": "nut", "size": 10, "axis": "x", "base": {"x": 32, "y": 0, "z": 20}}],
        "output": "body", "section_y": 0,
        "parts": [{"feature": "body", "name": "Корпус"}, {"feature": "bolt"}, {"feature": "washer"}, {"feature": "nut"}]})


def threaded_joints(sheet):
    """The features, parts and annotations of a JointsSheet (see its docstring)."""
    from math import ceil, cos, radians, tan
    from . import fasteners as library
    if sheet.proportions is None:
        raise ValueError("Перш ніж креслити, запитайте користувача, які розміри брати, і передайте відповідь у "
                         "template.proportions: gost — усі розміри за чинними ГОСТ (гайка М16 — 14,8 мм, ГОСТ "
                         "5915-70 у чинній редакції); course — таблиці методички М16–М24 для конструктивного "
                         "шпилькового з'єднання (гайка М16 — 13 мм) і її співвідношення від d (0,7d, 0,8d, 0,15d, "
                         "2,2d) для спрощених. Самі не вибирайте.")
    d, plate, screw_d = sheet.size, sheet.plate, sheet.screw_size
    simple, constructive = ("gost", "gost") if sheet.proportions == "gost" else ("relative", "course")
    for size, standard in ((d, "болта, шпильки, гайки й шайби"), (screw_d, "гвинта")):
        if size not in library.CLEARANCE:
            raise ValueError(f"Отвору під М{size} {standard} у ГОСТ 11284-75 у рушії немає.")
    if sheet.proportions == "course":
        library._course(d)
    across, _, nut = library.hex_dims(d, constructive)
    washer = library.washer_dims(d, constructive)[2]
    simple_washer = library.washer_dims(d, simple)[2]
    across = max(across, library.hex_dims(d, simple)[0])

    def series_length(kind, wanted, given, formula):
        if given is not None:
            library.check(kind, d, given)
            return given
        fitting = [l for l in library.LENGTHS[kind][d] if l >= wanted - 1e-9]
        if not fitting:
            raise ValueError(f"За формулою {formula} = {wanted:g} мм — довше за ряд {library.STANDARD[kind]} для М{d}.")
        return fitting[0]

    bolt = series_length("bolt", 2 * plate + washer + nut + 0.25 * d, sheet.bolt_length, "L = δ₁ + δ₂ + s + m + 0,25d")
    stud = series_length("stud", plate + washer + nut + 0.25 * d, sheet.stud_length, "l = δ + s + m + 0,25d")
    library.check(sheet.screw, screw_d, sheet.screw_length)
    course = sheet.proportions == "course"
    # The guide draws the hole under a thread ⌀0,85d and a through hole ⌀1,1d; by the standards they are the
    # thread's d1 (its conventional drawing) and a row of ГОСТ 11284. In a joint the hole stays d1: 0,85d is less
    # than the stud's d1 (17 < 17,29 for М20), and the stud would cut into the body; 0,85d is drawn on the socket's
    # own images, where no stud stands.
    drill_radius = lambda size: library.minor(size) / 2
    guide_drill = lambda size: 0.85 * size / 2 if course else library.minor(size) / 2
    hole_radius = lambda size: 1.1 * size / 2 if course else library.clearance(size, sheet.hole_row) / 2
    half = float(max(30, ceil(across + 6)))  # whole millimetres: the parts' width is a size on the sheet
    pitch = 2 * half + 20
    xs = (-pitch, 0.0, pitch)
    block = lambda cx: {"kind": "polygon", "vertices": [[cx - half, -25], [cx + half, -25], [cx + half, 25], [cx - half, 25]]}
    hole = lambda cx, z, h, r: {"op": "extrude", "z": z, "height": h,
                                "profile": {"kind": "circle", "center": [cx, 0], "radius": r}}

    def socket(tag, cx, size, engaged):
        """A blind tapped hole from z = 0 down: thread to engaged + 0,25d, drill to engaged + 0,5d, the 120° point."""
        thread, drill = engaged + 0.25 * size, engaged + 0.5 * size
        if drill - thread > library.undercut(size) + 1e-9:
            raise ValueError(f"Недоріз {drill - thread:g} мм більший за a = {library.undercut(size):g} ГОСТ 10549.")
        r = drill_radius(size)
        tip = -drill - r * tan(radians(30))
        body_depth = ceil(-tip + max(10.0, 0.5 * size))
        return ([{"id": f"blank{tag}", "op": "extrude", "z": -body_depth, "height": body_depth, "profile": block(cx)},
                 {"id": f"drill{tag}", **hole(cx, -drill, drill + 1, r)},
                 {"id": f"point{tag}", "op": "revolve", "center": [cx, 0],
                  "profile": {"kind": "polygon", "vertices": [[0, tip], [r, -drill], [0, -drill]]}},
                 {"id": f"socket{tag}", "op": "union", "left": f"drill{tag}", "right": f"point{tag}"},
                 {"id": f"body{tag}", "op": "cut", "left": f"blank{tag}", "right": f"socket{tag}"}],
                {"kind": "thread", "feature": f"drill{tag}", "nominal": size, "depth": thread})

    def cover(tag, cx, size, countersunk=False):
        r = hole_radius(size)
        found = [{"id": f"plate{tag}", "op": "extrude", "z": 0, "height": plate, "profile": block(cx)},
                 {"id": f"hole{tag}", **hole(cx, -1, plate + 2, r)}]
        tool = f"hole{tag}"
        if countersunk:
            head = library.COUNTERSUNK[size][0] / 2
            found += [{"id": f"sink{tag}", "op": "revolve", "center": [cx, 0], "profile": {"kind": "polygon",
                       "vertices": [[0, plate - head], [head, plate], [head, plate + 1], [0, plate + 1]]}},
                      {"id": f"tool{tag}", "op": "union", "left": f"hole{tag}", "right": f"sink{tag}"}]
            tool = f"tool{tag}"
        return found + [{"id": f"cover{tag}", "op": "cut", "left": f"plate{tag}", "right": tool}]

    bx, sx, vx = xs
    bolt_hole = hole_radius(d)
    features = [
        {"id": "a1", "op": "extrude", "z": 0, "height": plate, "profile": block(bx)},
        {"id": "a2", "op": "extrude", "z": plate, "height": plate, "profile": block(bx)},
        {"id": "ha", **hole(bx, -1, 2 * plate + 2, bolt_hole)},
        {"id": "plate1", "op": "cut", "left": "a1", "right": "ha"},
        {"id": "plate2", "op": "cut", "left": "a2", "right": "ha"},
        {"id": "bolt", "op": "fastener", "kind": "bolt", "size": d, "length": bolt, "simplified": True,
         "proportions": simple, "base": {"x": bx, "y": 0, "z": 0}},
        {"id": "washer", "op": "fastener", "kind": "washer", "size": d, "proportions": simple,
         "base": {"x": bx, "y": 0, "z": 2 * plate}},
        {"id": "nut", "op": "fastener", "kind": "nut", "size": d, "proportions": simple,
         "base": {"x": bx, "y": 0, "z": 2 * plate + simple_washer}}]
    stud_socket, stud_thread = socket("_s", sx, d, library.screwed_end(d, sheet.screwed))
    features += stud_socket + cover("_s", sx, d) + [
        {"id": "stud", "op": "fastener", "kind": "stud", "size": d, "length": stud, "screwed": sheet.screwed,
         "chamfered": True, "proportions": constructive, "base": {"x": sx, "y": 0, "z": 0}},
        {"id": "washer2", "op": "fastener", "kind": "washer", "size": d, "proportions": constructive,
         "base": {"x": sx, "y": 0, "z": plate}},
        {"id": "nut2", "op": "fastener", "kind": "nut", "size": d, "chamfered": True, "proportions": constructive,
         "base": {"x": sx, "y": 0, "z": plate + washer}}]
    countersunk = sheet.screw == "countersunk_screw"
    engaged = sheet.screw_length - plate
    if engaged <= 0:
        raise ValueError(f"Гвинт довжиною {sheet.screw_length:g} мм не проходить крізь деталь δ = {plate:g} мм.")
    screw_socket, screw_thread = socket("_v", vx, screw_d, engaged)
    features += screw_socket + cover("_v", vx, screw_d, countersunk) + [
        {"id": "screw", "op": "fastener", "kind": sheet.screw, "size": screw_d, "length": sheet.screw_length,
         "simplified": True, "up": False, "base": {"x": vx, "y": 0, "z": plate}}]
    names = (("plate1", "Пластина"), ("plate2", "Пластина"), ("body_s", "Корпус"), ("cover_s", "Пластина"),
             ("body_v", "Корпус"), ("cover_v", "Пластина"))
    annotations = [stud_thread, screw_thread]
    if sheet.conventional:
        # Under the joints, clear of the deepest body: ГОСТ 2.315 conventional images, one per joint.
        bottom = min(f["z"] for f in features if f["id"].startswith("blank"))
        k = 0.5  # signs, not sizes: drawn at half size to stay on the sheet
        tallest = k * (plate + max(plate, library.screwed_end(d, sheet.screwed) + 0.5 * d,
                                   sheet.screw_length - plate + 0.5 * screw_d) + 0.8 * d)
        level = bottom - 12 - tallest
        annotations += [{"kind": "conventional", "fastener": name, "plate": plate, "scale": k,
                         "at": {"x": cx, "y": 0, "z": level}} for name, cx in (("bolt", bx), ("stud", sx), ("screw", vx))]
    extra_parts = []
    # Sheet positions: `px` runs right on the sheet (world −x), z up; the joints stand around px = 0.
    at = lambda px, z: {"x": -px, "y": 0, "z": z}
    num = lambda v: f"{v:g}".replace(".", ",")
    sizes = (16, 18, 20, 22, 24)

    def small_table(left, top, caption, rows):
        """A caption and a table of the guide's kind (dн across, a row per value), its top-left at (left, top)."""
        annotations.append({"kind": "text", "at": at(left, top), "text": caption, "size": 2.5})
        annotations.append({"kind": "table", "at": at(left, top - 1.5), "widths": [14, 9, 9, 9, 9, 9],
                            "rows": [["dн, мм", *map(num, sizes)], *rows], "height": 5, "size": 2.5})
        return top - 1.5 - 5 * (len(rows) + 1) - 6

    joints_top = max(bolt, stud, plate + washer + nut, plate + library.CHEESE.get(screw_d, (0, 0))[1], 2 * plate)
    if sheet.items:
        b1 = library.screwed_end(d, sheet.screwed)
        head = library.hex_dims(d, constructive)[1]
        corner = across / cos(radians(30))
        screw_head = (library.CHEESE[screw_d][1] if sheet.screw == "cheese_screw" else 0)
        screw_width = (library.CHEESE if sheet.screw == "cheese_screw" else library.COUNTERSUNK)[screw_d][0]
        tables_room = 84 if sheet.guide else 0
        low = joints_top + 24 + tables_room
        row = (("item_bolt", {"kind": "bolt", "size": d, "length": bolt, "proportions": constructive}, corner,
                low + head, f"Болт М{d}×{num(bolt)}.58 {library.STANDARD['bolt']}"),
               ("item_stud", {"kind": "stud", "size": d, "length": stud, "screwed": sheet.screwed,
                              "proportions": constructive}, d, low + b1,
                f"Шпилька М{d}×{num(stud)}.58 {library.STUD_STANDARD[sheet.screwed]}"),
               ("item_screw", {"kind": sheet.screw, "size": screw_d, "length": sheet.screw_length}, screw_width,
                low + screw_head, f"Гвинт 2М{screw_d}×{num(sheet.screw_length)}.58 {library.STANDARD[sheet.screw]}"),
               ("item_nut", {"kind": "nut", "size": d, "proportions": constructive}, corner, low,
                f"Гайка М{d}.5 {library.STANDARD['nut']}"),
               ("item_washer", {"kind": "washer", "size": d, "proportions": constructive},
                library.washer_dims(d, constructive)[1], low, f"Шайба {d}.01.019 {library.STANDARD['washer']}"))
        gap = 20.0 if sheet.guide else 9.5  # room for the sizes either side
        span = sum(4 * gap + (1 if item["kind"] == "stud" else 2) * width for _, item, width, _, _ in row)
        cursor = -span / 2
        slots = []
        title_top = low
        for name, item, width, base, title in row:
            start = cursor
            if item["kind"] == "stud":
                cursor += gap
            cursor += width / 2 + gap
            features.append({"id": name, "op": "fastener", **item, "chamfered": item["kind"] != "washer",
                             "base": at(cursor, base)})
            annotations.append({"kind": "item", "item": name})
            extra_parts.append({"feature": name, "listed": False})
            centre = cursor
            cursor += width / 2 + gap
            if item["kind"] == "stud":
                cursor += gap
            else:
                # Beside it, the item turned to the viewer: its view along the axis (hexagon, head, ring).
                seen = across if item["kind"] in ("bolt", "nut") else width
                cursor += width / 2 + gap
                features.append({"id": f"{name}_end", "op": "fastener", **item,
                                 "chamfered": item["kind"] != "washer", "axis": "y", "up": False,
                                 "base": at(cursor, low + seen / 2)})
                annotations.append({"kind": "item", "item": f"{name}_end"})
                extra_parts.append({"feature": f"{name}_end", "listed": False})
                cursor += width / 2 + gap
            slots.append((item, start, cursor, centre, base))
            if sheet.guide:
                tip = base + item.get("length", library.nut_height("nut", d, constructive)
                                       if item["kind"] == "nut" else library.washer_dims(d, constructive)[2])
                title_top = max(title_top, max(tip, low + 40) + 18)
                annotations.append({"kind": "text", "at": at((start + cursor) / 2, max(tip, low + 40) + 18),
                                    "text": "√ " + title, "size": 3.5, "center": True, "underline": True})
        if sheet.guide:
            c = library.chamfer_size(d, None, constructive)
            radius = library.COURSE[d][3] if course else library.head_radius(d)
            for item, start, end, centre, base in slots:
                kind = item["kind"]
                if kind == "bolt":
                    tip = base + bolt
                    annotations += [{"kind": "label", "at": at(centre - d / 2, tip), "toward": [-0.6, -0.8],
                                     "text": f"{num(c)}×45°"},
                                    {"kind": "label", "at": at(centre + d / 2, base), "toward": [0.6, -0.8],
                                     "text": f"R{num(radius)}"}]
                    top = low - 20
                    top = small_table(start, top, "Висота головки болта",
                                      [["H", *(num(library.hex_dims(s, constructive)[1]) for s in sizes)]])
                    top = small_table(start, top, "Довжина нарізки різьби",
                                      [["l₀", *(num(library.COURSE[s][2] if course else
                                                     library._thread_length("bolt", s, 100)) for s in sizes)]])
                    small_table(start + 70, low - 20, "Розмір фаски під нарізку різьби",
                                [["c", *(num(library.chamfer_size(s, None, constructive)) for s in sizes)]])
                    small_table(start + 70, low - 20 - 22.5, "Радіус галтелі болта",
                                [["r", *(num(library.COURSE[s][3] if course else library.head_radius(s))
                                         for s in sizes)]])
                elif kind == "stud":
                    tip = base + stud
                    annotations += [{"kind": "label", "at": at(centre - d / 2, tip), "toward": [-0.6, -0.8],
                                     "text": f"{num(c)}×45°, 2 фаски"},
                                    {"kind": "text", "at": at(start, low - 20), "size": 3.5,
                                     "text": "L = δ + Hг + Sш + 0,25dн"},
                                    {"kind": "text", "at": at(start, low - 27), "size": 3.5,
                                     "text": "l₀ = L − 0,5dн" if course else "b — за ГОСТ 22032-76"}]
                elif kind == "nut":
                    top = small_table(start, low - 20, "Висота гайки",
                                      [["Hг", *(num(library.hex_dims(s, constructive)[2]) for s in sizes)]])
                    top = small_table(start, top, "Розмір під гайковий ключ",
                                      [["S", *(num(library.hex_dims(s, constructive)[0]) for s in sizes)]])
                    small_table(start + 70, low - 20, "Діаметр кола описаного навколо шестикутника",
                                [["D*", *(num(round(library.hex_dims(s, constructive)[0] / cos(radians(30)), 1))
                                          for s in sizes)]])
                    small_table(start + 70, low - 20 - 22.5, "Діаметр фасочного кола",
                                [["0,95S", *(num(round(0.95 * library.hex_dims(s, constructive)[0], 1))
                                             for s in sizes)]])
                elif kind == "washer":
                    small_table(start, low - 20, "Розміри шайб",
                                [[label, *(num(library.washer_dims(s, constructive)[i]) for s in sizes)]
                                 for label, i in (("d₁", 0), ("d₂", 1), ("Sш", 2))])
            annotations.append({"kind": "text", "at": at(-span / 2, low - 20 - 50), "size": 3.5,
                                "text": "L = δ₁ + δ₂ + Hг + Sш + 0,25dн (болт)"})
    if sheet.guide:
        # Sizes of the joints themselves: plates, lengths, holes.
        bpx, spx, vpx = -bx, -sx, -vx
        annotations += [
            {"kind": "size", "start": at(bpx + half, 0), "end": at(bpx + half, plate), "side": "right"},
            {"kind": "size", "start": at(bpx + half, plate), "end": at(bpx + half, 2 * plate), "side": "right"},
            {"kind": "size", "start": at(bpx - half, 0), "end": at(bpx - half, bolt), "side": "left"},
            {"kind": "size", "start": at(bpx - bolt_hole, 2 * plate), "end": at(bpx + bolt_hole, 2 * plate),
             "side": "above", "row": 2, "prefix": "⌀"},
            {"kind": "size", "start": at(spx + half, 0), "end": at(spx + half, plate), "side": "right"},
            {"kind": "size", "start": at(spx - half, -library.screwed_end(d, sheet.screwed)),
             "end": at(spx - half, 0), "side": "left"},
            {"kind": "size", "start": at(vpx - half, 0), "end": at(vpx - half, plate), "side": "left"},
            {"kind": "text", "at": at(0, joints_top + 14), "text": "√ З'єднання", "size": 3.5, "center": True,
             "underline": True}]
        # «Гніздо під шпильку»: the drilled hole and the tapped one, each with its view along the axis.
        drill_depth = library.screwed_end(d, sheet.screwed) + 0.5 * d
        thread_depth = library.screwed_end(d, sheet.screwed) + 0.25 * d
        r = guide_drill(d)
        point_depth = drill_depth + r * tan(radians(30))
        depth = ceil(point_depth + 10)
        first = max(bpx, spx, vpx) + half + 45
        for tag, px, tapped in (("_g1", first, False), ("_g2", first + 70, True)):
            features += [
                {"id": f"gb{tag}", "op": "extrude", "z": -depth, "height": depth,
                 "profile": {"kind": "polygon", "vertices": [[-px - 25, -20], [-px + 25, -20], [-px + 25, 20],
                                                             [-px - 25, 20]]}},
                {"id": f"gd{tag}", "op": "extrude", "z": -drill_depth, "height": drill_depth + 1,
                 "profile": {"kind": "circle", "center": [-px, 0], "radius": r}},
                {"id": f"gp{tag}", "op": "revolve", "center": [-px, 0], "profile": {"kind": "polygon", "vertices": [
                    [0, -point_depth], [r, -drill_depth], [0, -drill_depth]]}},
                {"id": f"gs{tag}", "op": "union", "left": f"gd{tag}", "right": f"gp{tag}"},
                {"id": f"socket{tag}", "op": "cut", "left": f"gb{tag}", "right": f"gs{tag}"},
                # Its view along the hole, behind the section plane so that it is seen, not cut.
                {"id": f"vb{tag}", "op": "extrude", "axis": "y", "z": -30, "height": 20,
                 "profile": {"kind": "polygon", "vertices": [[-px - 25, -depth - 70], [-px + 25, -depth - 70],
                                                             [-px + 25, -depth - 20], [-px - 25, -depth - 20]]}},
                {"id": f"vh{tag}", "op": "extrude", "axis": "y", "z": -31, "height": 22,
                 "profile": {"kind": "circle", "center": [-px, -depth - 45], "radius": r}},
                {"id": f"view{tag}", "op": "cut", "left": f"vb{tag}", "right": f"vh{tag}"}]
            extra_parts += [{"feature": f"socket{tag}", "name": "Гніздо", "listed": False},
                            {"feature": f"view{tag}", "name": "Гніздо", "listed": False}]
            annotations += [
                {"kind": "size", "start": at(px + 25, 0), "end": at(px + 25, -drill_depth if not tapped else
                                                                     -thread_depth), "side": "right"},
                # The tapped hole is named by its thread across d, the drilled one by its drill.
                {"kind": "size", "start": at(px - (d / 2 if tapped else r), 0),
                 "end": at(px + (d / 2 if tapped else r), 0), "side": "above",
                 **({"prefix": "M"} if tapped else {"prefix": "⌀"})}]
            if tapped:
                annotations += [{"kind": "thread", "feature": f"gd{tag}", "nominal": d, "depth": thread_depth},
                                {"kind": "thread-arc", "center": at(px, -depth - 45), "nominal": d}]
        annotations.append({"kind": "text", "at": at(first + 35, 18), "text": "√ Гніздо під шпильку", "size": 3.5,
                            "center": True, "underline": True})
        small_table(first - 25, -depth - 82, "Діаметр отвору під свердло",
                    [["0,85dн" if course else "d₁", *(num(round(0.85 * s if course else library.minor(s), 2))
                                                     for s in sizes)]])
        small_table(first - 25, -depth - 104, "Діаметр отвору під шпильку",
                    [["1,1dн" if course else "dh", *(num(round(1.1 * s if course else library.clearance(s, sheet.hole_row), 1))
                                                    for s in sizes)]])
        # Left of the joints: the guide's relations for simplified joints.
        left = min(bpx, spx, vpx) - half - 110
        annotations.append({"kind": "text", "at": at(left, 10), "size": 2.5,
                            "text": "Співвідношення для викреслення спрощених різьбових з'єднань"})
        annotations.append({"kind": "table", "at": at(left, 8.5), "widths": [14, 9, 9, 9, 9, 9], "height": 5,
                            "size": 2.5, "rows": [["dн, мм", *map(num, sizes)]]
                            + [[label, *(num(round(k * s, 1)) for s in sizes)]
                               for label, k in (("0,15dн", 0.15), ("0,7dн", 0.7), ("0,8dн", 0.8), ("2dн", 2.0),
                                                ("2,2dн", 2.2))]})
        # Above everything: the table of variants of the assignment (КНГГ03.01, transcribed from its sheet).
        variants = [str(n) for n in range(1, 31)]
        top_of_items = title_top if sheet.items else joints_top + 30
        annotations.append({"kind": "table", "at": at(-span / 2 if sheet.items else -200, top_of_items + 34),
                            "widths": [75, *([10] * 30)], "height": 5, "size": 2.5, "rows": [
                                ["Номер варіанта", *variants],
                                ["Номінальний діаметр різьби болта, шпильки M…",
                                 *(str(sizes[(n - 1) % 5]) for n in range(1, 31))],
                                ["Товщина деталей у з'єднанні δ₁ = δ₂, мм",
                                 *([str(16 + i), 5] for i in range(6))],
                                ["Довжина вкрученого кінця шпильки L1, мм", ["L₁ = 2dн згідно з ГОСТ 22038-76", 10],
                                 ["L₁ = 1,25dн згідно з ГОСТ 22034-76", 10], ["L₁ = dн згідно з ГОСТ 22032-76", 10]],
                                ["Гвинт 2М16×45.58 ГОСТ…", ["1491-80 (циліндрична головка)", 10],
                                 ["1491-80 (циліндрична головка, втоплений у пластину)", 10],
                                 ["17475-80 (конічна головка, втоплений у пластину)", 10]]]})
    if sheet.guide and sheet.conventional:
        bottom = min(f["z"] for f in features if f["id"].startswith("blank"))
        annotations.append({"kind": "text", "at": at(-span / 2 if sheet.items else -200, bottom - 92),
                            "size": 2.5, "text": "Література: Різьбові з'єднання. Методичні вказівки та варіанти "
                            "завдань до розділу креслення для студентів механічних спеціальностей / Укл. "
                            "А. М. Римар, І. Й. Врублевський, І. С. Афтаназів, С. С. Вахновський. — Львів: ЛПІ, "
                            "1990. — 44 с."})
    return {"features": features, "output": "body_s", "section_y": 0,
            "annotations": annotations,
            "parts": [{"feature": f, "name": n} for f, n in names]
            + [{"feature": f} for f in ("bolt", "washer", "nut", "stud", "washer2", "nut2", "screw")] + extra_parts}


def joints_lesson(spec, solids):
    """The steps of a threaded-joints sheet: each adds a group of parts to the section and says how to draw it, with
    the sizes of this variant. Every step is cut and hidden-lined anew with the parts drawn so far."""
    from math import radians
    from . import fasteners as library
    sheet = spec.template
    cq = _kernel()
    d, plate = sheet.size, sheet.plate
    simple, constructive = ("gost", "gost") if sheet.proportions == "gost" else ("relative", "course")
    course = sheet.proportions == "course"
    num = lambda v: f"{v:g}".replace(".", ",")
    parts = {p.feature: p for p in resolved_parts(spec)}
    feature = {f.id: f for f in spec.features}
    b1 = library.screwed_end(d, sheet.screwed)
    s_, k_, m_ = library.hex_dims(d, constructive)
    rs, rk, rm = library.hex_dims(d, simple)
    washer = library.washer_dims(d, constructive)
    bolt = feature["bolt"].length
    stud = feature["stud"].length
    hole = num(round(1.1 * d, 1) if course else library.clearance(d, sheet.hole_row))
    details = [n for n in ("plate1", "plate2", "body_s", "cover_s", "body_v", "cover_v") if n in parts]
    sockets = [n for n in parts if n.startswith(("socket_", "view_"))]
    items = [n for n in parts if n.startswith("item_")]
    groups = [
        ("Деталі з'єднань",
         f"Накресліть пластини δ₁ = δ₂ = {num(plate)} мм і корпуси. Отвори під болт і шпильку — ⌀{hole} мм"
         + (" (1,1dн за методичкою)." if course else f" (ГОСТ 11284, ряд {sheet.hole_row}).")
         + f" Гнізда: свердління на глибину L₁ + 0,5dн = {num(b1 + 0.5 * d)} мм із конусом 120°, різьба — на "
           f"L₁ + 0,25dн = {num(b1 + 0.25 * d)} мм. Деталі штрихуйте під 45°, суміжні — в протилежні боки.",
         details),
        ("Болтове з'єднання — спрощено",
         f"Болт М{d}×{num(bolt)}: L = δ₁ + δ₂ + Sш + Hг + 0,25dн, округлено до ряду ГОСТ 7798. За ГОСТ 2.315 — без "
         "фасок, різьба на всю довжину стрижня тонкою лінією"
         + (f"; головка {num(rk)} = 0,7dн, шайба {num(library.washer_dims(d, simple)[2])} = 0,15dн, гайка "
            f"{num(rm)} = 0,8dн, коло шестигранника 2dн." if course else
            f"; головка {num(rk)}, гайка {num(rm)}, S = {num(rs)} — за ГОСТ 7798 і 5915."),
         ["bolt", "washer", "nut"]),
        ("Шпилькове з'єднання — конструктивно",
         f"Шпилька М{d}×{num(stud)}: вкручений кінець L₁ = {num(b1)} мм ({library.STUD_STANDARD[sheet.screwed]}), "
         f"довжина l = δ + Sш + Hг + 0,25dн. Фаски {num(library.chamfer_size(d, None, constructive))}×45° на обох "
         f"кінцях; гайка Hг = {num(m_)}, S = {num(s_)}, дуги фаски 30° від кола ⌀{num(round(0.95 * s_, 1))} (0,95S); "
         f"шайба ⌀{num(washer[1])}×{num(washer[2])}. Межа різьби вкрученого кінця збігається з площиною деталі.",
         ["stud", "washer2", "nut2"]),
        ("Гвинтове з'єднання",
         f"Гвинт М{sheet.screw_size}×{num(sheet.screw_length)} {library.STANDARD[sheet.screw]}: спрощено, шліц — "
         "одна суцільна лінія по осі, на виді зверху — під 45° (ГОСТ 2.315 п. 7). Різьба в гнізді закінчується "
         "вище дна свердління.",
         ["screw"]),
        ("Гнізда під шпильку",
         f"Окремо: гніздо свердлене (⌀{num(round(0.85 * d, 2) if course else round(library.minor(d), 2))}, глибина "
         f"{num(b1 + 0.5 * d)}) і нарізане (M{d}, різьба на {num(b1 + 0.25 * d)}); на виглядах уздовж осі — коло "
         "отвору й ¾ тонкого кола різьби.",
         sockets),
        ("Конструктивні зображення виробів",
         f"Над з'єднаннями — болт, шпилька, гвинт, гайка й шайба з розмірами з таблиць: головка H = {num(k_)}, "
         f"гайка Hг = {num(m_)}, S = {num(s_)}, D* = {num(round(s_ / cos(radians(30)), 1))}. Біля кожного — вид з "
         "торця. Таблиці й умовні зображення завершують аркуш.",
         items)]
    drawn, steps = [], []
    for title, text, names in groups:
        names = [n for n in names if n in parts]
        if not names:
            continue
        drawn += names
        shown = [solids[n] for n in drawn]
        strokes, _ = cut_section(cq.Compound.makeCompound(shown), spec.section_y,
                                 [(solids[n], parts[n].standard) for n in drawn])
        steps.append((title, text, strokes))
    return steps


def joints_sheet_defaults(sheet):
    """The sheet the template is made for, so that a card or a bare tutor_final_sheet lays it out without the user
    picking a format: everything on A1, items alone on A2, the joints alone on A3."""
    fmt = "A1" if sheet.guide else "A2" if sheet.items or sheet.conventional else "A3"
    return {"format": fmt, "orientation": "landscape", "scale": "1:1", "views": ["section"],
            "specification": "separate", "title_block": "form1", "title": "Різьбові з’єднання",
            "dimensions": False}


def joints_demo(size: int = 16, plate: float = 16, screwed: float = 2, proportions: str = "gost"):
    """The coursework sheet «threaded joints» by its template; the defaults are variant 1 (М16, δ = 16, L1 = 2d)."""
    return CadSpec.model_validate({"template": {"kind": "threaded-joints", "size": size, "plate": plate,
                                                "screwed": screwed, "proportions": proportions}})


def pinned_demo():
    """A plate with an axle ⌀12 held by the cotter pin 3,2×25 (ГОСТ 397-79) through its cross hole and the
    cylindrical pin 6×20 (ГОСТ 3128-70) in a hole of the plate; section A–A."""
    return CadSpec.model_validate({"features": [
        {"id": "plate", "op": "extrude", "z": 0, "height": 10,
         "profile": {"kind": "polygon", "vertices": [[-40, -20], [40, -20], [40, 20], [-40, 20]]}},
        {"id": "seat", "op": "extrude", "z": -1, "height": 12, "profile": {"kind": "circle", "center": [0, 0], "radius": 6}},
        {"id": "pin_hole", "op": "extrude", "z": -1, "height": 12, "profile": {"kind": "circle", "center": [25, 0], "radius": 3}},
        {"id": "bored", "op": "cut", "left": "plate", "right": "seat"},
        {"id": "base_plate", "op": "cut", "left": "bored", "right": "pin_hole"},
        {"id": "rod", "op": "extrude", "z": -5, "height": 40, "profile": {"kind": "circle", "center": [0, 0], "radius": 6}},
        {"id": "cross", "op": "extrude", "axis": "x", "z": -10, "height": 20,
         "profile": {"kind": "circle", "center": [0, 25], "radius": 1.6}},
        {"id": "axle", "op": "cut", "left": "rod", "right": "cross"},
        {"id": "cotter", "op": "pin", "kind": "cotter", "size": 3.2, "length": 25, "axis": "x",
         "base": {"x": -6, "y": 0, "z": 25}},
        {"id": "pin", "op": "pin", "kind": "pin", "size": 6, "length": 20, "base": {"x": 25, "y": 0, "z": -5}}],
        "output": "base_plate", "section_y": 0,
        "parts": [{"feature": "base_plate", "name": "Плита"}, {"feature": "axle", "name": "Вісь"},
                  {"feature": "cotter"}, {"feature": "pin"}]})


def screwed_demo():
    """A housing and a cover held by a socket screw and by a stud with a nut, cut by section A–A."""
    return CadSpec.model_validate({"features": [
        {"id": "block", "op": "extrude", "z": 0, "height": 30,
         "profile": {"kind": "polygon", "vertices": [[-40, -20], [40, -20], [40, 20], [-40, 20]]}},
        {"id": "tapped", "op": "extrude", "z": 10, "height": 21, "profile": {"kind": "circle", "center": [-20, 0], "radius": 4.2}},
        {"id": "tapped2", "op": "extrude", "z": 15, "height": 16, "profile": {"kind": "circle", "center": [20, 0], "radius": 4.2}},
        {"id": "b1", "op": "cut", "left": "block", "right": "tapped"},
        {"id": "base", "op": "cut", "left": "b1", "right": "tapped2"},
        {"id": "lid", "op": "extrude", "z": 30, "height": 10,
         "profile": {"kind": "polygon", "vertices": [[-40, -20], [40, -20], [40, 20], [-40, 20]]}},
        {"id": "h1", "op": "extrude", "z": 29, "height": 12, "profile": {"kind": "circle", "center": [-20, 0], "radius": 5.5}},
        {"id": "h2", "op": "extrude", "z": 29, "height": 12, "profile": {"kind": "circle", "center": [20, 0], "radius": 5.5}},
        {"id": "l1", "op": "cut", "left": "lid", "right": "h1"},
        {"id": "cover", "op": "cut", "left": "l1", "right": "h2"},
        {"id": "screw", "op": "fastener", "kind": "screw", "size": 10, "length": 20,
         "base": {"x": -20, "y": 0, "z": 40}, "up": False},
        {"id": "stud", "op": "fastener", "kind": "stud", "size": 10, "length": 30, "base": {"x": 20, "y": 0, "z": 30}},
        {"id": "nut", "op": "fastener", "kind": "nut", "size": 10, "base": {"x": 20, "y": 0, "z": 40}}],
        "output": "base", "section_y": 0,
        "parts": [{"feature": "base", "name": "Корпус"}, {"feature": "cover", "name": "Кришка"},
                  {"feature": "screw"}, {"feature": "stud"}, {"feature": "nut"}]})


def keyway_demo():
    """A shaft ⌀40 with a keyway for a 12×8 key (ГОСТ 23360-78)."""
    return CadSpec.model_validate({"features": [
        {"id": "shaft", "op": "extrude", "z": 0, "height": 60, "profile": {"kind": "circle", "center": [0, 0], "radius": 20}},
        {"id": "slot", "op": "extrude", "z": 10, "height": 40,
         "profile": {"kind": "polygon", "vertices": [[-6, 15], [6, 15], [6, 22], [-6, 22]]}},
        {"id": "part", "op": "cut", "left": "shaft", "right": "slot"}], "output": "part",
        "annotations": [{"kind": "keyway", "shaft": "shaft", "slot": "slot"}]})


def fit_demo():
    """A bush ⌀40 pressed into a housing: the fit H7/k6 on the common cylinder (ISO 286)."""
    return CadSpec.model_validate({"features": [
        {"id": "block", "op": "extrude", "z": 0, "height": 30,
         "profile": {"kind": "polygon", "vertices": [[-40, -30], [40, -30], [40, 30], [-40, 30]]}},
        {"id": "bore", "op": "extrude", "z": -1, "height": 32, "profile": {"kind": "circle", "center": [0, 0], "radius": 20}},
        {"id": "housing", "op": "cut", "left": "block", "right": "bore"},
        {"id": "sleeve", "op": "extrude", "z": 0, "height": 30, "profile": {"kind": "circle", "center": [0, 0], "radius": 20}},
        {"id": "inner", "op": "extrude", "z": -1, "height": 32, "profile": {"kind": "circle", "center": [0, 0], "radius": 12.5}},
        {"id": "bush", "op": "cut", "left": "sleeve", "right": "inner"}],
        "output": "housing", "parts": [{"feature": "housing", "name": "Корпус"}, {"feature": "bush", "name": "Втулка"}],
        "annotations": [{"kind": "diameter", "feature": "bore", "fit": "H7/k6"}]})


def spline_demo():
    """A shaft ⌀40 with the spline d − 8×36×40×7 (ГОСТ 1139-80) on its upper 40 mm."""
    return CadSpec.model_validate({"features": [
        {"id": "shaft", "op": "extrude", "z": 0, "height": 70, "profile": {"kind": "circle", "center": [0, 0], "radius": 20}}],
        "output": "shaft", "annotations": [{"kind": "spline", "shaft": "shaft", "teeth": 8, "inner": 36, "low": 30}]})


def involute_spline_demo():
    """A shaft ⌀50 with the involute spline 50×2×9g ГОСТ 6033-80 (z = 24) on its upper 40 mm."""
    return CadSpec.model_validate({"features": [
        {"id": "shaft", "op": "extrude", "z": 0, "height": 70, "profile": {"kind": "circle", "center": [0, 0], "radius": 25}}],
        "output": "shaft", "annotations": [{"kind": "involute-spline", "shaft": "shaft", "module": 2, "teeth": 24,
                                            "field": "9g", "low": 30}]})


def demo():
    return CadSpec.model_validate({"features":[
        {"id":"base","op":"extrude","z":0,"height":8,"profile":{"kind":"polygon","vertices":[[-30,-20],[30,-20],[30,20],[-30,20]]}},
        {"id":"boss","op":"extrude","z":8,"height":18,"profile":{"kind":"circle","center":[0,0],"radius":13}},
        {"id":"joined","op":"union","left":"base","right":"boss"},
        {"id":"drill","op":"extrude","z":-1,"height":28,"profile":{"kind":"circle","center":[0,0],"radius":5}},
        {"id":"part","op":"cut","left":"joined","right":"drill"}],"output":"part","section_y":0})


def _vertical(feature):
    """Annotations measure along z on the plan and the front view; an extrusion along x or y is not read by them."""
    if feature.axis != "z":
        raise ValueError(f"{feature.id}: крім діаметра з допуском, розміри й різьба наносяться лише на елементи, "
                         f"видавлені вздовж z; "
                         f"цей видавлено вздовж {feature.axis}.")
    return feature


def _circle_feature(spec, name, any_axis=False):
    feature = next((f for f in spec.features if f.id == name), None)
    if feature is None:
        raise ValueError(f"Елемент {name} не знайдено серед операцій.")
    if not isinstance(feature, Extrude) or not isinstance(feature.profile, Circle):
        raise ValueError(f"{name}: розміри, різьба й допуск задаються для витискування кола (отвір чи бобишка).")
    return feature if any_axis else _vertical(feature)


def _polygon_feature(spec, name):
    feature = next((f for f in spec.features if f.id == name), None)
    if feature is None:
        raise ValueError(f"Елемент {name} не знайдено серед операцій.")
    if not isinstance(feature, Extrude) or not isinstance(feature.profile, Polygon):
        raise ValueError(f"{name}: сторони й кути задаються для витискування багатокутника.")
    return _vertical(feature)


def _wall_extent(shape, feature):
    """(zmin, zmax) of the planar side walls of the built part that run along the polygon profile's sides."""
    ring = [tuple(map(float, v)) for v in feature.profile.vertices]
    low, high = None, None
    for face in shape.Faces():
        if face.geomType() != "PLANE":
            continue
        box = face.BoundingBox()
        if box.zmax - box.zmin < 1e-7:
            continue
        centre = face.Center()
        normal = face.normalAt(centre)
        if abs(normal.z) > 1e-9:
            continue
        for a, b in zip(ring, ring[1:] + ring[:1]):
            on_plane = all(abs((p[0] - centre.x) * normal.x + (p[1] - centre.y) * normal.y) < 1e-6 for p in (a, b))
            inside = all(box.xmin - 1e-6 <= p[0] <= box.xmax + 1e-6 and box.ymin - 1e-6 <= p[1] <= box.ymax + 1e-6
                         for p in ((a[0] * .5 + b[0] * .5, a[1] * .5 + b[1] * .5),))
            if on_plane and inside:
                low = box.zmin if low is None else min(low, box.zmin)
                high = box.zmax if high is None else max(high, box.zmax)
    if low is None:
        raise ValueError(f"{feature.id}: бічних граней профілю в готовій деталі немає — висоту не прив'язано до моделі.")
    return low, high


def _reference(spec, shape, name, index, toward):
    """The coordinate a feature is located by along an axis: a circle's centre, or the polygon side parallel to the
    other axis that is nearest the base edge (the side a slot is measured to). Checked on the built part."""
    feature = next((f for f in spec.features if f.id == name), None)
    if feature is None:
        raise ValueError(f"Елемент {name} не знайдено серед операцій.")
    if isinstance(feature, Extrude) and isinstance(feature.profile, Circle):
        _cylinder_face(shape, _vertical(feature))
        return feature.profile.center[index]
    feature = _polygon_feature(spec, name)
    ring = [tuple(map(float, v)) for v in feature.profile.vertices]
    sides = [(a, b) for a, b in zip(ring, ring[1:] + ring[:1]) if abs(a[index] - b[index]) < 1e-9]
    if not sides:
        raise ValueError(f"{name}: жодна сторона профілю не паралельна осі {'yx'[index]}, тож положення вздовж "
                         f"{'xy'[index]} нема від чого відкласти; задайте кут і сторони (angle, edge).")
    side = min(sides, key=lambda s: abs(s[0][index] - toward))
    if not _side_on_part(shape, feature, *side):
        raise ValueError(f"{name}: сторона профілю на {'xy'[index]} = {side[0][index]:g} не збереглася ребром у готовій "
                         "деталі; положення не прив'язане до моделі.")
    return side[0][index]


def _complete(spec, shape):
    """Expand `complete` into the notes that fix every surviving extrude: size, position, height."""
    b = shape.BoundingBox()
    given = [n for n in spec.annotations if not isinstance(n, CompleteNote)]
    complete = [n for n in spec.annotations if isinstance(n, CompleteNote)]
    if not complete:
        return given, None
    base = complete[0].base
    library = {f.id for f in spec.features if isinstance(f, LIBRARY)}
    sized = {n.feature for n in given if isinstance(n, (DiameterNote, ThreadNote))}
    edged = {(n.feature, n.edge) for n in given if isinstance(n, EdgeNote)}
    angled = {(n.feature, n.vertex) for n in given if isinstance(n, AngleNote)}
    high = {n.feature for n in given if isinstance(n, HeightNote)}
    placed = {(f, n.axis) for n in given if isinstance(n, PositionNote) for f in n.features}
    added, report, refused, axes = [], [], [], []
    cq = _kernel()
    for feature in spec.features:
        if not isinstance(feature, Extrude) or feature.id in library:
            continue
        if feature.axis != "z":
            refused.append(f"{feature.id}: видавлений уздовж {feature.axis} — автоматично рушій розмірює лише "
                           "елементи вздовж z; приберіть complete або цей елемент.")
            continue
        circle = isinstance(feature.profile, Circle)
        try:
            if circle:
                _cylinder_face(shape, feature)
            else:
                _wall_extent(shape, feature)
        except ValueError:
            continue  # not a face of the finished part: an intermediate body
        notes, skipped = [], []
        blank = False
        if not circle:
            ring = [tuple(map(float, v)) for v in feature.profile.vertices]
            xs, ys = [p[0] for p in ring], [p[1] for p in ring]
            blank = (abs(min(xs) - b.xmin) < 1e-6 and abs(max(xs) - b.xmax) < 1e-6 and abs(min(ys) - b.ymin) < 1e-6
                     and abs(max(ys) - b.ymax) < 1e-6)
            sides = list(zip(ring, ring[1:] + ring[:1]))
            straight = [abs(p[0] - q[0]) < 1e-9 or abs(p[1] - q[1]) < 1e-9 for p, q in sides]
            rectangle = len(ring) == 4 and all(straight)
            if blank and rectangle:
                report.append({"feature": feature.id, "by": "габарити"})
                continue
            if rectangle:
                # Opposite sides are equal: one along x and one along y fix the rectangle, two more would repeat.
                chosen = [0 if abs(sides[0][0][1] - sides[0][1][1]) < 1e-9 else 1]
                chosen.append(1 - chosen[0])
            else:
                # The blank's sides on the overall outline are given by the overall sizes.
                chosen = [k for k, (p, q) in enumerate(sides) if straight[k] and not (blank and (
                    abs(p[0] - q[0]) < 1e-9 and abs(p[0] - b.xmin) < 1e-6 or abs(p[0] - q[0]) < 1e-9
                    and abs(p[0] - b.xmax) < 1e-6 or abs(p[1] - q[1]) < 1e-9 and abs(p[1] - b.ymin) < 1e-6
                    or abs(p[1] - q[1]) < 1e-9 and abs(p[1] - b.ymax) < 1e-6))]
                # A slanted side is fixed only by its length and an angle at one of its ends, given by the user:
                # which pair the drawing needs is a design choice, not something to guess.
                for k, (p, q) in enumerate(sides):
                    if not straight[k] and not ((feature.id, k) in edged and (
                            (feature.id, k) in angled or (feature.id, (k + 1) % len(ring)) in angled)):
                        refused.append(f"{feature.id}: похилу сторону {k}–{(k + 1) % len(ring)} задайте самі — edge "
                                       f"{k} і angle при вершині {k} або {(k + 1) % len(ring)}.")
            for k in chosen:
                if (feature.id, k) not in edged and _side_on_part(shape, feature, *sides[k]):
                    notes.append(EdgeNote(kind="edge", feature=feature.id, edge=k))
        if circle and feature.id not in sized:
            notes.append(DiameterNote(kind="diameter", feature=feature.id))
        # A cylinder on an axis already located (a bore in its boss) takes no second position: it would repeat it.
        coaxial = next((name for name, centre in axes if circle and
                        max(abs(p - q) for p, q in zip(centre, feature.profile.center)) < 1e-9), None)
        if circle and coaxial is None:
            axes.append((feature.id, tuple(feature.profile.center)))
        if coaxial is not None:
            skipped.append(f"положення — співвісний з {coaxial}")
        for axis, index in (("x", 0), ("y", 1)):
            if (feature.id, axis) in placed or coaxial is not None or blank:
                continue
            edge = (b.xmin, b.ymin)[index] if base == "min" else (b.xmax, b.ymax)[index]
            try:
                _reference(spec, shape, feature.id, index, edge)
            except ValueError as error:
                refused.append(str(error))
                continue
            notes.append(PositionNote(kind="position", features=[feature.id], axis=axis, base=base))
        # A through hole or slot is open at both ends: its depth is the part's own thickness there, not its size.
        if circle:
            _, low, top = _cylinder_face(shape, feature)
            cx, cy = feature.profile.center
            r = feature.profile.radius
            # A hole has air just inside its wall; a boss has material there, even with a bore along its axis.
            hole = not shape.isInside(cq.Vector(cx + r - 1e-3, cy, (low + top) / 2))
        else:
            low, top = _wall_extent(shape, feature)
            cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
            hole = not shape.isInside(cq.Vector(cx, cy, (low + top) / 2))
        through = (not blank and hole and not any(shape.isInside(cq.Vector(cx, cy, z)) for z in (low - 1e-3, top + 1e-3)))
        if through:
            skipped.append("глибина — отвір наскрізний")
        elif blank:
            skipped.append("висота — габаритний розмір")
        elif feature.id not in high:
            notes.append(HeightNote(kind="height", feature=feature.id))
        added += notes
        report.append({"feature": feature.id, "by": [n.kind for n in notes] or "задано вручну",
                       **({"omitted": skipped} if skipped else {})})
    if refused:
        raise ValueError("Розмірювання не повне: " + " ".join(refused))
    return given + added, {"name": "dimensioning_complete", "passed": True, "base": base, "features": report,
                           "note": "Кожен елемент деталі має розмір, положення за x і y від бази та висоту; "
                                   "заготовку визначають габаритні розміри аркуша."}


def _side_on_part(shape, feature, a, b):
    """The built part has a straight edge running over the profile side a–b, at some height of the extrude."""
    for edge in shape.Edges():
        if edge.geomType() != "LINE":
            continue
        p, q = edge.startPoint(), edge.endPoint()
        if abs(p.z - q.z) > 1e-7 or not feature.z - 1e-7 <= p.z <= feature.z + feature.height + 1e-7:
            continue
        for u, v in (((p.x, p.y), (q.x, q.y)), ((q.x, q.y), (p.x, p.y))):
            if all(abs(m - n) < 1e-6 for m, n in zip((*u, *v), (*a, *b))):
                return True
    return False


def _thread_chamfers(shape, feature, low, high):
    """Chamfers at the ends of a threaded cylinder: coaxial cone faces touching it, as (z from, z to, the radius of
    their other circle). ГОСТ 2.311 does not draw such a chamfer on the end view, and the thin line of the thread
    runs across it to the end."""
    cx, cy = feature.profile.center
    r = feature.profile.radius
    found = []
    for face in shape.Faces():
        if face.geomType() != "CONE":
            continue
        cone = _adaptor(face).Cone()
        axis, place = cone.Axis().Direction(), cone.Location()
        if abs(abs(axis.Z()) - 1) > 1e-9 or abs(place.X() - cx) > 1e-6 or abs(place.Y() - cy) > 1e-6:
            continue
        box = face.BoundingBox()
        if not (abs(box.zmax - low) < 1e-6 or abs(box.zmin - high) < 1e-6):
            continue
        radii = [e.radius() for e in face.Edges() if e.geomType() == "CIRCLE"]
        if not any(abs(q - r) < 1e-6 for q in radii):
            continue
        other = next((q for q in radii if abs(q - r) > 1e-6), None)
        if other is not None:
            found.append((box.zmin, box.zmax, other))
    return found


def _adaptor(face):
    """The analytic surface of a face. A face cut by another feature (a bore with a keyway) is a trimmed surface,
    whose geometric adaptor has no Cylinder(); the B-rep adaptor sees through the trimming."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    return BRepAdaptor_Surface(face.wrapped)


def axis_point(feature):
    """The world point of a circle extrude's axis where the coordinate along it is 0."""
    a, b = feature.profile.center
    return {"z": (a, b, 0), "x": (0, a, b), "y": (a, 0, b)}[getattr(feature, "axis", "z")]


def _cylinder_face(shape, feature):
    """The face of the built part that realises a circle extrude, with its extent along the axis."""
    along = "xyz".index(getattr(feature, "axis", "z"))
    across = [k for k in range(3) if k != along]
    centre = axis_point(feature)
    r = feature.profile.radius
    for face in shape.Faces():
        if face.geomType() != "CYLINDER":
            continue
        cylinder = _adaptor(face).Cylinder()
        axis, place = cylinder.Axis().Direction(), cylinder.Location()
        direction, location = (axis.X(), axis.Y(), axis.Z()), (place.X(), place.Y(), place.Z())
        if (abs(cylinder.Radius() - r) < 1e-6 and abs(abs(direction[along]) - 1) < 1e-9
                and all(abs(location[k] - centre[k]) < 1e-6 for k in across)):
            box = face.BoundingBox()
            return face, (box.xmin, box.ymin, box.zmin)[along], (box.xmax, box.ymax, box.zmax)[along]
    a, b = feature.profile.center
    raise ValueError(f"{feature.id}: циліндричної поверхні радіуса {r:g} мм з віссю в ({a:g}; {b:g}) у "
                     "готовій деталі немає — розмір не прив'язаний до моделі.")


def _face_at(shape, at, what):
    cq = _kernel()
    vertex = cq.Vertex.makeVertex(at.x, at.y, at.z)
    face = min(shape.Faces(), key=lambda f: f.distance(vertex))
    gap = face.distance(vertex)
    if gap > 1e-5:
        raise ValueError(f"Точка {what} ({at.x:g}; {at.y:g}; {at.z:g}) не лежить на поверхні деталі "
                         f"(відстань {gap:.3g} мм).")
    return face, cq.Vector(at.x, at.y, at.z)


def _geometry(face, point):
    """('plane', normal) or ('cylinder', axis direction, a point of the axis) of a face."""
    import numpy as np
    if face.geomType() == "PLANE":
        n = face.normalAt(point)
        return ("plane", np.array([n.x, n.y, n.z]))
    if face.geomType() == "CYLINDER":
        cylinder = _adaptor(face).Cylinder()
        d, o = cylinder.Axis().Direction(), cylinder.Location()
        return ("cylinder", np.array([d.X(), d.Y(), d.Z()]), np.array([o.X(), o.Y(), o.Z()]))
    return (face.geomType().lower(),)


def _relation(characteristic, own, datum):
    """Whether the toleranced face nominally stands in the relation its tolerance controls."""
    import numpy as np

    def direction(info):
        return info[1] / np.linalg.norm(info[1])

    if characteristic in ("position", "symmetry"):
        return None
    a, b = direction(own), direction(datum)
    cosine = abs(float(a @ b))
    if characteristic == "concentricity" or characteristic == "runout":
        if datum[0] != "cylinder":
            return "базою биття й співвісності має бути циліндрична поверхня (вісь)"
        offset = own[2] - datum[2]
        off_axis = np.linalg.norm(offset - (offset @ b) * b)
        if cosine < 1 - 1e-9 or off_axis > 1e-6:
            return f"осі не збігаються (відхилення {off_axis:.3g} мм)"
        return None
    # A plane's normal is its direction; a cylinder's axis is its line. Parallel planes have parallel
    # normals, a cylinder parallel to a plane has its axis perpendicular to the plane's normal.
    mixed = own[0] != datum[0]
    parallel = cosine < 1e-9 if mixed else cosine > 1 - 1e-9
    perpendicular = cosine > 1 - 1e-9 if mixed else cosine < 1e-9
    angle = float(np.degrees(np.arccos(min(1.0, cosine))))
    if characteristic == "parallelism" and not parallel:
        return f"номінально не паралельна базі (кут між напрямами {angle:.4g}°)"
    if characteristic == "perpendicularity" and not perpendicular:
        return f"номінально не перпендикулярна до бази (кут між напрямами {angle:.4g}°)"
    if characteristic == "angularity" and (parallel or perpendicular):
        return "розташована під 0° чи 90° до бази: для цього є паралельність чи перпендикулярність"
    return None


SIGHT = {"top": (0, 0, 1), "front": (0, 1, 0), "right": (-1, 0, 0)}


def _finish(spec, name, op):
    feature = next((f for f in spec.features if f.id == name), None)
    if not isinstance(feature, Finish) or feature.op != op:
        raise ValueError(f"{name}: це не операція {op}; позначення фаски чи радіуса прив'язується до неї.")
    return feature


def _nearest(shape, at):
    """The face of the part nearest a point, and the point on it."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    cq = _kernel()
    vertex = cq.Vertex.makeVertex(at.x, at.y, at.z)
    face = min(shape.Faces(), key=lambda f: f.distance(vertex))
    measure = BRepExtrema_DistShapeShape(vertex.wrapped, face.wrapped)
    point = measure.PointOnShape2(1)
    return face, measure.Value(), cq.Vector(point.X(), point.Y(), point.Z())


def section_thread(bare, cx, cy, low, high, radius, major):
    """On a section through a tapped hole the thread is visible (ГОСТ 2.311): thin lines of the major diameter
    along it and a solid line across where it ends, at the blind end. `bare` is the parts without fasteners."""
    cq = _kernel()
    eps = 1e-3
    opening_high = not bare.isInside(cq.Vector(cx + radius + eps, cy, high + eps))
    blind = low if opening_high else high
    lines = [{"kind": "thread_line", "view": "section", "internal": False,
              "start": VIEW_OF["front"]((cx + sign * major, cy, low)),
              "end": VIEW_OF["front"]((cx + sign * major, cy, high))} for sign in (-1, 1)]
    return lines + [{"kind": "thread_end", "view": "section", "start": VIEW_OF["front"]((cx - major, cy, blind)),
                     "end": VIEW_OF["front"]((cx + major, cy, blind))}]


def _internal(shape, feature, low, high):
    cq = _kernel()
    cx, cy = feature.profile.center
    return not shape.isInside(cq.Vector(cx, cy, (low + high) / 2))


def annotate(spec, shape):
    from .tolerances import limits, roughness_text, thread
    b = shape.BoundingBox()
    notes, checks = [], []
    expanded, completeness = _complete(spec, shape)
    if completeness is not None:
        spec = spec.model_copy(update={"annotations": expanded})
        checks.append(completeness)
    # In an assembly a tapped hole is filled by its screw: whether a hole is a hole is asked of the designed
    # parts alone, without the fasteners.
    bare = shape
    if spec.parts:
        solids, _ = build_all(spec)
        library = {f.id for f in spec.features if isinstance(f, LIBRARY)}
        kept = [solids[p.feature] for p in spec.parts if p.feature not in library]
        if kept:
            bare = _kernel().Compound.makeCompound(kept)
    rows = {"x": 0, "y": 0}
    for note in spec.annotations:
        if isinstance(note, DiameterNote):
            # A diameter stands on the view along the cylinder's axis, whatever that axis is.
            feature = _circle_feature(spec, note.feature, any_axis=True)
            face, low, high = _cylinder_face(shape, feature)
            r = feature.profile.radius
            suffix, stack = "", None
            if note.fit is not None:
                from .tolerances import fit as fit_of
                if note.tolerance or note.upper is not None or note.lower is not None:
                    raise ValueError(f"{feature.id}: посадку задають або полями fit, або допуском однієї деталі — не обома.")
                if not spec.parts:
                    raise ValueError(f"{feature.id}: посадка {note.fit} з'єднує дві деталі; задайте складання parts.")
                solids, _ = build_all(spec)
                # The cylinder of the fit is a face of both the hole's part and the shaft's part.
                holders = []
                for part in spec.parts:
                    try:
                        _cylinder_face(solids[part.feature], feature)
                        holders.append(part.feature)
                    except ValueError:
                        pass
                if len(holders) < 2:
                    raise ValueError(f"{feature.id}: циліндр ⌀{2 * r:g} є гранню лише {len(holders)} деталі складання; "
                                     f"посадка {note.fit} потребує отвору однієї деталі й вала другої.")
                hole, shaft = note.fit.split("/")
                pair = fit_of(2 * r, hole, shaft)
                suffix = note.fit
                checks.append({"name": "fit_on_assembly", "passed": True, "feature": feature.id, "fit": note.fit,
                               "parts": holders, "kind": pair["kind"], "hole": pair["hole"].text(),
                               "shaft": pair["shaft"].text(), "max_clearance_mm": pair["max_clearance_mm"],
                               "min_clearance_mm": pair["min_clearance_mm"]})
            elif note.tolerance or note.upper is not None or note.lower is not None:
                fit = limits(2 * r, note.tolerance, note.upper, note.lower)
                suffix, stack = fit.text(), fit.stacked()
            along = END_VIEW[feature.axis][0]
            notes.append({"kind": "diameter", "view": along, "center": VIEW_OF[along](axis_point(feature)),
                          "radius": r, "value": 2 * r, "suffix": suffix,
                          **({"deviations": stack} if stack else {})})
            checks.append({"name": "diameter_on_model", "feature": feature.id, "passed": True, "value_mm": 2 * r})
        elif isinstance(note, (TextNote, TableNote, SizeNote, LabelNote, ThreadArcNote)):
            notes.append(sheet_note(spec, note))
        elif isinstance(note, ConventionalNote):
            notes.extend(conventional_image(spec, note))
            checks.append({"name": "conventional_image", "passed": True, "feature": note.fastener,
                           "note": "Умовне зображення ГОСТ 2.315 табл. 1: знаки, а не розміри; шайби й знаки плану "
                                   "(черт. 2) не креслено."})
        elif isinstance(note, ItemNote):
            found, check = item_dimensions(spec, note, shape)
            notes.extend(found)
            checks.append(check)
        elif isinstance(note, HeightNote):
            feature = next((f for f in spec.features if f.id == note.feature), None)
            if isinstance(feature, Extrude) and isinstance(feature.profile, Polygon):
                low, high = _wall_extent(shape, _vertical(feature))
                ring = [tuple(map(float, v)) for v in feature.profile.vertices]
                left = min(ring, key=lambda p: p[0])  # the smallest x stands rightmost on the front view, as cx − r does
                cx, cy, x = left[0], left[1], left[0]
            else:
                feature = _circle_feature(spec, note.feature)
                _, low, high = _cylinder_face(shape, feature)
                cx, cy = feature.profile.center
                x = cx - feature.profile.radius
            notes.append({"kind": "linear", "view": "front", "start": VIEW_OF["front"]((x, cy, low)),
                          "end": VIEW_OF["front"]((x, cy, high)), "value": high - low, "side": "right"})
            checks.append({"name": "height_on_model", "feature": feature.id, "passed": True, "value_mm": high - low,
                           "note": "Висоту взято з осьової протяжності циліндричної грані готової деталі."})
        elif isinstance(note, PositionNote):
            index = 0 if note.axis == "x" else 1
            edge = (b.xmin, b.ymin)[index] if note.base == "min" else (b.xmax, b.ymax)[index]
            centres = [_reference(spec, shape, name, index, edge) for name in note.features]
            centres.sort(key=lambda c: abs(c - edge))
            line = rows[note.axis]
            previous = edge
            for centre in centres:
                start, end = (previous if note.chain else edge), centre
                if abs(end - start) < 1e-9:
                    continue
                if note.axis == "x":
                    a, z = VIEW_OF["top"]((start, b.ymax, 0)), VIEW_OF["top"]((end, b.ymax, 0))
                    side = "below"
                else:
                    a, z = VIEW_OF["top"]((b.xmax, start, 0)), VIEW_OF["top"]((b.xmax, end, 0))
                    side = "left"
                notes.append({"kind": "linear", "view": "top", "start": a, "end": z, "value": abs(end - start),
                              "side": side, "row": line, "boxed": note.exact})
                if not note.chain:
                    line += 1
                previous = centre
            rows[note.axis] = line + (1 if note.chain else 0)
            checks.append({"name": "positions_on_model", "passed": True, "features": list(note.features),
                           "base": f"{note.axis}{note.base}", "chain": note.chain})
        elif isinstance(note, ThreadNote):
            feature = _circle_feature(spec, note.feature)
            face, low, high = _cylinder_face(shape, feature)
            spec_thread = thread(note.nominal, note.pitch, note.left)
            drawn = 2 * feature.profile.radius
            internal = _internal(bare, feature, low, high)
            p = spec_thread.pitch
            if internal and not (spec_thread.nominal - 1.25 * p - 1e-9 <= drawn <= spec_thread.nominal - 0.9 * p + 1e-9):
                raise ValueError(f"{feature.id}: отвір ⌀{drawn:g} не відповідає внутрішній різьбі "
                                 f"{spec_thread.designation()}: діаметр отвору під неї — від "
                                 f"{spec_thread.nominal - 1.25 * p:.3g} до {spec_thread.nominal - 0.9 * p:.3g} мм "
                                 f"(d₁ = {spec_thread.minor:.4g} мм).")
            if not internal and not (spec_thread.nominal - 0.2 * p - 1e-9 <= drawn <= spec_thread.nominal + 1e-9):
                raise ValueError(f"{feature.id}: стрижень ⌀{drawn:g} не відповідає зовнішній різьбі "
                                 f"{spec_thread.designation()}: його діаметр має бути близьким до {spec_thread.nominal:g} мм.")
            major, minor = (spec_thread.nominal / 2, drawn / 2) if internal else (drawn / 2, spec_thread.minor / 2)
            cx, cy = feature.profile.center
            if note.depth is not None:
                if not internal:
                    raise ValueError(f"{feature.id}: глибину різьби depth задають лише для глухого отвору.")
                if note.depth > high - low + 1e-6:
                    raise ValueError(f"{feature.id}: різьба на {note.depth:g} мм глибша за отвір ({high - low:g} мм).")
                opens_high = not bare.isInside(_kernel().Vector(cx + feature.profile.radius + 1e-3, cy, high + 1e-3))
                low, high = (high - note.depth, high) if opens_high else (low, low + note.depth)
            chamfers = _thread_chamfers(shape, feature, low, high)
            for zmin, zmax, other_radius in chamfers:
                low, high = min(low, zmin), max(high, zmax)
                notes.append({"kind": "suppress_circle", "view": "top", "center": VIEW_OF["top"]((cx, cy, 0)),
                              "radius": other_radius})
            notes.append({"kind": "thread", "view": "top", "center": VIEW_OF["top"]((cx, cy, 0)),
                          "major": major, "minor": minor, "internal": internal,
                          "text": spec_thread.designation()})
            # Side view: thin lines of the other diameter along the threaded length (dashed when inside).
            other = major if internal else minor
            for sign in (-1, 1):
                notes.append({"kind": "thread_line", "view": "front", "internal": internal,
                              "start": VIEW_OF["front"]((cx + sign * other, cy, low)),
                              "end": VIEW_OF["front"]((cx + sign * other, cy, high))})
            plane = section_at(spec, cx)
            if internal and plane is not None and abs(cy - plane) < feature.profile.radius:
                notes += section_thread(bare, cx, cy, low, high, feature.profile.radius, major)
            checks.append({"name": "thread_fits_model", "passed": True, "feature": feature.id,
                           "designation": spec_thread.designation(), "internal": internal,
                           "drawn_mm": drawn, "minor_mm": spec_thread.minor,
                           **({"chamfers": len(chamfers), "note": "Фаску на торцевому вигляді не зображено, тонку "
                               "лінію різьби доведено крізь неї до торця (ГОСТ 2.311)."} if chamfers else {})})
        elif isinstance(note, (EdgeNote, AngleNote)):
            feature = _polygon_feature(spec, note.feature)
            ring = [tuple(map(float, v)) for v in feature.profile.vertices]
            count = len(ring)
            index = note.edge if isinstance(note, EdgeNote) else note.vertex
            if index >= count:
                raise ValueError(f"{feature.id}: профіль має {count} вершин, номер {index} поза ним.")
            area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(ring, ring[1:] + ring[:1])) / 2
            if isinstance(note, EdgeNote):
                # Not a, b: `b` is the part's bounding box for the position notes after this one.
                first, second = ring[index], ring[(index + 1) % count]
                if not _side_on_part(shape, feature, first, second):
                    raise ValueError(f"{feature.id}: сторона {index}–{(index + 1) % count} профілю не збереглася "
                                     "ребром у готовій деталі; її розмір не прив'язаний до моделі.")
                dx, dy = second[0] - first[0], second[1] - first[1]
                outward = (dy, -dx) if area > 0 else (-dy, dx)
                top = VIEW_OF["top"]
                notes.append({"kind": "linear", "view": "top", "start": top((*first, 0)), "end": top((*second, 0)),
                              "value": hypot(dx, dy),
                              "away": top((*outward, 0)), "side": "away"})
                checks.append({"name": "edge_on_model", "passed": True, "feature": feature.id, "edge": index})
            else:
                previous, vertex, following = ring[index - 1], ring[index], ring[(index + 1) % count]
                for first, second in ((previous, vertex), (vertex, following)):
                    if not _side_on_part(shape, feature, first, second):
                        raise ValueError(f"{feature.id}: сторона біля вершини {index} не збереглася ребром у "
                                         "готовій деталі; кут не прив'язаний до моделі.")
                u = (previous[0] - vertex[0], previous[1] - vertex[1])
                v = (following[0] - vertex[0], following[1] - vertex[1])
                cosine = (u[0] * v[0] + u[1] * v[1]) / ((u[0] ** 2 + u[1] ** 2) ** .5 * (v[0] ** 2 + v[1] ** 2) ** .5)
                inner = degrees(acos(max(-1.0, min(1.0, cosine))))
                # A reflex vertex turns against the ring's own orientation.
                turn = (vertex[0] - previous[0]) * (following[1] - vertex[1]) - (vertex[1] - previous[1]) * (following[0] - vertex[0])
                if turn * area < 0:
                    inner = 360 - inner
                top = VIEW_OF["top"]
                notes.append({"kind": "angle", "view": "top", "vertex": top((*vertex, 0)),
                              "first": top((*previous, 0)), "second": top((*following, 0)), "value": inner})
                checks.append({"name": "angle_on_model", "passed": True, "feature": feature.id, "vertex": index,
                               "degrees": inner})
        elif isinstance(note, (FormToleranceNote, DatumNote)):
            continue
        elif isinstance(note, KeywayNote):
            from .tolerances import key_for
            shaft = _circle_feature(spec, note.shaft)
            slot = _polygon_feature(spec, note.slot)
            _, low, high = _cylinder_face(shape, shaft)
            if _internal(bare, shaft, low, high) != note.hub:
                raise ValueError(f"{shaft.id}: циліндр ⌀{2 * shaft.profile.radius:g} — "
                                 + ("вал, а не отвір маточини: приберіть hub." if note.hub
                                    else "отвір, а не вал: паз у маточині задають з hub: true."))
            cx, cy = shaft.profile.center
            r = shaft.profile.radius
            ring = [(x - cx, y - cy) for x, y in slot.profile.vertices]
            if len(ring) != 4:
                raise ValueError(f"{slot.id}: паз задають прямокутником із чотирьох вершин.")
            # The slot's direction: from the axis towards its middle. Its width is across that direction and its
            # bottom the side nearest the axis.
            mx, my = sum(p[0] for p in ring) / 4, sum(p[1] for p in ring) / 4
            size = hypot(mx, my)
            if size < 1e-9:
                raise ValueError(f"{slot.id}: паз має бути збоку вала, а не на його осі.")
            ux, uy = mx / size, my / size
            along = [p[0] * ux + p[1] * uy for p in ring]
            across = [-p[0] * uy + p[1] * ux for p in ring]
            width = max(across) - min(across)
            key_b, h, t1, t2 = key_for(2 * r)
            # A shaft's slot is cut down from the surface (bottom nearest the axis), a hub's up from the bore.
            bottom = max(along) if note.hub else min(along)
            depth, wanted, name = (bottom - r, t2, "t2") if note.hub else (r - bottom, t1, "t1")
            sign = -1 if note.hub else 1
            where = "маточини з отвором" if note.hub else "вала"
            if abs(width - key_b) > 1e-6 or abs(depth - wanted) > 1e-6:
                raise ValueError(f"{slot.id}: паз {width:g}×{depth:g} не відповідає ГОСТ 23360-78 для {where} ⌀{2 * r:g}: "
                                 f"потрібно b = {key_b:g} мм, {name} = {wanted:g} мм (шпонка {key_b:g}×{h:g}).")
            if (min(along) > r + 1e-6) if note.hub else (max(along) < r - 1e-6):
                raise ValueError(f"{slot.id}: паз не виходить на поверхню {'отвору' if note.hub else 'вала'}.")
            if shape.isInside(_kernel().Vector(cx + ux * (bottom + sign * depth / 2), cy + uy * (bottom + sign * depth / 2),
                                               slot.z + slot.height / 2)):
                raise ValueError(f"{slot.id}: у готовій деталі паза немає — матеріал на його місці.")
            top = VIEW_OF["top"]
            vx, vy = -uy, ux
            w1 = (cx + ux * r + vx * key_b / 2, cy + uy * r + vy * key_b / 2, 0)
            w2 = (cx + ux * r - vx * key_b / 2, cy + uy * r - vy * key_b / 2, 0)
            far = (cx - ux * r, cy - uy * r, 0)
            base = (cx + ux * bottom, cy + uy * bottom, 0)
            # Past the overall size, which stands 10 mm off the shaft on this side too.
            notes.append({"kind": "linear", "view": "top", "start": top(w1), "end": top(w2), "value": key_b,
                          "side": "away", "away": top((ux, uy, 0)), "offset": 17})
            notes.append({"kind": "linear", "view": "top", "start": top(far), "end": top(base),
                          "value": 2 * r + t2 if note.hub else 2 * r - t1,
                          "side": "away", "away": top((vx, vy, 0)), "offset": (bottom if note.hub else r) + 8})
            checks.append({"name": "keyway_gost_23360", "passed": True, "shaft_mm": 2 * r, "b_mm": key_b,
                           **({"t2_mm": t2, "hub": True} if note.hub else {"t1_mm": t1}), "key": f"{key_b:g}×{h:g}"})
        elif isinstance(note, SplineNote):
            from .tolerances import spline_designation, spline_for
            shaft = _circle_feature(spec, note.shaft)
            _, low, high = _cylinder_face(shape, shaft)
            r = shaft.profile.radius
            width, series = spline_for(note.teeth, note.inner, 2 * r)
            if _internal(bare, shaft, low, high):
                raise ValueError(f"{shaft.id}: циліндр ⌀{2 * r:g} — отвір, а не вал; шліци втулки рушій не креслить.")
            start = low if note.low is None else note.low
            end = high if note.high is None else note.high
            if not low - 1e-6 <= start < end <= high + 1e-6:
                raise ValueError(f"{shaft.id}: шліци на z {start:g}…{end:g} виходять за поверхню вала ⌀{2 * r:g} "
                                 f"(z {low:g}…{high:g}).")
            cx, cy = shaft.profile.center
            plane = section_at(spec, cx)
            if plane is not None and abs(cy - plane) < r:
                raise ValueError(f"{shaft.id}: шліцьовий вал на розрізі за ГОСТ 2.409 рушій не креслить; "
                                 "задайте розріз поза валом.")
            fields, field_checks = None, None
            if note.fields is not None:
                from .tolerances import limits as field_limits
                if set(note.fields) != {"d", "D", "b"}:
                    raise ValueError(f"{shaft.id}: поля допусків шліців задають для всіх трьох розмірів d, D і b.")
                sizes = {"d": note.inner, "D": 2 * r, "b": width}
                # Each field must be a real ISO 286 field of its own size; ГОСТ 1139's list of recommended
                # fields (tables 4–6) is not checked.
                field_checks = {key: field_limits(sizes[key], note.fields[key]).text() for key in ("d", "D", "b")}
                fields = note.fields
            text = spline_designation(note.centering, note.teeth, note.inner, 2 * r, width, fields)
            notes.append({"kind": "spline", "view": "top", "center": VIEW_OF["top"]((cx, cy, 0)),
                          "major": r, "minor": note.inner / 2, "text": text})
            front = VIEW_OF["front"]
            for sign in (-1, 1):
                notes.append({"kind": "thread_line", "view": "front", "internal": False,
                              "start": front((cx + sign * note.inner / 2, cy, start)),
                              "end": front((cx + sign * note.inner / 2, cy, end))})
            # The boundary of the toothed surface is thin (unlike a thread's); on the shaft's end the edge is it.
            for level in (start, end):
                if low + 1e-6 < level < high - 1e-6:
                    notes.append({"kind": "thread_line", "view": "front", "internal": False,
                                  "start": front((cx - r, cy, level)), "end": front((cx + r, cy, level))})
            # ГОСТ 2.409 asks for the length of the full-profile teeth; over the whole shaft it is the overall height.
            if end - start < high - low - 1e-6:
                notes.append({"kind": "linear", "view": "front", "start": front((cx - r, cy, start)),
                              "end": front((cx - r, cy, end)), "value": end - start, "side": "right"})
            checks.append({"name": "spline_gost_1139", "passed": True, "feature": shaft.id, "series": series,
                           "z": note.teeth, "d_mm": note.inner, "D_mm": 2 * r, "b_mm": width,
                           "designation": text, "tolerance_fields": field_checks or "не вказано",
                           "note": "Зуби не моделюються (умовне зображення). Поля допусків — справжні поля ISO 286 "
                                   "своїх розмірів, але їхню відповідність рекомендованим у табл. 4–6 ГОСТ 1139 "
                                   "не звірено."})
        elif isinstance(note, InvoluteSplineNote):
            from .tolerances import involute_designation, involute_spline
            shaft = _circle_feature(spec, note.shaft)
            _, low, high = _cylinder_face(shape, shaft)
            r = shaft.profile.radius
            teeth = involute_spline(2 * r, note.module, note.teeth)
            if _internal(bare, shaft, low, high):
                raise ValueError(f"{shaft.id}: циліндр ⌀{2 * r:g} — отвір, а не вал; шліци втулки рушій не креслить.")
            start = low if note.low is None else note.low
            end = high if note.high is None else note.high
            if not low - 1e-6 <= start < end <= high + 1e-6:
                raise ValueError(f"{shaft.id}: шліци на z {start:g}…{end:g} виходять за поверхню вала ⌀{2 * r:g} "
                                 f"(z {low:g}…{high:g}).")
            cx, cy = shaft.profile.center
            plane = section_at(spec, cx)
            if plane is not None and abs(cy - plane) < r:
                raise ValueError(f"{shaft.id}: шліцьовий вал на розрізі за ГОСТ 2.409 рушій не креслить; "
                                 "задайте розріз поза валом.")
            field_check = "не вказано"
            if note.field is not None:
                if note.centering == "D":
                    from .tolerances import limits as field_limits
                    field_check = field_limits(2 * r, note.field).text()
                elif re.fullmatch(r"\d{1,2}[a-z]", note.field) is None:
                    raise ValueError(f"{shaft.id}: поле допуску бокових сторін за ГОСТ 6033-80 пишеться ступенем і "
                                     f"літерою (9g, 7h), а не «{note.field}».")
                else:
                    field_check = f"{note.field} (лише форма запису; з таблицею ГОСТ 6033-80 не звірено)"
            text = involute_designation(2 * r, note.module, note.centering, note.field)
            notes.append({"kind": "spline", "view": "top", "center": VIEW_OF["top"]((cx, cy, 0)),
                          "major": r, "minor": teeth["root"] / 2, "pitch": teeth["pitch"] / 2, "text": text})
            front = VIEW_OF["front"]
            for sign in (-1, 1):
                notes.append({"kind": "thread_line", "view": "front", "internal": False,
                              "start": front((cx + sign * teeth["root"] / 2, cy, start)),
                              "end": front((cx + sign * teeth["root"] / 2, cy, end))})
                notes.append({"kind": "center_line", "view": "front",
                              "start": front((cx + sign * teeth["pitch"] / 2, cy, start)),
                              "end": front((cx + sign * teeth["pitch"] / 2, cy, end))})
            for level in (start, end):
                if low + 1e-6 < level < high - 1e-6:
                    notes.append({"kind": "thread_line", "view": "front", "internal": False,
                                  "start": front((cx - r, cy, level)), "end": front((cx + r, cy, level))})
            if end - start < high - low - 1e-6:
                notes.append({"kind": "linear", "view": "front", "start": front((cx - r, cy, start)),
                              "end": front((cx - r, cy, end)), "value": end - start, "side": "right"})
            checks.append({"name": "involute_spline_gost_6033", "passed": True, "feature": shaft.id,
                           "D_mm": 2 * r, "m_mm": note.module, "z": note.teeth, "pitch_mm": teeth["pitch"],
                           "shift_mm": round(teeth["shift"], 6), "root_mm": teeth["root"], "designation": text,
                           "tolerance_field": field_check,
                           "note": "Зуби не моделюються (умовне зображення). D × m × z звірено з табл. 2 ГОСТ "
                                   "6033-80; окружність впадин — плоске дно D − 2,2m."})
        elif isinstance(note, ChamferNote):
            finish = _finish(spec, note.feature, "chamfer")
            face, gap, point = _nearest(shape, finish.edge_near)
            # A chamfer with legs a, b cuts a right-angled corner at ab/√(a² + b²) from the old edge (c/√2
            # when both legs are c).
            legs = (finish.size, finish.size2 if finish.size2 is not None else finish.size)
            expected = legs[0] * legs[1] / (legs[0] ** 2 + legs[1] ** 2) ** .5
            if face.geomType() != "PLANE" or abs(gap - expected) > 1e-4 * max(1.0, finish.size):
                raise ValueError(f"{finish.id}: у готовій деталі біля ребра немає плоскої фаски з катетами {legs[0]:g} і {legs[1]:g} "
                                 f"(найближча грань {face.geomType().lower()} на {gap:.4g} мм замість {expected:.4g}).")
            normal = face.normalAt(point)
            text = (f"{finish.size:g}×45°" if finish.size2 is None or abs(finish.size2 - finish.size) < 1e-9
                    else f"{finish.size:g}×{finish.size2:g}").replace(".", ",")
            notes.append({"kind": "leader_note", "view": note.view, "text": text,
                          "at": VIEW_OF[note.view]((point.x, point.y, point.z)),
                          "outward": VIEW_OF[note.view]((normal.x, normal.y, normal.z))})
            checks.append({"name": "chamfer_on_model", "passed": True, "feature": finish.id, "residual_mm": abs(gap - expected)})
        elif isinstance(note, FilletNote):
            finish = _finish(spec, note.feature, "fillet")
            face, gap, point = _nearest(shape, finish.edge_near)
            if face.geomType() != "CYLINDER" or abs(_adaptor(face).Cylinder().Radius() - finish.size) > 1e-6:
                raise ValueError(f"{finish.id}: у готовій деталі біля ребра немає циліндричного скруглення R{finish.size:g}.")
            cylinder = _adaptor(face).Cylinder()
            normal = face.normalAt(point)
            notes.append({"kind": "leader_note", "view": note.view, "text": f"R{finish.size:g}".replace(".", ","),
                          "at": VIEW_OF[note.view]((point.x, point.y, point.z)),
                          "outward": VIEW_OF[note.view]((normal.x, normal.y, normal.z))})
            from OCP.BRepTools import BRepTools
            umin, umax, _, _ = BRepTools.UVBounds_s(face.wrapped)
            length = finish.size * (umax - umin)
            check = {"name": "fillet_on_model", "passed": True, "feature": finish.id, "radius_mm": finish.size,
                     "arc_mm": length}
            if note.arc:
                axis = cylinder.Axis().Direction()
                sight = SIGHT[note.view]
                if abs(abs(axis.X() * sight[0] + axis.Y() * sight[1] + axis.Z() * sight[2]) - 1) > 1e-9:
                    raise ValueError(f"{finish.id}: довжину дуги наносять на вигляді вздовж осі скруглення; "
                                     f"вигляд {note.view} на неї не дивиться.")
                place, x_dir, y_dir = cylinder.Location(), cylinder.Position().XDirection(), cylinder.Position().YDirection()

                def at(u):
                    return (place.X() + finish.size * (cos(u) * x_dir.X() + sin(u) * y_dir.X()),
                            place.Y() + finish.size * (cos(u) * x_dir.Y() + sin(u) * y_dir.Y()),
                            place.Z() + finish.size * (cos(u) * x_dir.Z() + sin(u) * y_dir.Z()))
                notes.append({"kind": "arc_length", "view": note.view, "value": length, "radius": finish.size,
                              "center": VIEW_OF[note.view]((place.X(), place.Y(), place.Z())),
                              "start": VIEW_OF[note.view](at(umin)), "end": VIEW_OF[note.view](at(umax))})
            checks.append(check)
        else:
            cq = _kernel()
            point = cq.Vector(note.at.x, note.at.y, note.at.z)
            vertex = cq.Vertex.makeVertex(note.at.x, note.at.y, note.at.z)
            face = min(shape.Faces(), key=lambda f: f.distance(vertex))
            gap = face.distance(vertex)
            if gap > 1e-5:
                raise ValueError(f"Точка шорсткості ({note.at.x:g}; {note.at.y:g}; {note.at.z:g}) не лежить на "
                                 f"поверхні деталі (відстань {gap:.3g} мм).")
            normal = face.normalAt(point)
            outward = VIEW_OF[note.view]((normal.x, normal.y, normal.z))
            notes.append({"kind": "roughness", "view": note.view,
                          "at": VIEW_OF[note.view]((note.at.x, note.at.y, note.at.z)),
                          "outward": outward, "text": roughness_text(note.ra)})
            checks.append({"name": "roughness_on_face", "passed": True, "residual_mm": gap, "ra": note.ra})
    datums = {}
    for note in spec.annotations:
        if isinstance(note, DatumNote):
            if note.label in datums:
                raise ValueError(f"База {note.label} позначена двічі.")
            face, point = _face_at(shape, note.at, f"бази {note.label}")
            datums[note.label] = _geometry(face, point)
            normal = face.normalAt(point)
            notes.append({"kind": "datum", "view": note.view, "label": note.label,
                          "at": VIEW_OF[note.view]((note.at.x, note.at.y, note.at.z)),
                          "outward": VIEW_OF[note.view]((normal.x, normal.y, normal.z))})
    for note in spec.annotations:
        if not isinstance(note, FormToleranceNote):
            continue
        name = note.characteristic
        if note.datum and note.datums:
            raise ValueError("Задайте базу одним способом: datum або datums.")
        system = list(note.datums) or ([note.datum] if note.datum else [])
        if len(set(system)) != len(system):
            raise ValueError("Бази в системі повторюються.")
        note = note.model_copy(update={"datum": system[0] if system else None})
        if name in FORM and note.datum:
            raise ValueError(f"Допуск форми ({name}) не має бази: приберіть datum.")
        if name in RELATED and not note.datum:
            raise ValueError(f"Допуск розташування чи орієнтації ({name}) потребує бази: задайте datum.")
        for label in system:
            if label not in datums:
                raise ValueError(f"База {label} не позначена: додайте анотацію datum з цією літерою.")
        face, point = _face_at(shape, note.at, "допуску")
        own = _geometry(face, point)
        if name in PLANAR and name not in ROUND and own[0] != "plane" and name in ("flatness",):
            raise ValueError("Площинність задають для плоскої грані, а точка лежить на іншій поверхні.")
        if name in ("roundness", "cylindricity", "concentricity", "runout") and own[0] != "cylinder":
            raise ValueError(f"Допуск {name} задають для циліндричної поверхні, а точка лежить на "
                             f"{'площині' if own[0] == 'plane' else 'іншій поверхні'}.")
        if own[0] not in ("plane", "cylinder"):
            raise ValueError("Допуск рушій ставить лише на плоску чи циліндричну грань.")
        if (note.modifier == "P") != (note.projected is not None):
            raise ValueError("Виступне поле допуску задають парою: modifier=P і довжина projected.")
        if note.modifier:
            if name in FORM or name == "runout":
                raise ValueError(f"Залежний допуск (модифікатор {note.modifier}) не застосовують до {name}.")
            if own[0] != "cylinder":
                raise ValueError(f"Модифікатор {note.modifier} стосується елемента з розміром — отвору чи вала; "
                                 "плоска грань його не має.")
        if note.datum:
            problem = _relation(name, own, datums[note.datum])
            if problem:
                raise ValueError(f"Допуск {name} відносно бази {note.datum}: поверхня {problem}.")
        shared = []
        for extra in note.common:
            other_face, other_point = _face_at(shape, extra, "загальної зони")
            if _geometry(other_face, other_point)[0] != own[0]:
                raise ValueError("Загальна зона об'єднує поверхні одного виду: усі площини або всі циліндри.")
            other_normal = other_face.normalAt(other_point)
            shared.append({"at": VIEW_OF[note.view]((extra.x, extra.y, extra.z)),
                           "outward": VIEW_OF[note.view]((other_normal.x, other_normal.y, other_normal.z))})
        normal = face.normalAt(point)
        notes.append({"kind": "form_tolerance", "view": note.view, "characteristic": name, "common": shared,
                      "value": ("⌀" if name == "position" and own[0] == "cylinder" else "")
                               + f"{note.value:g}".replace(".", ",") + (" CZ" if note.common else ""),
                      "datum": note.datum,
                      "datums": system, "modifier": note.modifier,
                      "projected": f"{note.projected:g}".replace(".", ",") if note.projected else None,
                      "at": VIEW_OF[note.view]((note.at.x, note.at.y, note.at.z)),
                      "outward": VIEW_OF[note.view]((normal.x, normal.y, normal.z))})
        checks.append({"name": "form_tolerance_on_model", "passed": True, "characteristic": name,
                       "face": own[0], "datum": note.datum, "datums": system, "modifier": note.modifier,
                       "note": "Грань потрібного типу; номінальне відношення до бази виконується в моделі."})
    rest = roughness_text(spec.rest_roughness) if spec.rest_roughness is not None else None
    return notes, checks, rest
