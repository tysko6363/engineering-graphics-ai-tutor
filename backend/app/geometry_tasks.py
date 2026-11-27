"""Typed task inputs and drawing instructions, separate from the geometry kernel."""
from dataclasses import replace, dataclass
from math import acos, cos, degrees, hypot, pi, sin
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .geometry import (
    AXONOMETRIC, FRONT, RIGHT, TOP, Line, Plane, Point2, Point3, Polyhedron, Segment, Vector3,
    align_axes, area_vector, coplanar, exact, intersect_line_plane, intersect_polyhedron_plane,
    rectangular_solid, reduced, rejection, replace_plane, sight,
)
from . import development as unfold, hatching
from . import constraints
from . import meridian as meridians
from . import methods
from . import tangent as tangents
from . import transition as transitions
from .scene_validation import verify_angle_scene, verify_figure_scene
from .visibility import edge_intervals, projected_edges
from .polygonal import polygonal_body, polygonal_section
from .round_solids import RoundBody, circle, outline_strokes, round_section

Coordinate = Annotated[float, Field(ge=-1000, le=1000, allow_inf_nan=False)]
Length = Annotated[float, Field(ge=0.001, le=1000, allow_inf_nan=False)]


class XYZ(BaseModel):
    x: Coordinate
    y: Coordinate
    z: Coordinate

    def point(self) -> Point3:
        return Point3(self.x, self.y, self.z)


class PlaneInput(BaseModel):
    origin: XYZ
    normal: XYZ

    def plane(self) -> Plane:
        return Plane(self.origin.point(), Vector3(*self.normal.point()))


class Replacement(BaseModel):
    """One change of projection planes: keep `base`, hinge the new plane on `axis`."""
    base: Literal["front", "top", "right", "aux1"] = "front"
    axis: XYZ


class Objective(BaseModel):
    """A goal for which the engine chooses the replacement axes itself."""
    goal: Literal["true-length", "projecting-line", "true-size", "projecting-plane"] = Field(
        description="true-length and projecting-line work on the task's own line: the segment of "
                    "a segment or line-plane task, the common edge of a dihedral. true-size and "
                    "projecting-plane work on its plane: the vertices of a plane-figure task or "
                    "the cutting plane of a section.")
    base: Literal["front", "top", "right"] = "front"


class Task(BaseModel):
    scheme: Literal["first-angle", "third-angle"] = "first-angle"
    axonometry: Literal["isometric", "dimetric"] | None = Field(
        default=None, description="Add an axonometric view next to the three orthographic ones. "
                                  "Supported for spheres and polyhedra; round bodies with a "
                                  "vertical axis need elliptical end arcs and are refused.")
    transforms: Annotated[list[Replacement], Field(max_length=2)] = Field(
        default_factory=list,
        description="Changes of projection planes, producing views aux1 and aux2. The axis must "
                    "lie in the retained view's plane. The second replacement may keep aux1.")
    objective: Objective | None = Field(
        default=None,
        description="Ask for a goal instead of giving axes: the engine derives the one or two "
                    "replacements it needs, names each axis and says which view carries the "
                    "result. Mutually exclusive with transforms; an empty chain is the honest "
                    "answer that the retained view already shows it.")
    hatch: bool = Field(
        default=False,
        description="Hatch the section figure as material, ГОСТ 2.306, only where the figure is true "
                    "size. A level plane hatches on its own view; an inclined one makes the engine change "
                    "the projection planes itself (as objective true-size) and hatch on Π₄ or Π₅.")
    development: bool = Field(
        default=False,
        description="Add the true-size development of the lateral surface as a separate view. "
                    "Available for a prism, pyramid, cylinder or cone given with "
                    "operation=projection; with operation=section and a plane the cut line is "
                    "carried onto it. A sphere has no development and is refused. "
                    "kind=transition always carries its development.")
    approximate: bool = Field(
        default=False,
        description="Allow a conditional, approximate development where none exists: a sphere is then "
                    "unrolled into gores, and the note states what is exact and how much the edges stretch. "
                    "Never set it unless the user asked for an approximate development.")


# Which plane each retained view is, what a replacement preserves, and how its axis is named.
RETAINED = {"front": (2, "глибину y"), "top": (1, "висоту z"),
            "right": (3, "абсцису x"), "aux1": (4, "відстань до Π₄")}
SUBSCRIPT = "₀₁₂₃₄₅₆₇₈₉"
BASE = {"front": FRONT, "top": TOP, "right": RIGHT}
PLANE = {"front": "Π₂", "top": "Π₁", "right": "Π₃", "aux1": "Π₄", "aux2": "Π₅"}
# What each goal works on, and the relation its final view must have with that direction.
GOALS = {"true-length": ("line", "perpendicular"), "projecting-line": ("line", "parallel"),
         "true-size": ("plane", "parallel"), "projecting-plane": ("plane", "perpendicular")}
# Where a derived axis goes, and what the view it creates achieves. Both are keyed by the subject
# and by the relation that one replacement reaches, so the chain explains itself step by step.
PLACEMENT = {
    ("line", "perpendicular"): "паралельно проєкції прямої у збереженому вигляді",
    ("line", "parallel"): "перпендикулярно до проєкції прямої у збереженому вигляді",
    ("plane", "perpendicular"): "перпендикулярно до проєкції лінії рівня площини, тобто вздовж "
                                "проєкції її нормалі",
    ("plane", "parallel"): "вздовж прямої, у яку виродилася площина у збереженому вигляді",
}
ACHIEVED = {
    ("line", "perpendicular"): "пряма показує натуральну довжину",
    ("line", "parallel"): "пряма вироджується в точку",
    ("plane", "perpendicular"): "площина вироджується в пряму",
    ("plane", "parallel"): "фігура має натуральну величину",
}
# The level line of a plane whose projection the first new axis crosses, named per retained view.
LEVEL = {"front": ("f", "фронталь"), "top": ("h", "горизонталь"), "right": ("p", "профільна пряма")}


# A section is true size only on the view perpendicular to a level cutting plane.
TRUE_SIZE = ("right", "front", "top")


def auto_true_size(task):
    """An inclined section asked to be hatched gets its true-size view from the engine.

    The hatching must lie where the figure is true size. For an inclined plane that is a replaced
    view; the base is the standard view on which the plane is already projecting, so one replacement
    suffices whenever possible. Given axes or a goal are the user's own and are left alone.
    """
    plane = getattr(task, "plane", None)
    if (not getattr(task, "hatch", False) or plane is None or getattr(task, "operation", "section") != "section"
            or task.objective is not None or task.transforms):
        return task, False
    n = (plane.normal.x, plane.normal.y, plane.normal.z)
    if sum(abs(v) > 1e-12 for v in n) == 1:
        return task, False
    base = "front" if abs(n[1]) <= 1e-12 else "top" if abs(n[2]) <= 1e-12 else \
        "right" if abs(n[0]) <= 1e-12 else "front"
    return task.model_copy(update={"objective": Objective(goal="true-size", base=base)}), True


def hatched(task: Task, frames, objective=None, automatic=False):
    """Hatch the section figure where it has its true size, and refuse where it does not."""
    if not getattr(task, "hatch", False):
        return None
    plane = getattr(task, "plane", None)
    if plane is None or getattr(task, "operation", "section") != "section":
        raise ValueError("Штрихування наносять на фігуру перерізу: задайте січну площину "
                         "й operation=section.")
    normal = (plane.normal.x, plane.normal.y, plane.normal.z)
    axes = [index for index, value in enumerate(normal) if abs(value) > 1e-12]
    if len(axes) == 1:
        name = TRUE_SIZE[axes[0]]
    elif objective and objective["goal"] == "true-size" and objective["view"].startswith("aux"):
        name = objective["view"]
    else:
        raise ValueError("Фігура перерізу має натуральну величину лише на вигляді, паралельному січній "
                         "площині. Задані осі заміни такого вигляду не дають; приберіть transforms, і рушій "
                         "побудує його сам, або задайте objective true-size.")
    view = next((item for item in frames[-1]["views"] if item["id"] == name), None)
    if view is None:
        raise ValueError(f"У розв'язку немає проєкції {name}, на якій переріз був би натуральним.")
    rings = [[(point.x, point.y) for point in stroke["points"]]
             for stroke in view["strokes"] if stroke.get("closed") and stroke["role"] == "result"]
    if not rings:
        raise ValueError("У розв'язку немає замкненого контуру перерізу для штрихування.")
    segments, solids = hatching.hatch(rings)
    view["strokes"] = [*view["strokes"],
                       *({"role": "hatch", "closed": False, "points": [Point2(*end) for end in ends]}
                         for ends in segments),
                       *({"role": "hatch", "closed": True, "points": [Point2(*point) for point in ring]}
                         for ring in solids)]
    return {"view": name, "angle": hatching.ANGLE, "spacing": hatching.SPACING,
            "segments": len(segments), "solid": len(solids), "automatic_replacement": automatic,
            "note": f"Матеріал перерізу заштриховано під {hatching.ANGLE:g}° з кроком "
                    f"{hatching.SPACING:g} мм за ГОСТ 2.306 на проєкції, де фігура має натуральну "
                    "величину. Порожнини й отвори залишено без штрихування."
                    + (f" Площина похила, тому рушій сам виконав заміну площин проєкцій і штрихує на "
                       f"{PLANE[name]}; осі заміни й причину кожної названо в кроках." if automatic else "")}


def developed(task: Task):
    """The task's development, or None. Refuses anything it cannot unroll exactly."""
    if isinstance(task, TransitionTask):
        return transitions.transition(*task.contours()).flat
    if not getattr(task, "development", False):
        return None
    operation = getattr(task, "operation", "projection")
    # A section task carries its cutting plane onto the development as the cut line.
    plane = task.plane.plane() if operation == "section" and getattr(task, "plane", None) else None
    if isinstance(task, PolySectionTask):
        points = tuple(vertex.point() for vertex in task.vertices)
        if task.apex is not None:
            return (unfold.pyramid_cut(points, task.apex.point(), plane) if plane
                    else unfold.pyramid(points, task.apex.point()))
        return unfold.prism_cut(points, task.height, plane) if plane else unfold.prism(points, task.height)
    if isinstance(task, RoundSectionTask):
        if task.solid in unfold.UNDEVELOPABLE:
            if not task.approximate or plane:
                raise ValueError(unfold.UNDEVELOPABLE[task.solid] if not plane else
                                 "Лінію зрізу на умовну розгортку сфери рушій не переносить.")
            return unfold.sphere_gores(task.radius)
        if plane:
            # The development does not depend on where the axis points: cut in the body's own frame.
            frame = RoundBody(task.solid, task.origin.point(), task.radius, task.height, task.axis)
            if frame.axis == "z":
                return unfold.round_cut(task.solid, task.origin.point(), task.radius, task.height, plane)
            seam = frame.to_world(frame.origin.translated(Vector3(task.radius, 0, 0)))
            return unfold.round_cut(task.solid, task.origin.point(), task.radius, task.height,
                                    frame.local_plane(plane), seam,
                                    f"з кінця осі {frame.axis} назад, до основи")
        return unfold.BUILDERS[task.solid](task.radius, task.height)
    raise ValueError("Розгортку будує призма, піраміда, циліндр або конус (kind=poly-section чи "
                     "round-section, з operation=projection або з січною площиною для лінії зрізу), "
                     "а також перехідник kind=transition.")


def characteristic(task: Task, subject: str) -> Vector3:
    """The direction an automatic replacement works on: the task's own line, or its plane normal."""
    if subject == "line":
        if isinstance(task, (SegmentTask, LinePlaneTask, DihedralTask)):
            return task.a.point().to(task.b.point())
        raise ValueError("Мета для прямої потребує заданої прямої: задайте kind=segment, "
                         "line-plane або dihedral, де a і b — кінці відрізка чи спільного ребра.")
    if isinstance(task, PlaneFigureTask):
        return figure(task)[0]
    if isinstance(task, DihedralTask):
        raise ValueError("Для двогранного кута мета стосується спільного ребра: виберіть "
                         "goal=projecting-line. Натуральна величина однієї грані кута не дає.")
    plane = getattr(task, "plane", None)
    if plane is None:
        raise ValueError("Мета для площини потребує заданої площини: задайте січну площину з "
                         "operation=section або kind=plane-figure з вершинами фігури.")
    return Vector3(*plane.normal.point())


def chain(task: Task) -> list[tuple[str, Vector3, str]]:
    """The replacements to perform: the axes given in the task, or the ones its goal implies."""
    if task.objective is None:
        return [(item.base, Vector3(*item.axis.point()), "") for item in task.transforms]
    if task.transforms:
        raise ValueError("Виберіть одне: або задані осі в transforms, або мету в objective. "
                         "Рушій не змішує задану й обчислену вісь.")
    subject, relation = GOALS[task.objective.goal]
    derived = align_axes(BASE[task.objective.base], characteristic(task, subject), relation)
    return [(task.objective.base if index == 1 else f"aux{index - 1}", axis,
             f"{PLACEMENT[(subject, reached)]}, тому {ACHIEVED[(subject, reached)]}")
            for index, (axis, reached) in enumerate(derived, 1)]


def extra_views(task: Task):
    """Auxiliary and axonometric views, each replacement's note, and the goal's outcome."""
    available = dict(BASE)
    views, notes = [], []
    for index, (base, axis, reason) in enumerate(chain(task), 1):
        if base not in available:
            raise ValueError(f"Проєкції {base} ще не побудовано: другу заміну можна "
                             "виконувати від front, top, right або aux1.")
        view = replace_plane(available[base], axis)
        name = f"aux{index}"
        available[name] = view
        views.append((name, view))
        number, preserved = RETAINED[base]
        new = SUBSCRIPT[index + 3]
        axis_name = f"x{SUBSCRIPT[number]}{new}"
        notes.append({
            "view": name, "plane": f"Π{new}", "base": base, "axis_label": axis_name,
            "axis": [float(component) for component in axis],
            "instruction": f"Π{new} замінює площину, парну до Π{SUBSCRIPT[number]}. Проведіть нову вісь "
                           f"{axis_name} у збереженій проєкції в заданому напрямі, тоді від неї "
                           f"відкладіть ту саму {preserved}, що й від попередньої осі. "
                           "Відстані переносяться без зміни; нова проєкція розгорнута так, "
                           "що вони відкладаються вниз від осі.",
            **({"reason": f"Вісь {axis_name} проведено {reason}."} if reason else {}),
        })
    if task.axonometry:
        views.append((task.axonometry, AXONOMETRIC[task.axonometry]))
    return views, notes, outcome(task, notes)


def outcome(task: Task, notes: list[dict]) -> dict | None:
    """What a stated goal produced: how many replacements it took and which view carries it."""
    if task.objective is None:
        return None
    subject, relation = GOALS[task.objective.goal]
    count = len(notes)
    view = f"aux{count}" if count else task.objective.base
    achieved = ACHIEVED[(subject, relation)]
    note = (f"Збережена проєкція {PLANE[view]} уже така, що {achieved}: заміна площин проєкцій "
            "тут не потрібна." if not count else
            f"{'Одна заміна' if count == 1 else 'Дві заміни'} площин проєкцій: на {PLANE[view]} "
            f"{achieved}. Вісь кожної заміни вибрав рушій, причина названа в кроках.")
    return {"goal": task.objective.goal, "base": task.objective.base, "subject": subject,
            "replacements": count, "view": view,
            "axes": [item["axis_label"] for item in notes], "note": note}


class PointTask(Task):
    kind: Literal["point"]
    a: XYZ


class SegmentTask(Task):
    kind: Literal["segment"]
    a: XYZ
    b: XYZ


class LinePlaneTask(Task):
    kind: Literal["line-plane"]
    a: XYZ
    b: XYZ
    plane: PlaneInput


class SectionTask(Task):
    kind: Literal["section"]
    solid: Literal["prism", "pyramid"]
    base: XYZ
    width: Length
    depth: Length
    height: Length
    plane: PlaneInput


class PolySectionTask(Task):
    kind: Literal["poly-section"]
    vertices: Annotated[list[XYZ], Field(min_length=3, max_length=32)]
    height: Length | None = None
    apex: XYZ | None = None
    operation: Literal["section", "projection"] = "section"
    plane: PlaneInput | None = None


class RoundSectionTask(Task):
    kind: Literal["round-section"]
    solid: Literal["sphere", "cylinder", "cone"]
    origin: XYZ
    radius: Length
    height: Length | None = None
    axis: Literal["z", "y", "x", "-z", "-y", "-x"] = Field(
        default="z", description="Direction of the axis of a cylinder or cone from origin (the centre of its base): "
                                 "z is vertical (⊥ Π₁), y is ⊥ Π₂, x is ⊥ Π₃. Inclined axes are kind=bodies.")
    operation: Literal["section", "projection"] = "section"
    plane: PlaneInput | None = None


class PlaneFigureTask(Task):
    """A flat figure in a general-position plane, given by its boundary vertices in cyclic order.

    Coplanarity and a non-zero area are checked exactly; a self-intersecting outline is not,
    because the order of the vertices is taken as the drawing's own.
    """
    kind: Literal["plane-figure"]
    vertices: Annotated[list[XYZ], Field(min_length=3, max_length=32)]


class DihedralTask(Task):
    """A dihedral angle: common edge AB, a point C of one face and D of the other."""
    kind: Literal["dihedral"]
    a: XYZ
    b: XYZ
    c: XYZ
    d: XYZ


class XY(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: Coordinate
    y: Coordinate


class ContourInput(BaseModel):
    """A contour: a convex polygon by its vertices, or a circle by centre and radius. Horizontal: `z` with
    `vertices` or `center`. In an inclined plane (the task's `normal`): `points` in space, or `origin` in space
    with `radius`."""
    model_config = ConfigDict(extra="forbid")
    z: Coordinate | None = None
    vertices: Annotated[list[XY], Field(min_length=3, max_length=32)] | None = None
    center: XY | None = None
    radius: Length | None = None
    points: Annotated[list[XYZ], Field(min_length=3, max_length=32)] | None = None
    origin: XYZ | None = None

    @model_validator(mode="after")
    def one_shape(self):
        ways = [self.vertices is not None, self.center is not None, self.points is not None, self.origin is not None]
        round_shape = self.center is not None or self.origin is not None
        if sum(ways) != 1 or round_shape != (self.radius is not None):
            raise ValueError("Контур задається або вершинами опуклого багатокутника, або центром і "
                             "радіусом кола — одним із двох способів, повністю.")
        if (self.vertices is not None or self.center is not None) != (self.z is not None):
            raise ValueError("Горизонтальний контур (vertices чи center) має висоту z; контур у просторі (points "
                             "чи origin) — без z.")
        return self

    @property
    def spatial(self) -> bool:
        return self.points is not None or self.origin is not None

    def contour(self) -> "transitions.Contour":
        if self.vertices is not None:
            return transitions.Contour(self.z, tuple((v.x, v.y) for v in self.vertices))
        return transitions.Contour(self.z, center=(self.center.x, self.center.y), radius=self.radius)


class TransitionTask(Task):
    """A transition piece (перехідник) between two convex contours in parallel horizontal planes.

    The surface is the lateral surface of the two contours' convex hull, which is developable; its
    development by triangulation is always part of the answer. Rulings and contours are split by visibility
    on every view (the sheet hides from both sides; its open ends do not).
    """
    kind: Literal["transition"]
    bottom: ContourInput
    top: ContourInput
    normal: XYZ | None = Field(default=None, description="Contours in parallel inclined planes: their common normal; "
                                                         "then both contours are given in space (points, origin).")

    @model_validator(mode="after")
    def planes(self):
        spatial = {self.bottom.spatial, self.top.spatial}
        if len(spatial) != 1:
            raise ValueError("Обидва контури задаються однаково: обидва горизонтальні або обидва в просторі.")
        if spatial == {True} and self.normal is None:
            raise ValueError("Контури в похилих площинах потребують спільної нормалі normal.")
        if spatial == {False} and self.normal is not None:
            raise ValueError("Нормаль normal задають лише для контурів у просторі (points, origin).")
        return self

    def frame(self):
        """(u, v, n) with n the unit normal; the contours are horizontal in it. None for horizontal contours."""
        if self.normal is None:
            return None
        n = self.normal.point()
        size = (n.x ** 2 + n.y ** 2 + n.z ** 2) ** .5
        if size < 1e-12:
            raise ValueError("Нормаль площин контурів не може бути нульовою.")
        n = Vector3(n.x / size, n.y / size, n.z / size)
        seed = Vector3(1, 0, 0) if abs(n.x) < .9 else Vector3(0, 1, 0)
        u = seed.cross(n)
        length = (u.x ** 2 + u.y ** 2 + u.z ** 2) ** .5
        u = Vector3(u.x / length, u.y / length, u.z / length)
        return u, n.cross(u), n

    def contours(self):
        frame = self.frame()
        if frame is None:
            return self.bottom.contour(), self.top.contour()
        u, v, n = frame

        def dot(p, w):
            return p.x * w.x + p.y * w.y + p.z * w.z

        found = []
        for contour, name in ((self.bottom, "нижній"), (self.top, "верхній")):
            if contour.origin is not None:
                o = contour.origin.point()
                found.append(transitions.Contour(dot(o, n), center=(dot(o, u), dot(o, v)), radius=contour.radius))
                continue
            points = [p.point() for p in contour.points]
            levels = [dot(p, n) for p in points]
            if max(levels) - min(levels) > 1e-7 * max(1.0, *(abs(c) for p in points for c in p)):
                raise ValueError(f"Вершини контуру ({name}) не лежать у площині, перпендикулярній до normal: "
                                 "площини контурів мають бути паралельними.")
            found.append(transitions.Contour(sum(levels) / len(levels), tuple((dot(p, u), dot(p, v)) for p in points)))
        return tuple(found)

    def to_world(self):
        frame = self.frame()
        if frame is None:
            return lambda p: p
        u, v, n = frame
        return lambda p: Point3(*(p.x * a + p.y * b + p.z * c for a, b, c in zip(u, v, n)))

class PartialXYZ(BaseModel):
    """A point given by one projection: at most one coordinate left out, to be found on the surface."""
    model_config = ConfigDict(extra="forbid")
    x: Coordinate | None = None
    y: Coordinate | None = None
    z: Coordinate | None = None


class TangentPlaneTask(Task):
    """Tangent plane at a point of a sphere or of a cylinder or cone whose axis is x, y or z (`axis`).

    Leave one coordinate of `point` out to give the point by a projection, as in a textbook task;
    when two surface points share that projection, `side` says whether the missing coordinate is
    the larger (max) or the smaller (min) one. Without it the engine asks instead of choosing.
    """
    kind: Literal["tangent-plane"]
    solid: Literal["sphere", "cylinder", "cone"]
    origin: XYZ = Field(description="Centre of the sphere, or centre of the base of the cylinder or cone.")
    radius: Length
    height: Length | None = None
    axis: Literal["z", "y", "x", "-z", "-y", "-x"] = Field(
        default="z", description="Axis of a cylinder or cone from origin: z vertical, y ⊥ Π₂, x ⊥ Π₃.")
    point: PartialXYZ
    side: Literal["min", "max"] | None = None


class LineTracesTask(Task):
    """Traces of line AB: where it pierces Π₁ (z = 0), Π₂ (y = 0) and Π₃ (x = 0), and its quadrants."""
    kind: Literal["line-traces"]
    a: XYZ
    b: XYZ


class PlaneTracesTask(Task):
    """Traces h₀, f₀, p₀ of a plane and its vanishing points on the axes. With `point` given by two
    coordinates, the third is found on the plane through a horizontal parallel to h₀."""
    kind: Literal["plane-traces"]
    plane: PlaneInput
    point: PartialXYZ | None = None


class RotationTask(Task):
    """Rotation methods of descriptive geometry on a segment (2 vertices) or a flat figure (3+).

    about-projecting-line: a segment about a vertical axis (⊥ Π₁) or one ⊥ Π₂ until level (true length).
    plane-parallel: a segment to a level position; a figure in two moves to a horizontal one (true size).
    into-level-plane: a figure about its horizontal or frontal through vertex 1 into that level plane.
    """
    kind: Literal["rotation"]
    method: Literal["about-projecting-line", "plane-parallel", "into-level-plane"]
    vertices: Annotated[list[XYZ], Field(min_length=2, max_length=32)]
    axis: Literal["vertical", "frontal-projecting"] = Field(
        default="vertical", description="about-projecting-line: the axis ⊥ Π₁ (vertical) or ⊥ Π₂.")
    through: XYZ | None = Field(default=None, description="A point of the rotation axis; vertex 1 if omitted.")
    about: Literal["horizontal", "frontal"] = Field(
        default="horizontal", description="into-level-plane: the level line of the figure through vertex 1.")


class TangentConditionTask(Task):
    """Tangent planes fixed by a condition instead of the contact point.

    through-line (sphere; a, b on the line), parallel-to-plane (sphere; plane), through-point
    (cylinder or cone with axis x, y or z; a outside the body), parallel-to-line (cylinder or cone; a, b on the
    line). Every solution is returned: usually two.
    """
    kind: Literal["tangent-plane-condition"]
    solid: Literal["sphere", "cylinder", "cone"]
    origin: XYZ = Field(description="Centre of the sphere, or centre of the base of the cylinder or cone.")
    radius: Length
    height: Length | None = None
    axis: Literal["z", "y", "x", "-z", "-y", "-x"] = Field(
        default="z", description="Axis of a cylinder or cone from origin: z vertical, y ⊥ Π₂, x ⊥ Π₃.")
    condition: Literal["through-line", "parallel-to-plane", "through-point", "parallel-to-line"]
    a: XYZ | None = None
    b: XYZ | None = None
    plane: PlaneInput | None = None


class RevolutionSectionTask(Task):
    """Section of a general surface of revolution with its axis along a coordinate axis, given by its meridian.

    `profile` lists (r, z) along the meridian: r is the distance from the axis, z the position along `direction`
    (from the coordinate 0 of that axis). Close the body by starting and ending on the axis (r = 0); an open
    profile is a shell. A horizontal axis is solved in the body's own frame and carried back exactly.
    """
    kind: Literal["revolution-section"]
    axis: Annotated[tuple[Coordinate, Coordinate], Field(
        description="The other two coordinates of the axis, in world order: x, y for direction z; x, z for y; "
                    "y, z for x.")] = (0, 0)
    direction: Literal["z", "-z", "x", "-x", "y", "-y"] = Field(
        default="z", description="Direction of the axis; the meridian's z runs along it.")
    profile: Annotated[list[tuple[Annotated[float, Field(ge=0, le=1000)], Coordinate]],
                       Field(min_length=2, max_length=48)]
    plane: PlaneInput


class LineCondition(BaseModel):
    """One condition on the sought line. Planes take origin + normal, lines two points p, q."""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["parallel-plane", "perpendicular-line", "meets-line", "parallel-line", "in-plane"]
    origin: XYZ | None = None
    normal: XYZ | None = None
    p: XYZ | None = None
    q: XYZ | None = None

    @model_validator(mode="after")
    def operands(self):
        plane = self.kind in ("parallel-plane", "in-plane")
        if plane and (self.normal is None or (self.kind == "in-plane" and self.origin is None)):
            raise ValueError(f"Умова {self.kind} потребує площини: normal" +
                             (" і origin." if self.kind == "in-plane" else "."))
        if not plane and (self.p is None or self.q is None):
            raise ValueError(f"Умова {self.kind} потребує прямої: двох точок p і q.")
        return self

    def condition(self) -> "constraints.Condition":
        if self.kind in ("parallel-plane", "in-plane"):
            return constraints.Condition(self.kind, constraints.exact(self.normal.point()),
                                         constraints.exact(self.origin.point()) if self.origin else None)
        return constraints.Condition(self.kind, None, constraints.exact(self.p.point()),
                                     constraints.exact(self.q.point()))


class ConstrainedLineTask(Task):
    """A line through point a fixed by conditions (two, or one «parallel-line»), solved exactly."""
    kind: Literal["constrained-line"]
    a: XYZ
    conditions: Annotated[list[LineCondition], Field(min_length=1, max_length=2)]


class PlaneConditionInput(BaseModel):
    """One condition on the sought plane: lines by two points p, q; planes by their normal."""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["parallel-line", "perpendicular-plane", "contains-line", "perpendicular-line"]
    p: XYZ | None = None
    q: XYZ | None = None
    normal: XYZ | None = None

    @model_validator(mode="after")
    def operands(self):
        if self.kind == "perpendicular-plane" and self.normal is None:
            raise ValueError("Умова perpendicular-plane потребує нормалі площини normal.")
        if self.kind != "perpendicular-plane" and (self.p is None or self.q is None):
            raise ValueError(f"Умова {self.kind} потребує прямої: двох точок p і q.")
        return self

    def condition(self):
        if self.kind == "perpendicular-plane":
            return constraints.PlaneCondition(self.kind, normal=constraints.exact(self.normal.point()))
        return constraints.PlaneCondition(self.kind, constraints.exact(self.p.point()), constraints.exact(self.q.point()))


class ConstrainedPlaneTask(Task):
    """A plane through point a fixed by conditions, solved exactly."""
    kind: Literal["constrained-plane"]
    a: XYZ
    conditions: Annotated[list[PlaneConditionInput], Field(min_length=1, max_length=2)]


class DistancePointsTask(Task):
    """Points of line PQ at a given distance from a point (center) or from a plane."""
    kind: Literal["points-at-distance"]
    p: XYZ
    q: XYZ
    distance: Length
    center: XYZ | None = None
    plane: PlaneInput | None = None

    @model_validator(mode="after")
    def one_target(self):
        if (self.center is None) == (self.plane is None):
            raise ValueError("Задайте одне: точку center або площину plane, від якої відкладається відстань.")
        return self


class EquidistantTask(Task):
    """A point equidistant from given elements, found as the meeting of loci.

    on-line-from-points: on line p–q, equidistant from a and b. circumcentre: in the plane of a, b, c,
    equidistant from all three. on-line-from-planes: on line p–q, equidistant from two planes.
    """
    kind: Literal["equidistant-point"]
    mode: Literal["on-line-from-points", "circumcentre", "on-line-from-planes"]
    p: XYZ | None = None
    q: XYZ | None = None
    a: XYZ | None = None
    b: XYZ | None = None
    c: XYZ | None = None
    planes: Annotated[list[PlaneInput], Field(max_length=2)] = Field(default_factory=list)

    @model_validator(mode="after")
    def operands(self):
        need = {"on-line-from-points": ("p", "q", "a", "b"), "circumcentre": ("a", "b", "c"),
                "on-line-from-planes": ("p", "q")}[self.mode]
        missing = [name for name in need if getattr(self, name) is None]
        if missing or (self.mode == "on-line-from-planes" and len(self.planes) != 2):
            raise ValueError(f"Для {self.mode} задайте: " + ", ".join(missing or ["дві площини planes"]) + ".")
        return self


class SphereLocusTask(Task):
    """The points of a sphere at a given distance from a point or from a plane: one or two circles."""
    kind: Literal["sphere-locus"]
    center: XYZ
    radius: Length
    distance: Length
    point: XYZ | None = None
    plane: PlaneInput | None = None

    @model_validator(mode="after")
    def one_reference(self):
        if (self.point is None) == (self.plane is None):
            raise ValueError("Задайте одне: точку point або площину plane, від якої відкладається відстань.")
        return self


GeometryTask = Annotated[
    PointTask | SegmentTask | LinePlaneTask | SectionTask | PolySectionTask | RoundSectionTask |
    PlaneFigureTask | DihedralTask | TransitionTask | TangentPlaneTask | LineTracesTask | PlaneTracesTask |
    RotationTask | TangentConditionTask | RevolutionSectionTask | ConstrainedLineTask | ConstrainedPlaneTask |
    DistancePointsTask | EquidistantTask | SphereLocusTask,
    Field(discriminator="kind"),
]


@dataclass(frozen=True)
class Mark:
    label: str
    point: Point3
    # "plane" names a line of a plane: drawn and labelled, but not part of the body's overall size.
    role: Literal["given", "result", "construction", "plane"] = "given"


@dataclass(frozen=True)
class Stroke:
    points: tuple[Point3, ...]
    role: Literal["given", "plane", "result", "center", "construction"] = "given"
    closed: bool = False
    # A stroke split by visibility belongs to one view; every other stroke is drawn in all of them.
    view: str | None = None
    hidden: bool = False


@dataclass(frozen=True)
class Step:
    title: str
    explanation: str
    marks: tuple[Mark, ...] = ()
    strokes: tuple[Stroke, ...] = ()
    body: Polyhedron | RoundBody | None = None
    tools: str = "Лінійка, креслярський косинець, твердий олівець"
    paper: tuple[str, ...] = ()
    body_views: tuple[str, ...] | None = None


def edge_construction(body: Polyhedron, plane: Plane):
    lines = []
    instructions = []
    for i, j in body.edges:
        a, b = body.vertices[i], body.vertices[j]
        left, right = plane.signed_value(a), plane.signed_value(b)
        if left * right < 0:
            fraction = float(left / (left - right))
            lines.append(Stroke((a, b), "construction"))
            instructions.append(
                f"На ребрі від ({a.x:g}, {a.y:g}, {a.z:g}) до ({b.x:g}, {b.y:g}, {b.z:g}) "
                f"відкладіть {100 * fraction:.6g}% довжини від першого кінця. "
                "Відношення зберігається на будь-якій проєкції, де ребро має довжину."
            )
    return tuple(lines), tuple(instructions)


def projection_steps(task: PointTask | SegmentTask):
    a = task.a.point()
    if isinstance(task, PointTask):
        return "point", (a,), [
            Step("Знайдіть проєкції точки A",
                 "На фронтальному вигляді використайте x і z, зверху — x і y, праворуч — y і z.",
                 (Mark("A", a, "result"),),
                 paper=(f"Від O відкладіть x={a.x:g} мм ліворуч для додатного x. "
                        f"На фронтальному вигляді від цього місця відкладіть z={a.z:g} мм угору для додатного z.",
                        f"На плані на тій самій вертикалі відкладіть y={a.y:g} мм униз для додатного y. "
                        "Від’ємні значення відкладайте у протилежний бік.")),
            Step("Зв’яжіть однойменні проєкції",
                 "Косинцем перенесіть x між A₂ та A₁ і висоту z між A₂ та A₃. Глибину y перенесіть через лінію під 45°.",
                 paper=("Від A₂ проведіть тонку горизонталь до області профілю. "
                        "Від A₁ проведіть горизонталь до діагоналі 45°, а від перетину — вертикаль до першої горизонталі. Там буде A₃.",
                        "Залиште позначення A₁, A₂, A₃. Лінії перенесення залиште тонкими або зітріть після перевірки.")),
        ]
    segment = Segment(a, task.b.point())
    b = segment.end
    coincident = a == b
    explanation = (
        "Кінці збігаються, тому відрізок є точкою у всіх виглядах." if coincident else
        "У кожному вигляді з’єднайте відповідні кінці. Якщо вони збігаються, проєкція є точкою."
    )
    return ("point" if coincident else "segment"), (a,) if coincident else (a, b), [
        Step("Спроєктуйте кінці відрізка", "Відкладіть координати A і B у трьох виглядах. Проведіть тонкі лінії зв’язку косинцем.",
             (Mark("A", a),) if coincident else (Mark("A", a), Mark("B", b)),
             paper=("Від O відкладіть ширину x і висоту z для кожного кінця. "
                    "Під фронтальним або над ним відкладіть глибину y на плані. "
                    "Перенесіть глибину через 45°, а висоту — горизонталлю до профілю.",)),
        Step("Побудуйте проєкції відрізка", explanation,
             strokes=(Stroke((segment.start, segment.end), "result"),),
             paper=("Прикладіть лінійку до A₁ і B₁ та проведіть суцільний відрізок. "
                    "Повторіть для індексів 2 і 3. Якщо кінці збігаються, залиште одну точку з обома позначеннями.",)),
    ]


def line_plane_steps(task: LinePlaneTask):
    line = Line(task.a.point(), task.b.point())
    plane = task.plane.plane()
    result = intersect_line_plane(line, plane)
    a, b, hit = line.start, line.through, result.point
    center = hit if hit is not None else plane.project(a)
    u, v = plane.basis()
    span = max(1, *(abs(component) for component in a.to(b)))
    patch = tuple(center.translated(u.scaled(s * span / 2)).translated(v.scaled(t * span / 2))
                  for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1)))
    points = () if hit is None else (hit,)
    auxiliary = ()
    if hit is not None:
        direction = a.to(b).unit()
        normal = plane.normal.unit()
        axes = (Vector3(0, 0, 1), Vector3(0, 1, 0), Vector3(1, 0, 0))
        axis = max(axes, key=lambda vector: abs(vector.dot(normal)) * hypot(*direction.cross(vector)))
        if not axis.dot(normal) or hypot(*direction.cross(axis)) < 1e-8:
            axis = min(axes, key=lambda vector: abs(vector.dot(direction)))
        trace = normal.cross(direction.cross(axis)).unit().scaled(span / 2)
        marks = ()
        traces = (Stroke((hit.translated(trace.scaled(-1)), hit.translated(trace)), "construction"),
                  Stroke((a, a.translated(axis.scaled(span / 2))), "construction"))
        instructions = ("Почніть від A і проведіть тонку лінію в напрямку показаної осі. "
                        "Разом з AB вона задає допоміжну площину.",
                        "Знайдіть дві точки, спільні для обох площин, і сполучіть їх лінійкою. "
                        "У вигляді, де прямі не накладаються, їхній перетин задає P.")
        if abs(axis.dot(normal)) >= 1e-8:
            q, r = (intersect_line_plane(Line(p, p.translated(axis)), plane).point for p in (a, b))
            if q != r and max(abs(value) for point in (q, r) for value in point) <= 1e12:
                marks = (Mark("Q", q, "construction"), Mark("R", r, "construction"))
                traces += (Stroke((a, q), "construction"), Stroke((b, r), "construction"),
                           Stroke((q, r), "construction"))
                instructions = ("Від A та B проведіть дві тонкі паралельні прямі вздовж показаної осі. "
                                "Разом із AB вони лежать в одній допоміжній площині.",
                                "На перетині цих прямих із заданою площиною позначте Q та R. "
                                "Лінійкою проведіть QR і продовжте її до перетину з AB у вигляді, де їх можна розрізнити.")
        auxiliary = (Step("Проведіть допоміжну пряму",
                          "Візьміть допоміжну площину через AB, паралельну показаній осі. "
                          "Тонка пряма є спільною лінією цієї площини й заданої площини.",
                          marks, traces, paper=instructions),)
    explanation = {
        "point": "Підставте P = A + t(B − A) у рівняння площини. На ватмані проведіть через AB "
                 "допоміжну проєкціювальну площину. Побудуйте пряму її перетину із заданою "
                 "площиною. Там, де ця пряма перетне AB, буде точка P.",
        "parallel": "Напрям прямої перпендикулярний нормалі, а точка A поза площиною. Перетину немає.",
        "contained": "Обидві точки прямої належать площині. Спільних точок нескінченно багато.",
    }[result.kind]
    return result.kind, points, [
        Step("Побудуйте пряму та площину",
             "A і B задають нескінченну пряму. Блакитний контур показує фрагмент заданої площини.",
             (Mark("A", a), Mark("B", b)), (Stroke((a, b)), Stroke(patch, "plane", True))),
        *auxiliary,
        Step("Визначте перетин", explanation,
             () if hit is None else (Mark("P", hit, "result"),),
             () if hit is None else (Stroke((a, hit)),),
             paper=("Із P проведіть тонкі лінії зв’язку до двох інших виглядів. "
                    "Перевірте, що P лежить на відповідних проєкціях AB. Залиште точку P та її позначення."
                    if hit is not None else "Збережіть задану пряму та контур площини. Окремої точки P тут немає.",)),
    ]


def section_steps(task: SectionTask):
    solid = rectangular_solid(task.solid, task.base.point(), task.width, task.depth, task.height)
    plane = task.plane.plane()
    result = intersect_polyhedron_plane(solid, plane)
    contour = result.contour
    points = contour.vertices if contour else result.vertices
    edges, instructions = edge_construction(solid, plane)
    message = {
        "empty": "Усі вершини лежать по один бік площини. Спільних точок немає.",
        "point": "Площина торкається однієї вершини. Переріз вироджується в точку.",
        "segment": "Площина торкається вздовж ребра. Переріз є відрізком.",
        "face": "Площина збігається з гранню. Контур перерізу є межею цієї грані.",
        "polygon": "З’єднайте точки по колу в площині перерізу та замкніть контур.",
    }[result.kind]
    return result.kind, points, [
        Step("Спроєктуйте ребра тіла", "Перенесіть ребра на три вигляди. Видимі проведіть суцільно, закриті гранями — штриховою лінією.",
             body=solid),
        Step("Знайдіть спільні точки з площиною",
             "Обчисліть знак рівняння площини у вершинах. На ребрах зі зміною знака знайдіть точку перетину. "
             "Додайте вершини, що вже належать площині. На ватмані перенесіть знайдені "
             "точки на інші вигляди тонкими лініями косинця.",
             tuple(Mark(f"S{i}", point, "result") for i, point in enumerate(points, 1)), edges,
             paper=instructions or ("Позначте вершини, що лежать у площині. Якщо їх немає і жодне ребро не перетинається, контур порожній.",)),
        Step("Визначте контур перерізу", message,
             strokes=(Stroke(points, "result", contour is not None),) if len(points) > 1 else (),
             paper=("Прикладіть лінійку до сусідніх точок на одній грані. Обведіть замкнений контур, "
                    "якщо він є. Тонкі лінії зв’язку не входять до контуру.",)),
    ]


def drawing_steps(steps: list[Step], scheme: str, extra=()) -> list[dict]:
    views = [("front", FRONT), ("top", TOP)]
    if scheme == "third-angle":
        views.reverse()
    views.append(("right", RIGHT))
    # Opt-in only: every existing scene keeps exactly the three orthographic views.
    views.extend(extra)
    body_strokes = {}
    marks: list[Mark] = []
    strokes: list[Stroke] = []
    frames = []
    for index, step in enumerate(steps):
        marks.extend(step.marks)
        strokes.extend(step.strokes)
        if isinstance(step.body, RoundBody):
            body_strokes = {}
            for name, view in views:
                if step.body_views is not None and name not in step.body_views:
                    continue
                body_strokes[name] = outline_strokes(step.body, view)
        elif isinstance(step.body, Polyhedron):
            body_strokes = {
                name: sorted(
                    ({"role": "given", "closed": False, "hidden": hidden, "points": [a, b]}
                     for a, b, hidden in projected_edges(step.body, view)),
                    key=lambda stroke: not stroke["hidden"],
                ) for name, view in views
            }
        frames.append({
            "title": step.title,
            "guides": index > 0 or len(marks) > 1,
            "explanation": step.explanation,
            "paper": {"tools": step.tools, "instructions": step.paper or (step.explanation,)},
            "views": [{
                "id": view_id,
                "marks": [{"label": mark.label, "role": mark.role, "at": view.project(mark.point)}
                          for mark in marks],
                "strokes": body_strokes.get(view_id, []) + [{"role": stroke.role, "closed": stroke.closed,
                             "points": [view.project(point) for point in stroke.points],
                             **({"hidden": True} if stroke.hidden else {})}
                            for stroke in strokes if stroke.view in (None, view_id)],
            } for view_id, view in views],
        })
    return frames


def polygonal_steps(task: PolySectionTask):
    body, cells = polygonal_body(tuple(p.point() for p in task.vertices), height=task.height,
                                 apex=task.apex.point() if task.apex is not None else None)
    if task.operation == "projection":
        return body_projection_steps(body, body.vertices)
    if task.plane is None:
        raise ValueError("Задайте точку й нормаль січної площини.")
    plane = task.plane.plane()
    section = polygonal_section(body, cells, plane)
    edges, instructions = edge_construction(body, plane)
    return section.kind, section.vertices, [
        Step("Побудуйте три вигляди багатогранника",
             "Креслярським косинцем перенесіть висоти й глибини. Обведіть видимі ребра суцільно, "
             "невидимі — штрихами.", body=body),
        Step("Позначте точки перерізу",
             "На ребрах по різні боки площини знайдіть точки перетину. Перенесіть їх лініями зв’язку.",
             tuple(Mark(f"S{i}", p, "result") for i, p in enumerate(section.vertices, 1)), edges,
             paper=instructions or ("Відмітьте спільні вершини на гранях. За відсутності спільних точок нічого не обводьте.",)),
        Step("Зберіть контур",
             "З’єднайте точки в межах кожної грані. Якщо частини перерізу розділені, "
             "обведіть кожну окремо. Якщо спільних точок немає, контур порожній.",
             strokes=tuple(Stroke(path.points, "result", path.closed)
                           for path in section.boundaries if len(path.points) > 1)),
    ]


AXIS_WORDS = {
    "z": {"planes": "горизонтальні", "view": "плані", "along": "z", "pair": "xy", "level": "горизонталь"},
    "y": {"planes": "фронтальні", "view": "фронтальній проєкції", "along": "y", "pair": "xz",
          "level": "лінію зв’язку, перпендикулярну до осі"},
    "x": {"planes": "профільні", "view": "профільній проєкції", "along": "x", "pair": "yz",
          "level": "лінію зв’язку, перпендикулярну до осі"},
}


def round_steps(task: RoundSectionTask):
    world = RoundBody(task.solid, task.origin.point(), task.radius, task.height,
                      "z" if task.solid == "sphere" else task.axis)
    if world.axis == "z":
        return round_steps_local(task, world)
    # Solved in the body's own frame, where the axis is vertical; every point is carried back exactly.
    kind, guides, steps = round_steps_local(task, world)
    return kind, tuple(map(world.to_world, guides)), carried(world, steps)


def carried(world: RoundBody, steps):
    """Steps built in a body's own frame, with every point carried back to the world exactly."""
    move = world.to_world
    return [Step(step.title, step.explanation,
                 tuple(Mark(m.label, move(m.point), m.role) for m in step.marks),
                 tuple(replace(st, points=tuple(map(move, st.points))) for st in step.strokes),
                 world if step.body is not None else None, step.tools, step.paper, step.body_views)
            for step in steps]


def round_steps_local(task: RoundSectionTask, world: RoundBody):
    body = world.local()
    words = AXIS_WORDS[world.axis[-1]]
    origin = body.origin
    reach = body.radius * 1.12
    low = -reach if body.kind == "sphere" else -reach * 0.1
    high = reach if body.kind == "sphere" else body.height + reach * 0.1
    axes = tuple(Stroke((origin.translated(Vector3(*a)), origin.translated(Vector3(*b))), "center")
                 for a, b in (((-reach, 0, 0), (reach, 0, 0)), ((0, -reach, 0), (0, reach, 0)),
                              ((0, 0, low), (0, 0, high))))
    if task.operation == "projection":
        points = (origin,) if body.height is None else (origin, origin.translated(Vector3(0, 0, body.height)))
        return body_projection_steps(body, points, axes, upright=world.axis == "z")
    if task.plane is None:
        raise ValueError("Задайте точку й нормаль січної площини.")
    plane = world.local_plane(task.plane.plane())
    section = round_section(body, plane)
    method = (
        "Опустіть перпендикуляр від центра сфери на площину. У натуральному вигляді "
        "побудуйте циркулем коло з радіусом, знайденим за теоремою Піфагора."
        if body.kind == "sphere" else
        f"Проведіть тонкі {words['planes']} допоміжні площини. На кожній побудуйте циркулем коло "
        "тіла і перетніть його зі слідом січної площини. Перенесіть отримані точки косинцем."
    )
    message = {
        "empty": "Площина лежить поза тілом. Спільних точок немає.",
        "point": "Площина має з тілом одну спільну точку.",
        "segment": "Збігається одна твірна. Обведіть її відрізок у межах тіла.",
        "triangle": "Площина проходить через вершину. З’єднайте дві твірні й хорду основи.",
        "rectangle": "Площина паралельна осі. З’єднайте дві твірні та хорди торців.",
        "circle": "Переріз є колом. Нанесіть опорні точки циркулем і перенесіть їх у потрібні вигляди.",
        "ellipse": "Бічна крива еліптична. Проведіть її лекалом через опорні точки. На торці замкніть зріз хордою, якщо крива обрізана.",
        "parabola": "Площина паралельна твірній конуса. Проведіть параболічну дугу лекалом і з’єднайте її кінці хордою основи.",
        "hyperbola": "Проведіть гіперболічну дугу лекалом. Збережіть гілку в межах тіла й замкніть її хордою основи.",
    }[section.kind]
    levels = {}
    if body.kind != "sphere" and section.kind not in ("circle", "point", "segment"):
        for point in section.guides:
            levels.setdefault(point.z, []).append(point)
    chords = tuple(Stroke(tuple(points), "construction") for points in levels.values() if len(points) == 2)
    supports = ()
    support_marks = ()
    paper = []
    if body.kind == "sphere" and section.guides:
        center = plane.project(origin)
        distance = hypot(*origin.to(center))
        radius = hypot(*center.to(section.guides[0]))
        supports = (Stroke((origin, center), "construction"),)
        support_marks = (Mark("Oс", origin, "construction"), Mark("K", center, "construction"))
        paper.append(f"Від центра сфери Oс опустіть перпендикуляр до площини. Його основа K є центром перерізу. "
                     f"Довжина OсK = {distance:.6g} мм, радіус перерізу = {radius:.6g} мм. "
                     "У вигляді, паралельному площині, поставте ніжку циркуля в K і відкладіть цей радіус.")
    elif section.guides:
        nx, ny, nz = plane.normal.unit()
        horizontal = hypot(nx, ny)
        for z in sorted({p.z for p in section.guides}):
            radius = body.radius if body.kind == "cylinder" else body.radius * (1 - (z - origin.z) / body.height)
            if radius <= 0:
                continue
            center = Point3(origin.x, origin.y, z)
            rim = circle(center, radius, Vector3(1, 0, 0), Vector3(0, 1, 0))
            supports += (Stroke(rim.points, "construction", True),)
            trace_instruction = "Якщо січна площина горизонтальна, це коло і є перерізом."
            if horizontal:
                q = plane.origin
                offset = ((nx / horizontal) * (q.x - center.x) + (ny / horizontal) * (q.y - center.y)
                          + nz * (q.z - z) / horizontal)
                if abs(offset) <= radius * (1 + 1e-8):
                    trace_center = center.translated(Vector3(nx / horizontal, ny / horizontal, 0).scaled(offset))
                    tangent = Vector3(-ny / horizontal, nx / horizontal, 0).scaled(radius * 1.15)
                    supports += (Stroke((trace_center.translated(tangent.scaled(-1)),
                                         trace_center.translated(tangent)), "construction"),)
                    # Coordinates are said in the world frame: the local one is only the solver's.
                    seen = world.to_world(trace_center)
                    normal = world.to_world(world.origin.translated(Vector3(nx, ny, 0)))
                    normal = world.origin.to(normal)
                    a, b = words["pair"]
                    trace_instruction = (
                        f"На {words['view']} позначте точку ({getattr(seen, a):.6g}, {getattr(seen, b):.6g}) мм "
                        f"у просторових координатах {a}, {b}. Через неї проведіть лінійкою тонку пряму, "
                        f"перпендикулярну до {'горизонтального ' if a + b == 'xy' else ''}напряму нормалі "
                        f"({getattr(normal, a):.6g}, {getattr(normal, b):.6g}). "
                        "Перетини цієї прямої з колом дають точки перерізу на цьому рівні."
                    )
            level = getattr(world.to_world(center), words["along"])
            paper.append((f"На висоті z={level:.6g} мм проведіть горизонталь від осі. " if words["along"] == "z" else
                          f"На рівні {words['along']}={level:.6g} мм проведіть {words['level']}. ")
                         + f"На {words['view']} поставте циркуль "
                         f"у проєкцію осі й накресліть тонке коло радіуса {radius:.6g} мм. "
                         + trace_instruction)
    if section.guides:
        paper.append("Від позначених точок проведіть тонкі лінії зв’язку косинцем. "
                     "Перенесіть висоту горизонталлю, глибину через 45°.")
    return section.kind, section.guides, [
        Step("Побудуйте осі та обриси тіла",
             "Нанесіть осі штрихпунктиром. Побудуйте колові обриси циркулем, а твірні — лінійкою.",
             strokes=axes, body=body, tools="Лінійка, косинець, циркуль",
             paper=(f"Позначте центр ({origin.x:g}, {origin.y:g}, {origin.z:g}) мм. "
                    f"Від нього відкладіть радіус {body.radius:g} мм.",
                    (f"Від центра основи відкладіть угору {body.height:g} мм." if world.axis == "z" else
                     f"Від центра основи відкладіть {body.height:g} мм уздовж осі {world.axis}.")
                    if body.height is not None
                    else "У кожному вигляді обведіть коло навколо проєкції центра.")),
        Step("Знайдіть опорні точки", method,
             support_marks + tuple(Mark(f"S{i}", p, "result") for i, p in enumerate(section.guides, 1)),
             supports + chords, tools="Косинець, циркуль, твердий олівець", paper=tuple(paper)),
        Step("Проведіть контур перерізу", message,
             strokes=tuple(Stroke(path.points, "result", path.closed)
                           for path in section.boundaries if len(path.points) > 1),
             tools="Лекало, циркуль, лінійка",
             paper=(message, "Залиште контур перерізу, обриси тіла й осі. Допоміжні кола та лінії перенесення не обводьте.")),
    ]


def body_projection_steps(body, points, axes=(), upright=True):
    # The cone's own lesson speaks of a vertical axis ("угору", "фронтальні твірні"); other axes take the general one.
    if isinstance(body, RoundBody) and body.kind == "cone" and upright:
        r,h = body.radius,body.height
        return "projection",points,[
            Step("Позначте центр основи й вершину",
                 f"На фронтальному вигляді проведіть вісь косинцем. Від центра основи відкладіть {h:g} мм угору.",
                 tuple(Mark(f"V{i}", p) for i,p in enumerate(points,1)), axes,
                 paper=(f"На фронтальній осі відкладіть {h:g} мм від центра основи до вершини.",
                        "Через обидві точки проведіть тонкі горизонталі до профілю: висоти у цих двох виглядах однакові.")),
            Step("Проведіть фронтальні твірні",
                 f"Через центр основи проведіть горизонталь. Від осі відкладіть {r:g} мм ліворуч і {r:g} мм праворуч.",
                 body=body,body_views=("front",),
                 paper=(f"З’єднайте позначки на відстані {r:g} мм від осі з вершиною. Основа між ними має ширину {2*r:g} мм.",)),
            Step("Накресліть основу циркулем на плані",
                 f"Перенесіть положення центра з фронтального вигляду вертикальною лінією зв’язку. "
                 f"У центрі плану встановіть циркуль на {r:g} мм і проведіть коло.",
                 body=body,body_views=("front","top"),tools="Косинець, циркуль",
                 paper=(f"Перевірте діаметр плану: {2*r:g} мм. Вершина проєктується в центр основи.",)),
            Step("Перенесіть висоти й накресліть профіль",
                 f"Від профільної осі на рівні основи відкладіть по {r:g} мм ліворуч і праворуч. "
                 "З’єднайте кінці основи з перенесеною вершиною.",
                 body=body,paper=(f"Звірте висоту профілю з фронтальним виглядом: {h:g} мм. "
                                  f"Звірте ширину основи з планом: {2*r:g} мм.",)),
        ]
    return "projection", points, [
        Step("Позначте опорні точки",
             "Відкладіть координати від початку O. Косинцем перенесіть висоти між фронтальним і профільним виглядами, "
             "а глибини з плану — через лінію під 45°.",
             tuple(Mark(f"V{i}", p) for i, p in enumerate(points, 1)), axes),
        Step("Обведіть три вигляди",
             "З’єднайте проєкції сусідніх вершин лінійкою. Для круглих обрисів поставте циркуль у проєкцію центра "
             "та відкладіть радіус. Збережіть суцільні обриси, штрихові закриті ребра й штрихпунктирні осі.",
             body=body),
    ]


def figure(task: PlaneFigureTask):
    """Exact normal and validated vertices of a planar figure."""
    points = tuple(vertex.point() for vertex in task.vertices)
    if len(set(points)) != len(points):
        raise ValueError("Вершини фігури мусять бути різними точками.")
    normal = area_vector(points)
    if not any(normal):
        raise ValueError("Задані вершини не утворюють фігури з площею: вони або збігаються, "
                         "або лежать на одній прямій.")
    if not coplanar(points, normal):
        raise ValueError("Вершини не лежать в одній площині, тому плоскої фігури немає. "
                         "Натуральну величину має лише плоска фігура; перевірте координати.")
    return normal, points


def vertex_labels(count: int) -> list[str]:
    """A, B, C … while the alphabet lasts; numbered vertices beyond it."""
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return list(letters[:count]) if count <= len(letters) else [f"V{i}" for i in range(1, count + 1)]


def level_step(objective: dict, normal: Vector3, through: Point3, span: float) -> Step:
    """The level line of the figure's plane: the first new axis crosses its projection."""
    base = objective["base"]
    mark, name = LEVEL[base]
    index = SUBSCRIPT[RETAINED[base][0]]
    direction = Vector3(*(float(component) for component in
                          reduced(normal.cross(Vector3(*exact(sight(BASE[base]))))))).unit().scaled(span)
    return Step(f"Проведіть {name} у площині фігури",
                f"{name.capitalize()} {mark} — пряма площини фігури, паралельна {PLANE[base]}, тому "
                f"в цьому вигляді вона має натуральну довжину. Нову вісь {objective['axes'][0]} "
                f"проводять перпендикулярно до її проєкції {mark}{index}, і тоді на Π₄ площина "
                "фігури вироджується в пряму.",
                (Mark(mark, through.translated(direction), "construction"),),
                (Stroke((through.translated(direction.scaled(-1)), through.translated(direction)),
                        "construction"),),
                paper=(f"Через вершину фігури проведіть тонку пряму {mark} у площині фігури: у "
                       f"{PLANE[base]} вона паралельна осі, бо є лінією рівня.",
                       f"Вісь {objective['axes'][0]} проведіть косинцем перпендикулярно до "
                       f"{mark}{index}. Відстані до збереженої площини переносяться без зміни."))


def figure_steps(task: PlaneFigureTask, objective):
    """Three views of a flat figure and, when asked, the replacement that shows its true size."""
    normal, points = figure(task)
    labels = vertex_labels(len(points))
    sides = tuple(hypot(*a.to(b)) for a, b in zip(points, points[1:] + points[:1]))
    area = hypot(*(float(component) for component in normal)) / 2
    natural = [name for name in BASE if not align_axes(BASE[name], normal, "parallel")]
    where = (objective["view"] if objective and objective["goal"] == "true-size"
             else natural[0] if natural else "")
    measure = f"площа {area:.6g} мм², периметр {sum(sides):.6g} мм"
    steps = [Step("Побудуйте проєкції фігури",
                  "Відкладіть координати вершин і замкніть контур у тому самому порядку в кожному "
                  "вигляді. Плоска фігура загального положення спотворена в усіх трьох.",
                  tuple(Mark(label, point) for label, point in zip(labels, points)),
                  (Stroke(points, "given", True),),
                  paper=("Побудуйте вершини за координатами й з’єднайте їх лінійкою в заданому "
                         "порядку, замикаючи контур.",
                         "Звірте вигляди лініями зв’язку: однойменні вершини лежать на спільній "
                         "вертикалі між Π₂ і Π₁ та на спільній горизонталі між Π₂ і Π₃."))]
    if objective and objective["replacements"] == 2:
        steps.append(level_step(objective, normal, points[0], max(sides)))
    if where:
        steps.append(Step("Зніміть натуральну величину",
                          f"На {PLANE[where]} площина фігури паралельна площині проєкцій, тому "
                          f"контур має натуральну величину: {measure}. Довжини сторін і кути "
                          "знімаються з цього вигляду безпосередньо.",
                          strokes=(Stroke(points, "result", True),),
                          paper=(f"Обведіть контур на {PLANE[where]} як результат побудови.",
                                 "Звірте сторони з обчисленими: " + ", ".join(
                                     f"{first}{second} = {length:.6g} мм" for first, second, length
                                     in zip(labels, labels[1:] + labels[:1], sides)))))
    else:
        steps.append(Step("Обчисліть натуральну величину",
                          "Фігура лежить у площині загального положення, тому жоден стандартний "
                          f"вигляд не показує її натуральної величини. У просторі {measure}. "
                          'Задайте objective={"goal": "true-size"}, щоб рушій сам виконав заміну '
                          "площин проєкцій і побудував її.",
                          paper=("Натуральну величину в цій постановці не креслимо: немає вигляду, "
                                 "паралельного площині фігури.",)))
    return "plane-figure", points, steps, {"figure": {
        "area": area, "perimeter": sum(sides), "sides": list(sides),
        "normal": [float(component) for component in reduced(normal)],
        "view": where or None, "natural_views": natural, "labels": labels,
        "note": (f"Натуральна величина фігури на {PLANE[where]}: {measure}." if where else
                 f"Натуральна величина обчислена в просторі: {measure}. На креслені її немає — "
                 "немає вигляду, паралельного площині фігури.")}}


def section_measure(steps: list[Step], plane: Plane, objective: dict) -> dict:
    """True size of a section figure, read from the single closed contour the lesson draws.

    Only exact polygonal contours qualify. A curved section is drawn as a computed polyline, so its
    area would be the inscribed polygon's, and a number that is not the true one is worse than none;
    the auxiliary view still shows the figure where the body's outline can be drawn there.
    """
    rings = [stroke.points for step in steps for stroke in step.strokes
             if stroke.closed and stroke.role == "result" and len(stroke.points) >= 3]
    if len(rings) != 1:
        return {}
    points = rings[0]
    scale = max(1.0, max(hypot(*point) for point in points))
    span = hypot(*plane.normal)
    # The contour must lie on the given cutting plane: the residual is exact on its decimals.
    if max(abs(float(plane.signed_value(point))) for point in points) > 1e-9 * span * scale:
        return {}
    sides = [hypot(*a.to(b)) for a, b in zip(points, points[1:] + points[:1])]
    area = hypot(*(float(component) for component in area_vector(points))) / 2
    view = objective["view"]
    return {"figure": {"area": area, "perimeter": sum(sides), "sides": sides,
                       "normal": [float(component) for component in reduced(
                           Vector3(*exact(plane.normal)))],
                       "view": view, "natural_views": [], "labels": [],
                       "note": f"Натуральна величина фігури перерізу на {PLANE[view]}: площа "
                               f"{area:.6g} мм², периметр {sum(sides):.6g} мм."}}


def dihedral_steps(task: DihedralTask, objective):
    """The linear angle of a dihedral, measured where its common edge projects as a point."""
    a, b, c, d = (vertex.point() for vertex in (task.a, task.b, task.c, task.d))
    if a == b:
        raise ValueError("Кінці спільного ребра AB мусять бути різними точками.")
    edge = a.to(b)
    legs = [rejection(a, point, edge) for point in (c, d)]
    if any(not any(leg) for leg in legs):
        raise ValueError("Точка грані лежить на спільному ребрі, тому грань не визначена: "
                         "задайте C і D поза прямою AB.")
    if not any(legs[0].cross(legs[1])):
        raise ValueError("Точки C і D лежать в одній площині з ребром AB, тому двогранного кута "
                         "немає: грані або збігаються, або складають одну площину.")
    cosine = float(legs[0].dot(legs[1])) / (float(legs[0].dot(legs[0])) *
                                            float(legs[1].dot(legs[1]))) ** .5
    value = degrees(acos(max(-1.0, min(1.0, cosine))))
    middle = Point3(*(float((first + second) / 2) for first, second in zip(exact(a), exact(b))))
    m, n = (middle.translated(Vector3(*(float(component) for component in leg))) for leg in legs)
    natural = [name for name in BASE if not align_axes(BASE[name], edge, "parallel")]
    where = (objective["view"] if objective and objective["goal"] == "projecting-line"
             else natural[0] if natural else "")
    measured = (f"На {PLANE[where]} ребро AB вироджується в точку, тому кут MON там має "
                f"натуральну величину {value:.6g}° і знімається транспортиром."
                if where else
                f"Кут {value:.6g}° обчислено в просторі. Щоб виміряти його на креслені, ребро AB "
                'мусить вироджуватися в точку: задайте objective={"goal": "projecting-line"}.')
    return "angle", (middle, m, n), [
        Step("Побудуйте ребро й обидві грані",
             "Спільне ребро AB та по одній точці кожної грані задають двогранний кут. Обведіть "
             "трикутники ABC і ABD у трьох виглядах.",
             tuple(Mark(label, point) for label, point in zip("ABCD", (a, b, c, d))),
             (Stroke((a, b)), Stroke((a, b, c), "given", True), Stroke((a, b, d), "given", True)),
             paper=("Проведіть ребро AB, тоді з’єднайте його кінці з C і з D у кожному вигляді.",
                    "Грані позначте окремо: трикутник ABC і трикутник ABD мають спільну сторону AB.")),
        Step("Побудуйте лінійний кут",
             "Через точку O на ребрі проведіть у кожній грані перпендикуляр до AB: OM у грані ABC, "
             "ON у грані ABD. Кут MON і є двогранним кутом за означенням, тому далі вимірюють його.",
             (Mark("O", middle, "construction"), Mark("M", m, "construction"),
              Mark("N", n, "construction")),
             (Stroke((middle, m), "construction"), Stroke((middle, n), "construction")),
             tools="Лінійка, креслярський косинець, твердий олівець",
             paper=("За O візьміть середину AB. У площині кожної грані опустіть із C і з D "
                    "перпендикуляри на AB — їхні основи задають напрями OM і ON.",
                    "Перпендикулярність у вигляді видно лише тоді, коли AB там є лінією рівня; "
                    "інакше її переносять із вигляду, де вона натуральна.")),
        Step("Виміряйте кут", measured, strokes=(Stroke((m, middle, n), "result"),),
             tools="Транспортир, лінійка",
             paper=(measured, "Залиште сторони кута й позначення M, O, N; лінії перенесення "
                              "лишаються тонкими.")),
    ], {"angle": {"degrees": value, "vertex": "O", "legs": ["M", "N"], "view": where or None,
                  "point_views": natural, "note": measured}}


router = APIRouter()


@router.post("/api/geometry/solve")
def solve_geometry(task: GeometryTask):
    # The replacement chain depends only on the task, and a stated goal has to be resolved before
    # the lesson can name the view that carries its result.
    task, automatic = auto_true_size(task)
    try:
        extra, notes, objective = extra_views(task)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    measurement, piece = {}, None
    try:
        if isinstance(task, LinePlaneTask):
            kind, points, steps = line_plane_steps(task)
        elif isinstance(task, SectionTask):
            kind, points, steps = section_steps(task)
        elif isinstance(task, PolySectionTask):
            kind, points, steps = polygonal_steps(task)
        elif isinstance(task, RoundSectionTask):
            kind, points, steps = round_steps(task)
        elif isinstance(task, PlaneFigureTask):
            kind, points, steps, measurement = figure_steps(task, objective)
        elif isinstance(task, DihedralTask):
            kind, points, steps, measurement = dihedral_steps(task, objective)
        elif isinstance(task, TransitionTask):
            kind, points, steps, piece = transition_steps(task)
        elif isinstance(task, TangentPlaneTask):
            kind, points, steps, measurement = tangent_steps(task)
        elif isinstance(task, SphereLocusTask):
            kind, points, steps, measurement = sphere_locus_steps(task)
        elif isinstance(task, EquidistantTask):
            kind, points, steps, measurement = equidistant_steps(task)
        elif isinstance(task, ConstrainedPlaneTask):
            kind, points, steps, measurement = constrained_plane_steps(task)
        elif isinstance(task, DistancePointsTask):
            kind, points, steps, measurement = distance_points_steps(task)
        elif isinstance(task, ConstrainedLineTask):
            kind, points, steps, measurement = constrained_line_steps(task)
        elif isinstance(task, RevolutionSectionTask):
            kind, points, steps, measurement = revolution_section_steps(task)
        elif isinstance(task, TangentConditionTask):
            kind, points, steps, measurement = tangent_condition_steps(task)
        elif isinstance(task, LineTracesTask):
            kind, points, steps, measurement = line_trace_steps(task)
        elif isinstance(task, PlaneTracesTask):
            kind, points, steps, measurement = plane_trace_steps(task)
        elif isinstance(task, RotationTask):
            kind, points, steps, measurement = rotation_steps(task)
        else:
            kind, points, steps = projection_steps(task)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except OverflowError as error:
        raise HTTPException(422, "Перетин за межами числового діапазону креслення.") from error
    if not measurement and objective and objective["goal"] == "true-size" \
            and isinstance(task, (SectionTask, PolySectionTask)) and task.plane is not None:
        measurement = section_measure(steps, task.plane.plane(), objective)
    # The SVG needs finite bounds and enough room for line extensions.
    if any(abs(value) > 1e12 for point in points for value in point):
        raise HTTPException(422, "Перетин надто віддалений для побудови в одному масштабі.")
    # Rendering can refuse too: a new axis outside the retained plane, or an axonometric
    # outline of a round body, is not available.
    try:
        frames = drawing_steps(steps, task.scheme, extra)
        flat = developed(task)
        material = hatched(task, frames, objective, automatic)
        checks = measured(frames, measurement)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    scene = {"scheme": task.scheme, "unit": "mm", "task": task.model_dump(),
             "result": {"kind": kind, "points": points}, "steps": frames}
    scene.update(measurement)
    if objective:
        scene["objective"] = objective
    if checks:
        scene["checks"] = checks
    if notes:
        scene["transforms"] = notes
    if material:
        scene["hatching"] = material
    if flat is not None:
        for frame in frames:
            frame["views"] = [*frame["views"], flat.view()]
        scene["development"] = {"kind": flat.kind, "note": flat.note, "length": flat.length}
        if flat.checks:
            scene["checks"] = [*scene.get("checks", []), *flat.checks]
    if isinstance(task, RevolutionSectionTask):
        meridian_outline(frames, task, extra)
    if piece is not None:
        outlined(frames, piece, extra)
        scene["development"]["true_lengths"] = list(piece.table)
        # The development is the answer here, so the sheet shows it without being asked.
        scene["preferred_views"] = [view["id"] for view in frames[-1]["views"]]
        scene["checks"] = [*scene.get("checks", []), *piece.checks]
    return scene


@dataclass(frozen=True)
class PlacedTransition:
    """A transition built in its own frame (contours horizontal) and the map back into the world."""
    piece: "transitions.Transition"
    place: object

    def __getattr__(self, name):
        return getattr(self.piece, name)

    def silhouette(self, view):
        return [(self.place(a), self.place(b)) for a, b in self.piece.silhouette(view, place=self.place)]


def transition_strokes(piece, views=(("front", FRONT), ("top", TOP), ("right", RIGHT)), place=lambda p: p):
    """Contours and rulings view by view, split where the surface itself hides them.

    The piece is a sheet: its triangles hide from either side, the open ends do not. Each interval is exact
    (`edge_intervals`): occlusion by a projected triangle is affine along an edge."""
    vertices, index = [], {}

    def at(point):
        if point not in index:
            index[point] = len(vertices)
            vertices.append(place(point))
        return index[point]

    rulings = [(at(a), at(b)) for a, b in piece.sequence]
    faces = []
    for k, (low, high) in enumerate(piece.sequence):
        new_low, new_high = piece.sequence[(k + 1) % len(piece.sequence)]
        corners = list(dict.fromkeys((low, high, new_high, new_low)))
        if len(corners) == 3:
            faces.append(tuple(at(p) for p in corners))
    rings = []
    for contour in (piece.lower, piece.upper):
        ring = [at(p) for p in transitions.contour_points(contour)]
        rings += list(zip(ring, ring[1:] + ring[:1]))
    mesh = Polyhedron(tuple(vertices), tuple(rulings + rings), tuple(faces))
    kinds = {edge: "construction" for edge in rulings} | {edge: "given" for edge in rings}
    strokes = {"construction": [], "given": []}
    for name, view in views:
        for edge, lo, hi, hidden in edge_intervals(mesh, view):
            a, b = vertices[edge[0]], vertices[edge[1]]
            ends = tuple(Point3(*(float(u + t * (v - u)) for u, v in zip(a, b))) for t in (lo, hi))
            strokes[kinds[edge]].append(Stroke(ends, kinds[edge], False, name, hidden))
    return tuple(strokes["given"]), tuple(strokes["construction"])


def transition_steps(task: TransitionTask):
    piece = transitions.transition(*task.contours())
    place = task.to_world()
    labels = {place(p): name for p, name in piece.labels.items()}
    contours, rulings = transition_strokes(piece, place=place)
    points = tuple(dict.fromkeys(place(p) for ruling in piece.sequence for p in ruling))
    inclined = task.normal is not None
    lengths = tuple(f"Твірна {row['ruling']}: на плані {row['plan_mm']:.4g} мм, різниця висот "
                    f"{row['height_mm']:.4g} мм, натуральна довжина {row['true_mm']:.4g} мм."
                    for row in piece.table)
    height = piece.upper.z - piece.lower.z
    return "transition", points, [
        Step("Накресліть обидва контури перехідника",
             (f"Контури лежать у паралельних похилих площинах на відстані {height:g} мм одна від одної. Натуральну "
              "величину вони мають на додатковій площині проєкцій, паралельній їм; там і будуйте твірні, а "
              "різницю висот міряйте вздовж нормалі." if inclined else
              f"Нижній контур лежить на висоті {piece.lower.z:g} мм, верхній — на {piece.upper.z:g} мм. "
              "На плані обидва контури мають натуральну величину; на фронтальному й профільному "
              "виглядах вони вироджуються у відрізки."),
             tuple(Mark(labels[p], p) for p in points), contours, tools="Лінійка, циркуль, косинець"),
        Step("Розбийте поверхню на трикутники",
             "Поділіть дуги кола на рівні частини. Кожну точку з'єднайте з тією точкою іншого контуру, "
             "де дотична має той самий напрям: зі стороною багатокутника утворюється плоский трикутник, "
             "із вершиною — віяло твірних похилого конуса.",
             strokes=rulings,
             paper=("Проведіть твірні на плані, потім перенесіть їхні кінці лініями зв'язку на фронтальний "
                    "вигляд.",)),
        Step("Знайдіть натуральні довжини твірних",
             "Спосіб прямокутного трикутника: один катет — довжина твірної на плані, другий — різниця "
             f"висот контурів {height:g} мм; гіпотенуза — натуральна довжина. Розгортку будуйте з цих "
             "довжин циркулем, трикутник за трикутником.",
             paper=lengths, tools="Циркуль, лінійка"),
    ], PlacedTransition(piece, place)


LINE_NAMES = {"h": "горизонталь h", "f": "фронталь f", "p": "профільну пряму p", "l": "твірну l"}


# The level line tangent to the parallel circle, for each axis: its letter and how it is drawn.
LEVEL_LINE = {
    "z": ("h", "Горизонталь h на плані перпендикулярна до радіуса паралелі в точці A, на фронтальному вигляді — "
               "горизонтальна."),
    "y": ("f", "Фронталь f на фронтальній проєкції перпендикулярна до радіуса паралелі в точці A, на плані — "
               "паралельна осі x."),
    "x": ("p", "Профільна пряма p на профільній проєкції перпендикулярна до радіуса паралелі в точці A, на "
               "фронтальній проєкції й плані — перпендикулярна до осі x."),
}


def world_tangent(world: RoundBody, plane):
    """A tangent plane found in the body's frame, said in the world: point, normal, lines and their letters."""
    letter = LEVEL_LINE[world.axis[-1]][0]
    lines = tuple((letter if name == "h" else name, world.to_world_vector(d)) for name, d in plane.lines)
    return tangents.Tangent(world.to_world(plane.point), world.to_world_vector(plane.normal), lines, plane.checks)


def tangent_steps(task: TangentPlaneTask):
    world = RoundBody(task.solid, task.origin.point(), task.radius, task.height,
                      "z" if task.solid == "sphere" else task.axis)
    if world.axis == "z":
        return tangent_steps_local(task, world)
    kind, points, steps, measurement = tangent_steps_local(task, world)
    return kind, tuple(map(world.to_world, points)), carried(world, steps), measurement


def tangent_steps_local(task: TangentPlaneTask, world: RoundBody):
    turned = world.axis != "z"
    body = world.local()
    surface = tangents.Surface(task.solid, task.origin.point(), task.radius, task.height)
    given_world = task.point.model_dump()
    given = world.local_given(given_world) if turned else given_world
    missing = next((axis for axis in "xyz" if given[axis] is None), None)
    side = task.side
    if turned and missing is not None and side is not None and world.world_axis(missing)[1] < 0:
        side = "min" if side == "max" else "max"  # the world's larger value is the local smaller one
    point = tangents.locate(surface, given, side, frame=world)
    plane = tangents.tangent_plane(surface, point)
    seen = world_tangent(world, plane) if turned else plane
    origin = body.origin
    reach = task.radius * 1.12
    low, high = (-reach, reach) if task.solid == "sphere" else (-reach * 0.1, task.height + reach * 0.1)
    axes = tuple(Stroke((origin.translated(Vector3(*a)), origin.translated(Vector3(*b))), "center")
                 for a, b in (((-reach, 0, 0), (reach, 0, 0)), ((0, -reach, 0), (0, reach, 0)),
                              ((0, 0, low), (0, 0, high))))
    parallel = surface.radius_at(point.z)
    ring = (Stroke(circle(Point3(origin.x, origin.y, point.z), parallel, Vector3(1, 0, 0), Vector3(0, 1, 0)).points,
                   "construction", True),) if parallel > tangents.TOLERANCE else ()
    at = seen.point
    if missing is None:
        locate = (f"Точку A ({at.x:g}; {at.y:g}; {at.z:g}) задано повністю; рушій перевірив, "
                  "що вона лежить на поверхні.")
    elif turned:
        name, value = world.world_value(missing, getattr(point, missing))
        level_name, level = world.world_value("z", point.z)
        view = AXIS_WORDS[world.axis[-1]]["view"]
        locate = (f"Через проєкцію точки на {view} проведіть твірну конуса від вершини; лінія зв'язку на іншому "
                  f"вигляді перетне її при {name} = {value:.6g} мм." if missing == "z" else
                  f"Через точку при {level_name} = {level:g} мм проведіть паралель — коло радіуса {parallel:.6g} мм "
                  f"на {view}. Лінія зв'язку перетинає його у двох точках; за умовою взято "
                  f"{'більше' if task.side == 'max' else 'менше'} значення: {name} = {value:.6g} мм." if task.side else
                  f"Паралель при {level_name} = {level:g} мм дотикається лінії зв'язку в одній точці: "
                  f"{name} = {value:.6g} мм.")
    elif missing == "z":
        locate = (f"Через план точки проведіть твірну конуса від вершини; лінія зв'язку на фронтальному "
                  f"вигляді перетне її на висоті z = {point.z:.6g} мм.")
    else:
        locate = (f"Через точку на висоті z = {point.z:g} мм проведіть паралель — коло радіуса "
                  f"{parallel:.6g} мм на плані. Лінія зв'язку перетинає його у двох точках; за умовою взято "
                  f"{'більше' if task.side == 'max' else 'менше'} значення: {missing} = "
                  f"{getattr(point, missing):.6g} мм." if task.side else
                  f"Паралель на висоті z = {point.z:g} мм дотикається лінії зв'язку в одній точці: "
                  f"{missing} = {getattr(point, missing):.6g} мм.")
    span = task.radius * 0.9
    ends = []
    for name, d in plane.lines:
        if name == "l":
            # A generator is drawn as the textbook does: from the base to the apex (or top), exactly.
            foot = Point3(origin.x + (point.x - origin.x) * task.radius / parallel,
                          origin.y + (point.y - origin.y) * task.radius / parallel, origin.z)
            ends.append((foot, Point3(foot.x, foot.y, origin.z + task.height) if task.solid == "cylinder"
                         else Point3(origin.x, origin.y, origin.z + task.height)))
        else:
            ends.append((point.translated(d.scaled(-span)), point.translated(d.scaled(span))))
    # The lines belong to the plane, not to the body: they must not stretch its overall dimensions.
    strokes = tuple(Stroke(pair, "plane") for pair in ends)
    marks = tuple(Mark(name, pair[1], "plane") for (name, _), pair in zip(seen.lines, ends))
    names = " і ".join(LINE_NAMES[name] for name, _ in seen.lines)
    why = {"sphere": "Дотична площина сфери перпендикулярна до радіуса OA, тому горизонталь і фронталь "
                     "площини перпендикулярні до відповідних проєкцій радіуса.",
           "cylinder": "Дотична площина циліндра містить твірну через A і дотичну до паралелі в A.",
           "cone": "Дотична площина конуса містить твірну через A (вона проходить через вершину) і "
                   "дотичну до паралелі в A."}[task.solid]
    n = seen.normal
    measurement = {"tangent_plane": {"point": seen.point, "normal": n, "equation": seen.equation(),
                                     "lines": [{"name": name, "direction": d} for name, d in seen.lines]}}
    steps = [
        Step("Побудуйте осі та обриси тіла",
             "Нанесіть осі штрихпунктиром. Обриси кіл — циркулем, твірні — лінійкою.",
             strokes=axes, body=body, tools="Лінійка, косинець, циркуль"),
        Step("Знайдіть точку дотику A", locate, (Mark("A", point),), ring,
             tools="Циркуль, косинець", paper=(locate,)),
        Step("Проведіть дві прямі дотичної площини",
             f"{why} Через A проведіть {names}: дві прямі, що перетинаються, задають площину. "
             f"Її рівняння: {seen.equation()}.",
             marks, strokes, tools="Лінійка, косинець",
             paper=(why, LEVEL_LINE[world.axis[-1]][1])),
    ]
    measurement["checks"] = list(plane.checks)
    return "tangent-plane", (point,), steps, measurement


def segment_through(a: Point3, d, parameters, margin=0.15):
    """The part of line a + t·d spanning the given parameters, a little beyond both ends."""
    low, high = min(parameters), max(parameters)
    pad = (high - low) * margin or 1.0
    return (Point3(*(float(p + (low - pad) * q) for p, q in zip(a, d))),
            Point3(*(float(p + (high + pad) * q) for p, q in zip(a, d))))


def line_trace_steps(task: LineTracesTask):
    a, b = task.a.point(), task.b.point()
    traces, quadrants = methods.line_traces(a, b)
    d = tuple(q - p for p, q in zip(methods.exact_point(a), methods.exact_point(b)))
    found = [t for t in traces if t.point is not None]
    ends = segment_through(methods.exact_point(a), d, [0, 1, *(t.parameter for t in found)])
    marks = tuple(Mark(t.name, methods.as_point(t.point), "result") for t in found)
    text = " ".join(t.note for t in traces)
    passes = (f"Між слідами H і F пряма змінює чверть: вона проходить через {', '.join(quadrants)} "
              f"чверть{'і' if len(quadrants) > 1 else ''}." if quadrants else "")
    measurement = {"traces": [{"name": t.name, "plane": t.plane,
                               "point": methods.as_point(t.point) if t.point else None,
                               "exact": [methods.fraction_text(v) for v in t.point] if t.point else None,
                               "note": t.note} for t in traces],
                   "quadrants": quadrants}
    return "line-traces", tuple(m.point for m in marks), [
        Step("Побудуйте проєкції прямої", "Відкладіть A і B у трьох виглядах і проведіть через них пряму.",
             (Mark("A", a), Mark("B", b)), (Stroke(ends, "given"),)),
        Step("Знайдіть сліди прямої",
             "Горизонтальний слід H лежить на Π₁: його фронтальна проєкція — на осі x, де фронтальна "
             "проєкція прямої перетинає вісь; з цієї точки лінія зв'язку до плану прямої дає H₁. "
             "Фронтальний слід F будують так само від перетину плану прямої з віссю x. " + text,
             marks, paper=tuple(t.note for t in traces) + ((passes,) if passes else ())),
    ], measurement


def plane_trace_steps(task: PlaneTracesTask):
    origin, normal = task.plane.origin.point(), task.plane.normal.point()
    traces = methods.plane_traces(origin, normal)
    reach = [abs(float(v)) for point in traces.vanishing.values() if point for v in point]
    given = task.point.model_dump() if task.point else None
    solved = None
    if given:
        solved, missing = methods.solve_on_plane(traces, given)
        reach += [abs(float(v)) for v in solved]
    box = max([60.0, *reach]) * 1.3
    strokes, notes = [], []
    names = {"h0": "h₀ — горизонтальний", "f0": "f₀ — фронтальний", "p0": "p₀ — профільний"}
    for key, line in traces.lines.items():
        if line is None:
            notes.append(f"Слід {names[key]} не існує: площина паралельна цій площині проєкцій.")
            continue
        point, direction = line
        # As on paper: the trace runs between its vanishing points on the two axes of its plane, a
        # little beyond; with one of them (or both at the origin) it gets a fixed length instead.
        size = float(sum(c * c for c in direction)) ** 0.5
        params = []
        for axis in [i for i in range(3) if i != {"h0": 2, "f0": 1, "p0": 0}[key]]:
            vanish = traces.vanishing["xyz"[axis]]
            if vanish is not None:
                k = next(i for i in range(3) if direction[i] != 0)
                params.append((vanish[k] - point[k]) / direction[k])
        half = box / 2 / size
        if len(params) < 2 or abs(float(max(params) - min(params))) * size < 1e-9:
            centre = params[0] if params else 0
            params = [centre - half, centre + half]
        strokes.append(Stroke(segment_through(point, direction, params, 0.15), "result"))
        notes.append(f"Слід {names[key]}: проходить через ({', '.join(methods.fraction_text(v) for v in point)}) "
                     f"у напрямі ({', '.join(methods.fraction_text(v) for v in direction)}).")
    vanishing = tuple(Mark(f"P{axis}", methods.as_point(point), "result")
                      for axis, point in traces.vanishing.items() if point is not None)
    vanish_text = "; ".join(f"P{axis} = {methods.fraction_text(point['xyz'.index(axis)])} мм" if point else
                            f"площина паралельна осі {axis}" for axis, point in traces.vanishing.items())
    steps = [Step("Знайдіть точки сходу слідів на осях",
                  f"Площина перетинає осі в точках сходу слідів: {vanish_text}. Сусідні сліди сходяться на осі.",
                  vanishing),
             Step("Проведіть сліди площини",
                  "Горизонтальний слід h₀ лежить на Π₁, фронтальний f₀ — на Π₂, профільний p₀ — на Π₃. "
                  "Кожна пара слідів перетинається на спільній осі. " + " ".join(notes),
                  strokes=tuple(strokes), paper=tuple(notes))]
    measurement = {"plane_traces": {"equation": " + ".join(f"{methods.fraction_text(c)}·{a}"
                                                           for c, a in zip(traces.normal, "xyz") if c)
                                    + f" = {methods.fraction_text(traces.offset)}",
                                    "vanishing": {axis: methods.as_point(point) if point else None
                                                  for axis, point in traces.vanishing.items()},
                                    "notes": notes}}
    points = tuple(mark.point for mark in vanishing)
    if solved is not None:
        k = methods.as_point(solved)
        n = traces.normal
        horizontal = (-n[1], n[0], 0) if (n[0] or n[1]) else (1, 0, 0)
        guide = segment_through(solved, horizontal, [-box / 3, box / 3], 0.0) if any(horizontal) else ()
        text = (f"Через задану проєкцію точки проведіть горизонталь площини, паралельну h₀: її фронтальна "
                f"проєкція горизонтальна й перетинає f₀ у фронтальному сліді горизонталі. Координата "
                f"{missing} = {methods.fraction_text(solved['xyz'.index(missing)])} мм.")
        steps.append(Step("Побудуйте точку K площини за слідами", text, (Mark("K", k, "result"),),
                          (Stroke(guide, "construction"),) if guide else (), paper=(text,)))
        measurement["plane_traces"]["point"] = {"point": k, "missing": missing,
                                                "exact": methods.fraction_text(solved["xyz".index(missing)])}
        points += (k,)
    return "plane-traces", points, steps, measurement


def arc(start: Point3, centre: Point3, axis_index: int, angle: float, count=24):
    return tuple(methods.rotate(start, centre, axis_index, angle * k / count) for k in range(count + 1))


def rotation_steps(task: RotationTask):
    points = tuple(v.point() for v in task.vertices)
    figure = len(points) > 2
    labels = vertex_labels(len(points))
    closed = figure
    given = (Stroke(points, "given", closed),)
    marks = tuple(Mark(name, p) for name, p in zip(labels, points))
    if task.method == "about-projecting-line":
        if figure:
            raise ValueError("Обертання навколо проєціювальної прямої тут будує натуральну довжину відрізка: "
                             "задайте дві вершини. Для фігури використайте plane-parallel або into-level-plane.")
        centre = task.through.point() if task.through else points[0]
        moved, angle = methods.rotation_about_projecting(points, task.axis, centre)
        index = 2 if task.axis == "vertical" else 1
        goal = "frontal" if index == 2 else "horizontal"
        reach = max(1.0, methods.distance(*points))
        axis_line = tuple(Point3(*(c + (s * reach if k == index else 0) for k, c in enumerate(centre)))
                          for s in (-0.3, 1.3))
        arcs = tuple(Stroke(arc(p, centre, index, angle), "construction") for p in points
                     if methods.distance(p, moved[points.index(p)]) > 1e-9)
        view = "фронтальній" if goal == "frontal" else "горизонтальній"
        steps = [
            Step("Задайте вісь обертання", f"Вісь {'⊥ Π₁ (вертикальна)' if index == 2 else '⊥ Π₂'} проходить через "
                 f"({centre.x:g}; {centre.y:g}; {centre.z:g}). На площині, до якої вона перпендикулярна, вона — точка.",
                 marks, given + (Stroke(axis_line, "center"),)),
            Step("Поверніть відрізок до положення рівня",
                 f"Точки рухаються по колах із центром на осі; на {'плані' if index == 2 else 'фронтальній проєкції'} "
                 f"це дуги, на іншій проєкції — прямі, паралельні осі x. Кут повороту {abs(angle) * 180 / pi:.4g}°: "
                 f"проєкція відрізка стає паралельною осі x, і на {view} проєкції він натуральний.",
                 tuple(Mark(f"{n}′", p, "result") for n, p in zip(labels, moved)), arcs + (Stroke(moved, "result"),)),
        ]
        result = {"method": task.method, "true_length": methods.distance(*moved), "angle_deg": angle * 180 / pi}
        final = moved
    elif task.method == "plane-parallel":
        moves = methods.plane_parallel(points, "top", None)
        steps = [Step("Позначте вихідну фігуру", "Накресліть задані проєкції.", marks, given)]
        texts = ([("Перемістіть план до положення рівня",
                   "План переміщують як жорстку фігуру, не змінюючи його довжин: відрізок кладуть паралельно осі x. "
                   "Висоти точок при цьому не змінюються, тож нову фронтальну проєкцію будують за старими висотами; "
                   "вона натуральна.")] if not figure else
                 [("Перше переміщення: зробіть фігуру фронтально-проєціювальною",
                   "План переміщують як жорстку фігуру так, щоб горизонталі фігури стали перпендикулярні до Π₂. "
                   "Висоти не змінюються; фронтальна проєкція вироджується у відрізок."),
                  ("Друге переміщення: зробіть фігуру горизонтальною",
                   "Тепер переміщують фронтальну проєкцію-відрізок, кладучи її паралельно осі x. Глибини не змінюються; "
                   "план показує натуральну величину фігури.")])
        for index, ((title, text), move) in enumerate(zip(texts, moves), 1):
            primes = "′" * index
            steps.append(Step(title, text, tuple(Mark(f"{n}{primes}", p, "result" if index == len(moves) else "construction")
                                                 for n, p in zip(labels, move)),
                              (Stroke(move, "result" if index == len(moves) else "construction", closed),)))
        final = moves[-1]
        goal = "frontal" if not figure else "horizontal"
        result = {"method": task.method, "moves": len(moves),
                  **({"true_length": methods.distance(*final)} if not figure else {"true_area": methods.area(final)})}
    else:
        if not figure:
            raise ValueError("Суміщення застосовують до плоскої фігури: задайте щонайменше три вершини.")
        moved, direction, radii = methods.revolution_into_level(points, task.about)
        level = "горизонталі h" if task.about == "horizontal" else "фронталі f"
        goal = "horizontal" if task.about == "horizontal" else "frontal"
        reach = max(methods.distance(p, points[0]) for p in points) * 1.2 or 1.0
        hinge = tuple(Point3(*(c + s * reach * d for c, d in zip(points[0], direction))) for s in (-0.5, 1.0))
        steps = [
            Step(f"Проведіть {level} через вершину {labels[0]}",
                 f"Вона лежить у площині фігури й стане віссю обертання: точки на ній не рухаються.",
                 marks, given + (Stroke(hinge, "center"),)),
            Step("Знайдіть радіуси обертання",
                 "Кожна вершина обертається в площині, перпендикулярній до осі; радіус — натуральна відстань від "
                 "вершини до осі, яку знаходять способом прямокутного трикутника. Радіуси: "
                 + ", ".join(f"{n}: {r:.4g} мм" for n, r in zip(labels, radii)) + ".",
                 paper=tuple(f"Радіус обертання {n}: {r:.4g} мм." for n, r in zip(labels, radii))),
            Step("Поверніть фігуру в площину рівня",
                 f"Відкладіть радіуси від осі перпендикулярно до неї на {'плані' if goal == 'horizontal' else 'фронтальній проєкції'}. "
                 "Сполучена фігура має натуральну величину.",
                 tuple(Mark(f"{n}′", p, "result") for n, p in zip(labels, moved)), (Stroke(moved, "result", True),)),
        ]
        final = moved
        result = {"method": task.method, "true_area": methods.area(moved), "radii": radii}
    checks = methods.motion_checks(points, final, goal)
    return "rotation", tuple(final), steps, {"rotation": result, "checks": checks}


def plane_lines(surface, task, point, plane):
    """Two lines of a tangent plane through its contact point, as tangent_steps draws them."""
    origin = surface.origin
    span = task.radius * 0.9
    parallel = surface.radius_at(point.z)
    ends = []
    for name, d in plane.lines:
        if name == "l":
            foot = Point3(origin.x + (point.x - origin.x) * task.radius / parallel,
                          origin.y + (point.y - origin.y) * task.radius / parallel, origin.z)
            ends.append((foot, Point3(foot.x, foot.y, origin.z + task.height) if task.solid == "cylinder"
                         else Point3(origin.x, origin.y, origin.z + task.height)))
        else:
            ends.append((point.translated(d.scaled(-span)), point.translated(d.scaled(span))))
    return ends


def tangent_condition_steps(task: TangentConditionTask):
    if task.solid != "sphere" and task.height is None:
        raise ValueError("Для циліндра й конуса задайте висоту.")
    world = RoundBody(task.solid, task.origin.point(), task.radius, task.height,
                      "z" if task.solid == "sphere" else task.axis)
    if world.axis == "z":
        return tangent_condition_local(task, world)
    kind, points, steps, measurement = tangent_condition_local(task, world)
    return kind, tuple(map(world.to_world, points)), carried(world, steps), measurement


def tangent_condition_local(task: TangentConditionTask, world: RoundBody):
    turned = world.axis != "z"
    surface = tangents.Surface(task.solid, task.origin.point(), task.radius, task.height)
    body = world.local()
    given_marks, given_strokes = [], []
    if task.condition == "through-line":
        if task.a is None or task.b is None:
            raise ValueError("Задайте дві точки прямої: a і b.")
        a, b = world.to_local(task.a.point()), world.to_local(task.b.point())
        contacts = tangents.contacts_through_line(surface, a, b)
        condition = (a, b)
        given_marks = [Mark("A", a), Mark("B", b)]
        given_strokes = [Stroke((a, b), "given")]
        why = {"sphere": "Площина через пряму дотична до сфери, якщо віддалена від центра на R. Проведіть через центр "
                         "площину, перпендикулярну до прямої; у ній пряма — точка K, а дотичні з K до великого кола "
                         "дають точки дотику.",
               "cylinder": "Дотична площина циліндра паралельна його осі. Через пряму, паралельну осі, проведіть із її "
                           f"проєкції на {AXIS_WORDS[world.axis[-1]]['view']} дотичні до кола основи; через іншу пряму "
                           "можлива лише одна площина, паралельна осі, — вона дотична, якщо віддалена від осі на R.",
               "cone": "Дотична площина конуса проходить через вершину. Через пряму, що проходить через вершину, — як "
                       "через точку: слід прямої на площині основи й дотичні з нього до кола основи; через іншу пряму "
                       "можлива лише площина через пряму й вершину — вона дотична, якщо її слід дотикається кола основи."
               }[task.solid]
    elif task.condition == "parallel-to-plane":
        if task.plane is None:
            raise ValueError("Задайте площину, паралельно якій шукається дотична.")
        condition = world.to_local_vector(Vector3(*task.plane.normal.point()))
        contacts = tangents.contacts_parallel(surface, condition)
        why = {"sphere": "Дотична площина перпендикулярна до радіуса в точці дотику. Паралельна заданій площині — "
                         "отже, радіус іде вздовж її нормалі: точки дотику — кінці діаметра, перпендикулярного до "
                         "заданої площини.",
               "cylinder": "Дотична площина циліндра паралельна осі, тож задана площина теж має бути їй паралельна. "
                           "Точки дотику — кінці діаметра основи вздовж нормалі заданої площини.",
               "cone": "Дотична площина конуса проходить через вершину, тож шукана — єдина площина через вершину, "
                       "паралельна заданій; вона дотична, якщо її слід на площині основи дотикається кола основи."
               }[task.solid]
    elif task.condition == "parallel-to-line":
        if task.a is None or task.b is None:
            raise ValueError("Задайте дві точки прямої: a і b.")
        a, b = world.to_local(task.a.point()), world.to_local(task.b.point())
        d = a.to(b)
        contacts = tangents.contacts_parallel_line(surface, d)
        condition = d
        given_marks = [Mark("A", a), Mark("B", b)]
        given_strokes = [Stroke((a, b), "given")]
        view = AXIS_WORDS[world.axis[-1]]["view"]
        o = surface.origin
        if task.solid == "cone":
            apex = surface.apex
            if abs(d.z) > 1e-9 * max(1.0, hypot(*d)):
                q = apex.translated(d.scaled((o.z - apex.z) / d.z))
                given_strokes += [Stroke((apex, q), "construction")] + [Stroke((q, c), "construction") for c in contacts]
                given_marks.append(Mark("Q", q, "construction"))
        why = (f"Дотична площина циліндра містить твірну, а паралельна прямій — ще й її напрям: нормаль "
               f"перпендикулярна і до осі, і до прямої. Точки дотику — кінці діаметра основи, перпендикулярного до "
               f"проєкції прямої на {view}." if task.solid == "cylinder" else
               "Дотична площина конуса проходить через вершину S, а паралельна прямій — містить пряму через S, "
               "паралельну заданій. Знайдіть її слід Q на площині основи й проведіть із Q дотичні до кола основи; "
               "якщо пряма паралельна основі, дотичні до кола основи проводять паралельно їй.")
    else:
        if task.a is None:
            raise ValueError("Задайте точку a поза тілом.")
        a = world.to_local(task.a.point())
        contacts = tangents.contacts_through_point(surface, a)
        condition = a
        given_marks = [Mark("A", a)]
        # The construction on paper: for a cone the line SA down to its trace Q on the base plane, then the
        # tangents from Q; for a cylinder the tangents from A's own plan.
        o = surface.origin
        if task.solid == "cone":
            apex = surface.apex
            t = (o.z - apex.z) / (a.z - apex.z) if abs(a.z - apex.z) > 1e-12 else None
            if t is not None:
                q = Point3(apex.x + t * (a.x - apex.x), apex.y + t * (a.y - apex.y), o.z)
                given_strokes = [Stroke((apex, q), "construction")]
                given_marks.append(Mark("Q", q, "construction"))
                given_strokes += [Stroke((q, c), "construction") for c in contacts]
        else:
            foot = Point3(a.x, a.y, o.z)
            given_strokes = [Stroke((foot, Point3(c.x, c.y, o.z)), "construction") for c in contacts]
        why = ("Дотична площина циліндра містить твірну, тож вона вертикальна: проведіть із плану точки дотичні до "
               "кола основи." if task.solid == "cylinder" and not turned else
               "Дотична площина циліндра містить твірну, тож вона паралельна осі: проведіть із проєкції точки на "
               f"{AXIS_WORDS[world.axis[-1]]['view']} дотичні до кола основи." if task.solid == "cylinder" else
               "Дотична площина конуса проходить через вершину S, отже містить пряму SA. Знайдіть її слід Q на "
               "площині основи й проведіть із Q дотичні до кола основи: точки дотику визначають твірні.")
    planes = [tangents.tangent_plane(surface, point) for point in contacts]
    labels = ["T1", "T2"][:len(planes)] if len(planes) > 1 else ["T"]
    strokes, marks, checks, found = [], [], [], []
    for label, plane in zip(labels, planes):
        ends = plane_lines(surface, task, plane.point, plane)
        strokes += [Stroke(pair, "plane") for pair in ends]
        marks.append(Mark(label, plane.point, "result"))
        checks += [{**check, "plane": label} for check in plane.checks]
        checks.append({**tangents.condition_check(plane, task.condition, condition), "plane": label})
        seen = world_tangent(world, plane) if turned else plane
        found.append({"label": label, "point": seen.point, "normal": seen.normal, "equation": seen.equation()})
    steps = [
        Step("Побудуйте обриси тіла й задані елементи", "Обриси — циркулем і лінійкою; задану пряму чи точку "
             "перенесіть за координатами.", tuple(given_marks), tuple(given_strokes), body=body),
        Step("Знайдіть точки дотику", why + f" Розв'язків: {len(planes)}.", tuple(marks),
             tools="Циркуль, лінійка, косинець", paper=(why,)),
        Step("Проведіть дотичні площини", "Кожну площину задайте двома прямими через точку дотику: горизонталлю й "
             "фронталлю (сфера) або " + {"z": "горизонталлю", "y": "фронталлю", "x": "профільною прямою"}[world.axis[-1]]
             + " й твірною (циліндр, конус). Рівняння: "
             + "; ".join(f"{item['label']}: {item['equation']}" for item in found) + ".",
             strokes=tuple(strokes)),
    ]
    return "tangent-plane", tuple(p.point for p in planes), steps, {"tangent_planes": found, "checks": checks}


def constrained_line_steps(task: ConstrainedLineTask):
    a = constraints.exact(task.a.point())
    solution = constraints.solve(a, [item.condition() for item in task.conditions])
    point = task.a.point()
    direction = tuple(float(c) for c in solution.direction)
    meets = [Point3(*map(float, m)) for m in solution.meets]
    reach = max([30.0, *(abs(float(c)) for item in task.conditions for p in (item.p, item.q, item.origin) if p
                         for c in p.point())])
    size = sum(c * c for c in direction) ** .5
    unit = tuple(c / size for c in direction)
    params = [0.0, *(sum((m_ - p_) * u for m_, p_, u in zip((m.x, m.y, m.z), point, unit)) for m in meets)]
    low, high = min(params) - reach / 3, max(params) + reach / 3
    result = (Point3(*(p + low * u for p, u in zip(point, unit))), Point3(*(p + high * u for p, u in zip(point, unit))))
    given_strokes, given_marks = [], [Mark("A", point)]
    for index, item in enumerate(task.conditions, 1):
        if item.p is not None:
            given_strokes.append(Stroke((item.p.point(), item.q.point()), "given"))
            given_marks += [Mark(f"M{index}", item.p.point()), Mark(f"N{index}", item.q.point())]
        elif item.origin is not None:
            given_marks.append(Mark(f"Q{index}", item.origin.point()))
    explanation = " ".join(f"Умова {i}: пряма {c.condition().describe()}." for i, c in enumerate(task.conditions, 1))
    steps = [
        Step("Позначте точку A й задані елементи", explanation, tuple(given_marks), tuple(given_strokes)),
        Step("Знайдіть напрям шуканої прямої",
             "Кожна умова залишає для прямої через A лише площину можливих напрямів: паралельність площині — "
             "площину, паралельну їй; перпендикулярність до прямої — площину, перпендикулярну до неї; перетин "
             "прямої m — площину через A і m. Шукана пряма — лінія перетину двох таких площин. " + solution.note,
             paper=(solution.note,)),
        Step("Проведіть пряму й позначте спільні точки", "Через A проведіть пряму знайденого напряму. "
             + (f"Точки перетину з прямими умов: " + ", ".join(constraints.text(m) for m in solution.meets) + "."
                if solution.meets else ""),
             tuple(Mark(f"B{i}" if len(meets) > 1 else "B", m, "result") for i, m in enumerate(meets, 1)),
             (Stroke(result, "result"),)),
    ]
    return "line", (point, *meets), steps, {
        "line": {"through": point, "direction": [constraints.fraction_text(c) for c in solution.direction],
                 "meets": meets}, "checks": list(solution.checks)}


def plane_patch(point: Point3, normal, size: float):
    """A square of the plane around a point, for drawing a plane that has no figure of its own."""
    n = Vector3(*normal).unit()
    seed = min((Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1)), key=lambda e: abs(n.dot(e)))
    u = n.cross(seed).unit()
    v = n.cross(u)
    return tuple(point.translated(u.scaled(a * size)).translated(v.scaled(b * size))
                 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)))


def given_lines(conditions):
    strokes, marks = [], []
    for index, item in enumerate(conditions, 1):
        if getattr(item, "p", None) is not None:
            strokes.append(Stroke((item.p.point(), item.q.point()), "given"))
            marks += [Mark(f"M{index}", item.p.point()), Mark(f"N{index}", item.q.point())]
    return strokes, marks


def constrained_plane_steps(task: ConstrainedPlaneTask):
    a = constraints.exact(task.a.point())
    solution = constraints.solve_plane(a, [item.condition() for item in task.conditions])
    point = task.a.point()
    strokes, marks = given_lines(task.conditions)
    normal = tuple(float(c) for c in solution.normal)
    patch = plane_patch(point, normal, 25.0)
    explanation = " ".join(f"Умова {i}: площина {c.condition().describe()}." for i, c in enumerate(task.conditions, 1))
    steps = [
        Step("Позначте точку A й задані елементи", explanation, (Mark("A", point), *marks), tuple(strokes)),
        Step("Знайдіть нормаль шуканої площини",
             "Площину через A визначає її нормаль. Паралельність прямій чи перпендикулярність до площини робить "
             "нормаль перпендикулярною до напряму; площина, що містить пряму, дає дві такі умови. " + solution.note,
             paper=(solution.note,)),
        Step("Задайте площину двома прямими через A",
             "На кресленні площину задають двома прямими через A, перпендикулярними до нормалі; тут вона показана "
             "квадратом зі стороною 50 мм навколо A.", strokes=(Stroke(patch, "result", True),)),
    ]
    return "plane", (point,), steps, {"plane": {"normal": [constraints.fraction_text(c) for c in solution.normal],
                                                "equation": constraints.equation(solution.normal, solution.offset)},
                                      "checks": list(solution.checks)}


def distance_points_steps(task: DistancePointsTask):
    p, q = constraints.exact(task.p.point()), constraints.exact(task.q.point())
    distance = constraints.Fraction(str(task.distance))
    strokes = [Stroke((task.p.point(), task.q.point()), "given")]
    marks = [Mark("P", task.p.point()), Mark("Q", task.q.point())]
    if task.center is not None:
        centre = constraints.exact(task.center.point())
        found, rational, how, closed = constraints.points_at_distance(p, q, distance, centre=centre)
        marks.append(Mark("C", task.center.point()))
        reference = lambda k: abs(sum((a - float(b)) ** 2 for a, b in zip(k, centre)) ** .5 - task.distance)
    else:
        normal = constraints.exact(task.plane.normal.point())
        offset = constraints.dot(normal, constraints.exact(task.plane.origin.point()))
        found, rational, how, closed = constraints.points_at_distance(p, q, distance, plane=(normal, offset))
        size = sum(float(c) ** 2 for c in normal) ** .5
        strokes.append(Stroke(plane_patch(task.plane.origin.point(), tuple(map(float, normal)), 25.0), "plane", True))
        reference = lambda k: abs(abs(sum(float(n) * c for n, c in zip(normal, k)) - float(offset)) / size - task.distance)
    points = tuple(Point3(*k) for k in found)
    checks = [{"name": "distance_reached", "passed": max(reference(k) for k in found) < 1e-9,
               "residual_mm": max(reference(k) for k in found), "exact": True, "rational": rational,
               "note": "Відстань кожної знайденої точки звірено із заданою."}]
    steps = [
        Step("Позначте пряму й те, від чого відкладається відстань", "", tuple(marks), tuple(strokes)),
        Step("Знайдіть точки прямої на заданій відстані",
             how + ("" if rational else " " + "; ".join(f"K{i} = ({'; '.join(radical(c) for c in point)})"
                                                         for i, point in enumerate(closed, 1)) + "."),
             tuple(Mark(f"K{i}", k, "result") for i, k in enumerate(points, 1)), paper=(how,)),
    ]
    return "points", points, steps, {"points": [{"label": f"K{i}", "point": k, "exact": c}
                                                for i, (k, c) in enumerate(zip(points, closed), 1)],
                                     "exact": True, "rational": rational, "checks": checks}


def equidistant_steps(task: EquidistantTask):
    ex = constraints.exact
    marks, strokes = [], []
    for name in ("a", "b", "c"):
        if getattr(task, name) is not None:
            marks.append(Mark(name.upper(), getattr(task, name).point()))
    if task.p is not None:
        strokes.append(Stroke((task.p.point(), task.q.point()), "given"))
        marks += [Mark("P", task.p.point()), Mark("Q", task.q.point())]
    if task.mode == "on-line-from-points":
        found, how = constraints.equidistant_on_line(ex(task.p.point()), ex(task.q.point()),
                                                     ex(task.a.point()), ex(task.b.point()))
        points, exact = [tuple(map(float, found))], True
        references = [task.a.point(), task.b.point()]
    elif task.mode == "circumcentre":
        found, how = constraints.circumcentre(ex(task.a.point()), ex(task.b.point()), ex(task.c.point()))
        points, exact = [tuple(map(float, found))], True
        references = [task.a.point(), task.b.point(), task.c.point()]
        strokes.append(Stroke((task.a.point(), task.b.point(), task.c.point()), "given", True))
    else:
        planes = [(ex(item.normal.point()), constraints.dot(ex(item.normal.point()), ex(item.origin.point())))
                  for item in task.planes]
        points, rational, how, closed = constraints.equidistant_from_planes(ex(task.p.point()), ex(task.q.point()),
                                                                            planes)
        exact = True
        for item in task.planes:
            strokes.append(Stroke(plane_patch(item.origin.point(), tuple(item.normal.point()), 25.0), "plane", True))
        references = None
    result = [Point3(*k) for k in points]

    def spread(k):
        if references is not None:
            gaps = [sum((a - b) ** 2 for a, b in zip(k, r)) ** .5 for r in references]
        else:
            gaps = [abs(sum(float(n) * c for n, c in zip(normal, k)) - float(offset)) / sum(float(n) ** 2 for n in normal) ** .5
                    for normal, offset in planes]
        return max(gaps) - min(gaps)

    residual = max(spread(k) for k in points)
    checks = [{"name": "equidistant", "passed": residual < 1e-9, "residual_mm": residual, "exact": exact,
               "note": "Відстані знайденої точки до всіх заданих елементів звірено між собою."}]
    steps = [
        Step("Позначте задані елементи", "", tuple(marks), tuple(strokes)),
        Step("Перетніть геометричні місця точок", how,
             tuple(Mark(f"K{i}" if len(result) > 1 else "K", k, "result") for i, k in enumerate(result, 1)),
             paper=(how,)),
    ]
    return "points", tuple(result), steps, {"points": result, "exact": exact, "checks": checks}


def sphere_locus_steps(task: SphereLocusTask):
    ex = constraints.exact
    centre, radius = ex(task.center.point()), constraints.Fraction(str(task.radius))
    distance = constraints.Fraction(str(task.distance))
    body = RoundBody("sphere", task.center.point(), task.radius)
    marks, strokes = [Mark("O", task.center.point())], []
    if task.point is not None:
        circles, how = constraints.sphere_points_from_point(centre, radius, ex(task.point.point()), distance)
        marks.append(Mark("A", task.point.point()))
        target = task.point.point()
        gap = lambda p: abs(sum((a - b) ** 2 for a, b in zip(p, target)) ** .5 - task.distance)
    else:
        normal = ex(task.plane.normal.point())
        offset = constraints.dot(normal, ex(task.plane.origin.point()))
        circles, how = constraints.sphere_points_from_plane(centre, radius, normal, offset, distance)
        strokes.append(Stroke(plane_patch(task.plane.origin.point(), tuple(map(float, normal)), task.radius * 1.3),
                              "plane", True))
        size = sum(float(n) ** 2 for n in normal) ** .5
        gap = lambda p: abs(abs(sum(float(n) * c for n, c in zip(normal, p)) - float(offset)) / size - task.distance)
    drawn, found, residual = [], [], 0.0
    for index, circle in enumerate(circles, 1):
        c = Point3(*map(float, circle["centre"]))
        n = Vector3(*map(float, circle["normal"])).unit()
        seed = min((Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1)), key=lambda e: abs(n.dot(e)))
        u = n.cross(seed).unit()
        v = n.cross(u)
        r = float(circle["radius"])
        ring = tuple(c.translated(u.scaled(r * cos(2 * pi * i / 96))).translated(v.scaled(r * sin(2 * pi * i / 96)))
                     for i in range(96))
        residual = max([residual, *(gap(p) for p in ring),
                        *(abs(sum((a - b) ** 2 for a, b in zip(p, task.center.point())) ** .5 - task.radius) for p in ring)])
        drawn.append(Stroke(ring, "result", True))
        marks.append(Mark(f"C{index}" if len(circles) > 1 else "C", c, "construction"))
        squared = circle["radius_squared"]
        found.append({"centre": c, "radius": r, "exact": circle["exact"], "rational": circle["rational"],
                      "radius_exact": circle["radius_exact"], "centre_exact": circle["centre_exact"],
                      "radius_squared": squared if isinstance(squared, str) else constraints.fraction_text(squared)})
    checks = [{"name": "locus_on_sphere", "passed": residual < 1e-9, "residual_mm": residual,
               "note": "Кожна точка кола лежить на сфері й на заданій відстані."}]
    steps = [
        Step("Побудуйте сферу й заданий елемент", "", tuple(marks[:2] if task.point else marks[:1]), tuple(strokes),
             body=body),
        Step("Знайдіть геометричне місце", how + " Кіл: " + ", ".join(
            f"R = {item['radius']:.6g} мм" if item["rational"] else
            f"R = {radical(item['radius_exact'])} ≈ {item['radius']:.6g} мм" for item in found) + ".",
             tuple(marks), tuple(drawn), paper=(how,)),
    ]
    return "circles", tuple(item["centre"] for item in found), steps, {"circles": found, "checks": checks}


def radical(text: str) -> str:
    """A SymPy closed form as written on paper: 10*sqrt(5) → 10√5, sqrt(2)/2 → √2/2."""
    import re
    text = re.sub(r"\*?sqrt\((\d+)\)", lambda m: "√" + m.group(1), text)
    return text.replace("sqrt", "√")


def revolution_frame(task: RevolutionSectionTask) -> RoundBody:
    """The body's own frame: the axis is local z through the world point where the along-coordinate is 0."""
    a, b = map(float, task.axis)
    along = task.direction[-1]
    origin = {"z": Point3(a, b, 0), "y": Point3(a, 0, b), "x": Point3(0, a, b)}[along]
    return RoundBody("sphere", origin, 1.0, None, task.direction)


def revolution_section_steps(task: RevolutionSectionTask):
    world = revolution_frame(task)
    kind, points, steps, measurement = revolution_section_local(task, world)
    return kind, tuple(map(world.to_world, points)), carried(world, steps), measurement


def revolution_section_local(task: RevolutionSectionTask, world: RoundBody):
    o = world.origin
    body = meridians.Meridian((o.x, o.y), tuple((r, o.z + z) for r, z in task.profile))
    plane = world.local_plane(task.plane.plane())
    normal = tuple(plane.normal)
    origin = tuple(plane.origin)
    offset = sum(n * o for n, o in zip(normal, origin))
    curves = meridians.section(body, normal, offset)
    if not curves:
        raise ValueError("Січна площина не перетинає поверхні обертання.")
    paths = [tuple(Point3(*map(float, p)) for p in curve.points) for curve in curves]
    zs = [z for _, z in body.profile]
    low, high = min(zs), max(zs)
    cx, cy = body.centre
    axis = (Stroke((Point3(cx, cy, low - 5), Point3(cx, cy, high + 5)), "center"),)
    size = sum(n * n for n in normal) ** .5
    levels, guides, marks = [], [], []
    for k in range(1, 8):
        z = low + (high - low) * k / 8
        for (r0, z0), (r1, z1) in body.segments():
            if z0 == z1 or (z0 - z) * (z1 - z) > 0:
                continue
            r = r0 + (z - z0) / (z1 - z0) * (r1 - r0)
            if r <= 1e-9:
                continue
            circle_points = tuple(Point3(cx + r * cos_, cy + r * sin_, z) for cos_, sin_ in UNIT_CIRCLE)
            guides.append(Stroke(circle_points, "construction", True))
            pair = meridians.level_points(body, tuple(n / size for n in normal), offset / size, r, z) \
                if hypot(normal[0], normal[1]) > 1e-12 else None
            if pair:
                levels.append((z, r))
                marks += [Mark(f"P{len(marks) + 1}", p, "result") for p in pair]
    surface = max(body.residual(p) for path in paths for p in path)
    on_plane = max(abs(sum(n * c for n, c in zip(normal, (p.x, p.y, p.z))) - offset) / size
                   for path in paths for p in path)
    checks = [{"name": "section_on_surface", "passed": surface < 1e-7, "residual_mm": surface,
               "note": "Відстань кожної точки від осі звірено з меридіаном на її висоті."},
              {"name": "section_on_plane", "passed": on_plane < 1e-7, "residual_mm": on_plane}]
    seen = {}
    result_strokes = []
    for name, view in (("front", FRONT), ("top", TOP), ("right", RIGHT)):
        toward = tuple(world.to_local_vector(sight(view)))
        hidden_mm = 0.0
        for path, curve in zip(paths, curves):
            for run, hidden in meridians.split_visibility(body, curve.points, toward, curve.closed):
                points = tuple(Point3(*map(float, p)) for p in run)
                result_strokes.append(Stroke(points, "result", False, name, hidden))
                if hidden:
                    hidden_mm += sum(float(sum((q - p) ** 2 for p, q in zip(a, b))) ** .5 for a, b in zip(run, run[1:]))
        seen[name] = round(hidden_mm, 6)
    checks.append({"name": "section_visibility", "passed": True, "hidden_length_mm": seen,
                   "note": "Точка невидима, коли промінь до глядача ще раз перетинає поверхню (точно, пояс за "
                           "поясом меридіана); межі видимості уточнено бісекцією на хорді кривої."})
    steps = [
        Step("Побудуйте меридіан і вісь",
             "На фронтальній і профільній проєкціях обрис — сам меридіан по обидва боки осі; на плані — кола "
             "паралелей у вершинах меридіана.", strokes=axis, tools="Лінійка, лекало, циркуль"),
        Step(f"Проведіть допоміжні {AXIS_WORDS[task.direction[-1]]['planes']} площини",
             "Кожна площина рівня ріже поверхню по паралелі — колу, радіус якого читають на меридіані, — а січну "
             "площину по прямій. Спільні точки кола й прямої належать перерізу. Рівнів: "
             f"{len(levels)}; додатково знайдено точки дотику сліду до паралелей.",
             tuple(marks), tuple(guides), tools="Циркуль, лінійка"),
        Step("Проведіть криву перерізу",
             "З'єднайте точки лекалом у порядку обходу. Точки, де слід дотикається паралелі, — крайні; там дві "
             "гілки кривої сходяться. Ділянки на звороті поверхні, закриті нею від глядача, — штрихами; межа "
             "видимості лежить на обрисі вигляду.",
             strokes=tuple(result_strokes),
             tools="Лекало"),
    ]
    return "revolution-section", tuple(p for path in paths for p in path[:1]), steps, {"checks": checks,
           "section": {"curves": len(curves), "closed": sum(c.closed for c in curves)}}


UNIT_CIRCLE = tuple((cos(2 * pi * i / 96), sin(2 * pi * i / 96)) for i in range(96))


def meridian_outline(frames, task, extra=()):
    """The outline of a surface of revolution: the meridian (both halves) on a view across the axis, the parallels
    at the meridian's vertices on the view along it. Built in the body's frame and carried to the world."""
    world = revolution_frame(task)
    o, move = world.origin, world.to_world
    profile = [(r, o.z + z) for r, z in task.profile]
    cx, cy = o.x, o.y
    in_xz = [[move(Point3(cx + s * r, cy, z)) for r, z in profile] for s in (-1, 1)]
    in_yz = [[move(Point3(cx, cy + s * r, z)) for r, z in profile] for s in (-1, 1)]
    circles = [[move(Point3(cx + r * c, cy + r * s, z)) for c, s in UNIT_CIRCLE] for r, z in profile if r > 1e-9]
    shapes = {}
    for name, projector in (("front", FRONT), ("right", RIGHT), ("top", TOP)):
        local = world.to_local_vector(sight(projector))
        # The outline across the axis is the meridian in the plane through the axis facing the viewer.
        shapes[name] = (projector, [(p, True) for p in circles] if abs(local.z) > .5 else
                        [(p, False) for p in (in_xz if abs(local.y) > .5 else in_yz)])
    for frame in frames:
        for view in frame["views"]:
            if view["id"] not in shapes:
                continue
            projector, paths = shapes[view["id"]]
            view["strokes"] = [*({"role": "given", "closed": closed, "points": [projector.project(p) for p in path]}
                                 for path, closed in paths), *view["strokes"]]


def outlined(frames, piece, extra=()):
    """Draw the outline rulings view by view: which ruling bounds the surface depends on the view."""
    views = {"front": FRONT, "top": TOP, "right": RIGHT, **dict(extra)}
    for frame in frames[1:]:
        for view in frame["views"]:
            projector = views.get(view["id"])
            if projector is None:
                continue
            view["strokes"] = [*view["strokes"], *({"role": "given", "closed": False, "outline": True,
                                                     "points": [projector.project(a), projector.project(b)]}
                                                    for a, b in piece.silhouette(projector))]


def measured(frames, measurement: dict) -> list[dict]:
    """Read the true size back from the view that carries it, instead of trusting the formula."""
    drawn = measurement.get("figure") or measurement.get("angle")
    if not drawn or not drawn["view"]:
        return []
    if "area" in drawn:
        return verify_figure_scene(frames, drawn["view"], drawn["area"], drawn["sides"])
    return verify_angle_scene(frames, drawn["view"], drawn["degrees"])


def geometry_result(task: GeometryTask):
    """The {outputs, checks, scene} envelope the agent routes and the correction review expect."""
    scene = solve_geometry(task)
    scene["steps"] = [{"guides": False, **step} for step in scene["steps"]]
    return {"scene": scene, "checks": scene.get("checks", []),
            "outputs": {"geometry": {"kind": scene["result"]["kind"], "exact": scene["result"]["points"]}}}
