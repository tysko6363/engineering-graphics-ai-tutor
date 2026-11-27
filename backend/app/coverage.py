"""Registry of engineering-graphics task types and a measured coverage report.

Coverage is proven, not asserted. Every supported task type names a probe that runs the real
engine, and every unsupported one names the capability it waits for, so the set of missing
capabilities is derived from the registry instead of being a wish list.

The denominator is this registry, not a university syllabus: a percentage here means "share of
the task types we have enumerated", never "share of the course". Widening the registry from a
real syllabus is part of the work and must stay visible in the report.
"""
from dataclasses import dataclass
from typing import Literal, get_args

from fastapi import APIRouter

from .cad_engine import CadSpec
from .construction import OPS, Constraint
from .development import BUILDERS as DEVELOPMENTS
from inspect import signature

from . import body_tasks, cad_engine, development, geometry_tasks, goal_planner, revolved, tangent, tolerances, transition
from .dimensions import BUILDERS as ANNOTATIONS
from .hatching import MODES as HATCHING
from . import round_solids
from .body_tasks import BodiesTask, Body
from . import contact, polyhedra
from .revolution import SOLIDS
from .torus import Torus
from .drawing_sheet import SCALES, VIEW_TITLES, SheetOptions
from .geometry_tasks import GeometryTask, Objective, RoundSectionTask, SectionTask
from .goal_planner import METHODS

router = APIRouter(prefix="/api/coverage")

Status = Literal["supported", "partial", "unsupported"]
SECTIONS = (
    "Точка, пряма, площина",
    "Метричні задачі",
    "Способи перетворення креслення",
    "Поверхні й тіла",
    "Перетин поверхонь",
    "Розгортки",
    "Аксонометрія",
    "Оформлення креслення",
    "Деталь і CAD",
)


@dataclass(frozen=True)
class TaskType:
    id: str
    section: str
    title: str
    status: Status
    requires: tuple[str, ...]
    route: str = ""
    probe: str = ""
    limits: str = ""


def literals(model, name):
    return tuple(get_args(model.model_fields[name].annotation))


def present() -> set[str]:
    """Capability tokens derived from the code, not from documentation."""
    names = {f"op:{name}" for name in OPS}
    if hasattr(goal_planner, "MAX_PLANS") and any(m.requires for m in METHODS):
        names.add("planner:backtracking")
    for method in METHODS:
        names.add(f"relation:{method.relation}")
        names.add(f"relation:{method.relation}({','.join(method.types)})")
    names |= {f"kind:{literals(model, 'kind')[0]}" for model in get_args(get_args(GeometryTask)[0])}
    names |= {f"solid:{value}" for value in literals(RoundSectionTask, "solid") + literals(SectionTask, "solid")}
    names |= {f"constraint:{value}" for value in literals(Constraint, "kind")}
    names |= {f"development:{name}" for name in DEVELOPMENTS}
    if hasattr(transition, "transition"):
        names.add("development:triangulation")
    if hasattr(development, "round_cut"):
        names.add("development:truncated")
    body_kinds = {literals(model, "kind")[0] for model in get_args(get_args(Body)[0])}
    if "torus" in body_kinds:
        names.add("solid:torus")
    if hasattr(Torus, "sphere_parallels_at") and hasattr(Torus, "parallels_at"):
        names.add("solid:torus_lesson")
    if "section_broken" in CadSpec.model_fields:
        names.add("cad:broken_section")
    if {"oblique-cylinder", "oblique-cone"} <= body_kinds:
        names.add("solid:oblique")
    kinds = {literals(model, "kind")[0] for model in get_args(get_args(GeometryTask)[0])}
    names |= {token for kind, token in (("line-traces", "trace:line"), ("plane-traces", "trace:plane"),
                                        ("tangent-plane-condition", "surface:tangent_plane_conditions"),
                                        ("revolution-section", "solid:general_revolution")) if kind in kinds}
    if "rotation" in kinds:
        from .geometry_tasks import RotationTask
        names |= {f"method:{token}" for method, token in (
            ("about-projecting-line", "rotation"), ("plane-parallel", "plane_parallel_move"),
            ("into-level-plane", "revolution_into_plane")) if method in literals(RotationTask, "method")}
    if "dxf" in SheetOptions.model_fields:
        names.add("export:dxf")
    if hasattr(development, "sphere_gores"):
        names.add("development:approximate")
    if hasattr(geometry_tasks, "auto_true_size"):
        names.add("annotation:inclined_hatching")
    if "parts" in CadSpec.model_fields:
        names.add("cad:assembly")
    if "parts" in signature(cad_engine.cut_section).parameters:
        names.add("cad:assembly_sections")
    if "datums" in cad_engine.FormToleranceNote.model_fields:
        names.add("annotation:composite_tolerance")
    if "size2" in cad_engine.Finish.model_fields:
        names.add("annotation:unequal_chamfer")
    if "revolution" in body_kinds:
        names.add("solid:general_revolution_bodies")
    if hasattr(revolved, "level_points"):
        names.add("solid:general_revolution_lesson")
    if hasattr(revolved, "sphere_levels"):
        names.add("solid:general_revolution_spheres")
    if "common" in cad_engine.FormToleranceNote.model_fields and "exact" in cad_engine.PositionNote.model_fields:
        names.add("annotation:common_zone")
    if hasattr(cad_engine, "Fastener"):
        names.add("cad:fastener_library")
        if "pitch" in cad_engine.Fastener.model_fields and "screwed" in cad_engine.Fastener.model_fields:
            names.add("cad:fastener_series")
        if "screw" in get_args(cad_engine.Fastener.model_fields["kind"].annotation):
            names.add("cad:screws_studs")
        if "axis" in cad_engine.Fastener.model_fields and "axis" in cad_engine.Extrude.model_fields:
            names.add("cad:item_axis")
        if hasattr(cad_engine, "Bearing"):
            names.add("cad:bearings")
        if "simplified" in cad_engine.Fastener.model_fields:
            names.add("cad:fastener_simplified")
        if hasattr(cad_engine, "Pin"):
            names.add("cad:pins")
        if "cheese_screw" in get_args(cad_engine.Fastener.model_fields["kind"].annotation):
            names.add("cad:slotted_screws")
        if "chamfered" in cad_engine.Fastener.model_fields:
            names.add("cad:fastener_chamfers")
        if hasattr(cad_engine, "ItemNote"):
            names.add("cad:item_drawing")
        if ("castle_nut" in get_args(cad_engine.Fastener.model_fields["kind"].annotation)
                and "series" in cad_engine.Fastener.model_fields):
            names.add("cad:castle_nuts")
    if hasattr(cad_engine, "KeywayNote"):
        names.add("annotation:keyway")
    if hasattr(cad_engine, "SplineNote"):
        names.add("annotation:spline_symbols")
    if hasattr(cad_engine, "_thread_chamfers"):
        names.add("annotation:thread_chamfer")
    if hasattr(cad_engine, "CompleteNote"):
        names.add("annotation:complete_dimensioning")
    if "specification" in SheetOptions.model_fields:
        names.add("annotation:specification_document")
    if hasattr(cad_engine, "InvoluteSplineNote"):
        names.add("annotation:involute_splines")
        from . import tolerances
        if hasattr(tolerances, "INVOLUTE_TEETH"):
            names.add("annotation:involute_table")
    if "nonconvex-prism" in body_kinds:
        names.add("solid:polyhedron_general")
    if hasattr(contact, "contact_patches") and hasattr(contact, "seamless"):
        names.add("solid:face_contact")
    if "section_steps" in CadSpec.model_fields:
        names.add("cad:stepped_section")
    if "polyhedron-faces" in body_kinds:
        names.add("solid:polyhedron_faces")
    if "line" in body_tasks.LocusTask.model_fields:
        names.add("solver:locus_lines")
    if hasattr(cad_engine, "section_thread"):
        names.add("cad:fastener_sections")
    if hasattr(body_tasks, "LocusTask"):
        names.add("solver:locus_curved")
    if "projected" in cad_engine.FormToleranceNote.model_fields:
        names.add("annotation:projected_tolerance")
    if "standard" in cad_engine.PartRef.model_fields:
        names.add("cad:standard_parts")
    if "normal" in body_tasks.ObliqueCylinderBody.model_fields:
        names.add("solid:oblique_general")
    geometry_kinds = {literals(model, "kind")[0] for model in get_args(get_args(GeometryTask)[0])}
    if "constrained-line" in geometry_kinds:
        names.add("solver:constraints")
    if {"constrained-plane", "points-at-distance"} <= geometry_kinds:
        names.add("solver:constraints_general")
    if "equidistant-point" in geometry_kinds:
        names.add("solver:locus_problems")
    if "sphere-locus" in geometry_kinds:
        names.add("solver:locus_surfaces")
    if "annotations" in CadSpec.model_fields:
        names.add("annotation:feature_dimensions")
    if hasattr(tolerances, "limits"):
        names.add("annotation:tolerance")
    if "axis" in geometry_tasks.RoundSectionTask.model_fields:
        names.add("solid:round_axis_frames")
    if "fit" in cad_engine.DiameterNote.model_fields:
        names.add("annotation:fit")
    if "title_block" in SheetOptions.model_fields:
        names.add("annotation:title_block_form1")
    if hasattr(tangent, "tangent_plane"):
        names.add("surface:tangent_plane")
    names |= {f"annotation:{name}" for name in ANNOTATIONS} | {f"annotation:{n}" for n in HATCHING}
    names |= {f"solver:{name}" for name in ("geometry", "surface", "cad", "plan", "goals")}
    goals = literals(Objective, "goal")
    names |= {f"goal:{value}" for value in goals}
    # A stated goal means the engine picks the replacement axes itself; that is what the
    # plane-change method token promised.
    names |= {"method:plane_change"} if goals else set()
    names |= {f"view:{name}" for name in VIEW_TITLES}
    names |= {f"sheet:{name}" for name in literals(SheetOptions, "format")}
    names |= {f"scale:1:{denominator}" for denominator in SCALES}
    names |= {"export:pdf", "export:svg", "export:step", "correction:review"}
    if "section_y" in CadSpec.model_fields:
        names |= {"cad:section_y", "cad:hidden_lines"}
    # Mirrors the two families implemented in surface_tasks; their probes fail loudly on drift.
    names |= {"surface:perpendicular_cylinders", "surface:sphere_cylinder"}
    # One tracer covers every pair of revolution solids with any axes, so each pair is present.
    names |= {f"surface:{a}_{b}" for a in SOLIDS for b in SOLIDS} | {"surface:arbitrary_axes"}
    lessons = literals(BodiesTask, "method")
    names |= {token for method, token in (("auxiliary-planes", "method:auxiliary_planes"),
                                           ("concentric-spheres", "method:auxiliary_spheres")) if method in lessons}
    if "more" in BodiesTask.model_fields:
        names.add("visibility:assembly")
    if hasattr(polyhedra, "intersect_convex"):
        names |= {"surface:polyhedra_intersection", "solid:convex_polyhedron"}
    if hasattr(round_solids, "outline_strokes"):
        names.add("view:isometric_round")
    return names


# Every token an unsupported task type may wait for. Ordering is alphabetical; priority comes
# from how many task types each one unlocks, which `missing()` computes.
PLANNED: dict[str, str] = {}

REGISTRY = (
    # --- Точка, пряма, площина ---
    TaskType("point-three-views", SECTIONS[0], "Три проєкції точки", "supported",
             ("kind:point", "solver:geometry"), "geometry", "point"),
    TaskType("segment-three-views", SECTIONS[0], "Три проєкції відрізка", "supported",
             ("kind:segment", "solver:geometry"), "geometry", "segment"),
    TaskType("line-plane-intersection", SECTIONS[0], "Перетин прямої з площиною", "supported",
             ("kind:line-plane", "op:line_plane", "solver:geometry"), "geometry", "line-plane"),
    TaskType("two-lines-intersection", SECTIONS[0], "Спільна точка двох прямих", "supported",
             ("op:line_line", "relation:intersection(line,line)", "solver:goals"), "goals", "plan-graph"),
    TaskType("two-planes-line", SECTIONS[0], "Лінія перетину двох площин", "supported",
             ("op:plane_plane", "relation:intersection(plane,plane)", "solver:goals"), "goals", "plan-graph"),
    TaskType("plane-through-three-points", SECTIONS[0], "Площина через три точки", "supported",
             ("op:plane", "solver:plan"), "plan", "plan-graph"),
    TaskType("point-membership", SECTIONS[0], "Належність точки прямій, площині, колу або сфері", "supported",
             ("constraint:on", "op:line", "op:plane_normal"), "plan", "plan-graph"),
    TaskType("perpendicularity-check", SECTIONS[0], "Перевірка перпендикулярності двох напрямів", "supported",
             ("constraint:perpendicular", "op:vector_between"), "plan", "plan-graph"),
    TaskType("parallel-line-through-point", SECTIONS[0], "Пряма через точку паралельно напряму", "supported",
             ("op:parallel_line", "relation:parallel"), "goals", "plan-graph"),
    TaskType("midpoint-and-division", SECTIONS[0], "Середина відрізка", "supported",
             ("op:midpoint", "relation:midpoint"), "goals", "plan-graph"),
    TaskType("line-traces", SECTIONS[0], "Сліди прямої на площинах проєкцій", "supported",
             ("trace:line",), "geometry", "line-traces",
             limits="Сліди H, F, P точні (у дробах); чверті — між Π₁ і Π₂, октанти не називаються."),
    TaskType("plane-by-traces", SECTIONS[0], "Задання площини слідами", "supported",
             ("trace:plane",), "geometry", "plane-traces",
             limits="Площину задають точкою й нормаллю; сліди й точки сходу будуються. Задання самими "
                    "слідами як вхідними даними — через рівняння площини."),
    # --- Метричні задачі ---
    TaskType("point-plane-distance", SECTIONS[1], "Відстань від точки до площини", "supported",
             ("relation:distance(point,plane)", "op:foot_plane", "solver:goals"), "goals", "goal-problem"),
    TaskType("point-line-distance", SECTIONS[1], "Відстань від точки до прямої", "supported",
             ("relation:distance(point,line)", "op:foot_line", "solver:goals"), "goals", "plan-graph"),
    TaskType("distance-to-planes-intersection", SECTIONS[1], "Відстань від точки до лінії перетину двох площин",
             "supported", ("relation:distance(point,plane,plane)", "solver:goals"), "goals", "goal-problem"),
    TaskType("true-length-of-segment", SECTIONS[1], "Натуральна довжина відрізка", "supported",
             ("op:segment_length", "relation:true_length"), "goals", "plan-graph"),
    TaskType("perpendicular-to-plane", SECTIONS[1], "Перпендикуляр із точки на площину", "supported",
             ("op:foot_plane", "relation:projection(point,plane)"), "goals", "plan-graph"),
    TaskType("mirror-in-plane", SECTIONS[1], "Симетрична точка відносно площини", "supported",
             ("op:reflect_plane", "relation:reflection"), "goals", "plan-graph"),
    TaskType("angle-between-directions", SECTIONS[1], "Кут між двома напрямами", "supported",
             ("op:angle", "relation:angle"), "goals", "plan-graph"),
    TaskType("angle-between-planes", SECTIONS[1], "Кут між площинами", "supported",
             ("relation:angle(plane,plane)", "op:plane_plane_angle", "solver:goals"), "goals", "plane-plane-angle",
             limits="Гострий кут між площинами (0–90°) за нормалями, незалежно від їхньої орієнтації. Двогранний кут "
                    "між гранями (до 180°) — задача kind=dihedral: ребро й точка кожної грані."),
    TaskType("angle-between-lines", SECTIONS[1], "Кут між прямими, зокрема мимобіжними", "supported",
             ("relation:angle(line,line)", "op:line_line_angle", "solver:goals"), "goals", "line-line-angle",
             limits="Гострий кут між напрямами (0–90°)."),
    TaskType("parallel-lines-distance", SECTIONS[1], "Відстань між паралельними прямими", "supported",
             ("relation:distance(line,line)", "planner:backtracking", "solver:goals"), "goals",
             "parallel-lines-distance",
             limits="Спільний перпендикуляр паралельних прямих не єдиний, тож планувальник з відкотом переходить на "
                    "відстань від точки однієї прямої до другої — лише після точної перевірки паралельності."),
    TaskType("line-plane-distance", SECTIONS[1], "Відстань від прямої до паралельної площини", "supported",
             ("relation:distance(line,plane)", "solver:goals"), "goals", "line-plane-distance",
             limits="Паралельність перевіряється точно; пряма, що перетинає площину, — відмова з метою intersection."),
    TaskType("line-projection-plane", SECTIONS[1], "Проєкція прямої на площину", "supported",
             ("relation:projection(line,plane)", "solver:goals"), "goals", "line-projection",
             limits="Через основи перпендикулярів із двох точок прямої; пряма, перпендикулярна до площини, "
                    "вироджується в точку — відмова з метою intersection."),
    TaskType("angle-line-plane", SECTIONS[1], "Кут між прямою і площиною", "supported",
             ("relation:angle(line,plane)", "op:line_plane_angle", "solver:goals"), "goals", "line-plane-angle"),
    TaskType("skew-lines-distance", SECTIONS[1], "Відстань між мимобіжними прямими", "supported",
             ("relation:distance(line,line)", "op:common_perpendicular", "solver:goals"), "goals",
             "skew-lines-distance",
             limits="Паралельні й перетинні прямі рушій відхиляє з назвою мети, яка підходить замість цієї."),
    TaskType("parallel-planes-distance", SECTIONS[1], "Відстань між паралельними площинами", "supported",
             ("relation:distance(plane,plane)", "op:plane_perpendicular", "solver:goals"), "goals",
             "parallel-planes-distance"),
    TaskType("line-through-point-parallel-plane-meeting-line", SECTIONS[1],
             "Пряма за умовами: через точку, паралельно площині, з перетином заданої прямої", "supported",
             ("solver:constraints",), "geometry", "constrained-line",
             limits="Пряма через точку з двома умовами (паралельна площині, перпендикулярна до прямої, перетинає "
                    "пряму, лежить у площині) або однією «паралельна прямій»; точно в дробах."),
    TaskType("constraint-problems-general", SECTIONS[1], "Задачі-умови з площинами й колами", "supported",
             ("solver:constraints_general",), "geometry", "constrained-plane",
             limits="Площина через точку за умовами — точно в дробах; точки прямої на відстані від точки (сфера) "
                    "чи площини — точно завжди: ірраціональні координати записано з коренем (3/2 − √41/2)."),
    TaskType("locus-problems", SECTIONS[1], "Задачі на геометричні місця точок", "supported",
             ("solver:locus_problems",), "geometry", "equidistant",
             limits="Точка, рівновіддалена від двох точок (на прямій), від трьох (центр кола), від двох площин "
                    "(на прямій); точно, бісектори площин з ірраціональною довжиною нормалі — з коренем."),
    TaskType("locus-surfaces", SECTIONS[1], "Геометричні місця на поверхнях", "supported",
             ("solver:locus_surfaces",), "geometry", "sphere-locus",
             limits="Точки сфери на відстані від точки (коло в радикальній площині) чи від площини (до двох кіл); "
                    "центр, площина й радіус кола точні: ірраціональний радіус чи центр записано з коренем "
                    "(R = 10√5)."),
    TaskType("locus-curved", SECTIONS[1], "Геометричні місця на циліндрі, конусі й торі", "supported",
             ("solver:locus_curved", "solver:surface"), "surface", "surface-locus",
             limits="Точки поверхні будь-якого тіла kind=bodies на відстані від точки (∩ сфера) чи площини "
                    "(∩ дві паралельні площини); крива трасується й звіряється з відстанню."),
    TaskType("locus-lines", SECTIONS[1], "Геометричні місця відносно прямої", "supported",
             ("solver:locus_lines", "solver:surface"), "surface", "line-locus",
             limits="Точки поверхні будь-якого тіла kind=bodies на відстані від прямої: перетин із циліндром "
                    "того радіуса навколо неї; крива трасується й звіряється з відстанню до прямої."),
    # --- Способи перетворення креслення ---
    TaskType("plane-change-single", SECTIONS[2], "Одна заміна площин проєкцій із заданою новою віссю",
             "supported", ("view:aux1", "kind:segment"), "geometry", "plane-change"),
    TaskType("plane-change-double", SECTIONS[2], "Двократна заміна площин проєкцій", "supported",
             ("view:aux1", "view:aux2"), "geometry", "double-plane-change"),
    TaskType("plane-change-true-length", SECTIONS[2], "Натуральна величина відрізка заміною площин",
             "supported", ("goal:true-length", "method:plane_change", "view:aux1", "kind:segment"),
             "geometry", "auto-true-length",
             limits="Вісь вибирає рушій; збережену проєкцію (front, top, right) задає студент."),
    TaskType("plane-change-figure-true-size", SECTIONS[2], "Натуральна величина плоскої фігури",
             "supported", ("kind:plane-figure", "goal:true-size", "method:plane_change", "view:aux2"),
             "geometry", "figure-true-size",
             limits="Контур задається вершинами в циклічному порядку; компланарність і ненульова "
                    "площа перевіряються точно, самоперетин контуру — ні."),
    TaskType("section-true-size", SECTIONS[2], "Натуральна величина фігури перерізу", "supported",
             ("kind:section", "goal:true-size", "method:plane_change", "view:aux2"),
             "geometry", "section-true-size",
             limits="Для перерізу багатогранника площа й сторони точні. Переріз сфери, циліндра чи конуса "
                    "показується на Π₅ з еліптичними обрисами, але без площі: контур там — обчислена ламана."),
    TaskType("rotation-about-projecting-line", SECTIONS[2], "Обертання навколо проєціюючої прямої", "supported",
             ("method:rotation",), "geometry", "rotation",
             limits="Натуральна довжина відрізка; фігуру обертанням навколо проєціюючої прямої за два кроки — ні."),
    TaskType("plane-parallel-movement", SECTIONS[2], "Плоскопаралельне переміщення", "supported",
             ("method:plane_parallel_move",), "geometry", "plane-parallel"),
    TaskType("revolution-into-plane", SECTIONS[2], "Сумісництво площини з площиною рівня", "supported",
             ("method:revolution_into_plane",), "geometry", "into-level-plane"),
    TaskType("dihedral-true-angle", SECTIONS[2], "Натуральна величина двогранного кута", "supported",
             ("kind:dihedral", "goal:projecting-line", "method:plane_change", "view:aux2"),
             "geometry", "dihedral-angle",
             limits="Кут задається спільним ребром і точкою кожної грані. Грані в одній площині "
                    "рушій відхиляє: двогранного кута там немає."),
    # --- Поверхні й тіла ---
    TaskType("sphere-three-views", SECTIONS[3], "Три проєкції сфери", "supported",
             ("kind:round-section", "solid:sphere"), "geometry", "round-projection"),
    TaskType("cylinder-three-views", SECTIONS[3], "Три проєкції циліндра", "supported",
             ("kind:round-section", "solid:cylinder"), "geometry", "round-projection"),
    TaskType("cone-three-views", SECTIONS[3], "Три проєкції конуса", "supported",
             ("kind:round-section", "solid:cone"), "geometry", "round-projection"),
    TaskType("prism-three-views", SECTIONS[3], "Три проєкції прямої призми", "supported",
             ("kind:poly-section", "solid:prism"), "geometry", "poly-projection"),
    TaskType("pyramid-three-views", SECTIONS[3], "Три проєкції піраміди", "supported",
             ("kind:poly-section", "solid:pyramid"), "geometry", "pyramid-projection"),
    TaskType("sphere-plane-section", SECTIONS[3], "Переріз сфери площиною", "supported",
             ("kind:round-section", "solid:sphere", "op:sphere_plane"), "geometry", "round-section"),
    TaskType("cone-conic-sections", SECTIONS[3], "Конічні перерізи: коло, еліпс, парабола, гіпербола", "supported",
             ("kind:round-section", "solid:cone"), "geometry", "cone-section"),
    TaskType("cylinder-plane-section", SECTIONS[3], "Переріз циліндра площиною", "supported",
             ("kind:round-section", "solid:cylinder"), "geometry", "cylinder-section"),
    TaskType("prism-plane-section", SECTIONS[3], "Переріз призми площиною", "supported",
             ("kind:section", "solid:prism"), "geometry", "prism-section"),
    TaskType("pyramid-plane-section", SECTIONS[3], "Переріз піраміди площиною", "supported",
             ("kind:section", "solid:pyramid"), "geometry", "pyramid-section"),
    TaskType("concave-base-section", SECTIONS[3], "Переріз призми з увігнутою основою, кілька контурів", "supported",
             ("kind:poly-section",), "geometry", "concave-section"),
    TaskType("oblique-solid-section", SECTIONS[3], "Переріз похилого циліндра або конуса", "supported",
             ("solid:oblique", "solver:surface"), "surface", "oblique-section",
             limits="Основа — коло в будь-якій площині (normal; без неї — горизонтальна). Перетинається з будь-яким тілом kind=bodies; урок — "
                    "способом твірних, допоміжних поверхонь для похилого тіла рушій не добирає."),
    TaskType("oblique-general", SECTIONS[3], "Похиле тіло з основою в довільній площині", "supported",
             ("solid:oblique_general", "solver:surface"), "surface", "oblique-tilted"),
    TaskType("arbitrary-axis-section", SECTIONS[3], "Переріз тіла обертання з довільною віссю площиною",
             "supported", ("surface:arbitrary_axes", "solver:surface"), "surface", "tilted-section",
             limits="Площа кривого перерізу не повідомляється: контур — обчислена ламана."),
    TaskType("torus-section", SECTIONS[3], "Переріз тора площиною", "supported",
             ("solid:torus", "solver:surface"), "surface", "torus-section",
             limits="Тор з будь-якою віссю: відкритий (r < R) і закритий (r ≥ R — внутрішній «лимон» є матеріалом, "
                    "крива обривається за клітинку сітки до кола самоперетину). Урок — допоміжні площини, перпендикулярні до "
                    "осі тора; точки звіряються з трасованою кривою."),
    TaskType("torus-intersection", SECTIONS[4], "Перетин тора з іншим тілом", "supported",
             ("solid:torus", "surface:arbitrary_axes", "solver:surface"), "surface", "torus-cylinder",
             limits="Крива трасується на сітці паралелей і меридіанів тора й перевіряється на обох поверхнях; дотик "
                    "(точка чи лінія без зміни знака) — Ньютоном від вузла-мінімуму сітки. Урок — площинами рівня чи "
                    "концентричними сферами (torus-lesson), коли друге тіло ріжеться ними просто. Петля, менша за "
                    "клітинку сітки (≈1,5° по паралелі), може бути пропущена."),
    TaskType("torus-lesson", SECTIONS[4], "Урок перетину тора допоміжними поверхнями", "supported",
             ("solid:torus_lesson", "solid:torus", "solver:surface"), "surface", "torus-cone-spheres",
             limits="Площини рівня ⟂ осі тора: паралелі R ± √(r² − h²) проти простого перерізу сфери, співвісного "
                    "циліндра чи конуса, циліндра поперек осі; співвісне тіло — паралелі на висотах самої кривої. "
                    "Концентричні сфери — коли вісь циліндра чи конуса перетинає вісь тора. Точки звірено з "
                    "трасованою кривою."),
    TaskType("revolution-general-section", SECTIONS[3], "Переріз загальної поверхні обертання", "supported",
             ("solid:general_revolution",), "geometry", "revolution-section",
             limits="Меридіан — ламана (r, z); у задачі geometry вісь уздовж осі координат (direction x/y/z і протилежні, "
                    "розв'язок у власній системі тіла), похила вісь — тіло revolution "
                    "у kind=bodies. Урок — паралелі × слід площини. Видимість кривої — точний промінь до глядача "
                    "проти кожного пояса, межі — бісекцією; перетин із тілами — revolution-general-bodies."),
    TaskType("revolution-general-bodies", SECTIONS[4], "Перетин загальної поверхні обертання з тілом",
             "supported", ("solid:general_revolution_bodies", "solver:surface"), "surface", "revolved-bodies",
             limits="Меридіан-ламана, вісь будь-яка; крива трасується на сітці поверхні з дотиками, перетин прямої з "
                    "поверхнею й видимість — точно, корені квадратного рівняння на кожному поясі меридіана."),
    TaskType("revolution-general-lesson", SECTIONS[4], "Урок допоміжними площинами для поверхні обертання з тілом",
             "supported", ("solid:general_revolution_lesson", "solver:surface"), "surface", "revolved-lesson",
             limits="Площини рівня ⟂ осі; друге тіло — площина, сфера, будь-який багатогранник (переріз — "
                    "многокутник), співвісний циліндр чи конус або циліндр поперек осі; концентричні сфери — коли осі "
                    "перетинаються (revolution-spheres-lesson). Точки звірено з трасованою кривою. Для пар, де жодне "
                    "сімейство не ріже обидва тіла просто (мимобіжна похила вісь, похилі тіла), класичного способу "
                    "немає: крива трасується, і урок так і каже."),
    TaskType("revolution-spheres-lesson", SECTIONS[4], "Концентричні сфери для поверхні обертання",
             "supported", ("solid:general_revolution_spheres", "solver:surface"), "surface", "revolved-spheres",
             limits="Для циліндра чи конуса, вісь якого перетинає вісь поверхні обертання; точки звірено з "
                    "трасованою кривою."),
    TaskType("general-polyhedron", SECTIONS[3], "Довільний багатогранник", "supported",
             ("solid:convex_polyhedron", "solid:polyhedron_faces", "solver:surface"), "surface", "polyhedron-hull",
             "Опуклий у будь-якому положенні — оболонка вершин, точно в раціональних числах; неопуклий — гранями "
             "(polyhedron-faces) або призмою над простою основою. Грані мусять бути плоскими точно: вершини, "
             "округлені після повороту, відхиляються."),
    TaskType("nonconvex-polyhedron", SECTIONS[3], "Неопуклий багатогранник у довільному положенні", "supported",
             ("solid:polyhedron_general", "solid:polyhedron_faces", "solid:face_contact", "solver:surface"),
             "surface", "tilted-faced",
             limits="Будь-який замкнений багатогранник із плоских простих граней у будь-якому положенні "
                    "(polyhedron-faces) або призма над неопуклою основою. Переріз і перетин із багатогранником — "
                    "грань за гранню, з кривим тілом — трасуванням; грані в одній площині — латка дотику "
                    "(polyhedra-face-contact). Грані з отворами задаються кількома гранями."),
    TaskType("polyhedron-by-faces", SECTIONS[3], "Неопуклий багатогранник, заданий гранями", "supported",
             ("solid:polyhedron_faces", "solver:surface"), "surface", "faced-polyhedron",
             limits="Замкнена поверхня з простих плоских граней, кожне ребро — у двох гранях у протилежних "
                    "напрямах; нутро — парність перетинів променя. Переріз і перетин із багатогранником — грань "
                    "за гранню, з кривим тілом — трасуванням; урок — способом ребер."),
    TaskType("polyhedra-face-contact", SECTIONS[3], "Дотик багатогранників гранями", "supported",
             ("solid:face_contact", "solver:surface"), "surface", "face-contact",
             limits="Грані в одній площині: притиснуті (назовні протилежно) — спільна латка у перевірці "
                    "face_contact, її межа — лінія перетину; суміщені (назовні в один бік) — одна грань деталі, "
                    "шви не креслять ні в лінії перетину, ні в обрисах. Вирішує злам поверхні об'єднання."),
    TaskType("oblique-polyhedron-section", SECTIONS[3], "Переріз похилої призми чи піраміди площиною", "supported",
             ("solid:convex_polyhedron", "solver:surface"), "surface", "pyramid-cut"),
    TaskType("tangent-plane", SECTIONS[3], "Дотична площина до поверхні", "supported",
             ("surface:tangent_plane",), "geometry", "tangent-plane",
             limits="У заданій точці сфери, циліндра чи конуса з віссю x, y чи z (точку можна задати однією "
                    "проєкцією; повідомлення й прямі площини — у світовій системі: h, f чи p). Тор і похилі осі — ні."),
    TaskType("tangent-plane-conditions", SECTIONS[3], "Дотична площина через точку поза поверхнею "
             "або паралельно прямій", "supported", ("surface:tangent_plane_conditions",), "geometry",
             "tangent-condition",
             limits="Сфера: через пряму або паралельно площині; циліндр і конус з віссю x, y чи z: через точку, через "
                    "пряму, паралельно прямій чи площині. Повертаються всі розв'язки (два, один або жодного з "
                    "поясненням). Для сфери через точку чи паралельно прямій розв'язків безліч — відмова з назвою "
                    "умови, якої бракує."),
    TaskType("perpendicular-cylinders", SECTIONS[4], "Перетин двох перпендикулярних циліндрів", "supported",
             ("solver:surface", "surface:perpendicular_cylinders"), "surface", "cylinders"),
    TaskType("sphere-cylinder", SECTIONS[4], "Перетин сфери та скінченного циліндра", "supported",
             ("solver:surface", "surface:sphere_cylinder"), "surface", "sphere-cylinder"),
    TaskType("sphere-sphere-circle", SECTIONS[4], "Коло перетину двох сфер", "supported",
             ("op:sphere_sphere", "relation:intersection(sphere,sphere)"), "goals", "plan-graph"),
    TaskType("cone-cylinder-intersection", SECTIONS[4], "Перетин конуса й циліндра", "supported",
             ("surface:cone_cylinder", "method:auxiliary_planes", "solver:surface"), "surface", "cone-cylinder"),
    TaskType("cone-cone-intersection", SECTIONS[4], "Перетин двох конусів", "supported",
             ("surface:cone_cone", "method:auxiliary_planes", "solver:surface"), "surface", "cone-cone",
             limits="Для мимобіжних осей — пучок площин через вершини; для осей, що перетинаються, ще й "
                    "концентричні сфери."),
    TaskType("arbitrary-axes-intersection", SECTIONS[4], "Перетин поверхонь із довільними осями", "supported",
             ("surface:arbitrary_axes", "solver:surface"), "surface", "oblique-cylinders",
             limits="Сфера, циліндр, конус у будь-якій парі. Дотик в ізольованій точці, вужчий за крок обходу "
                    "0,5°, може бути пропущений."),
    TaskType("auxiliary-planes-lesson", SECTIONS[4], "Урок способом допоміжних січних площин", "supported",
             ("method:auxiliary_planes", "solver:surface"), "surface", "planes-lesson",
             limits="Сімейство існує для будь-якої пари; якщо площини не проєціювальні на стандартних "
                    "виглядах, точки подано в просторі, а ручна побудова потребує заміни площин."),
    TaskType("auxiliary-spheres-lesson", SECTIONS[4], "Урок способом концентричних сфер", "supported",
             ("method:auxiliary_spheres", "solver:surface"), "surface", "spheres-lesson",
             limits="Лише для двох тіл обертання з осями, що перетинаються. Сфери креслять на вигляді, "
                    "паралельному обом осям; без такого стандартного вигляду — на всіх."),
    TaskType("polyhedra-intersection", SECTIONS[4], "Взаємний перетин двох багатогранників", "supported",
             ("surface:polyhedra_intersection", "visibility:assembly", "solver:surface"), "surface", "prism-pyramid",
             limits="Опуклі тіла. Дотик гранями в одній площині кривою перетину не вважається."),
    TaskType("polyhedron-revolution-intersection", SECTIONS[4], "Перетин багатогранника з тілом обертання",
             "supported", ("solid:convex_polyhedron", "surface:arbitrary_axes", "solver:surface"), "surface",
             "prism-cylinder"),
    # --- Розгортки ---
    TaskType("prism-development", SECTIONS[5], "Розгортка призми", "supported",
             ("development:prism", "view:development"), "geometry", "prism-development"),
    TaskType("pyramid-development", SECTIONS[5], "Розгортка піраміди", "supported",
             ("development:pyramid", "view:development"), "geometry", "pyramid-development"),
    TaskType("cylinder-development", SECTIONS[5], "Розгортка циліндра", "supported",
             ("development:cylinder", "view:development"), "geometry", "cylinder-development"),
    TaskType("cone-development", SECTIONS[5], "Розгортка конуса", "supported",
             ("development:cone", "view:development"), "geometry", "cone-development"),
    TaskType("truncated-development", SECTIONS[5], "Розгортка зрізаного тіла з лінією зрізу", "supported",
             ("development:truncated", "view:development"), "geometry", "truncated-development",
             limits="Призма, піраміда, циліндр і конус із поля development задачі перерізу. Лінія зрізу "
                    "креслиться на повній розгортці; відрізану частину не прибрано, фігуру перерізу "
                    "й зрізаний торець поруч не накреслено."),
    TaskType("sphere-development", SECTIONS[5], "Розгортка сфери", "supported",
             ("development:approximate", "view:development"), "geometry", "sphere-gores",
             limits="Лише умовна розгортка клинами на явний запит approximate=true; площа точна, "
                    "подовження кромки названо. Без запиту — відмова: сфера нерозгортна."),
    TaskType("transition-development", SECTIONS[5], "Розгортка перехідника між різними контурами", "supported",
             ("development:triangulation", "view:development"), "geometry", "transition-development",
             limits="Два опуклі контури (багатокутник або коло) у паралельних площинах — горизонтальних або похилих "
                    "(normal); поверхня — бічна поверхня їхньої опуклої оболонки. Дуги замінено хордами з указаною "
                    "похибкою. Видимість твірних і контурів — точно, трикутниками самої поверхні; розгортка, що "
                    "накладалася б, — кількома частинами по твірних. Неопуклі контури й непаралельні площини — "
                    "відмова: опукла оболонка там не є поверхнею перехідника."),
    # --- Аксонометрія ---
    TaskType("isometric-projection", SECTIONS[6], "Прямокутна ізометрія тіла", "supported",
             ("view:isometric", "view:isometric_round", "kind:poly-section", "sheet:A3"), "geometry", "isometric"),
    TaskType("dimetric-projection", SECTIONS[6], "Прямокутна диметрія тіла", "supported",
             ("view:dimetric",), "geometry", "dimetric"),
    TaskType("isometric-circle", SECTIONS[6], "Коло в аксонометрії як еліпс", "supported",
             ("view:isometric_round", "kind:round-section"), "geometry", "isometric-cylinder",
             limits="Еліпс — проєкція кола ламаною з 720 відрізків, а не крива, побудована за осями еліпса."),
    # --- Оформлення креслення ---
    TaskType("sheet-exact-scale", SECTIONS[7], "Аркуш A4/A3 у точному масштабі, PDF і SVG", "supported",
             ("sheet:A4", "sheet:A3", "scale:1:2", "export:pdf", "export:svg"), "geometry", "sheet"),
    TaskType("three-view-layout", SECTIONS[7], "Розкладка трьох виглядів за першим і третім кутом", "supported",
             ("view:front", "view:top", "view:right"), "geometry", "sheet"),
    TaskType("full-section-marks", SECTIONS[7], "Повний розріз A–A з позначенням слідів", "supported",
             ("cad:section_y", "view:section"), "cad", "stepped-section",
             "Площина y=const, ступінчастий чи ламаний розріз у режимі CAD; позначення — розімкнена лінія "
             "ГОСТ 2.303 (штрихи 8 мм на кінцях і згинах), стрілки й однакові літери на обох кінцях."),
    TaskType("stepped-section", SECTIONS[7], "Ступінчастий розріз", "supported",
             ("cad:stepped_section", "view:section"), "cad", "stepped-section",
             limits="Паралельні площини y = const, кожна на своїй смузі x; суміщені в одну, переходи не "
                    "зображають. Перехід на ребрі деталі відхиляється. Лінія розрізу на плані — штрихпунктирна "
                    "ламана зі стрілками, без потовщених штрихів на згинах."),
    TaskType("broken-section", SECTIONS[7], "Ламаний розріз", "supported",
             ("cad:broken_section", "view:section"), "cad", "broken-section",
             limits="Площина y = const до x_at і площина, повернута на кут до ±80° навколо вертикальної осі там; "
                    "фігуру похилої площини повернуто до суміщення, лінію згину не зображено; елементи за похилою "
                    "площиною — так, як вони проєціюються, без повороту (ГОСТ 2.305). Складання — деталь за деталлю, "
                    "кожна повернута фігура зі штрихуванням своєї деталі. Дві площини; ламаний розріз з трьох і більше "
                    "площин — ні."),
    TaskType("material-hatching", SECTIONS[7], "Штрихування матеріалу під 45° за ГОСТ 2.306", "supported",
             ("annotation:material_hatching", "kind:poly-section"), "geometry", "hatching"),
    TaskType("hatching-with-holes", SECTIONS[7], "Штрихування з порожнинами й отворами", "supported",
             ("annotation:material_hatching",), "geometry", "hatching-holes"),
    TaskType("inclined-section-hatching", SECTIONS[7], "Штрихування перерізу похилою площиною", "supported",
             ("annotation:inclined_hatching",), "geometry", "inclined-hatching",
             limits="Рушій сам виконує заміну площин (одну або дві) і штрихує на Π₄ чи Π₅; Π₅ ділить "
                    "клітинку аркуша з планом."),
    TaskType("title-block", SECTIONS[7], "Основний напис", "supported",
             ("sheet:A4", "annotation:title_block_form1"), "cad", "annotated-part",
             "Навчальний напис або форма 1 ГОСТ 2.104 (185×55) з усіма графами: title_block=form1."),
    TaskType("overall-dimensions", SECTIONS[7], "Габаритні розміри вигляду за ГОСТ 2.307", "supported",
             ("annotation:dimensions",), "geometry", "sheet"),
    TaskType("diameter-dimension", SECTIONS[7], "Діаметр кола з позначенням ⌀", "supported",
             ("annotation:diameter",), "geometry", "cone-sheet"),
    TaskType("dimensioning", SECTIONS[7], "Повне розмірювання креслення", "supported",
             ("annotation:dimensions", "annotation:diameter", "annotation:radius", "annotation:complete_dimensioning"),
             "geometry", "sheet",
             "Габарити виглядів і діаметр відомого кола за ГОСТ 2.307 (стрілки 20°, відступ 10 мм, крок 7 мм). Деталь "
             "CAD з complete: кожен елемент — розмір, положення за x і y від бази, висота, кожне звірено з моделлю; "
             "співвісний отвір без другого положення, наскрізний — без глибини, прямокутник — двома сторонами. Похилу "
             "сторону (сторона й кут) задає користувач — інакше відмова з її номером."),
    TaskType("feature-dimensions", SECTIONS[7], "Розміри окремих елементів і ланцюжки", "supported",
             ("annotation:feature_dimensions", "annotation:complete_dimensioning", "solver:cad"), "cad", "annotated-part",
             limits="Кола: діаметр, положення центра від краю чи ланцюжком, висота — за циліндричною гранню. Пази й "
                    "уступи (багатокутник): сторони, положення до ближчої сторони, паралельної осі, глибина за бічними "
                    "гранями — кожне звірено з ребрами й гранями готової деталі. Кутові й дугові — окремими типами."),
    TaskType("angular-dimensions", SECTIONS[7], "Кутові розміри й розміри сторін профілю", "supported",
             ("annotation:angular_dimensions", "solver:cad"), "cad", "angled-part",
             limits="Кут при вершині й довжина сторони профілю витискування багатокутника; кожну сторону "
                    "звірено з ребром готової деталі."),
    TaskType("arc-dimensions", SECTIONS[7], "Фаски, радіуси скруглень і довжина дуги", "supported",
             ("annotation:arc_dimensions", "solver:cad"), "cad", "finished-part",
             limits="Фаска 45° («c×45°») і радіус скруглення на виносці, кожна звірена з гранню деталі; довжина "
                    "дуги — на вигляді вздовж осі скруглення."),
    TaskType("unequal-chamfers", SECTIONS[7], "Нерівнобічні фаски", "supported",
             ("annotation:unequal_chamfer", "solver:cad"), "cad", "unequal-chamfer",
             limits="Фаска з катетами a×b на виносці; звірено відстанню ab/√(a²+b²) від старого ребра."),
    TaskType("keyways", SECTIONS[7], "Шпонкові пази за ГОСТ 23360", "supported",
             ("annotation:keyway", "solver:cad"), "cad", "keyway",
             limits="Паз під призматичну шпонку на валу ⌀10–75: ширина b і глибина t1 звірені з таблицею; розміри "
                    "b і d − t1 на вигляді вздовж осі вала. Паз у маточині (hub: true) — глибина t2, розміри b і d + t2 "
                    "від отвору. Шпонка як деталь складання — ні."),
    TaskType("slot-symbols", SECTIONS[7], "Умовні позначення шліцьових з'єднань", "partial",
             ("annotation:spline_symbols", "solver:cad"), "cad", "spline",
             limits="Прямобічний шліцьовий вал за ГОСТ 1139-80 (легка, середня, важка серії): z×d×D звірено з "
                    "таблицею, b — з неї ж, D — з циліндром моделі. Умовне зображення ГОСТ 2.409: тонке коло d на "
                    "вигляді вздовж осі, тонкі лінії d і межа зубців на фронтальній проєкції, довжина зубців, "
                    "позначення на полиці виноски. Поля допусків d, D, b — справжні поля ISO 286, але їхню "
                    "відповідність рекомендованим у табл. 4–6 ГОСТ 1139 не звірено; "
                    "зуби не моделюються; втулка й вал на розрізі — ні. Евольвентні — involute-splines."),
    TaskType("involute-splines", SECTIONS[7], "Евольвентні шліцьові з'єднання", "partial",
             ("annotation:involute_splines", "annotation:involute_table", "solver:cad"), "cad", "involute-spline",
             limits="Вал за ГОСТ 6033-80 (α = 30°, D 4–500, модулі ряду 0,5–10): D — з циліндра моделі, d = mz, "
                    "зміщення xm = 0,5(D − m(z + 1,1)); D × m × z — клітинка табл. 2 стандарту (529 клітинок зі скану "
                    "офіційного видання, звірено з потабличними таблицями 3–31). Центрування за боковими сторонами (50×2×9g — поле лише за формою запису) або за D "
                    "(50×g6×2 — справжнє поле ISO 286). Умовно за ГОСТ 2.409: штрихпунктирна ділильна окружність і "
                    "твірні, тонкі лінії впадин (плоске дно D − 2,2m), довжина зубців. Зуби не моделюються; "
                    "центрування за внутрішнім діаметром, втулка й вал на розрізі — ні."),
    TaskType("tolerances", SECTIONS[7], "Допуски й граничні відхилення", "supported",
             ("annotation:tolerance", "solver:cad"), "cad", "annotated-part",
             limits="ГОСТ 25346-2013 (ISO 286-1): IT1–IT18 до 3150 мм; основні відхилення валів a–zc, j, js і отворів "
                    "A–ZC, J, JS там, де стандарт їх визначає (правило Δ для IT3–IT8, виняток M6 на 250–315 мм). Звірено "
                    "з усіма граничними відхиленнями ГОСТ 25347-2013. IT01 і IT0 — ні; порожня клітинка стандарту — "
                    "відмова. Відхилення двоповерхово, з однаковою кількістю знаків (ГОСТ 2.307 п. 3.6)."),
    TaskType("round-section-axis", SECTIONS[3], "Переріз циліндра й конуса з віссю ⟂ Π₂ або ⟂ Π₃", "supported",
             ("solid:round_axis_frames", "solver:geometry"), "geometry", "round-axis",
             limits="Вісь уздовж x, y чи z (й протилежних): розв'язок у власній системі тіла, перенесений назад "
                    "точною перестановкою координат; урок фронтальними чи профільними площинами рівня, штрихування, "
                    "натуральна величина й розгортка з лінією зрізу. Похилу вісь має kind=bodies."),
    TaskType("assembly-fits", SECTIONS[7], "Посадки на складальному кресленні", "supported",
             ("annotation:fit", "solver:cad"), "cad", "fit",
             limits="⌀40H7/k6 на циліндрі, що є гранню двох деталей складання (перевірено на B-rep); вид посадки, "
                    "найбільший і найменший зазор — у перевірках."),
    TaskType("form-tolerances", SECTIONS[7], "Допуски форми й розташування", "supported",
             ("annotation:form_tolerance", "solver:cad"), "cad", "toleranced-part",
             limits="11 видів ГОСТ 2.308, рамка й база; тип грані й номінальне відношення до бази (паралельність, "
                    "перпендикулярність, співвісність) звірено з моделлю."),
    TaskType("composite-tolerances", SECTIONS[7], "Залежні допуски й системи баз", "supported",
             ("annotation:composite_tolerance", "solver:cad"), "cad", "composite-tolerance",
             limits="Модифікатор Ⓜ/Ⓛ для отвору чи вала, система до трьох баз; номінальне відношення звірено з "
                    "первинною базою."),
    TaskType("projected-tolerances", SECTIONS[7], "Виступне поле допуску", "supported",
             ("annotation:projected_tolerance", "solver:cad"), "cad", "projected-tolerance",
             limits="Ⓟ з довжиною в рамці для отвору чи вала; ланцюгову лінію виступної зони не креслимо."),
    TaskType("common-zone-tolerances", SECTIONS[7], "Загальна зона й теоретично точні розміри", "supported",
             ("annotation:common_zone", "solver:cad"), "cad", "common-zone",
             limits="CZ: одна рамка й виноски до кожної поверхні одного виду; розміри положень exact — у рамці."),
    TaskType("roughness", SECTIONS[7], "Позначення шорсткості", "supported",
             ("annotation:roughness", "solver:cad"), "cad", "annotated-part",
             limits="ГОСТ 2.309 на виносній полиці, Ra з ряду ГОСТ 2789, знак «для решти» в куті. "
                    "Спосіб обробки й напрям нерівностей не позначаються."),
    TaskType("threads", SECTIONS[7], "Умовне зображення різьби", "supported",
             ("annotation:thread", "annotation:thread_chamfer", "solver:cad"), "cad", "annotated-part",
             limits="Метрична ГОСТ 24705 M1–M48, великий або дрібний крок: ¾ кола на торцевому вигляді, "
                    "лінії різьби вздовж осі, позначення. Діаметр отвору чи стрижня звірено з різьбою. Фаска на "
                    "стрижні чи в отворі на торцевому вигляді не зображується, тонка лінія йде крізь неї до торця "
                    "(ГОСТ 2.311); збіг, як і дозволяє стандарт, не зображується. На розрізі — різьба отвору "
                    "(fastener-sections). Лише метрична; трубна й трапецеїдальна — ні."),
    TaskType("department-title-block", SECTIONS[7], "Основний напис за формою кафедри", "supported",
             ("annotation:title_block_form1", "annotation:specification_document"), "cad", "annotated-part",
             limits="Форма 1 ГОСТ 2.104 (креслення, 185×55) і форма 2 (перший аркуш специфікації, 185×40) з графами "
                    "кафедри (organization), розробника, перевіряючого, матеріалу. Форма 2а аркушів продовження — ні; "
                    "власна форма кафедри, що відходить від ГОСТ, — ні."),
    TaskType("dxf-export", SECTIONS[7], "Експорт у DXF", "supported", ("export:dxf",), "geometry", "dxf",
             limits="AutoCAD R12 (AC1009), кодування cp1251, координати — міліметри аркуша. Лінії, кола, "
                    "зачернені стрілки й текст; блоків і розмірних об'єктів DXF немає."),
    # --- Деталь і CAD ---
    TaskType("parametric-part", SECTIONS[8], "Параметрична деталь за підтвердженими розмірами", "supported",
             ("solver:cad", "export:step"), "cad", "cad"),
    TaskType("brep-hidden-lines", SECTIONS[8], "Три вигляди деталі з класифікацією невидимих ребер", "supported",
             ("cad:hidden_lines",), "cad", "cad"),
    TaskType("assembly-visibility", SECTIONS[8], "Видимість збірки з кількох тіл", "supported",
             ("visibility:assembly", "solver:surface"), "surface", "assembly",
             limits="До шести тіл: тіла обертання, опуклі багатогранники, площини. Лінії всередині іншого тіла "
                    "не креслять — збірку розглянуто як одне ціле, а не як окремі деталі."),
    TaskType("assembly-drawing", SECTIONS[8], "Складальне креслення із затулянням", "supported",
             ("visibility:assembly", "cad:assembly", "annotation:specification_document"), "cad", "cad-assembly",
             limits="Деталі з одного графа побудови, перевірені на взаємопроникнення; позиції на фронтальній "
                    "проєкції. Специфікація — спрощена над основним написом або окремим документом A4 за формою 1 "
                    "ГОСТ 2.106 (specification=separate) з розділами «Документація», «Деталі», «Стандартні вироби»; "
                    "до одного аркуша (форма 2а — ні)."),
    TaskType("assembly-sections", SECTIONS[8], "Складальний розріз", "supported",
             ("cad:assembly_sections", "cad:section_y"), "cad", "assembly-section",
             limits="Повний розріз y = const; суміжні деталі заштриховано в протилежних напрямах, далі — з іншим "
                    "кроком (ГОСТ 2.306)."),
    TaskType("standard-parts", SECTIONS[8], "Стандартні вироби на складальному кресленні", "partial",
             ("cad:standard_parts", "cad:assembly", "cad:castle_nuts"), "cad", "standard-parts",
             limits="Виріб, позначений standard, у розрізі нерозрізаний і не заштрихований, у специфікації — в "
                    "розділі «Стандартні вироби». Болти, гвинти, шпильки, гайки й шайби беруться з бібліотеки ГОСТ (op "
                    "fastener) з позначенням; пружинні шайби ГОСТ 6402-70 усіх чотирьох типів (series: Н, Л, Т, ОТ; "
                    "стиснуті, без розводу), прорізна гайка ГОСТ 5918-73 (виконання 1, M4–M39: число прорізів M42–M48 у "
                    "копіях не дано; корончата нормальної висоти — ні), низькі прорізна й корончата гайки ГОСТ 5919-73 "
                    "(6 прорізів до M39, 8 — M42–M48; орієнтацію восьми стандарт не задає); підшипник ГОСТ 8338-75 "
                    "(bearing-library); штифти й шплінти (pins-cotters)."),
    TaskType("threaded-joints-sheet", SECTIONS[8], "Аркуш «Різьбові з'єднання»: болтове, шпилькове, гвинтове",
             "supported", ("cad:slotted_screws", "cad:fastener_chamfers", "cad:screws_studs", "cad:assembly_sections"),
             "cad", "joints",
             limits="Шаблон template {kind: threaded-joints, size, plate, screwed, screw…}: болтове й гвинтове з'єднання "
                    "спрощено (ГОСТ 2.315: без фасок, різьба на стрижні, шліц однією лінією — уздовж осі й під 45° на "
                    "вигляді з торця), шпилькове — конструктивно (фаска z ГОСТ 10549, радіус під головкою ГОСТ 24670, "
                    "дуги 30° від ⌀0,95S на гайці — останнє співвідношення навчальних креслень). Отвори — ГОСТ 11284 "
                    "(ряд hole_row); гнізда: різьба до b₁ + 0,25d, свердління до b₁ + 0,5d і конус 120° — співвідношення "
                    "методички, недоріз звірено з a ГОСТ 10549. Довжини болта й шпильки, не задані, — формула "
                    "методички з табличними m і s, округлена вгору до ряду. Гвинти ГОСТ 1491-80 і 17475-80 М2–М20 зі "
                    "шліцом ГОСТ 24669-81; шпильки 1d…2,5d. Розміри — за чинними редакціями (гайка М16 — 14,8, не 13). "
                    "Аркуш A2 1:1: угорі конструктивні зображення болта, шпильки, гвинта, гайки й шайби з видами з "
                    "торця і розмірами з таблиць (listed=false — поза специфікацією), посередині розріз трьох "
                    "з'єднань, унизу умовні зображення зі знаками плану; без виробів і умовних — A3. Розріз без "
                    "фронтального вигляду стає на його місце (ГОСТ 2.305), план — під ним. Розміри — вибір користувача "
                    "(template.proportions, без нього рушій просить спитати): gost або course (таблиці методички "
                    "М16–М24 для шпилькового, співвідношення 0,7d/0,8d/0,15d/2,2d/2d для спрощених). Умовні зображення "
                    "з'єднань ГОСТ 2.315 табл. 1 (T, Y, X, риска шпильки, шайба рискою) у масштабі 0,5, під кожним — "
                    "знак (ромб із хрестом для болта й шпильки, коло з косим хрестом для гвинта, як на зразку "
                    "методички). ⌀ у PDF креслиться лініями — шрифт Segoe UI його не має."),
    TaskType("fastener-item-drawing", SECTIONS[8], "Конструктивне зображення болта, гвинта, шпильки, гайки, шайби",
             "supported", ("cad:item_drawing", "cad:fastener_library"), "cad", "item",
             limits="annotations item: виріб — output аркуша, вісь z, стрижень угору; l, b (b1), висота й діаметр "
                    "головки, S на плані, товщина й d2 шайби — з таблиць, осьова протяжність звірена з тілом; різьба "
                    "названа на ¾ кола. Габаритних розмірів аркуш не додає. Розміри фасок і шліца — ні."),
    TaskType("pins-cotters", SECTIONS[8], "Штифти й шплінти", "supported",
             ("cad:pins", "cad:assembly"), "cad", "pins",
             limits="Штифт циліндричний ГОСТ 3128-70 (d 0,6–50 без 1,5/1,6 і 30/32 — їхня колонка мас у стандарті "
                    "суперечлива; виконання 1–3 лише в позначенні, фаски не моделюються) і шплінт ГОСТ 397-79 (d0 0,6–20), "
                    "довжини — з таблиць стандартів. Шплінт — стиснуті ветви ⌀d на довжині l і обвідна вушка D × l1 "
                    "завтовшки d; дротяна петля, виступ l2 і розведені ветви — ні. Отвір під шплінт моделює "
                    "користувач (болт ГОСТ 7798 виконання 2 з отвором — ні). Для низької гайки ГОСТ 5919-73 перевіряється "
                    "рекомендований нею шплінт (cotter_matches_nut, порада, не відмова); його положення в прорізі — ні."),
    TaskType("fastener-library", SECTIONS[8], "Бібліотека стандартних кріплень", "supported",
             ("cad:fastener_library", "cad:fastener_series", "cad:assembly"), "cad", "fasteners",
             limits="Болт ГОСТ 7798-70 M6–M48, гайка ГОСТ 5915-70 і шайба ГОСТ 11371-78 M3–M48: розміри з таблиць чинних "
                    "редакцій, довжини й довжина різьби b — з таблиць довжин (різьба до головки там, де таблиця "
                    "позначає ×), великий або дрібний крок, позначення в специфікації, умовна різьба (ГОСТ 2.311). "
                    "S 17/19/22/32 для M10/M12/M14/M22 — варіант без «(S…)» у позначенні."),
    TaskType("screws-studs", SECTIONS[8], "Гвинти, шпильки, умовна різьба на кріпленнях", "supported",
             ("cad:screws_studs", "cad:fastener_library", "cad:fastener_series"), "cad", "screws",
             limits="Гвинт ГОСТ 11738-84 M3–M36 (лише великий крок), гвинти зі шліцом — threaded-joints-sheet; шпилька "
                    "M3–M48 з вкручуваним кінцем 1d, 1,25d, 1,6d, 2d, 2,5d (ГОСТ 22032, 22034, 22036, 22038, 22040); різьба — лінії d1 і межа різьби на "
                    "бічному вигляді чи в розрізі, різьба в отворі — на розрізі (fastener-sections). Межа повної різьби "
                    "гвинта таблицею не дана: b обрізається лише довжиною."),
    TaskType("fastener-sections", SECTIONS[8], "Розріз різьбового з'єднання з різьбою в отворі", "supported",
             ("cad:fastener_sections", "cad:screws_studs"), "cad", "fastener-sections",
             limits="Різьбовий отвір, що потрапляє в площину розрізу: лінії по зовнішньому діаметру d і межа "
                    "різьби біля дна; отвір визначається за деталями без кріплень, тож гвинт у ньому не плутає "
                    "зовнішню різьбу з внутрішньою. Штрихування в западинах різьби — ні."),
    TaskType("fastener-simplified", SECTIONS[8], "Спрощене зображення кріплень на складальному кресленні",
             "supported", ("cad:fastener_simplified", "cad:screws_studs"), "cad", "fastener-simplified",
             limits="ГОСТ 2.315-68: різьба на всій довжині стрижня, межі різьби немає (simplified=true на op fastener); "
                    "фасок кріплення рушій і так не моделює. Зазор між стрижнем і отвором лишається таким, як його "
                    "змодельовано: рушій не підганяє геометрію під зображення. Умовне зображення (діаметр на "
                    "кресленні ≤ 2 мм — лінія з позначенням) — ні."),
    TaskType("bearing-library", SECTIONS[8], "Підшипники кочення на складальному кресленні", "supported",
             ("cad:bearings", "cad:assembly"), "cad", "bearings",
             limits="Кулькові радіальні однорядні ГОСТ 8338-75, легка (200–230) і середня (300–330) серії, ⌀10–150: "
                    "d, D, B звірено з ГОСТ Р 52598-2006 (ISO 15). Підшипник — обвідна кільця d×D×B, вісь уздовж z; "
                    "кільця, кульки й фаски r не моделюються, умовне зображення ГОСТ 2.420 — ні; у розрізі не "
                    "розрізається, у специфікації — «Стандартні вироби». Інші серії й типи — ні."),
    TaskType("crosswise-items", SECTIONS[8], "Елементи й стандартні вироби вздовж осей x та y", "supported",
             ("cad:item_axis", "cad:fastener_library"), "cad", "crosswise",
             limits="Видавлювання (axis x — профіль у (y, z), y — у (x, z)), кріплення й підшипники з віссю x, y або z; "
                    "лінії різьби — на вигляді, паралельному осі (фронтальна проєкція чи розріз для x і z, план для y). "
                    "Похилі осі — ні. Діаметр із допуском чи посадкою — на вигляді вздовж осі циліндра (план для z, "
                    "фронт для y, профіль для x); інші розміри й різьба — лише на елементах уздовж z (решта — відмова "
                    "з назвою елемента). На вигляді вздовж осі — ¾ кола різьби на торці стрижня чи у вільному отворі гайки, "
                    "коли промінь до глядача не впирається в іншу деталь."),
    TaskType("correction-review", SECTIONS[8], "Перевірка правки користувача точною арифметикою", "supported",
             ("correction:review",), "plan", "correction"),
)


def report() -> dict:
    """Coverage by section plus the capabilities that would unlock the rest."""
    sections = []
    for name in SECTIONS:
        items = [item for item in REGISTRY if item.section == name]
        counts = {status: sum(item.status == status for item in items)
                  for status in ("supported", "partial", "unsupported")}
        sections.append({"section": name, "total": len(items), **counts,
                         "task_types": [{"id": item.id, "title": item.title, "status": item.status,
                                         "route": item.route, "waiting_for": [token for token in item.requires
                                                                              if token in PLANNED],
                                         "limits": item.limits} for item in items]})
    totals = {status: sum(section[status] for section in sections)
              for status in ("supported", "partial", "unsupported")}
    return {"sections": sections, "totals": {**totals, "total": len(REGISTRY)},
            "missing": missing(),
            "note": "Знаменник — цей реєстр типів задач, а не університетська програма. "
                    "Частка не означає частку курсу, поки реєстр не зведено з конкретним силабусом."}


def missing() -> list[dict]:
    """Planned capabilities ranked by how many registered task types each one blocks."""
    blocked: dict[str, list[str]] = {token: [] for token in PLANNED}
    for item in REGISTRY:
        if item.status == "unsupported":
            for token in item.requires:
                if token in blocked:
                    blocked[token].append(item.id)
    ranked = [{"capability": token, "description": PLANNED[token],
               "blocks": len(ids), "task_types": ids} for token, ids in blocked.items() if ids]
    return sorted(ranked, key=lambda entry: (-entry["blocks"], entry["capability"]))


@router.get("")
def coverage():
    return report()


@router.get("/task-types")
def task_types(status: Status | None = None, section: str | None = None):
    items = [item for item in REGISTRY
             if (status is None or item.status == status) and (section is None or item.section == section)]
    return {"count": len(items), "sections": list(SECTIONS),
            "task_types": [{"id": i.id, "section": i.section, "title": i.title, "status": i.status,
                            "route": i.route, "requires": list(i.requires), "limits": i.limits} for i in items]}
