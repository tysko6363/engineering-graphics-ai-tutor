"""Private Streamable HTTP adapter for the existing construction engine."""
from asyncio import Semaphore
from dataclasses import dataclass, field
from gzip import compress
from hashlib import sha256
import json
import logging
import os
import re
from pathlib import Path
from secrets import token_urlsafe
from base64 import b64encode
from time import monotonic
from typing import Annotated, Any, Literal

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response

from .construction import ConstructionError, Plan, catalog, run
from .corrections import Corrections, review_graph, review_spec
from .coverage import PLANNED, REGISTRY, missing as missing_capabilities, report as coverage_report
from .dialogue import Turn
from .chatgpt_files import HostFile, fetch_image
from .cad_engine import CadSpec, demo as cad_demo, solve_cad
from .construction_examples import EXAMPLES
from .goal_planner import Problem, PlanningError, search as search_goals, capabilities
from .drawing_sheet import (
    DXF_ENCODING, SCALES, SheetOptions, build_sheet, dxf as sheet_dxf, goal_views, pdf as sheet_pdf, svg as sheet_svg)
from .drawing_sheet_api import export_sheet
from .geometry_tasks import GeometryTask, RoundSectionTask, geometry_result
from .surface_tasks import SphereCylinderTask, SurfaceSpec, control_task, solve_surface, sphere_control
from .condition_review import ConditionReview, formalize, unsupported_checks, report as condition_report

_ASSETS = Path(__file__).parent
_TEMPLATE = (_ASSETS / "mcp_widget.html").read_text(encoding="utf-8-sig").replace(
    "/* INSERT_LABEL_LAYOUT */", (_ASSETS / "label_layout.js").read_text(encoding="utf-8-sig"))
# Freeze the bundle for the lifetime of this process: a given URI must always return the same bytes.
UI_BUILD = sha256(_TEMPLATE.encode("utf-8")).hexdigest()[:12]
UI_HTML = _TEMPLATE.replace("__TUTOR_UI_BUILD__", UI_BUILD)
URI = f"ui://engineering-graphics/tutor-v2-{UI_BUILD}.html"
WIDGET = {"ui": {"resourceUri": URI}, "openai/outputTemplate": URI}
READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
MAX_TASKS = 32
TTL = 3600
Text = Annotated[str, Field(min_length=1, max_length=5000)]
ModelImage = Literal["visible_in_chat", "read_from_tool", "unavailable", "unknown"]
_EVENTS = logging.getLogger("uvicorn.error.tutor_route")
PLACEMENT_QUESTION = ("Яке підтверджене положення центра сфери відносно осі та обох торців циліндра? "
                      "Потрібні спільні координати або еквівалентні розміри.")


class StrictResolution(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GeometryResolution(StrictResolution):
    mode: Literal["geometry"]
    spec: GeometryTask


class CadResolution(StrictResolution):
    mode: Literal["cad"]
    spec: CadSpec


class SurfaceResolution(StrictResolution):
    mode: Literal["surface"]
    spec: SurfaceSpec


class PlanResolution(StrictResolution):
    mode: Literal["plan"]
    spec: Plan


class GoalResolution(StrictResolution):
    mode: Literal["goals"]
    spec: Problem


class ClarifyResolution(StrictResolution):
    mode: Literal["clarify"]
    questions: Annotated[list[Text], Field(min_length=1, max_length=10)]


class UnsupportedResolution(StrictResolution):
    mode: Literal["unsupported"]
    operations: Annotated[list[Text], Field(min_length=1, max_length=10)]


class UnavailableResolution(StrictResolution):
    mode: Literal["unavailable"]


Resolution = Annotated[
    GeometryResolution | CadResolution | SurfaceResolution | PlanResolution | GoalResolution |
    ClarifyResolution | UnsupportedResolution | UnavailableResolution, Field(discriminator="mode")]
_RESOLUTION = TypeAdapter(Resolution)
_SOLVER_SCHEMAS = {
    "geometry": TypeAdapter(GeometryTask), "surface": TypeAdapter(SurfaceSpec),
    "sphere-cylinder": TypeAdapter(SphereCylinderTask), "cad": TypeAdapter(CadSpec),
    "plan": TypeAdapter(Plan), "goals":TypeAdapter(Problem),
}


class ResolutionRequest(BaseModel):
    """Small public envelope; solver-specific validation stays in Python."""
    model_config = ConfigDict(extra="forbid")
    mode: Literal["geometry", "surface", "cad", "plan", "goals", "clarify", "unsupported", "unavailable"]
    spec: dict[str, Any] | None = Field(default=None, description="Confirmed parameters in mm. Fetch the selected schema via tutor_catalog(family=...) if needed.")
    questions: Annotated[list[Text], Field(min_length=1, max_length=10)] | None = None
    operations: Annotated[list[Text], Field(min_length=1, max_length=10)] | None = None
    placement_evidence: Annotated[Text, Field(description="For sphere-cylinder only: quote the explicit relative placement from the user or a readable dimensioned drawing. Omit if unknown; do not infer from pixels.")] | None = None
    condition_review: dict[str, Any] | None = Field(default=None, description="Source-reported facts, required for sphere-cylinder. Get condition_review_schema from tutor_catalog. May replace spec: the engine derives coordinates from relations.")
    purpose: Literal["verified","illustration"] = Field(default="verified", description="Use illustration when the user wants a teaching example/visual reproduction without exact coordinates and placement is only inferred from the drawing. Keep inferred placement as source=assumption with evidence. Never invent unknown dimensions. The result will be explicitly labelled illustration, not solved.")


class RouteDiagnostics(BaseModel):
    model_image_report: ModelImage = "unknown"
    mechanism: Literal["structured", "fileParams", "fileParams_then_structured", "none"] = "none"
    files_supplied: int = 0
    files_read: int = 0
    solver: Literal["geometry", "cad", "surface", "plan", "none"] = "none"
    outcome: Literal["solved", "illustration", "missing_data", "unsupported", "image_unavailable", "file_rejected",
                     "file_read", "solver_rejected", "stale_or_missing_task", "needs_formalization"]


def record(event: RouteDiagnostics):
    # Fixed enums and counts only. Never log statements, tool payloads, IDs or signed URLs.
    _EVENTS.info("tutor_route %s", event.model_dump_json())


@dataclass
class Task:
    id: str
    messages: list[Turn]
    revision: int = 1
    status: str = "draft"
    message: str = ""
    plan: Plan | None = None
    result: dict | None = None
    photo_ids: list[str] = field(default_factory=list)
    diagnostics: RouteDiagnostics | None = None
    condition_review: dict | None = None
    # The formalized input kept so a later correction edits the verified state, not a retyped guess.
    mode: str = ""
    spec: dict | None = None
    correction: dict | None = None
    touched: float = field(default_factory=monotonic)


class Snapshot(BaseModel):
    task_id: str
    revision: int
    status: str
    message: str
    history: list[Turn]
    outputs: dict
    checks: list[dict[str, Any]]
    scene: dict | None
    plan: dict[str, Any] | None
    ai_available: bool
    has_image: bool
    diagnostics: RouteDiagnostics | None = None
    fallback: dict[str, str] | None = None
    scene_available: bool = False
    condition_review: dict | None = None
    correction: dict | None = None


WidgetResult = Annotated[CallToolResult, Snapshot]


class WidgetRecoverySnapshot(Snapshot):
    scene_gzip: str | None = None


WidgetRecoveryResult = Annotated[CallToolResult, WidgetRecoverySnapshot]


INSTRUCTIONS = "Точний рушій інженерної графіки й нарисної геометрії. Користувач не вибирає його окремо: звертайся до нього сам щоразу, коли повідомлення стосується задачі з інженерної графіки, нарисної геометрії чи креслення — проєкції точки, прямої, площини, епюр Монжа, три вигляди, перерізи й перетини тіл і поверхонь, натуральні величини й відстані, заміна площин проєкцій, розгортки, аксонометрія, деталь із розмірами, допусками, різьбою, складальне креслення, аркуш A4/A3, а також фото такої задачі. Почни з tutor_solve_attachment; обов'язкова лише умова statement. Подай resolution, якщо готово, інакше продовжуй з отриманим task_id; питай лише суттєво відсутні розміри. Перевірене креслення — лише розв'язаний результат інструмента; ніколи не видавай SVG, намальоване тобою, за результат рушія. Фото спершу прочитай у чаті, використай model_image=visible_in_chat і пропусти tutor_create_task та tutor_receive_photos для читабельних фото. Для нових кутів, уточнених розмірів чи правок використовуй ті самі task_id і revision. Ніколи не виводь точну геометрію з пікселів. Якщо зображення не видно, tutor_receive_photos — лише коли хост дає справжні файли; інакше повідомляй unavailable або використай надійні структуровані дані, якщо їх досить. Питай лише суттєво відсутнє або назви непідтримані операції. Для сфери й скінченного циліндра — mode=surface і spec.kind=sphere-cylinder; діаметри й довжина циліндра самі не задають розташування: запитай центр сфери й центри торців циліндра в спільній системі або рівнозначні розміри розташування, наведи явне розташування в resolution.placement_evidence і не вигадуй зсуву. Детальну схему бери з tutor_catalog лише для потрібної родини. Розв'язаний результат уже відкриває інтерактивне SVG і кроки; для друку — tutor_final_sheet. Якщо картка не відкривається — tutor_result_fallback з локальним переглядачем і окремим експортом. Коли користувач виправляє чи заперечує число в розв'язаній задачі, виклич tutor_apply_correction замість власного судження: формалізуй як set_node/set_field/assert_value/assert_relation і передай вердикт. Спростована правка лишає попереднє перевірене креслення, і про неї кажуть як про спростовану з точним обчисленим значенням. Перш ніж стверджувати, що рушій уміє чи не вміє якийсь тип задач, виклич tutor_coverage і відповідай за його реєстром. Жоден інструмент не викликає зовнішню модель і не потребує ключа OpenAI API. Відповідай користувачеві українською."


def make_server() -> FastMCP:
    # The transport/client debug loggers can include request bodies or signed URLs.
    for name in ("httpx","httpcore","mcp.server.lowlevel.server"):
        logging.getLogger(name).setLevel(logging.WARNING)
    server = FastMCP("Інженерна графіка — точний рушій", host="127.0.0.1", port=8787,
                     json_response=True, stateless_http=True, max_request_body_size=9 * 1024 * 1024,
                     instructions=INSTRUCTIONS)
    tasks: dict[str, Task] = {}
    cad_slots = Semaphore(1)
    solvers = {"geometry": (geometry_result, _SOLVER_SCHEMAS["geometry"]),
               "surface": (solve_surface, _SOLVER_SCHEMAS["surface"]),
               "cad": (solve_cad, _SOLVER_SCHEMAS["cad"])}

    def prune():
        now = monotonic()
        for id, item in list(tasks.items()):
            if now - item.touched >= TTL:
                del tasks[id]

    def get(task_id: str, revision: int | None = None, *, write: bool = False) -> Task:
        prune()
        task = tasks.get(task_id)
        if task is None:
            raise ToolError("Задача відсутня або її сеанс закінчився. Створіть нову задачу.")
        if revision is not None and revision != task.revision:
            raise ToolError("Задачу вже оновлено. Отримайте актуальну версію.")
        task.touched = monotonic()
        return task

    def create(text: str) -> Task:
        prune()
        if len(tasks) >= MAX_TASKS:
            raise ToolError("Досягнуто ліміту активних задач. Спробуйте пізніше.")
        if not text.strip():
            raise ToolError("Введіть умову задачі.")
        task = Task(token_urlsafe(24), [Turn(role="user", text=text)],
                    message="Умову збережено. ChatGPT може уточнити дані й викликати побудову.")
        tasks[task.id] = task
        return task

    def fallback_links(task: Task) -> dict[str, str]:
        base = f"http://127.0.0.1:8787/viewer/{task.id}/{task.revision}"
        return {"viewer": base, "scene": base + "/scene.json",
                "svg": base + "/drawing.svg", "pdf": base + "/drawing.pdf", "dxf": base + "/drawing.dxf"}

    def view(task: Task, *, compact: bool = False) -> CallToolResult:
        result = task.result or {}
        scene = result.get("scene")
        links = fallback_links(task) if scene else None
        snapshot = Snapshot(task_id=task.id, revision=task.revision, status=task.status,
                            message=task.message, history=task.messages, outputs=result.get("outputs", {}),
                            checks=result.get("checks", []), scene=result.get("scene"),
                            plan=task.plan.model_dump(mode="json") if task.plan else None,
                            ai_available=False, has_image=bool(task.photo_ids),
                            diagnostics=task.diagnostics, fallback=links, scene_available=scene is not None,
                            condition_review=task.condition_review, correction=task.correction)
        metadata = {"cad_step":result["cad_step"]} if "cad_step" in result else {}
        structured = jsonable_encoder(snapshot)
        if compact and scene:
            encoded = json.dumps(structured["scene"], ensure_ascii=False, separators=(",", ":")).encode()
            if len(encoded) > 48_000:
                metadata["scene_gzip"] = b64encode(compress(encoded, mtime=0)).decode("ascii")
                structured["scene"] = None
        summary = (f"{task.message}\nTask ID: {task.id}; revision: {task.revision}."
                   + (f" Точні результати: {result['outputs']}" if result else ""))
        if links:
            summary += ("\nЯкщо інтерактивний віджет не відкрився, повторіть tutor_result або відкрийте "
                        f"локальний переглядач: {links['viewer']}. SVG: {links['svg']}. "
                        f"PDF: {links['pdf']}. JSON: {links['scene']}.")
        return CallToolResult(content=[TextContent(type="text", text=summary)],
                              structuredContent=structured, _meta=metadata or None)

    def evaluate(plan: Plan) -> dict:
        try:
            return run(plan)
        except ConstructionError as error:
            raise ToolError(str(error)) from None

    def apply(task: Task, plan: Plan | None, result: dict, *, mode: str = "", spec: dict | None = None):
        task.condition_review=task.correction=None
        task.plan, task.result = plan, result
        task.mode, task.spec = mode, spec
        task.status = "solved"
        task.message = "Геометричну задачу обчислено. Результат і покрокове креслення готові."

    @server.resource(URI, mime_type="text/html;profile=mcp-app",
                     meta={"ui": {"prefersBorder": True, "csp": {"connectDomains": [], "resourceDomains": []}}})
    def construction_widget() -> str:
        return UI_HTML

    @server.custom_route("/viewer/{task_id}/{revision:int}", methods=["GET"])
    @server.custom_route("/viewer/{task_id}/{revision:int}/{file}", methods=["GET", "POST"])
    async def local_viewer(request: Request) -> Response:
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                   "Cross-Origin-Resource-Policy": "same-origin", "Referrer-Policy": "no-referrer"}
        if (request.url.hostname not in {"127.0.0.1", "localhost"} or not request.client
                or request.client.host not in {"127.0.0.1", "::1"}):
            return Response(status_code=404, headers=headers)
        try:
            task = get(request.path_params["task_id"], request.path_params["revision"])
        except ToolError:
            return Response("Задача або її ревізія недоступна.", status_code=404,
                            media_type="text/plain", headers=headers)
        scene = (task.result or {}).get("scene")
        if not scene:
            return Response(status_code=404, headers=headers)
        file = request.path_params.get("file")
        if request.method == "GET":
            if not file:
                headers["Content-Security-Policy"] = (
                    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                    "connect-src 'self'; img-src data: blob:; frame-ancestors 'none'")
                return HTMLResponse(UI_HTML, headers=headers)
            if file == "scene.json":
                return JSONResponse(jsonable_encoder(scene), headers=headers)
            if file == "result.json":
                return JSONResponse(view(task).model_dump(by_alias=True, mode="json"), headers=headers)
            if file not in {"drawing.svg", "drawing.pdf", "drawing.dxf"}:
                return Response(status_code=404, headers=headers)
        elif file != "sheet.json":
            return Response(status_code=405, headers=headers)
        revision = task.revision
        try:
            if request.method == "POST":
                raw = await request.body()
                if len(raw) > 8192:
                    return Response(status_code=413, headers=headers)
                options = SheetOptions.model_validate_json(raw)
                options = sheet_options(scene, options)
                sheet = await run_in_threadpool(export_sheet, scene, options)
            else:
                download = await run_in_threadpool(render_download, scene, file)
            get(task.id, revision)
        except (HTTPException, ValueError, ToolError) as error:
            message = error.detail if isinstance(error, HTTPException) else "Перевірте параметри або ревізію аркуша."
            return JSONResponse({"error": message}, status_code=422, headers=headers)
        if file == "sheet.json":
            return JSONResponse({"_meta": {"sheet": sheet, "sheet_options": options.model_dump()}}, headers=headers)
        headers["Content-Disposition"] = f'attachment; filename="{file}"'
        mime = {"drawing.svg": "image/svg+xml", "drawing.dxf": "application/dxf"}.get(file, "application/pdf")
        return Response(download, media_type=mime, headers=headers)

    @server.tool(title="Схема вхідних даних розв'язувача", annotations=READ)
    def tutor_catalog(family: Literal["geometry", "surface", "sphere-cylinder", "cad", "plan", "goals"] | None = None) -> dict[str, Any]:
        """Використовуй, коли потрібна схема вхідних даних вибраної родини розв'язувачів tutor_solve_attachment.
        Передавай лише потрібну родину. Без родини повертає каталог операцій графа побудови."""
        if family:
            data={"family":family, "schema":_SOLVER_SCHEMAS[family].json_schema()}
            if family=="goals":
                data.update(methods=capabilities(),guidance="Supply confirmed given objects and semantic goals; the local typed hierarchical planner inserts and reuses intermediate operations. Goals may reference other goals by id. It can directly derive point-to-line/plane distance, distance to the intersection of two planes, distance between skew lines and between parallel planes (through their common perpendicular), the angle between a line and a plane, sphere-section center/radius, and section chord length. Parallel or intersecting lines and non-parallel planes are refused with the goal to use instead. Supported relations, operand order, and result types are listed in methods. Never select first/second intersection without an explicit branch requirement; intersection itself returns all finite points. No coordinate inference from pixels or automatic photo verification.")
            if family=="surface":
                data.update(guidance="Prefer kind=bodies: first and second are each a sphere {center, radius}, "
                    "cylinder {start, end, radius}, cone {base, apex, radius}, prism {base: convex corners, offset}, "
                    "pyramid {base, apex}, convex polyhedron {vertices} or cutting plane {origin, normal}, in any "
                    "position; more adds up to four bodies of an assembly. Polyhedra meet exactly (method of edges, "
                    "checked against the face segments); a polyhedron and a curved body get edge points then "
                    "auxiliary planes. One tracer walks the generators of a cylinder or cone (or chords of an end "
                    "disk) and solves a quadratic on each, so every pair, end disks included, and every plane section "
                    "use the same method; each point is checked on both surfaces. Visibility is ray-cast against all "
                    "solids. method=auto teaches the textbook construction: level or projecting auxiliary planes, "
                    "concentric spheres when the axes meet, a pencil of planes through the apexes otherwise; "
                    "every lesson point is checked on both surfaces and against the traced curve. method can "
                    "also be auxiliary-planes, concentric-spheres or generators. Two planes are refused: use goals intersection for their line. "
                    "A ring torus is {kind: torus, center, axis, major, minor} with minor < major; its section by a plane "
                    "is taught with level planes perpendicular to its axis, and any other pair is traced on its net. "
                    "Oblique bodies: {kind: oblique-cylinder, base, top, radius} and {kind: oblique-cone, base, apex, "
                    "radius}, base circle horizontal unless normal is given; their lesson uses generators. A solid of "
                    "revolution by its meridian: {kind: revolution, base, axis, profile: [[r, h], …]}, traced on its "
                    "own net against any body; against a plane, sphere, coaxial cylinder or cone, or a cylinder across its "
                    "axis it is taught with level planes, against a cylinder or cone whose axis meets its axis with concentric "
                    "spheres; both lessons are checked against the traced curve. A prism over a non-convex base in any plane: "
                    "{kind: nonconvex-prism, base, offset}. Any closed polyhedron by its faces: {kind: polyhedron-faces, "
                    "vertices, faces: [[i, j, k, …], …]}, each face a simple planar loop and every edge in two faces "
                    "traversed oppositely; its lesson is the method of edges. Loci on any body: {kind: surface-locus, "
                    "surface, distance, point | plane | line: [a, b]}.")
            if family=="geometry":
                data.update(guidance="Specialised solvers: point, segment, line-plane, sections of "
                    "prisms/pyramids/arbitrary polygons/round solids, plus plane-figure (a flat figure given "
                    "by its vertices), dihedral (common edge a,b and a point c,d of each face) and transition "
                    "(a transition piece between two convex horizontal contours bottom/top, each "
                    "{z, vertices:[{x,y}]} or {z, center:{x,y}, radius}; in parallel inclined planes give normal and "
                    "each contour as {points:[{x,y,z}]} or {origin:{x,y,z}, radius}; its development by triangulation "
                    "(in several pieces when one would overlap), true-length table, visibility of rulings and paper "
                    "read-back checks are always returned), and tangent-plane "
                    "(solid sphere/cylinder/cone, point with at most one coordinate omitted to give it by "
                    "a projection, side=min|max when two surface points share it; never guess side), line-traces "
                    "(a, b: exact H, F, P traces and quadrants), plane-traces (plane; optional point with one "
                    "coordinate omitted, found by a horizontal of the plane) and rotation (method "
                    "about-projecting-line | plane-parallel | into-level-plane on vertices: a segment or a "
                    "flat figure). axonometry may be isometric or dimetric. hatch on an inclined section makes "
                    "the engine change the projection planes itself. tangent-plane-condition gives every tangent plane for "
                    "condition through-line (sphere; a, b), parallel-to-plane (sphere; plane) or through-point "
                    "(vertical cylinder or cone; a outside). revolution-section cuts a surface of revolution about a "
                    "vertical axis given by its meridian profile [[r, z], …] with a plane. constrained-line finds the line through "
                    "a with two conditions (parallel-plane, perpendicular-line, meets-line, in-plane) or one "
                    "parallel-line, exactly; dependent or contradictory conditions are refused. constrained-plane does the same "
                    "for a plane (parallel-line, perpendicular-plane, contains-line, perpendicular-line); "
                    "points-at-distance finds the points of line p–q at a distance from center or plane. equidistant-point "
                    "finds a point equidistant from two points on a line, from three points (circumcentre) or from two "
                    "planes on a line. sphere-locus gives the circles of a sphere at a distance from a point or a plane. "
                    "A sphere's development is refused unless "
                    "approximate=true is set at the user's explicit request (gores, stretch stated). "
                    "objective={goal, base} asks the engine to derive the changes of projection planes for "
                    "true-length, projecting-line, true-size or projecting-plane; it reports the chosen axes, "
                    "the reason for each and the view carrying the result, and an empty chain means the "
                    "retained view already shows it. transforms gives those axes by hand instead and cannot "
                    "be combined with objective. development on a section task also carries the cut line onto "
                    "the development. Fields development, hatch and axonometry are opt-in and "
                    "refuse by name what they cannot draw.")
            if family=="cad":
                data.update(guidance="annotations put the part's own sizes on the drawing: diameter of a circle "
                    "extrude (optional ISO 286 field: shafts a–h, js, k, m, n, p, r, s, holes A–H, JS, K, M, N, P, R, S, grade 5–14, "
                    "up to 500 mm; or upper/lower in mm; or fit H7/f7 on an assembly, when the cylinder is a face of two "
                    "parts), position "
                    "of circle centres from a part edge or in a chain, height, metric thread (nominal M1–M48, "
                    "pitch for a fine thread; the hole or rod diameter must suit it), angle at a vertex and length of a "
                    "side of an extruded polygon profile (checked against the part's edges), datum and form-tolerance "
                    "(11 ГОСТ 2.308 characteristics; face type and nominal relation to the datum are checked; datums [A, B, C] "
                    "and modifier M/L, or P with projected length, for a hole or shaft; common: [points] for a common zone CZ), "
                    "chamfer and fillet notes of finish operations (unequal chamfer via size2; fillet arc length on the view "
                    "along its axis), "
                    "and roughness Ra from the "
                    "ГОСТ 2789 series at a point on a face; rest_roughness adds the corner sign. Each is checked on "
                    "the built part and refused if it does not match. tutor_final_sheet with title_block=form1 "
                    "draws the ГОСТ 2.104 form 1 title block (designation, material, organization, checker). parts turns "
                    "the graph into an assembly drawing: solids that are separate parts (touching, never overlapping), "
                    "position numbers on leaders and a specification table; with section_y the assembly section hatches "
                    "adjacent parts in opposite directions; a part marked standard stays uncut and is listed under "
                    "standard items. op fastener (kind bolt|nut|washer, size: bolt M6–M48, nut and washer M3–M48, length from the series of the standard for that size, base, up) builds "
                    "a ГОСТ fastener (also kind screw ГОСТ 11738-84 and stud ГОСТ 22032-76, threads drawn by convention; "
                    "spring_washer with series normal|light|heavy|extra_heavy, slotted_nut ГОСТ 5918-73, low_slotted_nut "
                    "and castle_nut ГОСТ 5919-73, cheese_screw ГОСТ 1491-80 and countersunk_screw ГОСТ 17475-80 with "
                    "slots, stud screwed 1|1.25|1.6|2|2.5; chamfered=true adds coursework chamfers); annotation "
                    "{kind: item, item} dimensions one fastener drawn alone (constructive drawing); the coursework "
                    "sheet of threaded joints is the spec {template: {kind: threaded-joints, size, plate, screwed, "
                    "screw, screw_size, screw_length, proportions}} with no features — draw it with views [section] on "
                    "A1 1:1 (the whole sample sheet; A2 with guide=false, A3 with items, guide and conventional false), "
                    "specification=separate, title_block=form1. Before drawing ASK the user whether sizes follow the current "
                    "ГОСТ tables (proportions=gost) or the coursework guide (course: its tables М16–М24 and relations "
                    "of d); never choose for them, and pass their answer; op pin (kind pin ГОСТ 3128-70 | cotter ГОСТ 397-79, size, length, base, "
                    "up, axis) adds a cylindrical pin or a cotter pin, whose hole the parts must have; as a "
                    "part it gets its designation and is standard. keyway {shaft, slot} checks a keyway against ГОСТ "
                    "23360-78 and dimensions b and d − t1. spline {shaft, teeth, inner, centering d|D|b, low, high} draws a "
                    "straight-sided spline shaft by ГОСТ 2.409 convention: shaft is the circle extrude of D, z×d×D must be "
                    "a ГОСТ 1139-80 row (b comes from it); fields {d, D, b} add ISO 286 shaft fields to the designation "
                    "(d−8×36f7×40a11×7f9). involute-spline {shaft, module, teeth, centering flanks|D, field, low, high} draws a "
                    "ГОСТ 6033-80 involute spline shaft by convention (dash-dotted pitch circle d = mz, thin root): "
                    "shaft is the circle extrude of D; designation 50×2×9g or 50×g6×2. complete {base min|max} dimensions every "
                    "surviving extrude (size, position from the base edges, height) and refuses a slanted side it cannot "
                    "fix; position and height also take polygon extrudes (slots, pockets). position exact=true boxes "
                    "theoretically exact dimensions.")
            if family=="plan":
                data.update(operations=catalog(), literals={"point":["x","y","z"],
                    "vector":["dx","dy","dz"],"length":["mm"]},
                    guidance="Compose typed operations in a dependency graph; no task-specific template needed. Exact circles, spheres, intersections and lengths are supported. Angle results are degrees. first_point/second_point explicitly select a finite intersection branch. Missing givens require clarification. Construction projections do not compute assembly occlusion.")
            if family=="sphere-cylinder":
                data.update(condition_review_schema=ConditionReview.model_json_schema(),
                    fact_keys=["sphere.diameter","cylinder.diameter","cylinder.length","cylinder.axis",
                               "cylinder.offset","front.alignment","front.height_offset","top.depth_offset","views",
                               "front.side","front.cylinder_shape"],
                    guidance="Required: diameters, length, axis x/y/z and views. Placement: cylinder.offset [x,y,z] OR front.alignment (left_edges/right_edges/centers), front.height_offset and top.depth_offset. Positive x points left on paper. All facts need source and evidence; assumptions/unknowns return clarification. Never describe a visual guess as a written dimension. Spec may be omitted: coordinates are derived.")
            return data
        return {"schema": Plan.model_json_schema(), "operations": catalog(),
                "literals": {"point": ["x", "y", "z"], "vector": ["dx", "dy", "dz"], "length": ["mm"]},
                "goal_planner":{"family":"goals","guidance":"Prefer givens plus semantic goals when supported; fetch tutor_catalog(family='goals') for methods and schema."},
                "cad": {"tool": "tutor_build_cad", "schema": CadSpec.model_json_schema(),
                        "limitations": ["Section A–A is y=constant, seen from +Y", "No threads or arbitrary viewing directions"]},
                "surface_operations": {"tutor_intersect_surfaces": "Finite perpendicular cylinders or sphere and finite cylinder",
                                       "tutor_solve_geometry": "Existing projections, line-plane and solid-plane sections"}}

    @server.tool(title="Що рушій уміє і чого ні", annotations=READ)
    def tutor_coverage(section: Annotated[str, Field(max_length=80)] = "",
                       status: Literal["supported", "partial", "unsupported", ""] = "") -> dict[str, Any]:
        """Використовуй перед тим, як сказати користувачеві, чи може рушій розв'язати певний тип задачі, і щоразу,
        коли питають, чого він не вміє або чому. Повертає реєстр типів задач інженерної графіки: маршрут для
        кожного доступного, названу межу для кожного часткового і відсутню спроможність для кожного
        непідтриманого. Відповідай за реєстром, а не навздогад: якщо типу задачі в ньому немає зовсім, скажи,
        що його не зареєстровано, а не стверджуй ні підтримку, ні відмову. Фільтруй за розділом або статусом,
        коли питають про одну тему. Відсотки рахують зареєстровані типи задач, а не програму курсу."""
        items = [item for item in REGISTRY
                 if (not section or item.section == section) and (not status or item.status == status)]
        if section or status:
            return {"count": len(items),
                    "task_types": [{"id": i.id, "section": i.section, "title": i.title, "status": i.status,
                                    "route": i.route, "limits": i.limits,
                                    "waiting_for": [t for t in i.requires if t in PLANNED]} for i in items],
                    "note": "Перелік типів задач цього рушія; знаменник — реєстр, не програма курсу."}
        summary = coverage_report()
        return {"totals": summary["totals"],
                "sections": [{k: v for k, v in s.items() if k != "task_types"} for s in summary["sections"]],
                "missing": missing_capabilities()[:10], "note": summary["note"]}

    @server.tool(title="Чернетка графа побудови", annotations=WRITE, meta=WIDGET)
    async def tutor_create_task(text: Text) -> WidgetResult:
        """Використовуй, коли для текстової задачі потрібна явна чернетка графа побудови. Креслення не розв'язує.
        Не використовуй для фото креслень: tutor_solve_attachment сам приймає дані або питання."""
        return view(create(text))

    @server.tool(title="Прийняти фото задачі", annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True),
                 meta={"openai/fileParams":["photos"]})
    async def tutor_receive_photos(
            photos: Annotated[list[HostFile], Field(min_length=1,max_length=4)],
            statement: Text, task_id: str | None = None, revision: int | None = None) -> WidgetResult:
        """Використовуй, коли від одного до чотирьох фото, наданих хостом, не видно в чаті. Передавай справжні
        файлові об'єкти хоста, а не лише ідентифікатори чи вгадані адреси. Повертає свідчення без картки.
        Далі виклич tutor_solve_attachment з отриманими task_id і revision. Якщо хост файлів не надав, не
        викликай цей інструмент."""
        if (task_id is None)!=(revision is None):
            raise ToolError("Для додавання фото потрібні ідентифікатор і ревізія задачі.")
        if task_id:
            get(task_id,revision,write=True)
        files=[]
        total=0
        try:
            for photo in photos:
                data,mime=await fetch_image(photo)
                total+=len(data)
                if total>8*1024*1024:
                    raise ValueError("Сумарний розмір фото перевищує 8 МіБ.")
                files.append(ImageContent(type="image",data=b64encode(data).decode("ascii"),mimeType=mime))
        except ValueError as error:
            record(RouteDiagnostics(mechanism="fileParams", files_supplied=len(photos),
                                    files_read=len(files), outcome="file_rejected"))
            raise ToolError(str(error)) from None
        task=get(task_id,revision,write=True) if task_id else create(statement)
        if task_id:
            task.messages=[*task.messages[:1],*task.messages[1:][-10:],Turn(role="user",text=statement)]
            task.revision+=1
        task.photo_ids=list(dict.fromkeys([*task.photo_ids,*(p.file_id for p in photos)]))[-12:]
        task.status,task.plan,task.result="draft",None,None
        task.message=f"Отримано {len(files)} фото. Прочитайте позначення в ChatGPT; уточніть нерозбірливі дані."
        task.diagnostics=RouteDiagnostics(mechanism="fileParams", files_supplied=len(photos),
                                          files_read=len(files), outcome="file_read")
        record(task.diagnostics)
        response=view(task)
        response.content.extend(files)
        return response

    @server.tool(title="Запитати відсутні дані", annotations=WRITE, meta=WIDGET)
    async def tutor_request_details(statement: Text, questions: Annotated[list[Text],Field(min_length=1,max_length=10)],
                                    task_id: str | None = None, revision: int | None = None) -> WidgetResult:
        """Коли бракує суттєвого розміру, положення, лінії перерізу чи напряму погляду, запиши лише конкретні
        питання; повертає картку уточнення без вигаданого креслення."""
        if (task_id is None)!=(revision is None):
            raise ToolError("Потрібні ідентифікатор і ревізія задачі.")
        task=get(task_id,revision,write=True) if task_id else create(statement)
        if task_id:
            task.revision+=1
        task.status,task.plan,task.result="clarify",None,None
        task.message="Потрібно уточнити: " + " ".join(q.strip() for q in questions)
        return view(task)

    @server.tool(title="Виконати граф побудови", annotations=WRITE, meta=WIDGET)
    async def tutor_execute_plan(task_id: str, revision: int, plan: Plan) -> WidgetResult:
        """Перевіряє й виконує граф, складений з каталогу tutor_catalog. Лише явні вихідні дані."""
        task = get(task_id, revision, write=True)
        if task.status == "clarify":
            raise ToolError("Спочатку додайте відповідь користувача через tutor_update_task.")
        result = await run_in_threadpool(evaluate, plan)
        task = get(task_id, revision, write=True)
        apply(task, plan, result, mode="plan")
        task.revision += 1
        return view(task)

    @server.tool(title="Додати уточнення до задачі", annotations=WRITE, meta=WIDGET)
    async def tutor_update_task(task_id: str, revision: int, clarification: Text,
                                plan: Plan | None = None, forget_image: bool = False) -> WidgetResult:
        """Додає уточнення користувача, коли надійшли нові вихідні дані й задачу треба скласти заново.
        Для суперечки про вже обчислене число чи відношення використовуй tutor_apply_correction — він судить
        правку за перевіреною геометрією. Передай виправлений граф, щоб перерахувати одразу."""
        task = get(task_id, revision, write=True)
        # Commit the corrected facts and invalidate old results even if a proposed graph fails.
        task.messages = [*task.messages[:1], *task.messages[1:][-10:], Turn(role="user", text=clarification)]
        if forget_image:
            task.photo_ids.clear()
        task.revision += 1
        task.plan, task.result = None, None
        task.status, task.message = "draft", "Умову оновлено. Складіть план із виправленими даними."
        if plan is not None:
            next_revision = task.revision
            try:
                result = await run_in_threadpool(evaluate, plan)
            except ToolError as error:
                task = get(task_id, next_revision, write=True)
                task.message = f"Умову оновлено. Перевірте новий план: {error}"
                return view(task)
            task = get(task_id, next_revision, write=True)
            apply(task, plan, result, mode="plan")
            task.revision += 1
        return view(task)

    STATUSES = {"applied": "solved", "confirmed": "solved", "refuted": "correction-refused",
                "clarify": "correction-clarify", "unsupported": "correction-unsupported"}

    @server.tool(title="Перевірити правку користувача", annotations=WRITE, meta=WIDGET)
    async def tutor_apply_correction(
            task_id: str, revision: int, corrections: Corrections,
            clarification: Annotated[Text, Field(description="The user's correction in their own words, for the task history.")]
            = "Виправлення від користувача.") -> WidgetResult:
        """Використовуй щоразу, коли користувач заперечує, виправляє чи ставить під сумнів число в розв'язаній
        задачі: «радіус не 40, а 45», «хорда має бути 10», «точка не лежить у площині», «ти помилився».
        Не вирішуй сам, хто має рацію, і не перерозв'язуй задачу мовчки. Формалізуй сказане як правки, і
        рушій їх розсудить: set_node змінює заданий літерал графа (точку, вектор, довжину за id вузла);
        set_field змінює одне наявне поле специфікації geometry/surface/cad за шляхом через крапку;
        assert_value — число, яке користувач вважає правильним; assert_relation — твердження про
        належність, перпендикулярність чи рівність. Прочитай вердикт і передай його: applied — вихідне дане
        змінено й усю побудову перераховано; confirmed — твердження збігається з точним значенням; refuted —
        твердження чи зміна суперечать перевіреній геометрії, entries[].reason містить точне обчислене
        значення й операцію, що його дала, а entries[].teaching пояснює ручний спосіб. Повідомляй відмову як
        відмову, ніколи як виправлений результат. Дивись recomputed: false означає, що попереднє перевірене
        креслення лишилося без змін; якщо правильна зміна прийшла разом із хибним прогнозом, побудову
        перебудовано, а прогноз лишається спростованим. clarify — названий об'єкт чи число не вдалося
        використати. Якщо в одному повідомленні змінено дане й передбачено результат, подай кілька правок
        разом."""
        task = get(task_id, revision, write=True)
        if task.result is None or (task.plan is None and task.spec is None):
            raise ToolError("Спочатку обчисліть задачу: виправляти можна лише перевірену побудову.")
        if task.plan is None and task.mode not in solvers:
            raise ToolError(f"Правки для режиму «{task.mode}» поки не підтримуються.")

        def work():
            if task.plan is not None:
                return review_graph(task.plan, corrections)
            operation, adapter = solvers[task.mode]
            return review_spec(task.spec, corrections, solve=operation, adapter=adapter, base=task.result)

        try:
            if task.mode == "cad":
                async with cad_slots:
                    review, state, result = await run_in_threadpool(work)
            else:
                review, state, result = await run_in_threadpool(work)
        except ConstructionError as error:
            raise ToolError(str(error)) from None
        task = get(task_id, revision, write=True)
        task.messages = [*task.messages[:1], *task.messages[1:][-10:], Turn(role="user", text=clarification)]
        task.revision += 1
        task.condition_review = None
        task.correction = review.model_dump(mode="json")
        task.status = STATUSES[review.status]
        task.message = review.message
        if review.recomputed:
            task.plan = state if isinstance(state, Plan) else None
            task.spec = None if isinstance(state, Plan) else state
            task.result = result
            changed = ", ".join(f"{c.name}: {c.before} → {c.after}" for c in review.changes)
            task.message += f" Змінені результати — {changed}." if changed else " Числові результати не змінилися."
        elif review.status != "confirmed":
            # Nothing in the verified state changed, so the previous drawing stays valid as itself.
            task.message += " Попереднє перевірене креслення залишено без змін."
        refusals = " ".join(e.reason for e in review.entries if e.status != "accepted")
        task.message = (task.message + " " + refusals).strip()
        return view(task, compact=True)

    @server.tool(title="Відкрити креслення ще раз", annotations=READ, meta=WIDGET)
    async def tutor_result(task_id: str, include_scene: bool = False) -> WidgetResult:
        """Повторно відкриває наявне креслення в картці. include_scene — лише якщо програмі потрібні сирі кадри."""
        return view(get(task_id), compact=not include_scene)

    @server.tool(title="Оновити креслення в картці", annotations=READ, meta={"ui": {"visibility": ["app"]}})
    async def tutor_widget_scene(task_id: str, revision: int | None = None) -> WidgetRecoveryResult:
        """Перезавантажує поточне креслення в уже відкриту картку."""
        # Recovery must work when the host only forwards structuredContent.
        response = view(get(task_id, revision), compact=True)
        if response.meta and "scene_gzip" in response.meta:
            response.structuredContent["scene_gzip"] = response.meta.pop("scene_gzip")
        return response

    @server.tool(title="Посилання на креслення без картки", annotations=READ)
    async def tutor_result_fallback(task_id: str) -> dict[str, Any]:
        """Використовуй, коли хост не може відкрити картку. Повертає статус і посилання на локальний переглядач та
        експорт без застосунку."""
        task = get(task_id)
        scene = (task.result or {}).get("scene")
        return {"task_id":task.id, "revision":task.revision, "status":task.status,
                "message":(task.message + " Якщо віджет не відкрився, повторіть tutor_result або "
                           "відкрийте локальний переглядач на комп’ютері з MCP-сервером."
                           if scene else task.message),
                "links":fallback_links(task) if scene else {}}

    def sheet_options(scene, options):
        # A template's sheet (threaded joints) knows its own format and stamp: they fill whatever was not chosen.
        defaults = {k: v for k, v in (scene.get("sheet_defaults") or {}).items() if k not in options.model_fields_set}
        if defaults:
            # Built anew so that the defaults count as chosen: the view logic below must not add to them.
            options = SheetOptions.model_validate({**options.model_dump(exclude_unset=True), **defaults})
        if scene.get("preferred_views") and "views" not in options.model_fields_set:
            options = options.model_copy(update={"views":scene["preferred_views"]})
        chosen="views" in options.model_fields_set
        objective=scene.get("objective")
        if objective and objective["replacements"] and not chosen:
            return options.model_copy(update={"views":goal_views(objective,options.views)})
        has_section=any(v["id"]=="section" for v in scene["steps"][-1]["views"])
        if has_section and not chosen:
            return options.model_copy(update={"views":[*options.views,"section"]})
        return options

    def render_download(scene, file):
        if scene.get("sheet_defaults"):
            # A template's sheet is made for its own format at 1:1 (A1 for threaded joints), never shrunk onto A3.
            drawing = build_sheet(scene, sheet_options(scene, SheetOptions()))
            if file == "drawing.dxf":
                return sheet_dxf(drawing).encode(DXF_ENCODING)
            return sheet_svg(drawing) if file == "drawing.svg" else sheet_pdf(drawing)
        for denominator in SCALES[1:]:
            options = sheet_options(scene, SheetOptions(format="A3", scale=f"1:{denominator}"))
            try:
                drawing = build_sheet(scene, options)
            except ValueError as error:
                if "не вміщується" not in str(error):
                    raise
            else:
                if file == "drawing.dxf":
                    return sheet_dxf(drawing).encode(DXF_ENCODING)
                return sheet_svg(drawing) if file == "drawing.svg" else sheet_pdf(drawing)
        raise HTTPException(422, "Креслення не вміщується на A3. Відкрийте переглядач і виберіть потрібні вигляди.")

    @server.tool(title="Готовий аркуш креслення", annotations=READ, meta=WIDGET)
    async def tutor_final_sheet(task_id: str, options: SheetOptions | None = None) -> WidgetResult:
        """Відкриває готовий аркуш креслення розв'язаної задачі: A4–A1, орієнтація, точний масштаб друку,
        допоміжні лінії, векторні PDF і SVG. Використовуй для прохань роздрукувати чи накреслити на папері, а
        також коли кнопка картки «Сформувати аркуш» не спрацювала. Аркуш «Різьбові з'єднання» без options сам
        бере A1, розріз і основний напис форми 1."""
        task = get(task_id)
        scene = (task.result or {}).get("scene")
        if not scene:
            raise ToolError("Спочатку обчисліть задачу.")
        revision = task.revision
        options = sheet_options(scene, options or (SheetOptions() if scene.get("sheet_defaults")
                                                   else SheetOptions(scale="1:2")))
        try:
            exported = await run_in_threadpool(export_sheet, scene, options)
        except HTTPException as error:
            raise ToolError(str(error.detail)) from None
        response = view(get(task_id, revision), compact=True)
        response.meta = {**(response.meta or {}), "sheet": exported, "sheet_options": options.model_dump()}
        response.content.append(TextContent(type="text", text=f"Готовий аркуш {options.format}, масштаб {options.scale}. "
                                                             "PDF і SVG доступні в картці."))
        return response

    @server.tool(title="Зберегти аркуш у файл",
                 annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True,
                                             openWorldHint=False))
    async def tutor_save_sheet(task_id: str, options: SheetOptions | None = None) -> dict[str, Any]:
        """Зберігає готовий аркуш розв'язаної задачі у PDF і SVG на диск користувача (тека Downloads/
        engineering-graphics або TUTOR_SAVE_DIR) і повертає шляхи. Використовуй, коли кнопка картки «Завантажити PDF»
        нічого не зберегла або користувач просить файл аркуша."""
        task = get(task_id)
        scene = (task.result or {}).get("scene")
        if not scene:
            raise ToolError("Спочатку обчисліть задачу.")
        options = sheet_options(scene, options or (SheetOptions() if scene.get("sheet_defaults")
                                                   else SheetOptions(scale="1:2")))
        try:
            drawing = await run_in_threadpool(build_sheet, scene, options)
        except ValueError as error:
            raise ToolError(str(error)) from None
        folder = Path(os.environ.get("TUTOR_SAVE_DIR") or Path.home() / "Downloads" / "engineering-graphics")
        folder.mkdir(parents=True, exist_ok=True)
        # Only the name is the user's: letters, digits, dots and dashes, inside the one folder.
        stem = re.sub(r"[^\w.-]+", "_", options.designation or f"аркуш-{task.id[:8]}-{task.revision}").strip("._")
        stem = stem[:80] or "аркуш"
        saved = {}
        for suffix, content in (("pdf", await run_in_threadpool(sheet_pdf, drawing)),
                                ("svg", sheet_svg(drawing))):
            path = folder / f"{stem}.{suffix}"
            path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
            saved[suffix] = str(path)
        return {"saved": saved, "format": options.format, "scale": options.scale,
                "message": f"Аркуш {options.format} {options.scale} збережено: {saved['pdf']}. Друкуйте на 100%."}

    async def solve_widget(operation, spec, task_id, revision, clarification, *, diagnostics=None, review=None,
                           mode=""):
        if (task_id is None) != (revision is None):
            raise ToolError("Для оновлення потрібні ідентифікатор задачі та її ревізія.")
        if task_id is not None:
            if get(task_id, revision, write=True).status=="clarify" and diagnostics is None:
                raise ToolError("Спочатку внесіть підтверджені уточнення користувача.")
        try:
            result = await run_in_threadpool(operation, spec)
        except (ValueError, ArithmeticError) as error:
            raise ToolError(str(error)) from None
        except HTTPException as error:
            raise ToolError(str(error.detail)) from None
        task = create(clarification) if task_id is None else get(task_id, revision, write=True)
        if task_id is not None:
            task.messages = [*task.messages[:1], *task.messages[1:][-10:], Turn(role="user", text=clarification)]
            task.revision += 1
        graph = spec if isinstance(spec, Plan) else None
        apply(task, graph, result, mode=mode,
              spec=None if graph is not None else spec.model_dump(mode="json"))
        task.condition_review=review
        if review and review["status"]=="illustration":
            task.status="illustration"
            task.message=review["message"]
            result["scene"]["illustration"]={"message":review["message"],"assumptions":review["assumptions"]}
        task.diagnostics=diagnostics
        return view(task, compact=diagnostics is not None)

    @server.tool(title="Перетин тіл і переріз площиною", annotations=WRITE, meta=WIDGET)
    async def tutor_intersect_surfaces(spec: SurfaceSpec, task_id: str | None = None,
                                       revision: int | None = None,
                                       clarification: Text = "Перетин поверхонь.",
                                       placement_evidence: Text | None = None,
                                       condition_review: dict[str, Any] | None = None) -> WidgetResult:
        """Використовуй, коли текстова задача дає тіла для перетину, тіло, розрізане площиною, або складання.
        kind=bodies бере сферу, циліндр, конус, призму, піраміду, опуклий багатогранник і площину в будь-якому
        положенні, з торцями, і ще до чотирьох тіл; старі форми двох циліндрів і сфери з циліндром мають
        власні уроки. Задавай центри, центри торців і радіуси в мм. Для сфери з циліндром наведи підтверджене
        розташування. Для звичайних задач з фото чи тексту використовуй tutor_solve_attachment.
        Повертає інтерактивне креслення в трьох виглядах; tutor_result відкриває його знову.
        Передай поточні task_id і revision, щоб перерахувати після правки."""
        if isinstance(spec,SphereCylinderTask):
            return await tutor_solve_attachment(clarification, ResolutionRequest(
                mode="surface",spec=spec.model_dump(),placement_evidence=placement_evidence,condition_review=condition_review),
                task_id=task_id,revision=revision)
        return await solve_widget(solve_surface, spec, task_id, revision, clarification, mode="surface")

    @server.tool(title="Розв'язати задачу з інженерної графіки (фото чи текст)", annotations=READ,
                 meta={**WIDGET,"ui":{"resourceUri":URI,"visibility":["model","app"]}})
    async def tutor_solve_attachment(
            statement: Annotated[Text,Field(description="Engineering problem and confirmed givens read from the chat/photo.")],
            resolution: ResolutionRequest | None = None,
            model_image: ModelImage = "unknown",
                                      task_id: str | None = None, revision: int | None = None) -> WidgetResult:
        """Головний вхід. Використовуй сам, без окремого вибору плагіна, щойно користувач просить розв'язати,
        накреслити, перевірити чи пояснити задачу з інженерної графіки або нарисної геометрії — з фото чи
        тексту: проєкції, епюр, три вигляди, переріз, натуральна величина, відстань, кут, перетин поверхонь,
        розгортка, аксонометрія, деталь, допуски, різьба, аркуш креслення. Виклич першим із розпізнаною
        умовою; додай resolution, коли готово. Якщо ні — продовжуй автоматично з тим самим task_id і
        останньою revision; tutor_catalog(family=...) дасть схему. Питай лише суттєво відсутні розміри.
        Для відстаней, проєкцій, перетинів, центрів, радіусів і їхніх ланцюжків обирай
        tutor_catalog(family="goals") і mode=goals: подай вихідні об'єкти й цілі, сервер сам складе проміжні
        побудови. mode=plan — для явного графа операцій.
        Для натуральної довжини, натуральної величини плоскої фігури чи фігури перерізу або справжнього
        двогранного кута — mode=geometry з objective={goal, base}: рушій виведе одну чи дві заміни площин
        проєкцій, назве кожну нову вісь і скаже, на якому вигляді результат. Для цього є kind plane-figure
        (вершини фігури) і dihedral (ребро a,b і точка кожної грані).
        Перехідник (квадрат→коло тощо) — mode=geometry kind=transition з контурами bottom/top.
        Координати: FRONT і TOP показують горизонталь −x (додатний x — ЛІВОРУЧ на папері). Вісь,
        перпендикулярна до фронтального вигляду, паралельна y, не x. Для суміщення лівих обрисів сфери R і
        циліндра r зсув циліндра по x дорівнює +(R−r) — лише коли суміщення задано явно; схожість на фото
        розміром не є. Дотримуйся запитаних виглядів через spec.views (front/top досить для уроку з
        горизонтальною площиною).
        Для сфери з циліндром подай condition_review з розмірами й відношеннями розташування та їхніми
        джерелами; схема — tutor_catalog(family="sphere-cylinder"). spec можна не подавати: рушій сам виведе
        координати. Невідоме чи виведене розташування лишається unknown/assumption.
        Коли користувач просить показати, ЯК креслити, відтворити схему або прямо каже, що точні координати
        не потрібні, — purpose=illustration і source=assumption для розташування, взятого з рисунка. Назви
        припущення й одразу поверни обчислений інтерактивний урок, не просячи підтвердити внутрішню
        координату. Не вигадуй діаметрів і довжин і не перейменовуй припущення на дані.
        Для перевіреної відповіді потрібне явне взаємне розташування. clarify — коли бракує даних,
        unsupported — коли операції немає, unavailable — коли зображення не прочитати. Розв'язаний результат
        відкриває інтерактивне SVG і кроки. Не підміняй його SVG, намальованим тобою."""
        if not statement.strip():
            raise ToolError("Передайте розпізнану умову задачі.")
        mode=resolution.mode if resolution else "prepare"
        solver="plan" if mode=="goals" else mode if mode in ("geometry","cad","surface","plan") else "none"
        common={"model_image_report":model_image,"solver":solver}
        if (task_id is None)!=(revision is None):
            record(RouteDiagnostics(**common,outcome="stale_or_missing_task"))
            raise ToolError("Для продовження потрібні ідентифікатор і ревізія задачі.")
        try:
            prior=get(task_id,revision) if task_id else None
        except ToolError:
            record(RouteDiagnostics(**common,outcome="stale_or_missing_task"))
            raise
        prior_read=(prior.diagnostics.files_read if prior and prior.diagnostics else 0)
        prior_supplied=(prior.diagnostics.files_supplied if prior and prior.diagnostics else 0)
        transport="fileParams_then_structured" if prior_read else "structured"
        common.update(mechanism=transport if mode!="unavailable" else "none",
                      files_supplied=prior_supplied,files_read=prior_read)
        review_report=None
        unavailable_checks=[]
        if mode=="surface" and ((resolution.spec or {}).get("kind")=="sphere-cylinder" or resolution.condition_review):
            if resolution.condition_review:
                try:
                    review=ConditionReview.model_validate(resolution.condition_review)
                    unavailable_checks=unsupported_checks(review)
                    derived,questions,checks=formalize(review,resolution.spec,illustration=resolution.purpose=="illustration")
                    review_report=condition_report(review,checks,illustration=resolution.purpose=="illustration")
                except (ValidationError,TypeError,ValueError):
                    derived=None
                    questions=["Передайте коректний перелік умов із джерелами; схема доступна в tutor_catalog(family='sphere-cylinder')."]
                if derived is not None:
                    resolution=resolution.model_copy(update={"spec":derived.model_dump()})
            else:
                # The agent must formalize what it already read, not ask the student
                # to author an internal JSON payload.
                questions=[]
                resolution=None
                mode="prepare"
                solver=common["solver"]="none"
            if questions:
                if review_report:
                    review_report.update(status="unsupported" if unavailable_checks else "needs_clarification",
                                         message="Геометрію не підтверджено.",questions=questions)
                resolution=(ResolutionRequest(mode="unsupported",operations=unavailable_checks[:10])
                            if unavailable_checks else ResolutionRequest(mode="clarify",questions=questions[:10]))
                mode=resolution.mode
                solver=common["solver"]="none"
        if resolution:
            try:
                checked=_RESOLUTION.validate_python(resolution.model_dump(exclude_none=True,
                                                                          exclude={"placement_evidence","condition_review","purpose"}))
            except ValidationError:
                record(RouteDiagnostics(**common,outcome="solver_rejected"))
                raise ToolError("Параметри не відповідають вибраному режиму. "
                                "Перегляньте схему через tutor_catalog або уточніть відсутні дані.") from None
        planning_trace=None
        if mode=="goals":
            try:
                found=search_goals(checked.spec)
                graph,planning_trace=found["plan"],found["trace"]
                checked=PlanResolution(mode="plan",spec=graph)
            except PlanningError as error:
                if error.status=="invalid":
                    record(RouteDiagnostics(**common,outcome="solver_rejected"))
                    raise ToolError(str(error)) from None
                mode="clarify" if error.status=="clarify" else "unsupported"
                checked=(ClarifyResolution(mode="clarify",questions=[str(error)]) if mode=="clarify" else
                         UnsupportedResolution(mode="unsupported",operations=[str(error)]))
                solver=common["solver"]="none"
        if solver!="none":
            selected={"geometry":geometry_result,"cad":solve_cad,"surface":solve_surface,"plan":evaluate}[solver]
            if planning_trace is not None:
                def selected(plan):
                    # Backtracking already ran the chosen graph; when every method failed, its reasons are the error.
                    if found["result"] is None:
                        raise ConstructionError(found["error"])
                    return found["result"] if plan is graph else evaluate(plan)
            diagnostic=RouteDiagnostics(**common,outcome="illustration" if review_report and review_report["status"]=="illustration" else "solved")
            try:
                if solver=="cad":
                    async with cad_slots:
                        result=await solve_widget(selected,checked.spec,task_id,revision,statement,
                                                  diagnostics=diagnostic,mode=solver)
                else:
                    result=await solve_widget(selected,checked.spec,task_id,revision,statement,
                                              diagnostics=diagnostic,review=review_report,mode=solver)
            except ToolError:
                record(RouteDiagnostics(**common,outcome="solver_rejected"))
                raise
            record(diagnostic)
            return result
        task=prior or create(statement)
        if prior:
            task.messages=[*task.messages[:1],*task.messages[1:][-10:],Turn(role="user",text=statement)]
            task.revision+=1
        task.plan,task.result=None,None
        task.condition_review=review_report
        if mode=="prepare":
            task.status="needs-formalization"
            task.message="Умову прийнято. Креслення ще не побудовано."
            outcome="needs_formalization"
        elif mode=="clarify":
            task.status="clarify"
            task.message="Потрібно уточнити: " + " ".join(checked.questions)
            outcome="missing_data"
        elif mode=="unsupported":
            task.status="unsupported"
            task.message="Креслення не побудовано. Поки не підтримується: " + "; ".join(checked.operations)
            outcome="unsupported"
        else:
            task.status="image-unavailable"
            task.message=("Зображення недоступне для аналізу: хост не надав читабельне фото або файловий доступ. "
                          "Якщо умову видно в чаті, можна продовжити за її підтвердженими параметрами.")
            outcome="image_unavailable"
        task.diagnostics=RouteDiagnostics(**common,outcome=outcome)
        record(task.diagnostics)
        result=view(task)
        if mode=="prepare":
            result.content.append(TextContent(type="text",text=(
                "Continue automatically: call tutor_solve_attachment with this task_id and revision plus resolution. "
                "For sphere-cylinder fetch tutor_catalog(family='sphere-cylinder') and supply condition_review facts "
                "with sources; do not ask the user to construct JSON or coordinates. Use unknown/assumption for "
                "unconfirmed facts. Use tutor_catalog(family=...) if you need a detailed schema. Choose clarify for missing "
                "givens or unsupported for unavailable operations. Do not ask the user to call a tool.")))
        return result

    @server.tool(title="Розв'язати формалізовану задачу геометрії", annotations=WRITE, meta=WIDGET)
    async def tutor_solve_geometry(spec: GeometryTask, task_id: str | None = None,
                                  revision: int | None = None,
                                  clarification: Text = "Задача з інженерної графіки.") -> WidgetResult:
        """Детерміновані модулі для проєкцій точки й відрізка, перетину прямої з площиною, проєкцій тіл і перерізів
        площиною. Повертає інтерактивне креслення. Це нижчий рівень для вже формалізованих специфікацій;
        звичайні задачі з фото чи тексту — через tutor_solve_attachment."""
        return await solve_widget(geometry_result, spec, task_id, revision, clarification, mode="geometry")

    @server.tool(title="Побудувати деталь (CAD)", annotations=WRITE, meta=WIDGET)
    async def tutor_build_cad(spec: CadSpec, task_id: str | None = None, revision: int | None = None,
                              clarification: Text = "Параметрична деталь за підтвердженими розмірами.") -> WidgetResult:
        """Будує й перевіряє деталь машини за підтвердженими розмірами в мм. Складається з витискувань
        багатокутника чи кола в площині XY, повних обертань навколо осі Z, булевих операцій і обробки ребер.
        Циліндричне вирізання моделює отвір, багатокутне — паз. Бобишки й ребра — об'єднанням. section_y — лише
        для підтвердженого повного розрізу A–A при y=const з погляду від +Y; section_steps [{y, x_to}, …, {y}]
        — для підтвердженого ступінчастого розрізу (паралельні площини на смугах x, ступінь не зображується);
        section_broken {y, x_at, angle} — для ламаного розрізу, друга площина якого повернута навколо
        вертикальної осі при x_at. Повертає перевірки B-rep, видимі й невидимі контури, три вигляди й за
        потреби заштрихований розріз у картці. Це нижчий рівень для вже формалізованих специфікацій; звичайні
        задачі — через tutor_solve_attachment. Не використовуй для нечітких креслень, довільних чи зсунутих
        розрізів або непідтвердженого вигляду B."""
        async with cad_slots:
            return await solve_widget(solve_cad,spec,task_id,revision,clarification,mode="cad")

    @server.tool(title="Пояснити крок креслення", annotations=READ)
    async def tutor_explain(task_id: str, revision: int, step: int,
                            object_id: Annotated[str, Field(max_length=80)] = "") -> dict[str, Any]:
        """Пояснює кадр (нумерація з 1) і, за потреби, об'єкт картки за перевіреною геометрією."""
        task = get(task_id, revision)
        frames = (task.result or {}).get("scene", {}).get("steps", [])
        if not 1 <= step <= len(frames):
            raise ToolError("Крок не існує в поточному кресленні.")
        frame = jsonable_encoder(frames[step - 1])
        selected = None
        origin_step = None
        if object_id:
            for drawing in frame["views"]:
                for key in ("marks", "strokes"):
                    for index, shape in enumerate(drawing[key]):
                        if object_id == f"{drawing['id']}:{key}:{index}":
                            selected = {"view": drawing["id"], **shape}
            if selected is None:
                raise ToolError("Об’єкт не знайдено в поточному кроці.")
            view_id, kind, _ = object_id.split(":")
            selected_shape = {k: v for k, v in selected.items() if k != "view"}
            for number, earlier in enumerate(frames[:step], 1):
                drawing = next(view for view in earlier["views"] if view["id"] == view_id)
                earlier_shapes = jsonable_encoder(drawing[kind])
                if selected_shape in earlier_shapes:
                    origin_step = {"step": number, "title": earlier["title"],
                                   "explanation": earlier["explanation"], "paper": earlier["paper"]}
                    break
        return {"step": step, "title": frame["title"], "explanation": frame["explanation"],
                "paper": frame["paper"], "selected": selected, "object_origin": origin_step,
                "exact": (task.result or {}).get("outputs", {}).get((selected or {}).get("label"))}

    @server.tool(title="Приклад через справжній рушій", annotations=WRITE, meta=WIDGET)
    async def tutor_example(example: Literal["distance-to-plane", "two-planes", "chain-intersections",
                                             "sphere-section-chord", "circumcircle-chord", "two-spheres-circle", "spatial-angle-reflection",
                                             "cylinder-intersection", "cone-gr0202-base", "cone-gr0202-horizontal",
                                             "cad-flange","sphere-cylinder"] = "two-planes") -> WidgetResult:
        """Проганяє офлайн-приклад через справжній геометричний рушій без платних запитів."""
        if example=="sphere-cylinder":
            return await solve_widget(solve_surface,sphere_control(),None,None,
                                      "Контроль: сфера Ø90, циліндр Ø60 × 100, вісь через центр сфери.",
                                      mode="surface")
        if example=="cad-flange":
            async with cad_slots:
                return await solve_widget(solve_cad,cad_demo(),None,None,
                                          "Контрольна деталь: плита, виступ і наскрізний отвір.",mode="cad")
        if example == "cylinder-intersection":
            return await solve_widget(solve_surface, control_task(), None, None,
                                      "Контрольний перетин двох перпендикулярних циліндрів R30 і R20.",
                                      mode="surface")
        if example.startswith("cone-gr0202-"):
            section = example.endswith("horizontal")
            origin = dict(x=0,y=0,z=0)
            spec = RoundSectionTask(kind="round-section",solid="cone",origin=origin,radius=45,height=120,
                operation="section" if section else "projection",
                plane={"origin":{**origin,"z":60},"normal":{**origin,"z":1}} if section else None)
            return await solve_widget(geometry_result,spec,None,None,
                "ГР 02.02: задано H120 і Ø90. " + ("Окремий контроль: горизонтальна площина z=60 мм."
                    if section else "Положення площин зі зразка не встановлено; побудовано тільки основу задачі."),
                mode="geometry")
        text, plan = EXAMPLES[example]
        result = await run_in_threadpool(evaluate, plan)
        task = create(text)
        apply(task, plan, result, mode="plan")
        return view(task)

    return server


mcp = make_server()
app = mcp.streamable_http_app()


if __name__ == "__main__":
    # stdio for a locally installed plugin host, streamable HTTP for a ChatGPT secure tunnel.
    # The tools, geometry and widget resource are identical on both transports.
    from sys import argv
    mcp.run(transport="stdio" if "--stdio" in argv[1:] else "streamable-http")
