"""Drawing and lesson adapter for analytic surface intersection operations."""
from math import cos, sin, sqrt, tau
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .geometry import FRONT, RIGHT, TOP
from .geometry_tasks import Mark, Step, Stroke, XYZ, drawing_steps
from .surface_intersection import Cylinder, PerpendicularCylinderIntersection, point3
from .sphere_cylinder import Sphere, SphereCylinderIntersection
from .scene_validation import verify_sphere_scene
from .section_plane_lesson import horizontal_plane_lesson
from .body_tasks import BodiesTask, LocusTask, solve_bodies, solve_locus


class CylinderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["cylinder"] = "cylinder"
    start: XYZ
    end: XYZ
    radius: Annotated[float, Field(ge=0.001, le=1000, allow_inf_nan=False)]

    def geometry(self):
        return Cylinder.between(tuple(self.start.point()), tuple(self.end.point()), self.radius)


class SurfaceTask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    first: CylinderInput
    second: CylinderInput
    scheme: Literal["first-angle", "third-angle"] = "first-angle"


class SphereCylinderTask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["sphere-cylinder"]
    sphere_center: XYZ
    sphere_radius: Annotated[float, Field(ge=.001, le=1000, allow_inf_nan=False)]
    cylinder: CylinderInput
    include_caps: bool = True
    scheme: Literal["first-angle", "third-angle"] = "first-angle"
    views: list[Literal["front", "top", "right"]] = Field(default_factory=lambda: ["front", "top"], min_length=1)


SurfaceSpec = SurfaceTask | SphereCylinderTask | BodiesTask | LocusTask


def sphere_control():
    """Explicit concentric-axis control, not an assumption about an uploaded task."""
    return SphereCylinderTask.model_validate({
        "kind":"sphere-cylinder", "sphere_center":{"x":0,"y":0,"z":0}, "sphere_radius":45,
        "cylinder":{"start":{"x":-50,"y":0,"z":0},"end":{"x":50,"y":0,"z":0},"radius":30},
    })


def control_task():
    return SurfaceTask.model_validate({
        "first": {"start": {"x": 0, "y": 0, "z": 0}, "end": {"x": 0, "y": 0, "z": 100}, "radius": 30},
        "second": {"start": {"x": -40, "y": 0, "z": 50}, "end": {"x": 40, "y": 0, "z": 50}, "radius": 20},
    })


def projected_runs(points, view, solids, role):
    ray = np.asarray(tuple(view.down.cross(view.right)))
    runs = []
    for a, b in zip(points, points[1:]):
        # Cast through a point on the analytic surface, never through an
        # interpolated chord midpoint inside the solid. Transitions are sampled.
        hidden = any(solid.occludes(a, ray) for solid in solids)
        if runs and runs[-1]["hidden"] == hidden:
            runs[-1]["points"].append(view.project(point3(b)))
        else:
            runs.append({"role": role, "closed": False, "hidden": hidden,
                         "points": [view.project(point3(a)), view.project(point3(b))]})
    return runs


def outlines(cylinder, view, solids):
    ray = np.asarray(tuple(view.down.cross(view.right)))
    tangent = np.cross(cylinder.axis, ray)
    size = np.linalg.norm(tangent)
    if size < 1e-9:
        tangent = np.asarray(tuple(view.right))
    else:
        tangent /= size
    second = np.cross(cylinder.axis, tangent)
    paths = []
    ends = cylinder.base, cylinder.base + cylinder.height*cylinder.axis
    for center in ends if size >= 1e-9 else (max(ends, key=lambda p: p @ ray),):
        paths.append(tuple(center + cylinder.radius*(cos(t)*tangent + sin(t)*second)
                           for t in np.linspace(0, tau, 181)))
    if size >= 1e-9:
        for sign in (-1, 1):
            a, b = (center + sign*cylinder.radius*tangent for center in ends)
            paths.append(tuple(np.linspace(a, b, 181)))
    return [stroke for path in paths for stroke in projected_runs(path, view, solids, "given")]


def solve_surface(task: SurfaceSpec):
    if isinstance(task,SphereCylinderTask):
        return solve_sphere_cylinder(task)
    if isinstance(task,BodiesTask):
        return solve_bodies(task)
    if isinstance(task,LocusTask):
        return solve_locus(task)
    first, second = task.first.geometry(), task.second.geometry()
    intersection = PerpendicularCylinderIntersection(first, second)
    curves = intersection.curves()
    angles = [tau*i/12 for i in range(12)]
    generators = [intersection.ring(t) for t in angles]
    ring_center = point3(second.base)
    division = tuple(Mark(f"G{i:02}", point3(p)) for i, p in enumerate(generators, 1))
    radial = tuple(Stroke((ring_center, point3(p)), "construction") for p in generators)
    lines = tuple(Stroke((point3(p), point3(p + second.height*second.axis)), "construction") for p in generators)
    marks = tuple(Mark(f"P{i:02}{label}", point3(p), "result")
                  for i, t in enumerate(angles, 1) for label, sign in (("A", -1), ("B", 1))
                  if (p := intersection.point(t, sign)) is not None)
    if curves and not marks:
        marks = tuple(Mark(f"P{i}", point3(curve.points[0]), "result") for i, curve in enumerate(curves, 1))
    if any(len(c.points) == 1 for c in curves):
        marks += tuple(Mark(f"T{i}", point3(c.points[0]), "result")
                       for i, c in enumerate(curves, 1) if len(c.points) == 1)

    axes = tuple(Stroke((point3(c.base - c.axis*c.radius*.15),
                         point3(c.base + c.axis*(c.height + c.radius*.15))), "center")
                 for c in (first, second))
    steps = [
        Step("Побудуйте три вигляди двох циліндрів",
             "Відкладіть центри торців і довжини осей. Вигляд уздовж осі дає коло, перпендикулярний до осі — прямокутник. "
             "У похилому вигляді торець проєктується еліпсом.", strokes=axes),
        Step("Розділіть допоміжне коло на 12 частин",
             "Працюйте на торці другого циліндра. Радіусом циркуля розбийте коло на шість частин. "
             "Косинцем і циркулем поділіть кожен центральний кут навпіл.", division, radial,
             tools="Циркуль, лінійка, косинець"),
        Step("Проведіть твірні другого циліндра",
             "Від кожної точки G проведіть тонку пряму паралельно осі другого циліндра. "
             "Зупиніть її на протилежному торці.", strokes=lines),
        Step("Перенесіть твірні на план",
             "Косинцем перенесіть спільні координати між виглядами. Для осей Oz та Ox "
             "на плані твірні паралельні Ox. Глибину з профілю перенесіть через діагональ 45°."),
        Step("Знайдіть точки на першому циліндрі",
             "На вигляді уздовж осі першого циліндра перетніть твірну з колом. "
             "У контрольній задачі це план. Відкиньте точки, що лежать за будь-яким торцем.", marks),
        Step("Перенесіть точки на фронтальний вигляд",
             "Від перетину на плані проведіть тонку вертикаль. Із відповідної точки G на профілі "
             "перенесіть висоту горизонталлю. Їх перетин задає фронтальну проєкцію P."),
        Step("Проведіть гілки кривої",
             "З’єднайте сусідні точки за порядком обертання кола лекалом. "
             "Замикайте лише ті гілки, які повертаються до початкової точки."),
        Step("Розділіть видимі й невидимі ділянки",
             "Дивіться перпендикулярно до площини проєкції. Якщо перед точкою є матеріал одного з циліндрів, "
             "позначте ділянку штрихом. Видимі ділянки обведіть суцільно."),
        Step("Оформіть остаточне креслення",
             "Залиште обриси, осі й криві перетину. Тонкі твірні, радіуси та лінії перенесення потрібні для побудови. "
             "На чистовому кресленні їх можна стерти."),
    ]
    frames = drawing_steps(steps, task.scheme)
    # Add the same projected geometry used by the existing interactive renderer.
    for name, view in {"front": FRONT, "top": TOP, "right": RIGHT}.items():
        outline = outlines(first, view, (first, second)) + outlines(second, view, (first, second))
        visible = [run for curve in curves for run in projected_runs(curve.points, view, (first, second), "result")]
        bare = [{"role": "result", "hidden": False, "closed": curve.closed,
                 "points": [view.project(point3(p)) for p in curve.points]}
                for curve in curves if len(curve.points) > 1]
        for i, frame in enumerate(frames):
            drawing = next(item for item in frame["views"] if item["id"] == name)
            frame["guides"] = i in (3, 5)
            if i == 8:
                drawing["strokes"] = [s for s in drawing["strokes"] if s["role"] != "construction"]
                drawing["marks"] = [mark for mark in drawing["marks"] if mark["role"] == "result"]
            curves_in_frame = visible if i >= 7 else bare if i == 6 else []
            drawing["strokes"] = (sorted(outline, key=lambda s: not s["hidden"])
                                  + drawing["strokes"]
                                  + sorted(curves_in_frame, key=lambda s: not s["hidden"]))
    return {
        "outputs": {"curve_count": {"kind": "count", "exact": len(curves)},
                    "closed_count": {"kind": "count", "exact": sum(c.closed for c in curves)}},
        "checks": [{"kind": "surface_membership", "args": ["first", "second"]}],
        "scene": {"scheme": task.scheme, "unit": "mm", "initial_step": 8,
                  "task": {"kind": "surface-intersection", **task.model_dump()},
                  "result": {"kind": "surface-intersection", "points": [],
                             "curves": [{"closed": curve.closed,
                                         "points": [point3(p) for p in curve.points]} for curve in curves]},
                  "steps": frames},
    }


def solve_sphere_cylinder(task: SphereCylinderTask):
    sphere=Sphere(np.asarray(tuple(task.sphere_center.point())),task.sphere_radius)
    cylinder=task.cylinder.geometry()
    problem=SphereCylinderIntersection(sphere,cylinder,task.include_caps)
    curves=problem.curves()
    xyz=[p for curve in curves for p in curve.points]
    levels=[]
    if xyz:
        low,high=min(p[2] for p in xyz),max(p[2] for p in xyz)
        for z in np.linspace(low,high,5):
            if levels and abs(z-levels[-1][0])<1e-7:
                continue
            candidates=problem.level_side_points(z)+problem.level_cap_points(z)
            candidates.extend(p for p in xyz if abs(p[2]-z)<1e-9)
            distinct=[]
            for p in candidates:
                if not any(np.linalg.norm(p-q)<1e-5 for q in distinct):
                    distinct.append(p)
            if len(distinct)>8:  # Whole level circle: mark four useful quadrants.
                distinct=[min(distinct,key=lambda p:p[0]),max(distinct,key=lambda p:p[0]),
                          min(distinct,key=lambda p:p[1]),max(distinct,key=lambda p:p[1])]
                distinct=list({tuple(p):p for p in distinct}.values())
            if distinct:
                levels.append((float(z),distinct))
    axes=(Stroke((point3(cylinder.base),point3(cylinder.base+cylinder.height*cylinder.axis)),"center"),)
    steps=[Step("Нанесіть сферу й циліндр",
                f"Сфера Ø{2*sphere.radius:g} мм, циліндр Ø{2*cylinder.radius:g} мм. "
                f"Позначте центр сфери й проведіть циркулем коло R{sphere.radius:g} мм у кожному вигляді. "
                f"Відкладіть центри торців циліндра: відстань між ними {cylinder.height:.6g} мм, "
                f"радіус кожного торця {cylinder.radius:g} мм. Через центри проведіть вісь штрихпунктиром.",
                (Mark("O",point3(sphere.center)),),axes,tools="Лінійка, косинець, циркуль")]
    number = 1
    for i,(z,points) in enumerate(levels,1):
        points.sort(key=lambda p: (-p[0], p[1], p[2]))
        dz=z-sphere.center[2]
        radius=sqrt(max(0.,sphere.radius**2-dz**2))
        center=np.array([*sphere.center[:2],z])
        traces=problem.level_cylinder(z)
        paths=[Stroke(tuple(point3(p) for p in path),"construction") for path in traces]
        if radius>1e-7:
            circle=tuple(point3(center+radius*np.array([cos(t),sin(t),0.])) for t in np.linspace(0,tau,145))
            paths.append(Stroke(circle,"construction"))
        if abs(cylinder.axis[2])<1e-12:
            offset=sqrt(max(0.,cylinder.radius**2-(z-cylinder.base[2])**2))
            note=(f"На плані від осі відкладіть перпендикулярно по {offset:.6g} мм в обидва боки. "
                  "Через позначки проведіть тонкі твірні паралельно осі між торцями. "
                  "Якщо відступ нульовий, проведіть одну твірну по осі.")
        else:
            note=("Поділіть коло нормального перерізу циліндра та проведіть через поділки твірні "
                  "паралельно осі. Перетніть їх на фронтальному вигляді з горизонталлю цього рівня, "
                  "перенесіть отримані точки на план уздовж відповідних твірних. Обведіть слід лекалом; "
                  "для вертикальної осі це коло, для похилої — еліпс, обрізаний торцями.")
        if task.include_caps:
            note+=" Якщо площина перетинає торець, його слід — відрізок; якщо збігається з ним, слід — диск."
        instruction=(f"На фронтальному вигляді проведіть косинцем горизонталь z = {z:.6g} мм. "
                     f"Її відступ від рівня центра сфери: {abs(dz):.6g} мм "
                     f"{'угору' if dz>0 else 'униз' if dz<0 else '(через центр)'}. "
                     + (f"На плані поставте циркуль у проєкцію O й відкладіть R = {radius:.6g} мм. "
                        if radius>1e-7 else "Площина дотична до сфери: на плані позначте лише проєкцію O. ")
                     +note+" Перетини слідів із колом дають позначені точки. "
                     "З плану перенесіть кожну точку вертикаллю до горизонталі рівня. "
                     "Точка з тим самим номером на обох проєкціях належить одній просторовій точці. "
                     "Якщо дві проєкції збігаються, їх номери записано через знак рівності.")
        marks=tuple(Mark(str(number+j),point3(p),"result") for j,p in enumerate(points))
        instruction += " На цьому рівні знайдіть точки " + ", ".join(m.label for m in marks) + "."
        number += len(marks)
        steps.append(Step(f"Горизонтальна площина z = {z:.6g} мм",instruction,marks,tuple(paths),
                          tools="Косинець, циркуль, лінійка, лекало"))
    extra=[p for p in problem.junctions()
           if not any(np.linalg.norm(p-q)<1e-5 for _,points in levels for q in points)]
    if extra:
        marks=tuple(Mark(str(number+i),point3(p),"result") for i,p in enumerate(extra))
        steps.append(Step("Позначте характерні точки",
            "Позначте аналітично знайдені точки на торцях і точки злиття гілок. "
            "Відкладіть координати від спільного початку: на плані x та y, на фронтальному вигляді x та z.",
            marks,tools="Лінійка, косинець",
            paper=tuple(f"{number+i}: x={p[0]:.6g}, y={p[1]:.6g}, z={p[2]:.6g} мм." for i,p in enumerate(extra))))
    steps.extend([
        Step("З’єднайте точки окремих гілок" if curves else "Перевірте відсутність спільних точок",
             (f"Обведіть лекалом гілки в показаному порядку ({sum(c.closed for c in curves)} замкнених). "
              "Не з’єднуйте різні гілки або ізольовані точки. Зупиніться на межі торця для бічної гілки."
              if curves else "На заданих скінченних поверхнях спільних точок немає. Лінію перетину не кресліть.")),
        Step("Перевірте видимість і завершіть",
             "Для кожного вигляду проведіть уявний промінь від точки до спостерігача. "
             "Якщо він проходить крізь матеріал сфери або скінченного циліндра, ділянка невидима: "
             "проведіть її штрихом. Залиште обриси, осі й контури перетину; тонкі допоміжні сліди "
             "залишайте, якщо цього вимагає умова."),
    ])
    frames=drawing_steps(steps,task.scheme)
    for name,view in {"front":FRONT,"top":TOP,"right":RIGHT}.items():
        u,v=np.asarray(tuple(view.right)),np.asarray(tuple(view.down))
        sphere_outline=tuple(sphere.center+sphere.radius*(cos(t)*u+sin(t)*v) for t in np.linspace(0,tau,241))
        bodies=(sphere,cylinder)
        body=projected_runs(sphere_outline,view,bodies,"given")+outlines(cylinder,view,bodies)
        bare=[{"role":"result","hidden":False,"closed":c.closed,
               "points":[view.project(point3(p)) for p in c.points]} for c in curves if len(c.points)>1]
        visible=[s for c in curves for s in projected_runs(c.points,view,bodies,"result")]
        for i,frame in enumerate(frames):
            drawing=next(item for item in frame["views"] if item["id"]==name)
            frame["guides"]=1<=i<=len(levels)
            if frame["guides"]:
                frame["guide_labels"]=[m.label for m in steps[i].marks]
            construction=[]
            if frame["guides"]:
                step=steps[i]
                construction=[{"role":"construction","closed":False,
                               "points":[view.project(p) for p in stroke.points]} for stroke in step.strokes]
                if name!="top":
                    z=levels[i-1][0]
                    extent=sphere.radius*1.1
                    center=np.array([*sphere.center[:2],z])
                    construction.append({"role":"construction","closed":False,"points":[
                        view.project(point3(center+sign*extent*u)) for sign in (-1,1)]})
            curves_here=visible if i==len(frames)-1 else bare if i==len(frames)-2 else []
            drawing["strokes"]=sorted(body,key=lambda s:not s["hidden"])+[
                s for s in drawing["strokes"] if s["role"]=="center"]+construction+sorted(curves_here,key=lambda s:not s["hidden"])
        # A finished educational drawing retains the construction of every level.
        for frame in frames[-2:]:
            drawing=next(v for v in frame["views"] if v["id"]==name)
            drawing["strokes"].extend(s for earlier in frames[1:1+len(levels)]
                for v in earlier["views"] if v["id"]==name
                for s in v["strokes"] if s["role"]=="construction")
            frame["guides"]=True
    frames=horizontal_plane_lesson(frames,levels,problem)
    return {
        "outputs":{"curve_count":{"kind":"count","exact":sum(len(c.points)>1 for c in curves)},
                   "closed_count":{"kind":"count","exact":sum(c.closed for c in curves)},
                   "isolated_count":{"kind":"count","exact":sum(len(c.points)==1 for c in curves)}},
        "checks":verify_sphere_scene(sphere,cylinder,curves,frames,task.include_caps),
        "scene":{"scheme":task.scheme,"unit":"mm","initial_step":0,"preferred_views":task.views,
                 "task":task.model_dump(),"result":{"kind":"surface-intersection","points":[],
                     "curves":[{"closed":c.closed,"points":[point3(p) for p in c.points]} for c in curves],
                     "levels_mm":[z for z,_ in levels]},"steps":frames},
    }
