"""Expand a computed horizontal-plane section into visible ruler/compass operations."""
from copy import deepcopy
from math import cos, sin, sqrt, tau

import numpy as np

from .geometry import FRONT, TOP, RIGHT, Point2
from .surface_intersection import point3


def annotation(label, at):
    return {"label":label,"at":at,"role":"annotation"}


def horizontal_plane_lesson(frames, levels, problem):
    sphere,cylinder=problem.sphere,problem.cylinder
    # This graphical construction uses the circular frontal view of the cylinder.
    # Other axis orientations keep their existing, mathematically computed lesson.
    if abs(cylinder.axis[1])<1-1e-10 or not levels:
        return frames
    if problem.include_caps and any(abs(end[1]-sphere.center[1])<=sphere.radius
            for end in (cylinder.base,cylinder.base+cylinder.axis*cylinder.height)):
        # End-disk intersections need an additional construction, not the
        # lateral-generators-only explanation below.
        return frames
    result=[deepcopy(frames[0])]
    intro=deepcopy(frames[0])
    intro.update(title="Виберіть площини особливого положення μᵢ ∥ Π₁",
        explanation="Позначимо сферу α, циліндр β, шукану лінію l = α ∩ β. "
        "Проводимо горизонтальні площини рівня μᵢ, паралельні Π₁. На Π₂ кожна така площина "
        "видима ребром — горизонтальною прямою. Вона перетинає сферу по колу aᵢ, "
        "а бічну поверхню горизонтального циліндра — по двох твірних bᵢ та b′ᵢ. "
        "Перетини цих ліній на Π₁ дають точки l. Крайні рівні вибрано на межах кривої, "
        "проміжні — між ними для її уточнення; це допоміжний вибір, не додаткові розміри з умови.",
        guides=False,stage={"id":"method","operation":"choose_planes","depends_on":[]})
    intro["paper"]={"tools":"Лінійка, косинець","instructions":[intro["explanation"]]}
    result.append(intro)
    all_annotations=[]
    for i,(z,points) in enumerate(levels,1):
        sub=str(i).translate(str.maketrans("0123456789","₀₁₂₃₄₅₆₇₈₉"))
        mu,a,b=f"μ{sub}",f"a{sub}",f"b{sub}"
        source=frames[i]
        prior={m["label"] for m in frames[i-1]["views"][0]["marks"]}
        current=[m["label"] for m in source["views"][0]["marks"] if m["label"] not in prior and m["role"]=="result"]
        radius=sqrt(max(0.,sphere.radius**2-(z-sphere.center[2])**2))
        offset=sqrt(max(0.,cylinder.radius**2-(z-cylinder.base[2])**2))
        center=np.array([*sphere.center[:2],z])
        ring=[point3(center+radius*np.array([cos(t),sin(t),0])) for t in np.linspace(0,tau,145)]
        traces=[path for path in problem.level_cylinder(z)
                if abs(path[-1][1]-path[0][1])>1e-8]
        plane_at=Point2(-sphere.center[0]-sphere.radius*1.18,-z)
        all_annotations.append(annotation(mu,plane_at))
        instructions=[
            (f"Проведіть {mu} — горизонтальну січну площину",
             f"На Π₂ від рівня O₂ відкладіть {abs(z-sphere.center[2]):.4g} мм "
             f"{'вгору' if z>sphere.center[2] else 'вниз' if z<sphere.center[2] else '(через центр)'}. "
             f"Косинцем проведіть тонку горизонталь через обидва контури та підпишіть {mu}. "
             "Це проєкція допоміжної площини, а не готова лінія перетину.",
             "Косинець, лінійка","plane"),
            (f"Побудуйте коло {a} = α ∩ {mu}",
             f"На Π₂ знайдіть, де {mu} перетинає велике коло сфери. Візьміть циркулем "
             "відстань від вертикальної осі сфери до одного з цих перетинів — половину хорди. "
             f"Не змінюючи розхилу, поставте ніжку в O₁ на Π₁ та проведіть тонке коло {a}. "
             f"Контрольний радіус: {radius:.4g} мм. "
             + ("При нульовому радіусі замість кола позначте його центр." if radius<1e-7 else ""),
             "Циркуль, лінійка","sphere_section"),
            (f"Побудуйте твірні {b}, b′{sub} = β ∩ {mu}",
             f"На Π₂ знайдіть перетини {mu} з малим колом циліндра. "
             "Із кожного проведіть вертикальну лінію зв’язку до Π₁. "
             "У межах прямокутника ці лінії задають твірні, паралельні осі циліндра. "
             f"Їх відступи від осі: {offset:.4g} мм. "
             + ("Тут площина дотична: обидві твірні збігаються, тому проводимо одну."
                if offset<1e-7 else "Має бути дві різні твірні."),
             "Лінійка, косинець","cylinder_section"),
            (f"Знайдіть точки {', '.join(current)} на Π₁",
             f"Позначте лише перетини кола {a} з твірними {b} та b′{sub} "
             f"усередині довжини циліндра. Це точки {', '.join(current)}. "
             f"Кожна належить одночасно α, β і {mu}; на довільному місці кривої точки не ставимо.",
             "Олівець, лінійка","intersect"),
            (f"Перенесіть точки {', '.join(current)} на Π₂",
             f"Із кожної щойно позначеної точки Π₁ проведіть вертикаль до перетину з {mu} на Π₂. "
             "Поставте той самий номер з індексом ₂. Якщо проєкції збіглися, запишіть обидва номери через «=». "
             "Перевірка: однойменні проєкції лежать на одній вертикалі, усі нові точки Π₂ — на цій горизонталі.",
             "Косинець, лінійка","transfer"),
        ]
        for phase,(title,text,tools,operation) in enumerate(instructions,1):
            frame=deepcopy(source)
            frame.update(title=title,explanation=text,guides=phase==5,guide_labels=current,
                paper={"tools":tools,"instructions":[text]},
                stage={"id":f"mu{i}:{operation}","operation":operation,"plane_z":z,
                       "circle_radius":radius,"point_labels":current,
                       "depends_on":[result[-1].get("stage",{}).get("id","given")]})
            frame["projectors"]=[]
            for view in frame["views"]:
                name=view["id"]
                projection={"front":FRONT,"top":TOP,"right":RIGHT}[name]
                view["strokes"]=[s for s in view["strokes"] if s["role"] in ("given","center")]
                view["marks"]=[m for m in view["marks"] if m["label"] not in current or phase==5 or (phase==4 and name=="top")]
                if name!="top":
                    view["strokes"].append({"role":"construction","closed":False,
                        "points":[projection.project(point3(center+sign*sphere.radius*1.1*np.array(tuple(projection.right)))) for sign in (-1,1)],
                        "construction_id":mu})
                if name=="front":
                    view["marks"].append(annotation(mu,plane_at))
                    if phase>=2:
                        view["strokes"].append({"role":"construction","closed":False,
                            "points":[Point2(-center[0],-z),Point2(-center[0]+radius,-z)],
                            "construction_id":f"radius:{a}"})
                if phase>=2 and name=="top":
                    view["strokes"].append({"role":"construction","closed":True,
                        "points":[projection.project(p) for p in ring],"construction_id":a})
                    view["marks"].append(annotation(a,Point2(-center[0]+radius,center[1])))
                if phase>=3:
                    view["strokes"].extend({"role":"construction","closed":False,
                        "points":[projection.project(point3(p)) for p in path],"construction_id":f"{b}:{j}"}
                        for j,path in enumerate(traces))
                    if name=="top":
                        for j,x in enumerate(sorted({float(cylinder.base[0]-offset),float(cylinder.base[0]+offset)})):
                            near=min(float(cylinder.base[1]),float(cylinder.base[1]+cylinder.axis[1]*cylinder.height))
                            view["marks"].append(annotation(b if j==0 else f"b′{sub}",Point2(-x,near)))
                            frame["projectors"].append({"from_view":"front","to_view":"top",
                                "start":Point2(-x,-z),"end":Point2(-x,near)})
            result.append(frame)
    # Preserve any additional mathematically computed junction step.
    result.extend(deepcopy(frames[1+len(levels):-2]))
    for frame in deepcopy(frames[-2:]):
        frame["explanation"]="l = α ∩ β проходить через отримані точки всіх площин μᵢ. "+frame["explanation"]
        for view in frame["views"]:
            if view["id"]=="front":
                view["marks"].extend(deepcopy(all_annotations))
            curve=next((s for s in view["strokes"] if s["role"]=="result" and len(s["points"])>2),None)
            if curve:
                view["marks"].append(annotation("l",curve["points"][len(curve["points"])//3]))
        result.append(frame)
    return result
