"""A bounded, typed construction DAG. No expressions or code from a planner are evaluated."""
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict
from sympy import ImmutableMatrix, Rational, sqrt, simplify

from .geometry import Point3
from .geometry_tasks import Mark, Step, Stroke, drawing_steps
from .exact_curves import OPS as CURVE_OPS, on_circle, verify
from .geometry import FRONT, TOP, RIGHT
from .round_solids import RoundBody, outline

Op = Literal["point", "vector", "line", "plane", "plane_normal", "line_plane", "line_line",
             "plane_plane", "midpoint", "foot_plane", "foot_line", "segment", "distance", "translate",
             "length", "parallel_line", "vector_between", "cross", "unit_vector", "vector_length",
             "sphere", "circle", "circumcircle", "sphere_plane", "sphere_sphere", "circle_center",
             "circle_radius", "line_sphere", "line_circle", "circle_circle", "first_point", "second_point",
             "angle", "reflect_plane", "sphere_center", "sphere_radius", "segment_length",
             "line_direction", "plane_normal_vector", "common_perpendicular", "plane_perpendicular",
             "line_plane_angle", "line_line_angle", "plane_plane_angle", "line_point"]
ID = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,23}")
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|[0-9]+/[1-9][0-9]*)")


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Node(Contract):
    id: str
    op: Op
    args: list[str]
    values: list[str]


class Constraint(Contract):
    kind: Literal["on", "perpendicular", "equal", "parallel"]
    args: list[str]


class Plan(Contract):
    scheme: Literal["first-angle", "third-angle"]
    nodes: list[Node]
    outputs: list[str]
    constraints: list[Constraint]


class ConstructionError(ValueError):
    pass


@dataclass(frozen=True)
class Object:
    kind: str
    value: object


def require(condition, message):
    if not condition:
        raise ConstructionError(message)


def nonzero(v):
    return any(simplify(part) != 0 for part in v)


def axis(origin, direction):
    require(nonzero(direction), "Нульовий напрям. Перевірте задані точки або нормаль.")
    return origin, direction


def line_plane(line, plane):
    p, d = line
    q, n = plane
    denominator = simplify(n.dot(d))
    require(denominator != 0, "Пряма лежить у площині або паралельна їй. Єдиної точки перетину немає.")
    hit = p + d * (n.dot(q - p) / denominator)
    require(simplify(n.dot(hit - q)) == 0 and not nonzero((hit - p).cross(d)), "Порушено належність точки перетину.")
    return hit


def line_line(first, second):
    p, d = first
    q, e = second
    n = d.cross(e)
    require(nonzero(n), "Прямі паралельні або збігаються.")
    require(simplify((q - p).dot(n)) == 0, "Прямі мимобіжні.")
    hit = p + d * ((q - p).cross(e).dot(n) / n.dot(n))
    require(not nonzero((hit - p).cross(d)) and not nonzero((hit - q).cross(e)),
            "Порушено належність точки двом прямим.")
    return hit


def plane_plane(first, second):
    p, n = first
    q, m = second
    d = n.cross(m)
    require(nonzero(d), "Площини паралельні або збігаються.")
    x = (m.cross(d) * n.dot(p) + d.cross(n) * m.dot(q)) / d.dot(d)
    require(all(simplify(v)==0 for v in (n.dot(x-p), m.dot(x-q), n.dot(d), m.dot(d))),
            "Порушено належність прямої двом площинам.")
    return x, d


def foot(point, target, plane):
    p, d = target
    part = d * ((point - p).dot(d) / d.dot(d))
    result = point - part if plane else p + part
    if plane:
        valid = simplify(d.dot(result - p)) == 0 and not nonzero((point - result).cross(d))
    else:
        valid = not nonzero((result - p).cross(d)) and simplify((point - result).dot(d)) == 0
    require(valid, "Не пройдено перевірку перпендикуляра.")
    return result


# Operand types, output type, exact function, and a trusted teaching instruction.
OPS = {
    "line": (("point", "point"), "line", lambda a,b: axis(a, b-a), "Лінійкою проведіть пряму через дві точки."),
    "plane": (("point", "point", "point"), "plane", lambda a,b,c: axis(a, (b-a).cross(c-a)), "Три неколінеарні точки визначають площину. Сполучіть їх попарно."),
    "plane_normal": (("point", "vector"), "plane", axis, "Площина проходить через задану точку перпендикулярно до нормалі."),
    "line_plane": (("line", "plane"), "point", line_plane, "Знайдіть спільну точку прямої та площини. Підставте параметричне рівняння прямої в рівняння площини."),
    "line_line": (("line", "line"), "point", line_line, "Знайдіть точку, що належить обом прямим, і перенесіть її між виглядами косинцем."),
    "plane_plane": (("plane", "plane"), "line", plane_plane, "Візьміть дві різні спільні точки площин. Пряма через них є лінією перетину."),
    "midpoint": (("point", "point"), "point", lambda a,b: (a+b)/2, "Відкладіть половину довжини між заданими кінцями. Відношення 1:1 зберігається у кожному вигляді, де кінці різні."),
    "foot_plane": (("point", "plane"), "point", lambda p,t: foot(p,t,True), "Від точки проведіть пряму в напрямку нормалі. Її перетин із площиною є основою перпендикуляра."),
    "foot_line": (("point", "line"), "point", lambda p,t: foot(p,t,False), "Знайдіть на прямій точку, від якої відрізок до заданої точки перпендикулярний до прямої."),
    "segment": (("point", "point"), "segment", lambda a,b: (a,b), "Сполучіть однойменні проєкції двох кінців лінійкою."),
    "distance": (("point", "point"), "length", lambda a,b: sqrt((a-b).dot(a-b)), "Обчисліть натуральну величину за трьома різницями координат. Довжина на одному вигляді може бути меншою."),
    "translate": (("point", "vector"), "point", lambda p,v: p+v, "Від заданої точки відкладіть компоненти вектора по відповідних осях."),
}
OPS.update(CURVE_OPS)


def catalog():
    return {name: {"args": args, "returns": result, "description": instruction}
            for name, (args, result, _, instruction) in OPS.items()}


def check_constraint(constraint, objects):
    require(all(name in objects for name in constraint.args), "Невідомий об’єкт обмеження.")
    values = [objects[name] for name in constraint.args]
    require(len(values) == 2, "Обмеження потребує двох аргументів.")
    a, b = values
    if constraint.kind == "equal":
        return a.kind == b.kind and a.value == b.value
    if constraint.kind == "on":
        require(a.kind == "point" and b.kind in ("line", "plane","sphere","circle"), "Належність потребує точки та прямої, площини, сфери або кола.")
        if b.kind=="circle":
            return on_circle(a.value,b.value)
        if b.kind=="sphere":
            center,radius=b.value
            return simplify((a.value-center).dot(a.value-center)-radius**2)==0
        p, d = b.value
        return simplify((a.value - p).dot(d)) == 0 if b.kind == "plane" else not nonzero((a.value - p).cross(d))
    if constraint.kind == "parallel":
        # Directions are parallel when their cross product vanishes; a line is parallel to a plane when its
        # direction is across the normal. Coinciding objects count as parallel: the distance is then zero.
        def bearing(obj):
            p, q = obj.value if obj.kind in ("line", "plane", "segment") else (None, obj.value)
            return q - p if obj.kind == "segment" else q
        require({a.kind, b.kind} <= {"vector", "line", "segment", "plane"},
                "Паралельність потребує прямих, площин або напрямів.")
        u, v = bearing(a), bearing(b)
        if (a.kind == "plane") != (b.kind == "plane"):
            return nonzero(u) and nonzero(v) and simplify(u.dot(v)) == 0
        return nonzero(u) and nonzero(v) and not nonzero(u.cross(v))
    require(a.kind in ("vector", "line", "segment") and b.kind in ("vector", "line", "segment"),
            "Перпендикулярність потребує двох напрямів.")
    def direction(obj):
        if obj.kind == "vector":
            return obj.value
        p, q = obj.value
        return q-p if obj.kind == "segment" else q
    u, v = direction(a), direction(b)
    return nonzero(u) and nonzero(v) and simplify(u.dot(v)) == 0


def as_point(vector):
    values = np.asarray(list(vector), dtype=np.float64)
    require(np.isfinite(values).all() and np.abs(values).max() <= 1e8, "Координати виходять за межі креслення.")
    return Point3(*map(float, values))


def serialize(obj):
    if obj.kind in ("length","angle"):
        return str(obj.value)
    if obj.kind in ("point", "vector"):
        return list(map(str, obj.value))
    if obj.kind=="sphere":
        center,radius=obj.value
        return {"center":list(map(str,center)),"radius":str(radius)}
    if obj.kind=="circle":
        center,normal,radius=obj.value
        return {"center":list(map(str,center)),"normal":list(map(str,normal)),"radius":str(radius),
                "degenerate":radius==0}
    return [list(map(str, v)) for v in obj.value]


def bound_exact(kind, value):
    def scalars(v):
        if isinstance(v,(tuple,list,ImmutableMatrix)):
            for part in v:
                yield from scalars(part)
        else:
            yield v
    for v in scalars(value):
        require(v.is_real is True and v.is_finite is True and v.count_ops()<=512,
                "Точний результат не є скінченним дійсним числом або перевищує межу складності.")
        require(all(max(abs(r.p).bit_length(),r.q.bit_length())<=4096 for r in v.atoms(Rational)),
                "Точний результат перевищує обчислювальну межу графа.")


def run(plan: Plan):
    require(1 <= len(plan.nodes) <= 48 and 1 <= len(plan.outputs) <= 16 and len(plan.constraints) <= 24,
            "План має містити до 48 операцій, до 16 результатів і до 24 обмежень.")
    nodes = {node.id: node for node in plan.nodes}
    require(len(nodes) == len(plan.nodes) and all(ID.fullmatch(name) for name in nodes), "Некоректні або повторні імена вузлів.")
    require(all(name in nodes for name in plan.outputs), "Невідомий вихід плану.")
    objects, active, steps = {}, set(), []
    sphere_drawings=[]

    def visit(name):
        if name in objects:
            return objects[name]
        require(name in nodes, f"Відсутня залежність {name}.")
        require(name not in active, "Циклічна залежність у плані.")
        active.add(name)
        node = nodes[name]
        require(len(node.args) <= 3 and len(node.values) <= 3, "Забагато операндів.")
        require(all(ID.fullmatch(ref) for ref in node.args), "Некоректне посилання на вузол.")
        args = [visit(ref) for ref in node.args]
        if node.op in ("point", "vector","length"):
            size=1 if node.op=="length" else 3
            require(not args and len(node.values) == size and all(len(v) <= 24 and NUMBER.fullmatch(v) for v in node.values),
                    f"Задайте {size} десяткових чисел або звичайних дробів.")
            values=[Rational(v) for v in node.values]
            require(all(abs(v) <= 100000 for v in values), "Задані компоненти виходять за допустимий діапазон.")
            value=values[0] if node.op=="length" else ImmutableMatrix(values)
            require(node.op!="length" or value>=0,"Довжина не може бути від’ємною.")
            kind = node.op
            instruction = ("Задайте натуральну довжину для наступних операцій." if kind=="length" else
                           "Відкладіть задані компоненти по осях від початку координат.")
        else:
            types, kind, compute, instruction = OPS[node.op]
            require(not node.values and tuple(arg.kind for arg in args) == types, f"Несумісні аргументи операції {node.op}.")
            try:
                value = compute(*(arg.value for arg in args))
            except (ValueError,ZeroDivisionError) as error:
                raise ConstructionError(str(error)) from None
        bound_exact(kind, value)
        require(verify(node.op,[arg.value for arg in args],value),f"Не пройдено перевірку геометричних інваріантів {name}.")
        obj = Object(kind, value)
        objects[name] = obj
        active.remove(name)
        marks, strokes = (), ()
        role = "result" if name in plan.outputs else "given"
        if kind == "point":
            marks = (Mark(name, as_point(value), role),)
        elif kind=="points":
            marks=tuple(Mark(f"{name}{i}",as_point(p),role) for i,p in enumerate(value,1))
            instruction+=f" Знайдено точок: {len(value)}."
        elif kind=="sphere":
            center,radius=value
            require(radius <= 1e8,"Радіус виходить за межі креслення.")
            marks=(Mark(name,as_point(center),role),)
            sphere_drawings.append((len(steps),RoundBody("sphere",as_point(center),float(radius))))
            instruction+=f" Радіус: {radius} мм."
        elif kind=="circle":
            center,normal,radius=value
            require(radius <= 1e8,"Радіус виходить за межі креслення.")
            marks=(Mark(name,as_point(center),role),)
            if radius!=0:
                n=np.asarray(list(normal/max(abs(t) for t in normal)),dtype=float)
                n/=np.linalg.norm(n)
                seed=np.eye(3)[np.argmin(abs(n))]
                u=np.cross(n,seed);u/=np.linalg.norm(u)
                v=np.cross(n,u)
                p=np.asarray(list(center),dtype=float)
                points=tuple(Point3(*map(float,p+float(radius)*(np.cos(t)*u+np.sin(t)*v)))
                             for t in np.linspace(0,2*np.pi,145))
                strokes=(Stroke(points,role,True),)
            instruction+=f" Центр: ({', '.join(map(str,center))}); радіус {radius} мм."
            if radius==0:
                instruction+=" Переріз виродився в одну точку."
        elif kind in ("line", "segment"):
            p, q = value
            if kind == "line":
                q = args[1].value if node.op == "line" else p + q / max(abs(v) for v in q) * 20
            strokes = (Stroke((as_point(p), as_point(q)), role),)
        elif node.op == "plane":
            strokes = (Stroke(tuple(as_point(arg.value) for arg in args), "plane", True),)
        elif node.op == "plane_normal":
            p, n = value
            unit_axis = ImmutableMatrix([int(i == min(range(3), key=lambda j: abs(n[j]))) for i in range(3)])
            u = n.cross(unit_axis)
            v = n.cross(u)
            u, v = (w / max(abs(t) for t in w) * 10 for w in (u, v))
            strokes = (Stroke(tuple(as_point(p+s*u+t*v) for s,t in ((-1,-1),(1,-1),(1,1),(-1,1))), "plane", True),)
        if node.op in ("foot_line", "foot_plane"):
            strokes += (Stroke((as_point(args[0].value), as_point(value)), "construction"),)
            if node.op == "foot_line":
                strokes += (Stroke((as_point(args[1].value[0]), as_point(value)), "construction"),)
        if node.op in ("line_plane", "line_line"):
            lines = args[:1] if node.op == "line_plane" else args
            strokes += tuple(Stroke((as_point(line.value[0]), as_point(value)), "construction") for line in lines)
        if node.op=="distance":
            strokes += (Stroke(tuple(as_point(arg.value) for arg in args),role),)
            instruction += f" Вимірюваний відрізок: {node.args[0]}–{node.args[1]}."
        if node.op=="segment_length":
            # The measured segment is highlighted like a distance, so a derived perpendicular reads as the answer.
            strokes += (Stroke(tuple(as_point(end) for end in args[0].value),role),)
        if kind in ("length","angle"):
            instruction += f" Результат: {value} {'мм' if kind=='length' else 'градусів'}."
        tools = "Лінійка, креслярський косинець, твердий олівець"
        if kind in ("circle","sphere"):
            tools += ", циркуль; лекало для похилої проєкції"
        if kind=="angle":
            tools += ", транспортир на натуральному вигляді"
        paper=(instruction,)
        if node.args:
            paper+=(f"Використайте вже побудовані об’єкти: {', '.join(node.args)}.",)
        steps.append(Step(f"{name} · {node.op}", instruction, marks, strokes,tools=tools,paper=paper))
        return obj

    for name in nodes:
        visit(name)
    for constraint in plan.constraints:
        require(check_constraint(constraint, objects),
                f"{' і '.join(constraint.args)} не паралельні, тому спосіб для паралельних тут не застосовний."
                if constraint.kind == "parallel" else
                f"Обмеження {constraint.kind} не виконується для {', '.join(constraint.args)}.")
    frames=drawing_steps(steps,plan.scheme)
    for index,body in sphere_drawings:
        for frame in frames[index:]:
            for view in frame["views"]:
                path=outline(body,{"front":FRONT,"top":TOP,"right":RIGHT}[view["id"]])
                view["strokes"].insert(0,{"role":"given","closed":True,
                                         "points":[{"front":FRONT,"top":TOP,"right":RIGHT}[view["id"]].project(p) for p in path.points]})
    for frame,name in zip(frames,objects):
        frame["operation"]={"id":name,"op":nodes[name].op,"depends_on":nodes[name].args}
    return {
        "outputs": {name: {"kind": objects[name].kind, "exact": serialize(objects[name])} for name in plan.outputs},
        "checks": [constraint.model_dump() for constraint in plan.constraints],
        "order": list(objects),
        "scene": {"scheme": plan.scheme, "unit": "mm", "task": {"kind": "construction"},
                  "result": {"kind": "construction", "points": []}, "steps": frames},
    }
