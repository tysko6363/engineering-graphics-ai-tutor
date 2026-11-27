"""Bounded, typed hierarchical planning. Methods describe relations, not exercise templates."""
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field

from .construction import Contract, Node, Plan, Constraint, OPS, ID, ConstructionError, run


class Goal(Contract):
    id: str
    relation: Annotated[str, Field(min_length=1, max_length=40)]
    args: Annotated[list[str], Field(min_length=1, max_length=3)]


class Problem(Contract):
    scheme: Literal["first-angle", "third-angle"] = "first-angle"
    givens: Annotated[list[Node], Field(min_length=1, max_length=24)]
    goals: Annotated[list[Goal], Field(min_length=1, max_length=12)]
    constraints: Annotated[list[Constraint], Field(max_length=24)] = Field(default_factory=list)


class PlanningError(ConstructionError):
    def __init__(self, message, status="unsupported"):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Call:
    relation: str
    args: tuple


@dataclass(frozen=True)
class Method:
    relation: str
    types: tuple[str, ...]
    operation: str | None = None
    expansion: Call | None = None
    # Exact preconditions on the operands, (constraint kind, operand index, operand index). A fallback that is
    # right only in a special case (distance of parallel lines from a point) carries it, so backtracking can
    # never pick it for the general case and return a wrong value.
    requires: tuple[tuple[str, int, int], ...] = ()
    label: str = ""
    # Said instead of the raw error when a plan with this method fails: the only way it can fail.
    refusal: str = ""


# A relation can have multiple typed methods. Recursive expansions use the same
# resolver as user goals; geometry is always executed by construction.run.
METHODS = [
    Method("intersection", OPS[op][0], op) for op in
    ("line_plane", "line_line", "plane_plane", "sphere_plane", "sphere_sphere",
     "line_sphere", "line_circle", "circle_circle")
] + [Method(relation, OPS[op][0], op) for relation, op in (
    ("projection", "foot_plane"), ("projection", "foot_line"),
    ("nearest", "foot_plane"), ("nearest", "foot_line"),
    ("distance", "distance"), ("midpoint", "midpoint"),
    ("center", "circle_center"), ("center", "sphere_center"),
    ("radius", "circle_radius"), ("radius", "sphere_radius"),
    ("true_length", "segment_length"),
    ("through", "line"), ("through", "circumcircle"),
    ("angle", "angle"), ("angle", "line_plane_angle"), ("angle", "line_line_angle"), ("angle", "plane_plane_angle"),
    ("point_on", "line_point"), ("shift", "translate"), ("reflection", "reflect_plane"),
    ("common_perpendicular", "common_perpendicular"), ("common_perpendicular", "plane_perpendicular"),
    ("join", "segment"), ("direction", "vector_between"), ("direction", "line_direction"),
    ("normal", "plane_normal_vector"),
    ("parallel", "parallel_line"), ("first", "first_point"), ("second", "second_point"),
)] + [Method("distance", ("point", target), expansion=Call("distance", (0, Call("projection", (0, 1)))))
     for target in ("plane", "line")] + [
    Method("center", ("sphere","plane"), expansion=Call("center",(Call("intersection",(0,1)),))),
    Method("radius", ("sphere","plane"), expansion=Call("radius",(Call("intersection",(0,1)),))),
    Method("distance", ("point","plane","plane"),
           expansion=Call("distance",(0,Call("intersection",(1,2))))),
] + [
    Method("chord_length", (kind,"line"),
           expansion=Call("distance",(Call("first",(Call("intersection",(0,1)),)),
                                      Call("second",(Call("intersection",(0,1)),)))))
    for kind in ("sphere","circle")
]+ [Method("distance", (kind, kind),
           expansion=Call("true_length",(Call("common_perpendicular",(0,1)),)))
     for kind in ("line", "plane")
] + [Method("section_chord_length", ("sphere","plane","line"),
           expansion=Call("chord_length",(Call("intersection",(0,1)),2)))] + [
    # Fallbacks come last: the general method is always tried first. Distance of parallel lines: the common
    # perpendicular is not unique there.
    Method("distance", ("line", "line"), expansion=Call("distance", (Call("point_on", (0,)), 1)),
           requires=(("parallel", 0, 1),), label="від точки однієї паралельної прямої до другої"),
    Method("distance", ("line", "plane"), expansion=Call("distance", (Call("point_on", (0,)), 1)),
           requires=(("parallel", 0, 1),), label="від точки прямої, паралельної площині",
           refusal="Пряма {0} не паралельна площині {1}: вона її перетинає, тож відстань між ними нульова. "
                   "Спільну точку дає мета intersection({0}, {1})."),
    # Projection of a line: the feet of two of its points. They coincide only for a line across the plane.
    Method("projection", ("line", "plane"),
           expansion=Call("through", (Call("projection", (Call("point_on", (0,)), 1)),
                                      Call("projection", (Call("shift", (Call("point_on", (0,)),
                                                                         Call("direction", (0,)))), 1)))),
           label="через основи перпендикулярів із двох точок прямої",
           refusal="Пряма {0} перпендикулярна до площини {1}: її проєкція вироджується в точку. Цю точку дає "
                   "мета intersection({0}, {1})."),
]

COMMUTATIVE = {"intersection", "distance", "midpoint", "angle", "center", "radius", "chord_length"}
GIVEN_OPS = {"point", "vector", "length", "line", "plane", "plane_normal", "circle", "sphere", "segment"}


def capabilities():
    result_types={"projection":"point","nearest":"point","distance":"length","midpoint":"point",
                  "center":"point","radius":"length","true_length":"length","through":"geometry",
                  "angle":"angle","reflection":"point","join":"segment","direction":"vector",
                  "normal":"vector","parallel":"line","first":"point","second":"point",
                  "intersection":"geometry","point_on":"point","shift":"point","common_perpendicular":"segment","chord_length":"length","section_chord_length":"length"}
    return [{"relation":m.relation,"args":m.types,
             "returns":OPS[m.operation][1] if m.operation else result_types[m.relation],
             "method":m.operation or "composed"} for m in METHODS]


REASONS={
    "intersection":"Побудувати спільний геометричний об’єкт заданих об’єктів.",
    "projection":"Опустити перпендикуляр і знайти його основу.",
    "nearest":"Знайти найближчу точку як основу перпендикуляра.",
    "distance":"Виміряти натуральну довжину між отриманими точками.",
    "center":"Визначити центр побудованого кола або заданої сфери.",
    "radius":"Визначити натуральний радіус побудованого перерізу або тіла.",
    "chord_length":"Знайти дві точки перетину й виміряти хорду між ними.",
    "section_chord_length":"Спочатку побудувати переріз, потім його хорду заданою прямою.",
    "true_length":"Обчислити натуральну довжину заданого відрізка.",
    "first":"Взяти першу точку впорядкованого точного перетину.",
    "second":"Взяти другу точку впорядкованого точного перетину; при дотику її немає.",
    "direction":"Отримати напрям із заданої прямої або двох точок.",
    "normal":"Отримати нормальний напрям заданої площини.",
    "join":"Сполучити дві знайдені точки відрізком.",
    "common_perpendicular":"Побудувати відрізок, перпендикулярний до обох об’єктів; його довжина — відстань між ними.",
    "angle":"Виміряти кут на натуральному вигляді: між напрямами, між прямими чи площинами (гострий) або між прямою та її проєкцією на площину.",
    "point_on":"Взяти точку, через яку задано пряму.",
    "shift":"Відкласти від точки заданий напрям.",
}
MAX_PLANS = 16


def synthesize(problem: Problem, choice=None, points=None, refusals=None):
    """The graph for one choice of methods. `choice` maps (relation, operands) to the index of the method to
    use there (0 by default); `points` collects how many methods each such place has, for `solve`."""
    choice = choice or {}
    points = {} if points is None else points
    refusals = [] if refusals is None else refusals
    nodes = {n.id:n for n in problem.givens}
    goals = {g.id:g for g in problem.goals}
    names = [n.id for n in problem.givens] + [g.id for g in problem.goals]
    if len(set(names)) != len(names) or not all(ID.fullmatch(n) for n in names):
        raise PlanningError("Імена об’єктів і цілей мають бути різними коректними ідентифікаторами.", "invalid")
    if any(n.op not in GIVEN_OPS for n in nodes.values()):
        raise PlanningError("У givens задавайте об’єкти; шукані перетини та виміри перенесіть до goals.", "invalid")
    types, active, trace, memo, guards = {}, set(), [], {}, []
    generated = []
    reserved=set(names)

    def fresh(kind):
        prefix={"point":"H","line":"l","circle":"c","length":"d","vector":"v","points":"X"}.get(kind,"G")
        name=prefix
        i=1
        while name in reserved:
            name=f"{prefix}{i}"
            i+=1
        reserved.add(name)
        return name

    def resolve(name):
        if name in types: return types[name]
        if name in active: raise PlanningError("Циклічна залежність вихідних об’єктів або цілей.", "invalid")
        if name not in nodes and name not in goals:
            raise PlanningError(f"Не задано об’єкт {name}. Потрібні його вихідні дані.", "clarify")
        active.add(name)
        if name in nodes:
            node=nodes[name]
            operand_types=tuple(resolve(arg) for arg in node.args)
            if node.op in ("point","vector","length"):
                if node.args: raise PlanningError("Числовий літерал не має залежностей.", "invalid")
                kind=node.op
            else:
                expected,kind,_,_=OPS[node.op]
                if expected!=operand_types: raise PlanningError(f"Несумісні типи для {name}.", "invalid")
            types[name]=kind
        else:
            goal=goals[name]
            derive(goal.relation,tuple(goal.args),name)
        active.remove(name)
        return types[name]

    def derive(relation, args, target=None, depth=0):
        if depth>8: raise PlanningError("Досягнуто межі глибини планування.")
        argtypes=tuple(resolve(arg) for arg in args)
        key=(relation,args)
        if target is None and key in memo: return memo[key]
        variants=[(args,argtypes)]
        if relation in COMMUTATIVE and len(args)==2 and argtypes[0]!=argtypes[1]:
            variants.append((args[::-1],argtypes[::-1]))
        candidates=[(m,a) for a,t in variants for m in METHODS if m.relation==relation and m.types==t]
        if not candidates:
            raise PlanningError(f"Немає методу {relation} для ({', '.join(argtypes)}). Необхідна операція ще не підтримується.")
        if len(candidates)>1:
            points.setdefault(key,len(candidates))
        method,ordered=candidates[choice.get(key,0)]
        if method.refusal:
            refusals.append(method.refusal.format(*ordered))
        for kind,i,j in method.requires:
            guards.append(Constraint(kind=kind,args=[ordered[i],ordered[j]]))
        if method.expansion:
            def expand(call, output=None):
                refs=tuple(ordered[x] if isinstance(x,int) else expand(x) for x in call.args)
                return derive(call.relation,refs,output,depth+1)
            result=expand(method.expansion,target)
        else:
            result=target or fresh(OPS[method.operation][1])
            generated.append(Node(id=result,op=method.operation,args=list(ordered),values=[]))
            types[result]=OPS[method.operation][1]
            if len(nodes)+len(generated)>48: raise PlanningError("План перевищує 48 операцій.")
        memo[key]=result
        trace.append({"goal":target or result,"output":result,"output_type":types[result],
                      "relation":relation,"args":list(args),
                      "method":method.operation or (f"складений метод: {method.label}" if method.label else "складений метод"),
                      **({"requires":[f"{k}({ordered[i]}, {ordered[j]})" for k,i,j in method.requires]} if method.requires else {}),
                      "reason":REASONS.get(relation,"Застосувати типізоване геометричне відношення.")})
        return result

    for name in nodes: resolve(name)
    for name in goals: resolve(name)
    graph=Plan(scheme=problem.scheme,nodes=[*nodes.values(),*generated],
               outputs=list(goals),constraints=[*problem.constraints,*guards])
    return graph,trace


def choices(points):
    """Every combination of method indices at the known choice places, in order: the first methods first."""
    combos=[{}]
    for key,count in points.items():
        combos=[{**c,key:i} for c in combos for i in range(count)]
    return combos


def search(problem: Problem):
    """Typed planning with backtracking: when a plan fails on the exact geometry (a guard does not hold, the
    common perpendicular of parallel lines is not unique), the next combination of methods is tried. New choice
    places found on the way are explored too; at most MAX_PLANS graphs are run.

    Returns the chosen graph, its trace and result, and what was rejected. When every plan fails the result is
    None, the graph is the first (general) one and `error` names the reason of each method."""
    points,tried,failures={}, [], []
    queue=[{}]
    first=None
    # A place left out of a choice takes its first method: the canonical form spells every known place out.
    canonical=lambda choice:{key:choice.get(key,0) for key in points}
    while queue and len(tried)<MAX_PLANS:
        choice=queue.pop(0)
        if canonical(choice) in tried:
            continue
        refusals=[]
        try:
            graph,trace=synthesize(problem,choice,points,refusals)
            tried.append(canonical(choice))
            first=first or (graph,trace)
            result=run(graph)
        except PlanningError as error:
            if error.status!="unsupported" or not points:
                raise
            # Marked as tried even though no graph came out, or the same choice would be queued again.
            tried.append(canonical(choice))
            failures.append(str(error))
        except ConstructionError as error:
            failures.append(refusals[-1] if refusals else str(error))
        else:
            tracking={"plans_tried":len(tried),"rejected":failures}
            result["scene"]["planning"]={"method":"typed-hierarchical","trace":trace,"backtracking":tracking}
            return {"plan":graph,"trace":trace,"result":result,"backtracking":tracking,"error":None}
        queue+= [c for c in choices(points) if c not in tried and c not in queue]
    unique=list(dict.fromkeys(failures))
    # Every method failed: each reason is named, the first one (the general method's) first.
    error=unique[0] if len(unique)==1 else "Жоден спосіб не підійшов. " + " ".join(
        f"Спосіб {i+1}: {text}" for i,text in enumerate(unique))
    if first is None:
        raise PlanningError(error)
    return {"plan":first[0],"trace":first[1],"result":None,
            "backtracking":{"plans_tried":len(tried),"rejected":failures},"error":error}


def solve(problem: Problem):
    found=search(problem)
    if found["result"] is None:
        raise ConstructionError(found["error"])
    return {"plan":found["plan"].model_dump(),"trace":found["trace"],"result":found["result"]}
