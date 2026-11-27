"""Deterministic review of a user's correction.

A correction is applied only when the verified construction still holds. A claim about a
result is checked against the exact computed value and refuted with that value when it is
wrong. No AI model decides whether a correction is correct, and a refused correction never
produces a drawing.
"""
from copy import deepcopy
from math import isfinite
from typing import Annotated, Any, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from sympy import Float, Rational, simplify, sympify

from .construction import NUMBER, OPS, Constraint, ConstructionError, Plan, run

REJECTED = (ValueError, TypeError, ArithmeticError, HTTPException)

LITERALS = {"point": 3, "vector": 3, "length": 1}
COMPARABLE = {"length", "angle", "point", "vector", "count"}
MAX_CORRECTIONS = 8
TOLERANCE = 1e-7


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SetNode(Strict):
    kind: Literal["set_node"]
    target: Annotated[str, Field(min_length=1, max_length=24,
                                 description="Id of a given literal node (point, vector or length) in the graph.")]
    values: Annotated[list[Annotated[str, Field(min_length=1, max_length=24)]], Field(min_length=1, max_length=3)]
    note: Annotated[str, Field(max_length=500)] = ""


class SetField(Strict):
    kind: Literal["set_field"]
    path: Annotated[str, Field(min_length=1, max_length=120,
                               description="Dotted path to an existing scalar in the solver spec, e.g. cylinder.start.x")]
    value: Any = Field(description="Replacement value in mm. Must already exist in the spec; new fields are rejected.")
    note: Annotated[str, Field(max_length=500)] = ""


class AssertValue(Strict):
    kind: Literal["assert_value"]
    target: Annotated[str, Field(min_length=1, max_length=24,
                                 description="Graph node id or solver output name the user makes a claim about.")]
    value: Any = Field(description="Value the user believes is correct: one number, or three for a point or vector.")
    note: Annotated[str, Field(max_length=500)] = ""


class AssertRelation(Strict):
    kind: Literal["assert_relation"]
    relation: Literal["on", "perpendicular", "equal"]
    args: Annotated[list[Annotated[str, Field(min_length=1, max_length=24)]], Field(min_length=2, max_length=2)]
    note: Annotated[str, Field(max_length=500)] = ""


Correction = Annotated[SetNode | SetField | AssertValue | AssertRelation, Field(discriminator="kind")]
Corrections = Annotated[list[Correction], Field(min_length=1, max_length=MAX_CORRECTIONS)]
CORRECTIONS = TypeAdapter(Corrections)


class Entry(Strict):
    index: int
    kind: str
    subject: str
    status: Literal["accepted", "refuted", "clarify", "unsupported"]
    reason: str
    claimed: Any = None
    actual: Any = None
    match: Literal["exact", "approximate", "mismatch"] | None = None
    teaching: str = ""


class Change(Strict):
    name: str
    kind: str
    before: Any
    after: Any


class Review(Strict):
    status: Literal["applied", "confirmed", "refuted", "clarify", "unsupported"]
    message: str
    entries: list[Entry]
    changes: list[Change] = Field(default_factory=list)
    recomputed: bool = False


# A refusal outranks a request for data: the student must learn that the claim was wrong.
RANK = {"refuted": 3, "unsupported": 2, "clarify": 1, "accepted": 0}
SUMMARY = {
    "applied": "Правку прийнято, побудову перераховано.",
    "confirmed": "Твердження узгоджується з перевіреною побудовою. Змінювати нічого не потрібно.",
    "refuted": "Правку відхилено: вона суперечить перевіреній геометрії.",
    "clarify": "Правку не застосовано: бракує даних або об'єкт названо неоднозначно.",
    "unsupported": "Правку не застосовано: така зміна поки не підтримується.",
}


def claimed_number(value):
    """Exact rational for a written number, inexact Float for a decimal measurement."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, str):
        text = value.strip()
        return Rational(text) if len(text) <= 24 and NUMBER.fullmatch(text) else None
    if isinstance(value, int):
        return Rational(value) if abs(value) <= 10**9 else None
    return Float(value) if isfinite(value) and abs(value) <= 1e9 else None


def claimed_numbers(value):
    items = value if isinstance(value, list) else [value]
    parsed = [claimed_number(item) for item in items]
    return None if not parsed or len(parsed) > 3 or any(p is None for p in parsed) else parsed


def compare(actual, claim):
    """Exact first, then a declared tolerance, so 2*sqrt(2) and 2.8284271 do not read as a contradiction."""
    # actual comes from this engine's own serializer, never from a prompt: the claim is already
    # restricted to the NUMBER grammar before it reaches here.
    exact = [sympify(a) if isinstance(a, str) else a for a in actual]
    if len(exact) != len(claim):
        return "mismatch"
    if all(simplify(a - c) == 0 for a, c in zip(exact, claim)):
        return "exact"
    try:
        gaps = [abs(float(a) - float(c)) for a, c in zip(exact, claim)]
        scale = max([abs(float(a)) for a in exact] + [1.0])
    except (TypeError, ValueError):
        return "mismatch"
    return "approximate" if max(gaps) <= TOLERANCE * scale else "mismatch"


def as_numbers(exact):
    """Scalars of a serialized output, or None when the type needs its own named property."""
    if isinstance(exact, str):
        return [exact]
    if isinstance(exact, (int, float)) and not isinstance(exact, bool):
        return [exact]
    if isinstance(exact, list) and len(exact) == 3 and all(isinstance(v, str) for v in exact):
        return exact
    return None


def entry(index, correction, status, reason, **extra):
    subject = (correction.path if correction.kind == "set_field" else
               f"{correction.relation}({', '.join(correction.args)})" if correction.kind == "assert_relation"
               else correction.target)
    return Entry(index=index, kind=correction.kind, subject=subject, status=status, reason=reason, **extra)


def verdict(entries, changes, recomputed):
    status = max((e.status for e in entries), key=lambda s: RANK[s])
    if status == "accepted":
        status = "applied" if recomputed else "confirmed"
    return Review(status=status, message=SUMMARY[status], entries=entries,
                  changes=changes, recomputed=recomputed)


def differences(before, after):
    changes = []
    for name in dict.fromkeys([*before, *after]):
        old, new = before.get(name, {}), after.get(name, {})
        if old.get("exact") != new.get("exact"):
            changes.append(Change(name=name, kind=new.get("kind") or old.get("kind", "unknown"),
                                  before=old.get("exact"), after=new.get("exact")))
    return changes


def literal_sources(nodes, name, seen=None):
    """Given literals a derived object depends on: what the student may actually change."""
    seen = seen if seen is not None else set()
    if name in seen or name not in nodes:
        return []
    seen.add(name)
    node = nodes[name]
    if node.op in LITERALS:
        return [name]
    return [source for arg in node.args for source in literal_sources(nodes, arg, seen)]


def review_graph(plan: Plan, corrections) -> tuple[Review, Plan | None, dict | None]:
    """Review corrections against a typed construction graph. Returns the review, and the
    recomputed plan and result only when every correction was accepted."""
    nodes = {node.id: node for node in plan.nodes}
    base = run(plan)
    entries: dict[int, Entry] = {}
    updates: dict[str, list[str]] = {}

    for index, correction in enumerate(corrections):
        if correction.kind == "set_field":
            entries[index] = entry(index, correction, "unsupported",
                                   "Шлях у spec застосовний до модулів geometry, surface і cad. "
                                   "У графі змінюйте вихідний вузол через set_node.")
        elif correction.kind == "set_node":
            node = nodes.get(correction.target)
            if node is None:
                available = ", ".join(name for name, item in nodes.items() if item.op in LITERALS)
                entries[index] = entry(index, correction, "clarify",
                                       f"У побудові немає об'єкта {correction.target}. "
                                       f"Вихідні дані, які можна змінити: {available or 'відсутні'}.")
            elif node.op not in LITERALS:
                sources = literal_sources(nodes, correction.target)
                entries[index] = entry(
                    index, correction, "refuted",
                    f"{correction.target} не задають: це результат операції {node.op} над "
                    f"{', '.join(node.args) or 'вихідними даними'}. Щоб змінити його, виправте вихідні дані: "
                    f"{', '.join(sources) or 'немає числових вихідних даних'}.",
                    teaching=OPS[node.op][3])
            elif len(correction.values) != LITERALS[node.op]:
                entries[index] = entry(index, correction, "clarify",
                                       f"{correction.target} має тип {node.op}: потрібно "
                                       f"{LITERALS[node.op]} числових значень, передано {len(correction.values)}.")
            elif not all(NUMBER.fullmatch(value.strip()) for value in correction.values):
                entries[index] = entry(index, correction, "clarify",
                                       f"{correction.target}: значення задають десятковим числом або звичайним "
                                       "дробом у міліметрах, без виразів і одиниць.")
            elif correction.target in updates:
                entries[index] = entry(index, correction, "clarify",
                                       f"{correction.target} виправлено двічі; залиште одне узгоджене значення.")
            else:
                updates[correction.target] = [value.strip() for value in correction.values]
                entries[index] = entry(index, correction, "accepted",
                                       f"Вихідні дані {correction.target} оновлено.")

    candidate, result = plan, base
    if updates and all(entries[i].status == "accepted" for i in entries if corrections[i].kind == "set_node"):
        candidate = plan.model_copy(update={"nodes": [
            node.model_copy(update={"values": updates[node.id]}) if node.id in updates else node
            for node in plan.nodes]})
        try:
            result = run(candidate)
        except ConstructionError as error:
            candidate, result = plan, base
            for index, correction in enumerate(corrections):
                if correction.kind == "set_node" and entries[index].status == "accepted":
                    entries[index] = entry(index, correction, "refuted",
                                           f"З цією правкою побудова неможлива: {error} "
                                           "Попередній перевірений результат залишено без змін.")
    recomputed = candidate is not plan

    claims = [(i, c) for i, c in enumerate(corrections) if c.kind == "assert_value"]
    known = [(i, c) for i, c in claims if c.target in {n.id for n in candidate.nodes}]
    probe, probe_error = {}, ""
    if known:
        try:
            probe = run(candidate.model_copy(update={
                "outputs": list(dict.fromkeys(c.target for _, c in known))[:16]}))["outputs"]
        except ConstructionError as error:
            probe_error = str(error)
    for index, correction in claims:
        output = probe.get(correction.target)
        claim = claimed_numbers(correction.value)
        if output is None:
            entries[index] = entry(index, correction, "clarify", probe_error or
                                   f"У побудові немає об'єкта {correction.target}. "
                                   "Назвіть позначення з креслення або отриманий результат.")
            continue
        actual = as_numbers(output["exact"])
        node = {n.id: n for n in candidate.nodes}[correction.target]
        teaching = OPS[node.op][3] if node.op in OPS else ""
        if output["kind"] not in COMPARABLE or actual is None:
            entries[index] = entry(index, correction, "unsupported",
                                   f"{correction.target} має тип {output['kind']}: пряме порівняння з числом "
                                   "не визначене. Додайте операцію для конкретної властивості, "
                                   "наприклад circle_radius або distance.", actual=output["exact"])
        elif claim is None:
            entries[index] = entry(index, correction, "clarify",
                                   "Передайте твердження числом: одне значення для довжини чи кута "
                                   "й три для точки або вектора.", actual=output["exact"])
        else:
            match = compare(actual, claim)
            unit = "мм" if output["kind"] == "length" else "градусів" if output["kind"] == "angle" else ""
            if match == "mismatch":
                entries[index] = entry(index, correction, "refuted",
                                       f"{correction.target} обчислено операцією {node.op} над "
                                       f"{', '.join(node.args) or 'вихідними даними'}; точне значення "
                                       f"{output['exact']} {unit}".strip() + ". Твердження не підтверджено.",
                                       claimed=correction.value, actual=output["exact"], match=match,
                                       teaching=teaching)
            else:
                entries[index] = entry(index, correction, "accepted",
                                       f"{correction.target} = {output['exact']} {unit}".strip()
                                       + (". Значення збігається." if match == "exact"
                                          else ". Збігається в межах допуску; точне значення залишається дробовим."),
                                       claimed=correction.value, actual=output["exact"], match=match)

    for index, correction in enumerate(corrections):
        if correction.kind != "assert_relation":
            continue
        try:
            run(candidate.model_copy(update={"constraints": [
                Constraint(kind=correction.relation, args=list(correction.args))]}))
        except ConstructionError as error:
            status = "refuted" if "не виконується" in str(error) else "clarify"
            entries[index] = entry(index, correction, status, str(error))
        else:
            entries[index] = entry(index, correction, "accepted",
                                   f"Умову {correction.relation} для "
                                   f"{', '.join(correction.args)} перевірено точною арифметикою.")

    review = verdict([entries[i] for i in sorted(entries)], differences(base["outputs"], result["outputs"]),
                     recomputed)
    # A valid change stands even when a prediction sent with it was refuted: the caller keeps the
    # recomputed state and still reports the refutation.
    return (review, candidate, result) if recomputed else (review, None, None)


def dig(data, path):
    """Walk an existing dotted path. Returns the container and key, never creating a field."""
    keys = path.split(".")
    node = data
    for key in keys[:-1]:
        if isinstance(node, list):
            if not key.lstrip("-").isdigit() or not -len(node) <= int(key) < len(node):
                return None, None
            node = node[int(key)]
        elif isinstance(node, dict) and key in node:
            node = node[key]
        else:
            return None, None
    last = keys[-1]
    if isinstance(node, list) and last.lstrip("-").isdigit() and -len(node) <= int(last) < len(node):
        return node, int(last)
    return (node, last) if isinstance(node, dict) and last in node else (None, None)


def review_spec(spec: dict, corrections, *, solve, adapter: TypeAdapter,
                base: dict | None = None) -> tuple[Review, dict | None, dict | None]:
    """Review corrections against a formalized solver spec (geometry, surface or cad)."""
    entries: dict[int, Entry] = {}
    candidate = deepcopy(spec)
    requested = False

    for index, correction in enumerate(corrections):
        if correction.kind in ("set_node", "assert_relation"):
            entries[index] = entry(index, correction, "unsupported",
                                   "Граф вузлів і обмежень доступний у режимах plan і goals. "
                                   "У цьому модулі змінюйте поле spec через set_field.")
        elif correction.kind == "set_field":
            container, key = dig(candidate, correction.path)
            if container is None:
                entries[index] = entry(index, correction, "clarify",
                                       f"У формалізованій умові немає поля {correction.path}. "
                                       "Назвіть наявне поле; нові поля рушій не створює.")
            elif isinstance(correction.value, (dict, list)) and not isinstance(container[key], (dict, list)):
                entries[index] = entry(index, correction, "clarify",
                                       f"Поле {correction.path} очікує одне значення, а не структуру.")
            else:
                container[key] = correction.value
                requested = True
                entries[index] = entry(index, correction, "accepted",
                                       f"Поле {correction.path} оновлено.", claimed=correction.value)

    original = base if base is not None else solve(adapter.validate_python(spec))
    result, recomputed = original, False
    if requested and all(e.status == "accepted" for e in entries.values()):
        try:
            fresh = solve(adapter.validate_python(candidate))
        except REJECTED as error:
            message = getattr(error, "detail", None) or str(error)
            for index, correction in enumerate(corrections):
                if correction.kind == "set_field":
                    entries[index] = entry(index, correction, "refuted",
                                           f"З цією правкою умова недопустима: {message} "
                                           "Попередній перевірений результат залишено без змін.",
                                           claimed=correction.value)
        else:
            result, recomputed = fresh, True

    for index, correction in enumerate(corrections):
        if correction.kind != "assert_value":
            continue
        output = result["outputs"].get(correction.target)
        claim = claimed_numbers(correction.value)
        if output is None:
            names = ", ".join(result["outputs"]) or "відсутні"
            entries[index] = entry(index, correction, "clarify",
                                   f"Модуль не повертає результат {correction.target}. Доступні: {names}.")
        elif (actual := as_numbers(output["exact"])) is None or output["kind"] not in COMPARABLE:
            entries[index] = entry(index, correction, "unsupported",
                                   f"Результат {correction.target} має тип {output['kind']}: "
                                   "пряме порівняння з числом не визначене.", actual=output["exact"])
        elif claim is None:
            entries[index] = entry(index, correction, "clarify",
                                   "Передайте твердження числом: одне значення для довжини чи кількості "
                                   "й три для точки.", actual=output["exact"])
        else:
            match = compare(actual, claim)
            entries[index] = entry(index, correction, "refuted" if match == "mismatch" else "accepted",
                                   f"Рушій дає {correction.target} = {output['exact']}."
                                   + (" Твердження не підтверджено." if match == "mismatch" else " Збігається."),
                                   claimed=correction.value, actual=output["exact"], match=match)

    review = verdict([entries[i] for i in sorted(entries)],
                     differences(original["outputs"], result["outputs"]), recomputed)
    return (review, candidate, result) if recomputed else (review, None, None)
