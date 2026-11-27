"""Source-reported requirements, deterministic formalization and independent checks.

Evidence is reported by the host model. This module does not claim to read or
authenticate a photograph. New families can register their own predicates.
"""
from math import isclose, isfinite
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .surface_tasks import SphereCylinderTask


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=80)
    value: Any
    source: Literal["user", "dimension", "explicit_relation", "assumption", "unknown"]
    evidence: str = Field(min_length=1, max_length=1000)


class ConditionReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    family: str = Field(default="sphere-cylinder", min_length=1, max_length=80)
    facts: list[Fact] = Field(min_length=1, max_length=40)


LABELS = {
    "sphere.diameter":"Діаметр сфери",
    "cylinder.diameter":"Діаметр циліндра",
    "cylinder.length":"Довжина циліндра",
    "cylinder.axis":"Напрям осі циліндра (x, y або z)",
    "cylinder.offset":"Положення центра циліндра відносно центра сфери",
    "front.alignment":"Розташування кіл: ліві краї, праві краї або центри суміщені",
    "front.height_offset":"Різниця висот центрів",
    "top.depth_offset":"Положення середини циліндра за глибиною відносно центра сфери",
    "views":"Потрібні проєкції",
    "front.side":"Сторона розташування центра циліндра",
    "front.cylinder_shape":"Форма фронтальної проєкції циліндра",
}


def equal(actual, expected):
    if isinstance(actual, (int, float)) and not isinstance(actual, bool):
        return isinstance(expected, (int, float)) and not isinstance(expected, bool) and isfinite(expected) and isclose(actual,expected,rel_tol=1e-8,abs_tol=1e-7)
    if isinstance(actual, list):
        return isinstance(expected,list) and len(actual)==len(expected) and all(equal(a,b) for a,b in zip(actual,expected))
    return actual == expected


def formalize_sphere_cylinder(review: ConditionReview, spec: dict | None = None, *, illustration=False):
    """Return a validated specification or specific questions; never fill missing givens."""
    facts, questions, checks = {}, [], []
    for fact in review.facts:
        if fact.key not in LABELS:
            questions.append(f"Перевірка умови «{fact.key}» поки не підтримується.")
        elif fact.key in facts:
            questions.append(f"Умова «{LABELS[fact.key]}» передана двічі; залиште одне узгоджене значення.")
        else:
            facts[fact.key] = fact
        if fact.source=="unknown" or (fact.source=="assumption" and (
                not illustration or fact.key in ("sphere.diameter","cylinder.diameter","cylinder.length"))):
            questions.append(f"{LABELS.get(fact.key,fact.key)}: потрібні вихідні дані; припущення не є підтвердженням.")
    required = ["sphere.diameter","cylinder.diameter","cylinder.length","cylinder.axis","views"]
    circle_implies_axis = "cylinder.axis" not in facts and facts.get("front.cylinder_shape") is not None and facts["front.cylinder_shape"].value=="circle"
    if circle_implies_axis:
        required.remove("cylinder.axis")
    required += ["cylinder.offset"] if "cylinder.offset" in facts else [
        "front.alignment","front.height_offset","top.depth_offset"]
    for key in required:
        if key not in facts:
            questions.append(f"Уточніть: {LABELS[key]}.")
    if questions:
        return None, questions, checks
    values = {k:f.value for k,f in facts.items()}
    if circle_implies_axis:
        values["cylinder.axis"]="y"
    for key in ("sphere.diameter","cylinder.diameter","cylinder.length"):
        if not isinstance(values[key],(int,float)) or isinstance(values[key],bool) or not isfinite(values[key]) or not 0 < values[key] <= 2000:
            questions.append(f"{LABELS[key]}: потрібне додатне скінченне число в мм (до 2000).")
    axis = values["cylinder.axis"]
    if axis not in ("x","y","z"):
        questions.append("Автоматичне складання за цим описом підтримує вісь x, y або z. Для похилої осі потрібен окремий перевірювач умов.")
    views = values["views"]
    if not isinstance(views,list) or not views or any(not isinstance(v,str) or v not in ("front","top","right") for v in views) or len(set(views))!=len(views):
        questions.append("Виберіть неповторювані проєкції: front, top, right.")
    if questions:
        return None,questions,checks
    if "front.alignment" in values and axis!="y":
        return None,["Суміщення кіл на фронтальній проєкції несумісне з переданим напрямом осі; потрібна вісь y."],checks
    r, cr, length = values["sphere.diameter"]/2,values["cylinder.diameter"]/2,values["cylinder.length"]
    if "cylinder.offset" in values:
        offset = values["cylinder.offset"]
    else:
        if axis!="y":
            questions.append("Умова суміщення кіл на фронтальній проєкції вимагає осі циліндра вздовж y.")
        alignment=values["front.alignment"]
        if alignment not in ("left_edges","right_edges","centers"):
            questions.append("Уточніть розташування: left_edges, right_edges або centers.")
        offset=[r-cr if alignment=="left_edges" else cr-r if alignment=="right_edges" else 0,
                values["top.depth_offset"],values["front.height_offset"]]
    if not isinstance(offset,list) or len(offset)!=3 or any(not isinstance(v,(int,float)) or isinstance(v,bool) or not isfinite(v) for v in offset):
        questions.append("Положення центрів має задавати три скінченні відстані в мм.")
    if questions:
        return None,questions,checks
    direction=np.eye(3)["xyz".index(axis)]
    start,end=np.asarray(offset)-length/2*direction,np.asarray(offset)+length/2*direction
    generated={"kind":"sphere-cylinder","sphere_center":dict(x=0,y=0,z=0),"sphere_radius":r,
               "cylinder":{"start":dict(zip("xyz",start)),"end":dict(zip("xyz",end)),"radius":cr},
               "views":views}
    try:
        task=SphereCylinderTask.model_validate(spec if spec is not None else generated)
        c=task.cylinder.geometry()
        center=np.array(tuple(task.sphere_center.point()))
        actual_offset=c.base+c.axis*c.height/2-center
        actual={"sphere.diameter":task.sphere_radius*2,"cylinder.diameter":c.radius*2,
                "cylinder.length":c.height,"cylinder.offset":actual_offset.tolist(),
                "cylinder.axis":axis if np.allclose(np.abs(c.axis),direction,atol=1e-8) else "other",
                "views":task.views,"front.height_offset":float(actual_offset[2]),
                "top.depth_offset":float(actual_offset[1])}
        actual["front.side"]="left" if actual_offset[0]>1e-7 else "right" if actual_offset[0]<-1e-7 else "centered"
        actual["front.cylinder_shape"]="circle" if abs(c.axis[1])>1-1e-10 else "rectangle" if abs(c.axis[1])<1e-10 else "other"
        actual["front.alignment"]=(
            "left_edges" if isclose(actual_offset[0],task.sphere_radius-c.radius,abs_tol=1e-7)
            else "right_edges" if isclose(actual_offset[0],c.radius-task.sphere_radius,abs_tol=1e-7)
            else "centers" if abs(actual_offset[0])<1e-7 else "other")
        requested_alignment=values.get("front.alignment")
        alignment_offsets={"left_edges":task.sphere_radius-c.radius,
                           "right_edges":c.radius-task.sphere_radius,"centers":0.}
        if isinstance(requested_alignment,str) and requested_alignment in alignment_offsets and isclose(actual_offset[0],alignment_offsets[requested_alignment],abs_tol=1e-7):
            actual["front.alignment"]=requested_alignment
    except (ValueError,TypeError):
        return None,["Геометричні параметри некоректні; перевірте розміри й торці циліндра."],checks
    for key,fact in facts.items():
        passed=equal(actual[key],fact.value)
        checks.append({"requirement":key,"expected":fact.value,"actual":actual[key],"passed":passed})
        if not passed:
            questions.append(f"{LABELS[key]}: умова {fact.value}, але передана геометрія дає {actual[key]}. Виправте формалізацію.")
    # Offset is derived from all three placement relations, even when not supplied as coordinates.
    if not np.allclose(actual_offset,offset,atol=1e-7,rtol=1e-8) and not questions:
        questions.append("Положення центрів суперечить заданим геометричним зв’язкам.")
    return task if not questions else None,questions,checks


REVIEWERS = {"sphere-cylinder": formalize_sphere_cylinder}
SUPPORTED_KEYS = {"sphere-cylinder": set(LABELS)}


def unsupported_checks(review):
    if review.family not in REVIEWERS:
        return [f"Перевірка умов: {review.family}"]
    return [f"Перевірка умови: {fact.key}" for fact in review.facts
            if fact.key not in SUPPORTED_KEYS[review.family]]


def formalize(review: ConditionReview, spec: dict | None = None, *, illustration=False):
    handler=REVIEWERS.get(review.family)
    if handler is None:
        return None,[f"Перевірка умов для родини «{review.family}» поки не підтримується."],[]
    return handler(review,spec,illustration=illustration)


def report(review, checks, *, illustration=False):
    result={"status":"conditions_checked","source_image_verified":False,
            "message":"Геометрія відповідає переданим умовам. Читання фото повідомлене моделлю, а не перевірене незалежно.",
            "facts":[f.model_dump() for f in review.facts],"checks":checks}
    if illustration and any(f.source=="assumption" for f in review.facts):
        result.update(status="illustration",
            message="Навчальна побудова за припущеннями. Це не підтверджений точний розв’язок варіанта.",
            assumptions=[f.model_dump() for f in review.facts if f.source=="assumption"])
    return result
