import copy
import json
from pathlib import Path
import unittest

import pytest
from app.condition_review import ConditionReview, formalize
from app.surface_tasks import solve_surface
from app.scene_validation import verify_sphere_scene
from app.sphere_cylinder import Sphere
import numpy as np
from test_mcp_tutor import with_session

FIXTURES=json.loads((Path(__file__).parents[2]/"tests/fixtures/verified_conditions.json").read_text(encoding="utf-8"))


def test_relations_derive_geometry_and_independent_residuals():
    task,questions,checks=formalize(ConditionReview.model_validate(FIXTURES["left_aligned_y"]))
    assert not questions and all(c["passed"] for c in checks)
    assert task.cylinder.start.x==15 and task.cylinder.end.x==15
    assert task.cylinder.start.y==-50 and task.cylinder.end.y==50
    result=solve_surface(task)
    assert result["checks"][0]["max_sphere_residual_mm"]<1e-7
    assert result["checks"][1]["passed"]
    frames=copy.deepcopy(result["scene"]["steps"])
    mark=next(m for m in frames[-1]["views"][0]["marks"] if m["role"]=="result")
    mark["at"]=type(mark["at"])(mark["at"].x+1,mark["at"].y)
    with pytest.raises(ValueError,match="Проєкції"):
        verify_sphere_scene(Sphere(np.zeros(3),45),task.cylinder.geometry(),[],frames,True)


def test_front_circle_determines_axis_and_side_is_checked():
    data=copy.deepcopy(FIXTURES["left_aligned_y"])
    data["facts"]=[f for f in data["facts"] if f["key"]!="cylinder.axis"]
    data["facts"].append({"key":"front.cylinder_shape","value":"circle","source":"explicit_relation","evidence":"Фронтальна проєкція циліндра — коло."})
    data["facts"].append({"key":"front.side","value":"left","source":"user","evidence":"Мале коло ліворуч."})
    task,questions,_=formalize(ConditionReview.model_validate(data))
    assert not questions and task.cylinder.start.x==15
    data["facts"][-1]["value"]="right"
    task,questions,checks=formalize(ConditionReview.model_validate(data))
    assert task is None and questions and not checks[-1]["passed"]


def test_illustration_preserves_assumptions_but_never_invents_dimensions():
    data=copy.deepcopy(FIXTURES["left_aligned_y"])
    data["facts"][4]["source"]="assumption"
    review=ConditionReview.model_validate(data)
    assert formalize(review)[0] is None
    task,questions,_=formalize(review,illustration=True)
    assert task is not None and not questions and task.cylinder.start.x==15
    assert review.facts[4].source=="assumption"
    data["facts"][4]["source"]="unknown"
    assert formalize(ConditionReview.model_validate(data),illustration=True)[0] is None
    data["facts"][4]["source"]="assumption"
    data["facts"][0]["source"]="assumption"
    assert formalize(ConditionReview.model_validate(data),illustration=True)[0] is None


@pytest.mark.parametrize("change",["sign","radius","axis","views","height"])
def test_wrong_parameters_are_rejected(change):
    review=ConditionReview.model_validate(FIXTURES["left_aligned_y"])
    task,_,_=formalize(review)
    spec=task.model_dump()
    if change=="sign":
        spec["cylinder"]["start"]["x"]=spec["cylinder"]["end"]["x"]=-15
    elif change=="radius":
        spec["cylinder"]["radius"]=31
    elif change=="axis":
        spec["cylinder"]["start"],spec["cylinder"]["end"]={"x":-35,"y":0,"z":0},{"x":65,"y":0,"z":0}
    elif change=="views":
        spec["views"].append("right")
    else:
        spec["cylinder"]["start"]["z"]=spec["cylinder"]["end"]["z"]=3
    task,questions,checks=formalize(review,spec)
    assert task is None and questions and any(not c["passed"] for c in checks)


@pytest.mark.parametrize("change",["assumption","missing","duplicate","unsupported","bad_views","nan"])
def test_ambiguous_or_invalid_conditions_do_not_produce_geometry(change):
    data=copy.deepcopy(FIXTURES["left_aligned_y"])
    if change=="assumption": data["facts"][4]["source"]="assumption"
    elif change=="missing": data["facts"].pop(6)
    elif change=="duplicate": data["facts"].append(data["facts"][0])
    elif change=="unsupported": data["facts"].append({"key":"gear.pitch","value":2,"source":"user","evidence":"m2"})
    elif change=="bad_views": data["facts"][-1]["value"]=[{}]
    else: data["facts"][0]["value"]=float("nan")
    task,questions,_=formalize(ConditionReview.model_validate(data))
    assert task is None and questions


class ConditionMCPTests(unittest.IsolatedAsyncioTestCase):
    @with_session
    async def test_illustration_opens_lesson_and_watermarks_exports(self):
        data=copy.deepcopy(FIXTURES["left_aligned_y"])
        data["facts"][4].update(source="assumption",evidence="Для навчального відтворення припускаємо суміщення лівих країв.")
        reply=await self.session.call_tool("tutor_solve_attachment",{
            "statement":"Покажи як креслити; точні координати не потрібні.",
            "resolution":{"mode":"surface","purpose":"illustration","condition_review":data}})
        assert not reply.isError,reply.content
        snapshot=reply.structuredContent
        assert snapshot["status"]=="illustration" and snapshot["scene_available"]
        assert snapshot["condition_review"]["status"]=="illustration"
        assert snapshot["condition_review"]["assumptions"][0]["source"]=="assumption"
        reopened=await self.session.call_tool("tutor_result",{"task_id":snapshot["task_id"],"include_scene":True})
        assert reopened.structuredContent["scene"]["illustration"]
        assert len(reopened.structuredContent["scene"]["steps"])==29
        fallback=await self.session.call_tool("tutor_result_fallback",{"task_id":snapshot["task_id"]})
        assert fallback.structuredContent["status"]=="illustration"
        assert "припущеннями" in fallback.structuredContent["message"]
        sheet=await self.session.call_tool("tutor_final_sheet",{
            "task_id":snapshot["task_id"],"options":{"format":"A3","scale":"1:1","title":"Моя робота"}})
        assert not sheet.isError,sheet.content
        assert sheet.structuredContent["status"]=="illustration"
        assert "НАВЧАЛЬНА СХЕМА ЗА ПРИПУЩЕННЯМИ" in sheet.meta["sheet"]["svg"]
        assert sheet.meta["sheet"]["pdf"].startswith("JVBER")
        # Confirming a source is a distinct revision, not an automatic promotion.
        verified=await self.session.call_tool("tutor_solve_attachment",{
            "task_id":snapshot["task_id"],"revision":snapshot["revision"],
            "statement":"Умова містить явне суміщення.",
            "resolution":{"mode":"surface","condition_review":FIXTURES["left_aligned_y"]}})
        assert not verified.isError
        assert verified.structuredContent["status"]=="solved"
        assert verified.structuredContent["revision"]>snapshot["revision"]

    @with_session
    async def test_main_route_derives_and_invalidates_stale_drawing(self):
        response=await self.session.call_tool("tutor_solve_attachment",{
            "statement":"Контроль з явно заданими зв’язками.",
            "resolution":{"mode":"surface","condition_review":FIXTURES["left_aligned_y"]}})
        assert not response.isError,response.content
        solved=response.structuredContent
        assert solved["status"]=="solved" and solved["scene_available"]
        assert solved["condition_review"]["status"]=="conditions_checked"
        assert solved["condition_review"]["source_image_verified"] is False
        ambiguous=copy.deepcopy(FIXTURES["left_aligned_y"])
        ambiguous["facts"][4]["source"]="assumption"
        response=await self.session.call_tool("tutor_solve_attachment",{
            "statement":"На фото суміщення не підтверджено.","task_id":solved["task_id"],"revision":solved["revision"],
            "resolution":{"mode":"surface","condition_review":ambiguous}})
        assert not response.isError
        assert response.structuredContent["status"]=="clarify"
        assert response.structuredContent["scene"] is None
        reopened=await self.session.call_tool("tutor_result",{"task_id":solved["task_id"]})
        assert not reopened.structuredContent["scene_available"]
        task,_,_=formalize(ConditionReview.model_validate(FIXTURES["left_aligned_y"]))
        legacy=await self.session.call_tool("tutor_solve_attachment",{
            "statement":"Нібито все відомо.","resolution":{"mode":"surface",
                "spec":task.model_dump(),"placement_evidence":"Я так вирішив."}})
        assert legacy.structuredContent["status"]=="needs-formalization"
        assert legacy.structuredContent["scene"] is None
        unsupported=await self.session.call_tool("tutor_solve_attachment",{
            "statement":"Перевірка непідтримуваної умови.",
            "resolution":{"mode":"surface","condition_review":{
                "family":"gear","facts":[{"key":"pitch","value":2,"source":"user","evidence":"Модуль 2."}]}}})
        assert unsupported.structuredContent["status"]=="unsupported"
        assert unsupported.structuredContent["scene"] is None
