import unittest

import httpx
import pytest

from app.construction import ConstructionError
from app.construction_examples import point, node
from app.goal_examples import EXAMPLES, goal
from app.goal_planner import Problem, PlanningError, synthesize, solve
from app.main import app
from test_mcp_tutor import with_session


def problem(givens, goals):
    return Problem.model_validate({"givens":givens,"goals":goals})


@pytest.mark.parametrize("key,name,expected",[
    ("point-plane-distance","D","5"),
    ("sphere-section-radius","Radius","4"),
    ("nearest-line-of-planes","D","2*sqrt(13)"),
    ("sphere-section-chord","Chord","8"),
])
def test_reference_goals(key,name,expected):
    result=solve(EXAMPLES[key][1])
    assert result["result"]["outputs"][name]["exact"]==expected
    assert result["result"]["scene"]["planning"]["trace"]==result["trace"]


def test_new_translated_tilted_problem_is_not_example_lookup():
    # Plane x+2y+2z=9. A=(7,4,3), residual=12, normal length=3 -> distance=4.
    p=problem([point("A",7,4,3),point("O",9,0,0),node("N","vector",values=("1","2","2")),
               node("P","plane_normal",("O","N"))],[goal("D","distance","P","A")])
    result=solve(p)
    assert result["result"]["outputs"]["D"]["exact"]=="4"
    graph=result["plan"]
    assert [n["op"] for n in graph["nodes"][-2:]]==["foot_plane","distance"]
    frame=result["result"]["scene"]["steps"][-2]
    front=next(v for v in frame["views"] if v["id"]=="front")
    foot=front["marks"][-1]["at"]
    assert foot.x==pytest.approx(-17/3) and foot.y==pytest.approx(-1/3)
    last=result["result"]["scene"]["steps"][-1]
    for view in last["views"]:
        assert view["strokes"][-1]["role"]=="result"
        assert len(view["strokes"][-1]["points"])==2


def test_shared_subgoal_forward_references_and_name_collisions():
    p=EXAMPLES["point-plane-distance"][1].model_copy(deep=True)
    data=p.model_dump()
    data["givens"].append(node("H1","length",values=["1"]))
    data["goals"]=[goal("H","projection","A","P"),goal("D","distance","A","P"),
                   goal("V","direction","H","A")]
    graph,_=synthesize(Problem.model_validate(data))
    assert len([n for n in graph.nodes if n.op=="foot_plane"])==1
    assert len(set(n.id for n in graph.nodes))==len(graph.nodes)
    solve(Problem.model_validate(data))
    data["goals"]=[goal("D","distance","A","P")]
    graph,_=synthesize(Problem.model_validate(data))
    assert any(n.id=="H" and n.op=="foot_plane" for n in graph.nodes)


@pytest.mark.parametrize("kind",["missing","cycle","unsupported","duplicate"])
def test_rejects_incomplete_or_unavailable_plans(kind):
    data=EXAMPLES["point-plane-distance"][1].model_dump()
    if kind=="missing": data["goals"]=[goal("D","distance","A","Absent")]
    if kind=="cycle": data["goals"]=[goal("D","distance","A","D")]
    if kind=="unsupported": data["goals"]=[goal("D","develop_surface","P")]
    if kind=="duplicate": data["goals"]=[goal("A","distance","A","P")]
    with pytest.raises(PlanningError) as error: synthesize(Problem.model_validate(data))
    assert error.value.status=={"missing":"clarify","unsupported":"unsupported","cycle":"invalid","duplicate":"invalid"}[kind]


def test_no_implicit_branch_selection_and_tangent_second_rejected():
    givens=[point("O",0,0,0),node("R","length",values=["5"]),node("S","sphere",["O","R"]),
            point("A",-10,0,0),point("B",10,0,0),node("L","line",["A","B"])]
    data=problem(givens,[goal("X","intersection","S","L")])
    out=solve(data)["result"]["outputs"]["X"]
    assert out=={"kind":"points","exact":[["-5","0","0"],["5","0","0"]]}
    p=data.model_dump()
    p["goals"].append(goal("H","projection","X","L"))
    with pytest.raises(PlanningError): solve(Problem.model_validate(p))
    givens[3]=point("A",-10,0,5);givens[4]=point("B",10,0,5)
    with pytest.raises(ConstructionError):
        solve(problem(givens,[goal("X","intersection","S","L"),goal("P","second","X")]))


def test_generic_object_properties_and_true_length():
    givens=[point("A",0,0,0),point("B",3,4,0),node("AB","segment",["A","B"]),
            node("L","line",["A","B"]),node("N","vector",values=["0","0","1"]),
            node("P","plane_normal",["A","N"]),node("R","length",values=["7"]),node("S","sphere",["A","R"])]
    p=problem(givens,[goal("Length","true_length","AB"),goal("Direction","direction","L"),
                      goal("Normal","normal","P"),goal("Center","center","S"),goal("Radius","radius","S")])
    outputs=solve(p)["result"]["outputs"]
    assert outputs["Length"]["exact"]=="5"
    assert outputs["Direction"]["exact"]==["3","4","0"]
    assert outputs["Normal"]["exact"]==["0","0","1"]
    assert outputs["Center"]["exact"]==["0","0","0"]
    assert outputs["Radius"]["exact"]=="7"


class GoalIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_goal_api_and_demo_catalog(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            examples=(await client.get("/api/construction/examples")).json()
            assert len([e for e in examples if "problem" in e])==len(EXAMPLES)
            response=await client.post("/api/construction/goals/solve",json=EXAMPLES["point-plane-distance"][1].model_dump())
            assert response.json()["result"]["outputs"]["D"]["exact"]=="5"
            payload=EXAMPLES["point-plane-distance"][1].model_dump()
            payload["goals"]=[goal("D","distance","A","Missing")]
            rejected=(await client.post("/api/construction/goals/solve",json=payload)).json()
            assert rejected["status"]=="clarify" and rejected["result"] is None

    @with_session
    async def test_mcp_synthesis_widget_and_unsupported_clears_previous_result(self):
        catalog=await self.session.call_tool("tutor_catalog",{"family":"goals"})
        assert not catalog.isError and catalog.structuredContent["methods"]
        for statement,p in EXAMPLES.values():
            result=await self.session.call_tool("tutor_solve_attachment",{
                "statement":statement,"resolution":{"mode":"goals","spec":p.model_dump()}})
            assert not result.isError,result.content
            snap=result.structuredContent
            assert snap["status"]=="solved" and snap["plan"]
            opened=await self.session.call_tool("tutor_result",{"task_id":snap["task_id"],"include_scene":True})
            assert opened.structuredContent["scene"]["planning"]["trace"]
        # Any given of the last example will do: the relation, not the operand, is what is unsupported.
        invalid=p.model_dump();invalid["goals"]=[goal("G","unsupported_operation",p.givens[0].id)]
        rejected=await self.session.call_tool("tutor_solve_attachment",{
            "statement":"Уточнення: потрібна інша операція.","task_id":snap["task_id"],"revision":snap["revision"],
            "resolution":{"mode":"goals","spec":invalid}})
        assert not rejected.isError,rejected.content
        assert rejected.structuredContent["status"]=="unsupported"
        assert rejected.structuredContent["scene"] is None and not rejected.structuredContent["scene_available"]
        invalid["goals"]=[goal("Gap","distance",p.givens[0].id,"Missing")]
        clarification=await self.session.call_tool("tutor_solve_attachment",{
            "statement":"Відстань до об’єкта з невідомими даними.","resolution":{"mode":"goals","spec":invalid}})
        assert not clarification.isError
        assert clarification.structuredContent["status"]=="clarify"
        assert clarification.structuredContent["scene"] is None
