import json
import unittest
from base64 import b64encode
from io import BytesIO
from unittest.mock import AsyncMock, patch

import httpx
from openai import AsyncOpenAI
from PIL import Image

from app.construction import ConstructionError, run
from app.construction_chat import Proposal
from app.construction_examples import EXAMPLES, node, plan, point
from app.main import app


class ConstructionTests(unittest.TestCase):
    def test_midpoint_foot_and_true_length_in_dependency_order(self):
        result = run(EXAMPLES["distance-to-plane"][1])
        self.assertEqual(result["outputs"]["H"]["exact"], ["3", "2", "1"])
        self.assertEqual(result["outputs"]["L"]["exact"], "4")
        self.assertLess(result["order"].index("M"), result["order"].index("H"))
        self.assertEqual(len(result["checks"]), 2)

    def test_intersect_planes_then_project_onto_line(self):
        result = run(EXAMPLES["two-planes"][1])
        self.assertEqual(result["outputs"]["H"]["exact"], ["2", "3", "7"])
        self.assertEqual(len(result["checks"]), 3)
        views = {view["id"]: view for view in result["scene"]["steps"][-1]["views"]}
        for view, at in {"front": {"x": -2, "y": -7}, "top": {"x": -2, "y": 3}, "right": {"x": -3, "y": -7}}.items():
            self.assertIn({"label": "H", "role": "result", "at": at},
                          [dict(mark, at=vars(mark["at"])) for mark in views[view]["marks"]])

    def test_intersection_then_translate_and_bisect_is_exact(self):
        result = run(EXAMPLES["chain-intersections"][1])
        self.assertEqual(result["outputs"]["P"]["exact"], ["4/3", "2/3", "2"])
        self.assertEqual(result["outputs"]["M"]["exact"], ["11/6", "1/6", "2"])

    def test_skew_lines_and_false_constraints_are_rejected(self):
        a, b, c, d = (point("A", 0, 0, 0), point("B", 1, 0, 0),
                      point("C", 0, 0, 1), point("D", 0, 1, 1))
        lines = [a, b, c, d, node("AB", "line", ("A", "B")), node("CD", "line", ("C", "D"))]
        with self.assertRaisesRegex(ConstructionError, "мимобіжні"):
            run(plan(lines + [node("P", "line_line", ("AB", "CD"))], ["P"]))
        with self.assertRaisesRegex(ConstructionError, "не виконується"):
            run(plan(lines, ["AB"], [("on", ["C", "AB"])]))

    def test_cycles_bad_types_and_nonliteral_values_are_rejected(self):
        cases = [
            plan([node("A", "midpoint", ("A", "A"))], ["A"]),
            plan([point("A", 0, 0, 0), node("D", "distance", ("A", "missing"))], ["D"]),
            plan([node("A", "point", values=("sqrt(2)", "0", "0"))], ["A"]),
            plan([node("A", "vector", values=("0", "0", "0")), node("L", "line", ("A", "A"))], ["L"]),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ConstructionError):
                run(case)


class ConstructionChatTests(unittest.IsolatedAsyncioTestCase):
    async def test_photo_reaches_responses_as_image_and_runs_parsed_graph(self):
        graph = EXAMPLES["chain-intersections"][1]
        proposal = Proposal(status="plan", message="Побудуємо послідовність.", plan=graph)
        calls = []

        async def transport(request):
            calls.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "resp_test", "object": "response", "created_at": 0, "model": "vision-test",
                "status": "completed", "output": [{"id": "msg_test", "type": "message",
                    "role": "assistant", "status": "completed", "content": [
                        {"type": "output_text", "text": proposal.model_dump_json(), "annotations": []},
                    ]}],
            })

        def mock_client(**settings):
            self.assertEqual(settings["max_retries"], 0)
            return AsyncOpenAI(**settings, http_client=httpx.AsyncClient(transport=httpx.MockTransport(transport)))

        photo = BytesIO()
        Image.new("RGB", (32, 32)).save(photo, "PNG")
        payload = {"messages": [{"role": "user", "text": "Розв’яжи задачу на фото."}], "confirm": True,
                   "image": {"mime": "image/png", "base64": b64encode(photo.getvalue()).decode()}}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            with patch("app.construction_chat.AsyncOpenAI", side_effect=mock_client), \
                 patch("app.construction_chat.api_key", return_value="test-key"), \
                 patch("app.construction_chat.vision_model", return_value="vision-test"):
                response = await client.post("/api/construction/chat", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["result"]["outputs"]["M"]["exact"], ["11/6", "1/6", "2"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["input"][-1]["content"][-1]["type"], "input_image")
        self.assertFalse(calls[0]["store"])
        self.assertTrue(calls[0]["text"]["format"]["strict"])

    async def test_structured_plans_and_followup_with_verified_context(self):
        graph = EXAMPLES["two-planes"][1]
        proposal = AsyncMock(side_effect=[
            Proposal(status="plan", message="Побудуємо пряму й перпендикуляр.", plan=graph),
            Proposal(status="explain", message="H належить обом площинам.", plan=None),
            Proposal(status="clarify", message="Які координати точки?", plan=None),
        ])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            request = {"messages": [{"role": "user", "text": "Знайди найближчу точку на перетині площин."}]}
            with patch("app.construction_chat.propose", proposal):
                self.assertEqual((await client.post("/api/construction/chat", json=request)).status_code, 428)
                proposal.assert_not_called()
                request["confirm"] = True
                response = (await client.post("/api/construction/chat", json=request)).json()
                self.assertEqual(response["status"], "solved")
                self.assertEqual(response["result"]["outputs"]["H"]["exact"], ["2", "3", "7"])
                request["previous_plan"] = response["plan"]
                request["messages"].append({"role": "user", "text": "Поясни, чому H тут."})
                followup = (await client.post("/api/construction/chat", json=request)).json()
                self.assertEqual(followup["status"], "explain")
                self.assertEqual(proposal.await_args.args[1]["outputs"]["H"]["exact"], ["2", "3", "7"])
                self.assertEqual((await client.post("/api/construction/chat", json=request)).json()["status"], "clarify")
