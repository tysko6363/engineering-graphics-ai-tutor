import unittest
from contextlib import AsyncExitStack
from functools import wraps
from unittest.mock import AsyncMock, patch

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import AnyUrl

from app.construction_examples import EXAMPLES
from app.mcp_tutor import URI, make_server
from app.surface_tasks import control_task


def with_session(test):
    @wraps(test)
    async def wrapped(self):
        async with AsyncExitStack() as stack:
            app = make_server().streamable_http_app()
            await stack.enter_async_context(app.router.lifespan_context(app))
            http = await stack.enter_async_context(httpx.AsyncClient(transport=httpx.ASGITransport(app=app)))
            read, write, _ = await stack.enter_async_context(
                streamable_http_client("http://127.0.0.1:8787/mcp", http_client=http))
            self.session = await stack.enter_async_context(ClientSession(read, write))
            await self.session.initialize()
            await test(self)
    return wrapped


class MCPTests(unittest.IsolatedAsyncioTestCase):
    async def call(self, name, **args):
        response = await self.session.call_tool(name, args)
        self.assertFalse(response.isError, response.content)
        return response

    @with_session
    async def test_composed_curves_through_primary_route(self):
        catalog=(await self.call("tutor_catalog",family="plan")).structuredContent
        self.assertIn("sphere_plane",catalog["operations"])
        self.assertIn("length",catalog["literals"])
        for key in ("sphere-section-chord","circumcircle-chord","two-spheres-circle","spatial-angle-reflection"):
            statement,graph=EXAMPLES[key]
            result=(await self.call("tutor_solve_attachment",statement=statement,
                resolution={"mode":"plan","spec":graph.model_dump()})).structuredContent
            self.assertEqual(result["status"],"solved")
            self.assertEqual(result["diagnostics"]["solver"],"plan")
            reopened=(await self.call("tutor_result",task_id=result["task_id"],include_scene=True)).structuredContent
            self.assertEqual(len(reopened["scene"]["steps"]),len(graph.nodes))
            paper=await self.call("tutor_final_sheet",task_id=result["task_id"],
                options={"format":"A3","scale":"1:1"})
            self.assertTrue(paper.meta["sheet"]["pdf"].startswith("JVBER"))
            self.assertIn("<svg",paper.meta["sheet"]["svg"])

    @with_session
    async def test_surface_widget_and_legacy_solid_modules_are_discoverable(self):
        tools = {tool.name: tool for tool in (await self.session.list_tools()).tools}
        for name in ("tutor_intersect_surfaces", "tutor_solve_geometry", "tutor_result"):
            self.assertEqual(tools[name].meta["ui"]["resourceUri"], URI)
            self.assertNotIn("visibility", tools[name].meta["ui"])
        spec = control_task()
        first = (await self.call("tutor_intersect_surfaces", spec=spec.model_dump())).structuredContent
        self.assertEqual(first["outputs"]["closed_count"]["exact"], 2)
        self.assertEqual(len(first["scene"]["steps"]), 9)
        reopened = (await self.call("tutor_result", task_id=first["task_id"], include_scene=True)).structuredContent
        self.assertEqual(reopened["scene"], first["scene"])
        spec.second.radius = 18
        second = (await self.call("tutor_intersect_surfaces", spec=spec.model_dump(),
                                  task_id=first["task_id"], revision=first["revision"],
                                  clarification="Радіус другого циліндра 18 мм.")).structuredContent
        self.assertEqual(second["scene"]["task"]["second"]["radius"], 18)
        self.assertEqual(second["revision"], first["revision"] + 1)
        self.assertEqual(second["history"][-1]["text"], "Радіус другого циліндра 18 мм.")
        right = next(view for view in second["scene"]["steps"][-1]["views"] if view["id"] == "right")
        index = next(i for i, mark in enumerate(right["marks"]) if mark["label"] == "P01B")
        explained = (await self.call("tutor_explain", task_id=second["task_id"], revision=second["revision"],
                                     step=9, object_id=f"right:marks:{index}")).structuredContent
        self.assertEqual(explained["selected"]["at"], {"x": 0, "y": -68})
        self.assertEqual(explained["object_origin"]["step"], 5)
        plane = {"origin": {"x": 0, "y": 0, "z": 2}, "normal": {"x": 0, "y": 0, "z": 1}}
        legacy = (await self.call("tutor_solve_geometry", spec={
            "kind": "round-section", "solid": "sphere", "origin": {"x": 0, "y": 0, "z": 0},
            "radius": 5, "plane": plane,
        })).structuredContent
        self.assertEqual(legacy["scene"]["result"]["kind"], "circle")

    @with_session
    async def test_protocol_widget_and_context_revision(self):
        tools = {t.name: t for t in (await self.session.list_tools()).tools}
        self.assertEqual(tools["tutor_execute_plan"].meta["ui"]["resourceUri"], URI)
        self.assertNotIn("tutor_analyze", tools)
        self.assertNotIn("tutor_read_sheet_method", tools)
        self.assertEqual(tools["tutor_receive_photos"].meta["openai/fileParams"], ["photos"])
        self.assertNotIn("ui", tools["tutor_receive_photos"].meta)
        self.assertIsNotNone(tools["tutor_create_task"].outputSchema)
        resource = (await self.session.read_resource(AnyUrl(URI))).contents[0]
        self.assertEqual(resource.mimeType, "text/html;profile=mcp-app")
        self.assertIn("ui/update-model-context", resource.text)

        statement, plan = EXAMPLES["distance-to-plane"]
        initial = (await self.call("tutor_create_task", text=statement)).structuredContent
        id = initial["task_id"]
        result = (await self.call("tutor_execute_plan", task_id=id, revision=1,
                                  plan=plan.model_dump())).structuredContent
        self.assertEqual(result["outputs"]["L"]["exact"], "4")
        frame = len(result["scene"]["steps"])
        explanation = (await self.call("tutor_explain", task_id=id, revision=result["revision"], step=frame,
                                       object_id="front:marks:0")).structuredContent
        self.assertEqual(explanation["step"], frame)
        self.assertEqual(explanation["selected"]["view"], "front")
        self.assertLess(explanation["object_origin"]["step"], frame)

        revised = plan.model_copy(deep=True)
        next(n for n in revised.nodes if n.id == "B").values[2] = "10"
        corrected = (await self.call("tutor_update_task", task_id=id, revision=result["revision"],
                                     clarification="Висота B дорівнює 10 мм.", plan=revised.model_dump())).structuredContent
        self.assertEqual(corrected["outputs"]["L"]["exact"], "5")
        self.assertEqual(corrected["history"][-1]["text"], "Висота B дорівнює 10 мм.")
        reopened = (await self.call("tutor_result", task_id=id)).structuredContent
        self.assertEqual(corrected["scene"], reopened["scene"])
        stale = await self.session.call_tool("tutor_execute_plan", {"task_id": id, "revision": 1,
                                                                   "plan": plan.model_dump()})
        self.assertTrue(stale.isError)

    @with_session
    async def test_native_photos_clarification_and_execute(self):
        from app.cad_engine import demo
        import importlib.util
        photo={"download_url":"https://files.oaiusercontent.com/example","file_id":"file_test"}
        with patch("app.mcp_tutor.fetch_image", AsyncMock(return_value=(b"image-bytes","image/png"))) as fetch:
            received=await self.call("tutor_receive_photos",statement="Два вигляди деталі.",photos=[photo,{**photo,"file_id":"file_side"}])
        self.assertEqual(fetch.await_count,2)
        self.assertEqual(len([v for v in received.content if v.type=="image"]),2)
        initial=received.structuredContent
        self.assertTrue(initial["has_image"])
        self.assertNotIn(photo["download_url"],received.model_dump_json())
        task=initial["task_id"]
        missing=(await self.call("tutor_request_details",task_id=task,revision=initial["revision"],
                                  statement="Бракує параметра",questions=["Де проходить A–A?"])).structuredContent
        self.assertEqual(missing["status"],"clarify")
        self.assertIsNone(missing["scene"])
        blocked=await self.session.call_tool("tutor_build_cad",{"task_id":task,"revision":missing["revision"],"spec":demo().model_dump()})
        self.assertTrue(blocked.isError)
        corrected=(await self.call("tutor_update_task",task_id=task,revision=missing["revision"],
                                   clarification="Площина y=0, інші розміри підтверджено.")).structuredContent
        if importlib.util.find_spec("cadquery") is not None:
            cad=await self.call("tutor_build_cad",task_id=task,revision=corrected["revision"],spec=demo().model_dump())
            self.assertEqual(cad.structuredContent["outputs"]["cad"]["exact"]["section_area_mm2"],688)
            sheet=await self.call("tutor_final_sheet",task_id=task)
            self.assertIn("Розріз A–A",sheet.meta["sheet"]["svg"])
            self.assertTrue(sheet.meta["sheet"]["pdf"].startswith("JVBER"))

    @with_session
    async def test_readable_chat_image_skips_upload_and_keeps_task_for_correction(self):
        from app.mcp_tutor import _EVENTS
        spec={"kind":"segment","a":{"x":0,"y":0,"z":0},"b":{"x":30,"y":20,"z":10}}
        async def route(mode, **kwargs):
            return (await self.call("tutor_solve_attachment",statement="private statement marker",
                                    model_image="visible_in_chat",resolution=mode,**kwargs)).structuredContent
        with patch("app.mcp_tutor.fetch_image", AsyncMock()) as fetch, self.assertLogs(_EVENTS,level="INFO") as logs:
            first=await route({"mode":"geometry","spec":spec})
            self.assertEqual(first["diagnostics"]["mechanism"],"structured")
            self.assertFalse(first["has_image"])
            self.assertIsNotNone(first["scene"])
            task=first["task_id"]
            missing=await route({"mode":"clarify","questions":["Уточніть висоту кінця."]},
                                task_id=task,revision=first["revision"])
            self.assertIsNone(missing["scene"])
            self.assertEqual(missing["diagnostics"]["outcome"],"missing_data")
            spec["b"]["z"]=15
            corrected=await route({"mode":"geometry","spec":spec},task_id=task,revision=missing["revision"])
            self.assertEqual(corrected["task_id"],task)
            self.assertEqual(corrected["scene"]["task"]["b"]["z"],15)
            unsupported=await route({"mode":"unsupported","operations":["Ламаний розріз"]},
                                    task_id=task,revision=corrected["revision"])
            self.assertEqual(unsupported["status"],"unsupported")
            self.assertIsNone(unsupported["scene"])
            fetch.assert_not_called()
        self.assertNotIn("private statement marker",str(logs.output))
        self.assertNotIn(task,str(logs.output))
        self.assertIn("visible_in_chat",str(logs.output))

    @with_session
    async def test_attachment_fallback_then_solve_without_second_upload(self):
        photo={"download_url":"https://files.oaiusercontent.com/test?private=signed","file_id":"private-id"}
        with patch("app.mcp_tutor.fetch_image",AsyncMock(return_value=(b"photo","image/png"))) as fetch:
            first=(await self.call("tutor_receive_photos",statement="Деталь",photos=[photo])).structuredContent
            second=(await self.call("tutor_receive_photos",statement="Додатковий ракурс",photos=[{**photo,"file_id":"next"}],
                                    task_id=first["task_id"],revision=first["revision"])).structuredContent
            solved=(await self.call("tutor_solve_attachment",statement="Побудуйте точку",
                resolution={"mode":"geometry","spec":{"kind":"point","a":{"x":10,"y":20,"z":30}}},
                model_image="read_from_tool",task_id=second["task_id"],revision=second["revision"])).structuredContent
            self.assertEqual(fetch.await_count,2)
            self.assertEqual(solved["task_id"],first["task_id"])
            self.assertEqual(solved["diagnostics"]["mechanism"],"fileParams_then_structured")
            self.assertTrue(solved["has_image"])
        unavailable=(await self.call("tutor_solve_attachment",statement="Недоступне фото",
                           model_image="unavailable",resolution={"mode":"unavailable"})).structuredContent
        self.assertIsNone(unavailable["scene"])
        self.assertEqual(unavailable["diagnostics"]["outcome"],"image_unavailable")

    @with_session
    async def test_corrections_are_judged_by_the_engine_and_recompute_the_graph(self):
        solved=(await self.call("tutor_example",example="sphere-section-chord")).structuredContent
        self.assertEqual(solved["status"],"solved")
        refused=(await self.call("tutor_apply_correction",task_id=solved["task_id"],revision=solved["revision"],
            corrections=[{"kind":"assert_value","target":"D","value":10}],
            clarification="Хорда має бути 10 мм.")).structuredContent
        self.assertEqual(refused["status"],"correction-refused")
        self.assertEqual(refused["correction"]["status"],"refuted")
        self.assertEqual(refused["correction"]["entries"][0]["actual"],"8")
        self.assertTrue(refused["scene_available"])
        self.assertIn("без змін",refused["message"])
        applied=(await self.call("tutor_apply_correction",task_id=refused["task_id"],revision=refused["revision"],
            corrections=[{"kind":"set_node","target":"H","values":["0","0","4"]}],
            clarification="Січна площина на висоті 4 мм.")).structuredContent
        self.assertEqual(applied["status"],"solved")
        self.assertEqual(applied["correction"]["status"],"applied")
        self.assertEqual(applied["outputs"]["D"]["exact"],"6")
        self.assertIn("8 → 6",applied["message"])
        stale=await self.session.call_tool("tutor_apply_correction",{
            "task_id":applied["task_id"],"revision":applied["revision"]-1,
            "corrections":[{"kind":"assert_value","target":"D","value":6}]})
        self.assertTrue(stale.isError)

    @with_session
    async def test_a_spec_field_correction_rebuilds_a_module_task(self):
        solved=(await self.call("tutor_solve_attachment",statement="Відрізок AB у трьох виглядах.",
            resolution={"mode":"geometry","spec":{"kind":"segment","a":{"x":0,"y":0,"z":0},
                                                  "b":{"x":30,"y":20,"z":10}}})).structuredContent
        fixed=(await self.call("tutor_apply_correction",task_id=solved["task_id"],revision=solved["revision"],
            corrections=[{"kind":"set_field","path":"b.z","value":15}],
            clarification="Кінець B на висоті 15 мм.")).structuredContent
        self.assertEqual(fixed["correction"]["status"],"applied")
        reopened=(await self.call("tutor_result",task_id=fixed["task_id"],include_scene=True)).structuredContent
        self.assertEqual(reopened["scene"]["task"]["b"]["z"],15)
        unknown=(await self.call("tutor_apply_correction",task_id=fixed["task_id"],revision=fixed["revision"],
            corrections=[{"kind":"set_field","path":"b.height","value":15}])).structuredContent
        self.assertEqual(unknown["status"],"correction-clarify")
        self.assertEqual(unknown["correction"]["entries"][0]["status"],"clarify")

    @with_session
    async def test_a_task_without_a_verified_result_cannot_be_corrected(self):
        draft=(await self.call("tutor_create_task",text="Умова без обчисленого розв'язку.")).structuredContent
        failed=await self.session.call_tool("tutor_apply_correction",{
            "task_id":draft["task_id"],"revision":draft["revision"],
            "corrections":[{"kind":"assert_value","target":"D","value":1}]})
        self.assertTrue(failed.isError)
