"""Run against the loopback MCP server. The browser emulates the MCP Apps host."""
import asyncio
from base64 import b64decode
from gzip import decompress
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from playwright.sync_api import expect, sync_playwright
from pydantic import AnyUrl

URL = os.environ.get("TUTOR_MCP_URL", "http://127.0.0.1:8787/mcp")


async def fixture():
    async with streamable_http_client(URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert any(t.name == "tutor_execute_plan" for t in tools.tools)
            result = await session.call_tool("tutor_example", {"example": "two-planes"})
            assert not result.isError, result
            cylinders = await session.call_tool("tutor_example", {"example": "cylinder-intersection"})
            assert not cylinders.isError, cylinders
            sheet = await session.call_tool("tutor_final_sheet", {
                "task_id": cylinders.structuredContent["task_id"],
                "options": {"format": "A3", "scale": "1:1", "helpers": True}})
            assert not sheet.isError, sheet.content
            assert sheet.meta["sheet"]["pdf"].startswith("JVBER")
            cone = await session.call_tool("tutor_example",{"example":"cone-gr0202-horizontal"})
            assert not cone.isError, cone.content
            cone_sheet = await session.call_tool("tutor_final_sheet",{
                "task_id":cone.structuredContent["task_id"],
                "options":{"format":"A3","orientation":"portrait","scale":"1:1","helpers":True}})
            assert not cone_sheet.isError, cone_sheet.content
            demo = await session.call_tool("tutor_example",{"example":"cad-flange"})
            assert not demo.isError, demo.content
            cad = await session.call_tool("tutor_solve_attachment", {
                "statement":"Вихідні розміри прочитані з фото у чаті.",
                "model_image":"visible_in_chat",
                "resolution":{"mode":"cad","spec":demo.structuredContent["scene"]["task"]["spec"]}})
            assert not cad.isError and cad.structuredContent["status"]=="solved", cad.content
            assert cad.structuredContent["diagnostics"]["files_read"]==0
            assert cad.structuredContent["diagnostics"]["mechanism"]=="structured"
            cad_sheet = await session.call_tool("tutor_final_sheet",{
                "task_id":cad.structuredContent["task_id"],
                "options":{"format":"A3","scale":"1:1","views":["front","top","right","section"]}})
            assert not cad_sheet.isError, cad_sheet.content
            sphere_demo=await session.call_tool("tutor_example",{"example":"sphere-cylinder"})
            assert not sphere_demo.isError, sphere_demo.content
            sphere=await session.call_tool("tutor_solve_attachment",{
                "statement":"Сфера Ø90, циліндр Ø60 × 100 з віссю через центр сфери.",
                "resolution":{"mode":"surface","spec":sphere_demo.structuredContent["scene"]["task"],
                              "condition_review":json.loads((Path(__file__).parent / "fixtures/verified_conditions.json").read_text(encoding="utf-8"))["centered_x"]},
                "model_image":"visible_in_chat"})
            assert not sphere.isError and sphere.structuredContent["outputs"]["closed_count"]["exact"]==2
            reopened = await session.call_tool("tutor_result", {"task_id":sphere.structuredContent["task_id"]})
            assert not reopened.isError and reopened.structuredContent["scene"] is None
            assert reopened.structuredContent["scene_available"]
            full = await session.call_tool("tutor_result", {"task_id":sphere.structuredContent["task_id"],
                                                           "include_scene": True})
            assert json.loads(decompress(b64decode(reopened.meta["scene_gzip"]))) == full.structuredContent["scene"]
            assert len(reopened.model_dump_json()) < len(full.model_dump_json()) // 3
            reference = {key: reopened.structuredContent[key] for key in ("task_id", "revision")}
            recovered = await session.call_tool("tutor_widget_scene", reference)
            assert not recovered.isError
            assert json.loads(decompress(b64decode(recovered.structuredContent["scene_gzip"]))) == full.structuredContent["scene"]
            assert len(recovered.model_dump_json()) < len(full.model_dump_json()) // 3
            assert (await session.call_tool("tutor_widget_scene", {
                **reference, "revision": reference["revision"] + 1,
            })).isError
            print(f"tutor_result bytes: {len(reopened.model_dump_json().encode())} compact, "
                  f"{len(full.model_dump_json().encode())} full", flush=True)
            fallback = await session.call_tool("tutor_result_fallback", {"task_id":sphere.structuredContent["task_id"]})
            assert not fallback.isError
            assert fallback.structuredContent["links"] == reopened.structuredContent["fallback"]
            sphere_sheet=await session.call_tool("tutor_final_sheet",{
                "task_id":sphere.structuredContent["task_id"],"options":{"format":"A3","scale":"1:1"}})
            assert not sphere_sheet.isError and sphere_sheet.meta["sheet"]["pdf"].startswith("JVBER")
            uris = {t.meta["ui"]["resourceUri"] for t in tools.tools if t.meta and "resourceUri" in t.meta.get("ui", {})}
            upload=next(t for t in tools.tools if t.name=="tutor_receive_photos")
            entry=next(t for t in tools.tools if t.name=="tutor_solve_attachment")
            assert set(entry.meta["ui"]["visibility"])=={"model","app"}
            assert entry.description.startswith("Головний вхід")
            assert upload.meta["openai/fileParams"]==["photos"] and "ui" not in upload.meta
            schema=upload.inputSchema
            items=schema["properties"]["photos"]["items"]["$ref"].split("/")[-1]
            file=schema["$defs"][items]
            assert set(file["required"])=={"download_url","file_id"}
            assert all(file["properties"][key]["type"]=="string"
                       for key in ("download_url","file_id","mime_type","file_name"))
            assert len(uris) == 1
            uri, = uris
            render_tool = next(t for t in tools.tools if t.name=="tutor_result")
            recovery_tool = next(t for t in tools.tools if t.name=="tutor_widget_scene")
            assert recovery_tool.meta["ui"] == {"visibility": ["app"]}
            assert render_tool.meta["openai/outputTemplate"] == render_tool.meta["ui"]["resourceUri"] == uri
            build = re.fullmatch(r"ui://engineering-graphics/tutor-v2-([0-9a-f]{12})\.html", uri)[1]
            assert uri in {str(r.uri) for r in (await session.list_resources()).resources}
            resource = await session.read_resource(AnyUrl(uri))
            assert resource.contents[0].mimeType == "text/html;profile=mcp-app"
            assert resource.contents[0].meta["ui"]["csp"]["resourceDomains"] == []
            assert not re.search(r"<(?:script|link|img)\b[^>]*\b(?:src|href)\s*=", resource.contents[0].text, re.I)
            assets = Path(__file__).resolve().parents[1] / "backend/app"
            template = (assets / "mcp_widget.html").read_text(encoding="utf-8-sig").replace(
                "/* INSERT_LABEL_LAYOUT */", (assets / "label_layout.js").read_text(encoding="utf-8-sig"))
            assert sha256(template.encode()).hexdigest()[:12] == build
            assert resource.contents[0].text == template.replace("__TUTOR_UI_BUILD__", build)
            print(f"MCP UI: {uri}; {resource.contents[0].mimeType}; verified build {build}", flush=True)
            return (resource.contents[0].text, result.model_dump(by_alias=True, mode="json", exclude_none=True),
                    cylinders.model_dump(by_alias=True, mode="json", exclude_none=True),
                    sheet.model_dump(by_alias=True, mode="json", exclude_none=True),
                    cone_sheet.model_dump(by_alias=True, mode="json", exclude_none=True),
                    cad.model_dump(by_alias=True, mode="json", exclude_none=True),
                    cad_sheet.model_dump(by_alias=True, mode="json", exclude_none=True),
                    sphere.model_dump(by_alias=True,mode="json",exclude_none=True),
                    sphere_sheet.model_dump(by_alias=True,mode="json",exclude_none=True),
                    reopened.model_dump(by_alias=True,mode="json",exclude_none=True),
                    recovered.structuredContent)


html, snapshot, cylinder_snapshot, final_sheet, cone_sheet, cad_snapshot, cad_sheet, sphere_snapshot, sphere_sheet, reopened, recovered = asyncio.run(fixture())
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 650, "height": 800})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_content('<iframe sandbox="allow-scripts allow-downloads" title="MCP Apps" style="width:100%;height:750px;border:0"></iframe>')
    page.evaluate("""([html, result, sheet]) => {
      const frame = document.querySelector("iframe");
      window.events = [];
      window.addEventListener("message", event => {
        if (event.source !== frame.contentWindow) return;
        const m = event.data;
        window.events.push(m);
        function send(data) { event.source.postMessage({jsonrpc:"2.0", ...data}, "*"); }
        if (m.method === "ui/initialize") {
          send({id:m.id, result:{protocolVersion:"2026-01-26",
            hostContext:{availableDisplayModes:["inline","fullscreen"],displayMode:"inline",theme:"light"}}});
        } else if (m.method === "ui/notifications/initialized") {
          send({method:"ui/notifications/tool-result",params:result});
        } else if (m.method === "ui/request-display-mode") {
          send({id:m.id,result:{mode:m.params.mode}});
        } else if (m.method === "ui/notifications/size-changed") {
          frame.style.height = Math.max(400, m.params.height) + "px";
        } else if (m.method === "ui/update-model-context") {
          send({id:m.id,result:{}});
        } else if (m.method === "tools/call" && m.params.name === "tutor_final_sheet") {
          send({id:m.id,result:sheet});
        } else if (m.method === "tools/call") {
          send({id:m.id,result:{...result,structuredContent:{...result.structuredContent,
            revision:result.structuredContent.revision+1,message:"Діагностична відповідь хоста."}}});
        }
      });
      const csp = `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:">`;
      frame.srcdoc = html.replace("<head>", "<head>"+csp).replace("<body>",`<body><script>
        window.openai={uploadFile:async file=>({fileId:"file_"+file.name}),
          setWidgetState:state=>{window.openai.widgetState=state}};
        </script>`);
    }""", [html, snapshot, final_sheet])
    ui = page.frame_locator("iframe")
    expect(ui.get_by_role("heading",name="Інженерна графіка — точний рушій")).to_be_visible()
    assert re.fullmatch("[0-9a-f]{12}", ui.locator("#ui-build code").inner_text())
    expect(ui.locator("#share-photos")).to_be_hidden()
    ui.get_by_text("Додати нові ракурси (необов’язково)",exact=True).click()
    ui.locator("#file").set_input_files([{"name":"front.png","mimeType":"image/png","buffer":b"host-mock"},
                                        {"name":"side.jpg","mimeType":"image/jpeg","buffer":b"host-mock"}])
    ui.locator("#share-photos").click()
    expect(ui.locator("#notice")).to_contain_text("Фото передано хосту")
    assert ui.locator("body").evaluate("()=>window.openai.widgetState.imageIds") == ["file_front.png","file_side.jpg"]
    expect(ui.get_by_role("button", name="Назад")).to_be_disabled()
    ui.get_by_role("button", name="Далі", exact=True).click()
    expect(ui.locator("#step")).to_contain_text("Крок 2/")
    ui.get_by_role("button", name="Повне креслення").click()
    point = ui.get_by_role("button", name="Π₃ · Профільна проєкція · точка H", exact=False)
    point.focus()
    point.press("Enter")
    expect(point).to_have_class("mark target selected")
    page.wait_for_function("""window.events.some(e => e.method === 'ui/update-model-context'
      && e.params.structuredContent.object_id.startsWith('right:marks:'))""")
    before = ui.locator("#svg").get_attribute("viewBox")
    ui.get_by_role("button", name="Збільшити масштаб").click()
    assert ui.locator("#svg").get_attribute("viewBox") != before
    ui.get_by_role("button", name="Розгорнути").click()
    expect(ui.get_by_role("button", name="Згорнути")).to_be_visible()
    assert not snapshot["structuredContent"]["ai_available"]
    assert page.evaluate("window.events.filter(e => e.method === 'tools/call').length") == 0
    page.evaluate("""result => document.querySelector("iframe").contentWindow.postMessage({
      jsonrpc:"2.0",method:"ui/notifications/tool-result",params:result},"*")""", cylinder_snapshot)
    expect(ui.locator("#step")).to_contain_text("Крок 9/9")
    expect(ui.locator("polyline.result.hidden").first).to_be_attached()
    expect(ui.locator("polyline.result:not(.hidden)").first).to_be_attached()
    expect(ui.locator("polyline.construction")).to_have_count(0)
    expect(ui.get_by_role("button", name="Π₃ · Профільна проєкція · точка P01B", exact=False)).to_be_attached()
    expect(ui.get_by_role("button", name="Показати готовий аркуш")).to_be_visible()
    def check_labels():
        labels = ui.locator("#svg .point-label")
        assert labels.count() > 0
        assert labels.evaluate_all("""nodes=>nodes.every((n,i)=>{
          const a=n.getBBox();return nodes.slice(i+1).every(m=>{
            const b=m.getBBox();return a.x+a.width<=b.x||b.x+b.width<=a.x||a.y+a.height<=b.y||b.y+b.height<=a.y;
          });
        })""")

    for theme in ("light","dark"):
        page.evaluate("""theme => document.querySelector("iframe").contentWindow.postMessage({
          jsonrpc:"2.0",method:"ui/notifications/host-context-changed",params:{theme}},"*")""",theme)
        expect(ui.locator("html")).to_have_attribute("data-theme",theme)
        expect(ui.locator("#svg text").first).to_have_css("fill", "rgb(238, 245, 247)" if theme=="dark" else "rgb(23, 54, 68)")
        expect(ui.locator("body")).to_have_css("background-color","rgb(32, 33, 35)" if theme=="dark" else "rgb(255, 255, 255)")
        for width in (1366,390):
            page.set_viewport_size({"width":width,"height":900})
            page.wait_for_timeout(150)
            check_labels()
            if os.environ.get("TUTOR_QA_DIR"):
                page.screenshot(full_page=True,path=os.path.join(os.environ["TUTOR_QA_DIR"],f"v2-{theme}-{width}.png"))
    ui.get_by_role("button", name="На початок", exact=True).click()
    expect(ui.locator("#step")).to_contain_text("Крок 1/9")
    ui.get_by_role("button", name="Далі", exact=True).click()
    expect(ui.get_by_role("button", name="Π₃ · Профільна проєкція · точка G01", exact=False)).to_be_attached()
    for width in (1366, 390):
        page.set_viewport_size({"width":width,"height":900})
        page.wait_for_timeout(150)
        check_labels()
        if os.environ.get("TUTOR_QA_DIR"):
            page.screenshot(path=os.path.join(os.environ["TUTOR_QA_DIR"],f"after-{width}.png"))
    ui.locator("#point-list").select_option(label=ui.locator('[data-point="G01"]').first.get_attribute("aria-label"))
    assert ui.locator('[data-point="G01"].selected').count() > 1
    ui.locator("#view").select_option("front")
    expect(ui.locator("#svg")).not_to_contain_text("Правий")
    ui.get_by_role("button", name="Показати готовий аркуш").click()
    expect(ui.locator("#sheet-preview svg")).to_have_attribute("width","420mm")
    expect(ui.locator("#sheet-notice")).to_contain_text("50 мм")
    ui.locator("#sheet-step").select_option("2")
    expect(ui.locator("#sheet-lines li").first).to_contain_text("Товщина")
    ui.locator("#sheet-ruler").select_option("distance")
    paper=ui.locator("#sheet-preview svg")
    paper.evaluate("""svg=>{for(const [x,y] of [[25,25],[75,25]]){
      const p=new DOMPoint(x,y).matrixTransform(svg.getScreenCTM());
      svg.dispatchEvent(new MouseEvent('click',{clientX:p.x,clientY:p.y}));
    }}""")
    expect(ui.locator("#sheet-measure")).to_contain_text("мм на аркуші")
    actual=float(re.search(r" · ([\d.]+) мм на аркуші",ui.locator("#sheet-measure").inner_text())[1])
    assert abs(actual-50)<2
    with page.expect_download() as download:
        ui.get_by_role("button",name="Завантажити PDF").click()
    assert download.value.suggested_filename == "engineering-drawing.pdf"
    with page.expect_download() as svg_download:
        ui.get_by_role("button",name="Завантажити SVG").click()
    assert svg_download.value.suggested_filename == "engineering-drawing.svg"
    page.evaluate("""result => document.querySelector("iframe").contentWindow.postMessage({
      jsonrpc:"2.0",method:"ui/notifications/tool-result",params:result},"*")""", cone_sheet)
    expect(paper).to_have_attribute("width","297mm")
    expect(paper.locator('circle[data-kind="given"]')).to_have_attribute("r","45.000000")
    expect(paper.locator('circle[data-kind="result"]')).to_have_attribute("r","22.500000")
    ui.locator("#sheet-ruler").select_option("angle")
    paper.evaluate("""svg=>{for(const [x,y] of [[25,25],[75,25],[75,75]]){
      const p=new DOMPoint(x,y).matrixTransform(svg.getScreenCTM());
      svg.dispatchEvent(new MouseEvent('click',{clientX:p.x,clientY:p.y}));
    }}""")
    expect(ui.locator("#sheet-measure")).to_contain_text("90.00°")
    for envelope in (cad_snapshot,cad_sheet):
        page.evaluate("""result => document.querySelector("iframe").contentWindow.postMessage({
          jsonrpc:"2.0",method:"ui/notifications/tool-result",params:result},"*")""",envelope)
        if envelope is cad_snapshot:
            expect(ui.locator("#svg")).to_contain_text("Розріз A–A")
            expect(ui.locator("#share-photos")).to_be_hidden()
            ui.get_by_text("Діагностика обробки",exact=True).click()
            expect(ui.locator("#route-status")).to_contain_text("прочитано: 0")
            with page.expect_download() as step:
                ui.locator("#save-step").click()
            assert step.value.path().read_bytes().startswith(b"ISO-10303-21;")
    expect(paper).to_have_attribute("width","420mm")
    legacy = browser.new_page()
    legacy.on("pageerror", lambda error: errors.append(str(error)))
    legacy.set_content('<iframe sandbox="allow-scripts" style="width:100%;height:800px"></iframe>')
    legacy.evaluate("""([html,envelope])=>{
      const bootstrap=JSON.stringify({toolOutput:envelope.structuredContent,toolResponseMetadata:{mcp_tool_result:envelope}})
        .replaceAll("<","\\u003c");
      document.querySelector("iframe").srcdoc=html.replace("<body>","<body><script>window.openai="+bootstrap+";</script>");
    }""", [html,reopened])
    legacy_ui=legacy.frame_locator("iframe")
    expect(legacy_ui.locator("#step")).to_contain_text("Крок 1/8")
    expect(legacy_ui.locator("#svg polyline.given").first).to_be_attached()
    for delivery in ("input-only", "summary-only", "no-data"):
        remount = browser.new_page()
        remount.on("pageerror", lambda error: errors.append(str(error)))
        remount.set_content('<iframe sandbox="allow-scripts" style="width:100%;height:800px"></iframe>')
        remount.evaluate("""([html, summary, recovered, delivery]) => {
          const frame = document.querySelector("iframe");
          window.calls = [];
          window.addEventListener("message", event => {
            if (event.source !== frame.contentWindow) return;
            const m = event.data;
            const send = payload => event.source.postMessage({jsonrpc:"2.0", ...payload}, "*");
            if (m.method === "ui/initialize") send({id:m.id,result:{hostContext:{theme:"dark"}}});
            if (m.method === "ui/notifications/initialized" && delivery !== "no-data") {
              send({method:"ui/notifications/tool-input",
                    params:{arguments:{task_id:summary.task_id}}});
              if (delivery === "summary-only") {
                send({method:"ui/notifications/tool-result",params:{structuredContent:summary}});
              }
            }
            if (m.method === "tools/call") {
              window.calls.push(m.params);
              if (delivery === "summary-only" && window.calls.length === 1) {
                send({id:m.id,error:{code:-32603,message:"Temporary host failure"}});
              } else {
                send({id:m.id,result:{structuredContent:recovered}});
                // A delayed duplicate summary must not blank the recovered drawing.
                send({method:"ui/notifications/tool-result",params:{structuredContent:summary}});
              }
            }
          });
          frame.srcdoc=html;
        }""", [html, reopened["structuredContent"], recovered, delivery])
        restored = remount.frame_locator("iframe")
        if delivery == "no-data":
            expect(restored.locator("#status")).to_have_text("Дані креслення не надійшли до картки.", timeout=9000)
            expect(restored.locator("#retry-scene")).to_be_hidden()
            assert remount.evaluate("window.calls") == []
        else:
            args = {"task_id": recovered["task_id"]}
            if delivery == "summary-only":
                expect(restored.locator("#retry-scene")).to_be_visible()
                restored.locator("#retry-scene").click()
                args["revision"] = recovered["revision"]
            expect(restored.locator("#step")).to_contain_text("Крок 1/8")
            expect(restored.locator("#svg polyline.given").first).to_be_attached()
            expect(restored.locator("#retry-scene")).to_be_hidden()
            assert remount.evaluate("window.calls") == [
                {"name": "tutor_widget_scene", "arguments": args}
            ] * (2 if delivery == "summary-only" else 1)
        remount.close()
    viewer=browser.new_page()
    viewer.on("pageerror", lambda error: errors.append(str(error)))
    links=reopened["structuredContent"]["fallback"]
    assert viewer.goto(links["viewer"]).ok
    expect(viewer.locator("#step")).to_contain_text("Крок 1/8")
    for kind,content_type in (("scene","application/json"),("svg","image/svg+xml"),("pdf","application/pdf")):
        response=viewer.request.get(links[kind])
        assert response.ok and content_type in response.headers["content-type"]
    viewer.get_by_role("button",name="Показати готовий аркуш").click()
    expect(viewer.locator("#sheet-preview svg")).to_be_visible()
    assert not errors, errors
    expect(paper.locator('polyline[data-kind="hatch"]').first).to_be_attached()
    with page.expect_download() as pdf:
        ui.locator("#save-pdf").click()
    assert pdf.value.path().read_bytes().startswith(b"%PDF")
    page.evaluate("""result => document.querySelector("iframe").contentWindow.postMessage({
      jsonrpc:"2.0",method:"ui/notifications/tool-result",params:result},"*")""",sphere_snapshot)
    expect(ui.locator("#step")).to_contain_text("Крок 1/8")
    ui.get_by_role("button",name="Далі",exact=True).click()
    expect(ui.locator("#step")).to_contain_text("z = -30 мм")
    expect(ui.locator("#svg polyline.construction").first).to_be_attached()
    expect(ui.locator("#svg .guide").first).to_be_attached()
    ui.get_by_role("button",name="Повне креслення").click()
    expect(ui.locator("#svg polyline.result.hidden").first).to_be_attached()
    expect(ui.locator("#svg polyline.result:not(.hidden)").first).to_be_attached()
    page.evaluate("""result => document.querySelector("iframe").contentWindow.postMessage({
      jsonrpc:"2.0",method:"ui/notifications/tool-result",params:result},"*")""",sphere_sheet)
    expect(paper).to_have_attribute("width","420mm")
    if os.environ.get("TUTOR_QA_DIR"):
        page.set_viewport_size({"width":1366,"height":1000})
        ui.locator("#sheet-preview").scroll_into_view_if_needed()
        page.screenshot(path=os.path.join(os.environ["TUTOR_QA_DIR"],"mcp-sheet.png"))
    browser.close()
print("PASS real Streamable HTTP and MCP Apps widget in a local Chromium host")
