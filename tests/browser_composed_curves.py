"""Live MCP -> actual widget HTML -> Chromium; no model or paid requests."""
import asyncio
from base64 import b64decode
import json
import os
from pathlib import Path
import sys
from io import BytesIO
from xml.etree import ElementTree

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from playwright.sync_api import sync_playwright, expect
from pydantic import AnyUrl
from pypdf import PdfReader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"backend"))
from app.construction_examples import COMPOSED_EXAMPLES


async def fixtures():
    results=[]
    async with streamable_http_client("http://127.0.0.1:8787/mcp") as (read,write,_):
        async with ClientSession(read,write) as client:
            await client.initialize()
            tools={t.name:t for t in (await client.list_tools()).tools}
            uri=tools["tutor_solve_attachment"].meta["ui"]["resourceUri"]
            resource=(await client.read_resource(AnyUrl(uri))).contents[0]
            assert resource.mimeType=="text/html;profile=mcp-app"
            catalog=(await client.call_tool("tutor_catalog",{"family":"plan"})).structuredContent
            assert "circle_circle" in catalog["operations"] and "length" in catalog["literals"]
            for key,(statement,graph) in COMPOSED_EXAMPLES.items():
                solved=await client.call_tool("tutor_solve_attachment",{
                    "statement":statement,"resolution":{"mode":"plan","spec":graph.model_dump()}})
                assert not solved.isError,solved.content
                assert solved.structuredContent["status"]=="solved"
                result=await client.call_tool("tutor_result",{"task_id":solved.structuredContent["task_id"],"include_scene":True})
                assert not result.isError,result.content
                sheet=await client.call_tool("tutor_final_sheet",{"task_id":solved.structuredContent["task_id"],
                    "options":{"format":"A3","scale":"1:1"}})
                assert not sheet.isError,sheet.content
                results.append((key,result.structuredContent,sheet.meta["sheet"]))
            return resource.text,results


html,results=asyncio.run(fixtures())
directory=Path(os.environ.get("TUTOR_QA_DIR","output/composed-curves"))
directory.mkdir(parents=True,exist_ok=True)
(directory/"resource.html").write_text(html,encoding="utf-8")
with sync_playwright() as p:
    browser=p.chromium.launch()
    for key,result,sheet in results:
        page=browser.new_page(viewport={"width":1100,"height":1000})
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        assert page.goto(result["fallback"]["viewer"]).ok
        expect(page.locator("#step")).to_contain_text("Крок 1/")
        page.get_by_role("button",name="Далі",exact=True).click()
        expect(page.locator("#step")).to_contain_text("Крок 2/")
        page.get_by_role("button",name="Повне креслення",exact=True).click()
        total=len(result["scene"]["steps"])
        expect(page.locator("#step")).to_contain_text(f"Крок {total}/{total}")
        for theme in ["light","dark"]:
            page.emulate_media(color_scheme=theme)
            page.screenshot(path=str(directory/f"{key}-{theme}.png"),full_page=True)
        page.get_by_role("button",name="Показати готовий аркуш").click()
        expect(page.locator("#sheet-preview svg")).to_be_visible()
        assert not errors,errors
        assert b64decode(sheet["pdf"]).startswith(b"%PDF-")
        root=ElementTree.fromstring(sheet["svg"])
        assert (root.get("width"),root.get("height"))==("420mm","297mm")
        pdfpage=PdfReader(BytesIO(b64decode(sheet["pdf"]))).pages[0]
        assert abs(float(pdfpage.mediabox.width)*25.4/72-420)<1e-4
        assert abs(float(pdfpage.mediabox.height)*25.4/72-297)<1e-4
        (directory/f"{key}.pdf").write_bytes(b64decode(sheet["pdf"]))
        (directory/f"{key}.svg").write_text(sheet["svg"],encoding="utf-8")
        (directory/f"{key}.json").write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8")
        print(f"PASS {key}: {total} steps; {result['fallback']['viewer']}",flush=True)
        page.close()
    page=browser.new_page(viewport={"width":1100,"height":1000})
    page.goto("http://127.0.0.1:5173")
    page.get_by_role("button",name="Чат із репетитором",exact=True).click()
    for number in range(4,8):
        page.get_by_role("button",name=f"Приклад {number}",exact=True).click()
        expect(page.get_by_role("heading",name="Точні результати")).to_be_visible()
        page.get_by_role("button",name="Показати повний розв’язок").click()
        expect(page.get_by_role("img",name="Проєкції геометричної задачі")).to_be_visible()
    print("PASS all four composed graphs in the local React chat",flush=True)
    browser.close()
