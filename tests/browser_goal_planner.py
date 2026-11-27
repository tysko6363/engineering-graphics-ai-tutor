"""Live deterministic goal planning -> real MCP widget -> PDF and React. No AI requests."""
import asyncio
from base64 import b64decode
from io import BytesIO
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from playwright.sync_api import sync_playwright, expect
from pypdf import PdfReader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"backend"))
from app.goal_examples import EXAMPLES


async def fixtures():
    snapshots=[]
    async with streamable_http_client("http://127.0.0.1:8787/mcp") as (read,write,_):
        async with ClientSession(read,write) as client:
            await client.initialize()
            for key,(text,problem) in EXAMPLES.items():
                result=await client.call_tool("tutor_solve_attachment",{
                    "statement":text,"resolution":{"mode":"goals","spec":problem.model_dump()}})
                assert not result.isError,result.content
                snap=result.structuredContent
                assert snap["status"]=="solved"
                reopened=await client.call_tool("tutor_result",{"task_id":snap["task_id"],"include_scene":True})
                assert not reopened.isError,reopened.content
                assert reopened.structuredContent["scene"]["planning"]["trace"]
                sheet=await client.call_tool("tutor_final_sheet",{"task_id":snap["task_id"],
                    "options":{"format":"A3","scale":"1:1"}})
                assert not sheet.isError,sheet.content
                snapshots.append((key,reopened.structuredContent,sheet.meta["sheet"]))
    return snapshots


results=asyncio.run(fixtures())
directory=Path(os.environ.get("TUTOR_QA_DIR","output/goal-planning"))
directory.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch()
    for key,snapshot,sheet in results:
        page=browser.new_page(viewport={"width":1100,"height":1000})
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        assert page.goto(snapshot["fallback"]["viewer"]).ok
        expect(page.locator("#step")).to_contain_text("Крок 1/")
        expect(page.locator("#planning")).to_be_visible()
        page.locator("#planning summary").click()
        expect(page.locator("#planning-steps li").first).to_be_visible()
        for index,frame in enumerate(snapshot["scene"]["steps"]):
            if index: page.get_by_role("button",name="Далі",exact=True).click()
            expect(page.locator("#step")).to_contain_text(frame["title"])
        for theme in ("light","dark"):
            page.emulate_media(color_scheme=theme)
            page.screenshot(path=str(directory/f"{key}-{theme}.png"),full_page=True)
        page.get_by_role("button",name="Показати готовий аркуш").click()
        expect(page.locator("#sheet-preview svg")).to_be_visible()
        raw=b64decode(sheet["pdf"])
        pdf=PdfReader(BytesIO(raw)).pages[0]
        assert abs(float(pdf.mediabox.width)*25.4/72-420)<1e-4
        (directory/f"{key}.pdf").write_bytes(raw)
        (directory/f"{key}.svg").write_text(sheet["svg"],encoding="utf-8")
        (directory/f"{key}.json").write_text(json.dumps(snapshot,ensure_ascii=False),encoding="utf-8")
        assert not errors,errors
        print(f"PASS {key}: {snapshot['fallback']['viewer']}",flush=True)
        page.close()
    page=browser.new_page(viewport={"width":1100,"height":1000})
    page.goto("http://127.0.0.1:5173")
    page.get_by_role("button",name="Чат із репетитором",exact=True).click()
    for i in range(1,5):
        page.get_by_role("button",name=f"Планування {i}",exact=True).click()
        expect(page.get_by_text("Демонстрація планування:",exact=False)).to_be_visible()
        expect(page.get_by_role("heading",name="Точні результати")).to_be_visible()
        page.get_by_role("button",name="Показати повний розв’язок").click()
        expect(page.get_by_role("img",name="Проєкції геометричної задачі")).to_be_visible()
    browser.close()
print("PASS local React goal-planning examples")
