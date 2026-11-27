"""Real MCP illustration route and Chromium: assumptions remain visible everywhere."""
import asyncio
from base64 import b64decode
from copy import deepcopy
import json
import os
from pathlib import Path

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from playwright.sync_api import sync_playwright, expect


async def fixture():
    facts=deepcopy(json.loads((Path(__file__).parent/"fixtures/verified_conditions.json").read_text(encoding="utf-8"))["left_aligned_y"])
    descriptions={
        "cylinder.axis":"Для навчального прикладу вісь циліндра перпендикулярна фронтальній площині.",
        "front.alignment":"За рисунком прийнято суміщення лівих країв кіл; окремого розміру зміщення немає.",
        "front.height_offset":"У навчальній схемі центри кіл прийнято на одній висоті.",
        "top.depth_offset":"У навчальній схемі середину довжини циліндра суміщено з центром сфери за глибиною.",
    }
    for fact in facts["facts"]:
        if fact["key"] in descriptions:
            fact.update(source="assumption",evidence=descriptions[fact["key"]])
    async with streamable_http_client("http://127.0.0.1:8787/mcp") as (read,write,_):
        async with ClientSession(read,write) as client:
            await client.initialize()
            result=await client.call_tool("tutor_solve_attachment",{
                "statement":"Покажи як відтворити побудову методом січних площин. Діаметри 90 і 60, довжина 100; точні координати не потрібні.",
                "resolution":{"mode":"surface","purpose":"illustration","condition_review":facts}})
            assert not result.isError,result.content
            assert result.structuredContent["status"]=="illustration"
            paper=await client.call_tool("tutor_final_sheet",{"task_id":result.structuredContent["task_id"],
                "options":{"format":"A3","scale":"1:1","title":"Навчальна побудова · сфера та циліндр"}})
            assert not paper.isError,paper.content
            assert "НАВЧАЛЬНА СХЕМА ЗА ПРИПУЩЕННЯМИ" in paper.meta["sheet"]["svg"]
            return result.structuredContent,paper.meta["sheet"]


snapshot,sheet=asyncio.run(fixture())
directory=Path(os.environ.get("TUTOR_QA_DIR","output/illustration-review"))
directory.mkdir(parents=True,exist_ok=True)
(directory/"drawing.pdf").write_bytes(b64decode(sheet["pdf"]))
(directory/"drawing.svg").write_text(sheet["svg"],encoding="utf-8")
(directory/"result.json").write_text(json.dumps(snapshot,ensure_ascii=False),encoding="utf-8")
with sync_playwright() as p:
    browser=p.chromium.launch()
    page=browser.new_page(viewport={"width":1000,"height":1100})
    errors=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    assert page.goto(snapshot["fallback"]["viewer"]).ok
    expect(page.locator("#status")).to_contain_text("Навчальна побудова за припущеннями")
    expect(page.locator("#illustration-note")).to_be_visible()
    expect(page.locator("#illustration-note")).to_contain_text("суміщення лівих країв")
    expect(page.locator("#step")).to_contain_text("Крок 1/29")
    page.get_by_role("button",name="Далі",exact=True).click()
    expect(page.locator("#step")).to_contain_text("μᵢ")
    page.get_by_role("button",name="Повне креслення",exact=True).click()
    expect(page.locator("#step")).to_contain_text("Крок 29/29")
    page.screenshot(path=str(directory/"lesson.png"),full_page=True)
    page.get_by_role("button",name="Показати готовий аркуш").click()
    expect(page.locator("#sheet-preview svg")).to_contain_text("НАВЧАЛЬНА СХЕМА ЗА ПРИПУЩЕННЯМИ")
    assert not errors,errors
    browser.close()
print("PASS illustration opens a computed lesson; assumptions and export warnings stay visible")
print("Viewer: "+snapshot["fallback"]["viewer"])
