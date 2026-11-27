"""Live MCP and Chromium check of an explicitly specified left-aligned case.

This is a geometric control, not proof of an unlabelled offset in a photograph.
"""
import asyncio
from base64 import b64decode
import json
import os
from pathlib import Path

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from playwright.sync_api import sync_playwright, expect


async def solve():
    async with streamable_http_client("http://127.0.0.1:8787/mcp") as (read, write, _):
        async with ClientSession(read, write) as client:
            await client.initialize()
            result = await client.call_tool("tutor_solve_attachment", {
                "statement":"Контроль прочитання варіанта 3: ліві краї кіл суміщені. "
                            "Це явно задана умова контрольної побудови; на фото зсув не підписано.",
                "resolution":{"mode":"surface","condition_review":json.loads((Path(__file__).parent/"fixtures/verified_conditions.json").read_text(encoding="utf-8"))["left_aligned_y"],"placement_evidence":
                    "Для цього контрольного прикладу явно задано суміщення лівих країв; x=45−30=15.",
                    "spec":{"kind":"sphere-cylinder","sphere_center":{"x":0,"y":0,"z":0},"sphere_radius":45,
                            "cylinder":{"start":{"x":15,"y":-50,"z":0},
                                        "end":{"x":15,"y":50,"z":0},"radius":30},
                            "views":["front","top"]}}})
            assert not result.isError, result.content
            sheet = await client.call_tool("tutor_final_sheet",{
                "task_id":result.structuredContent["task_id"],
                "options":{"format":"A3","scale":"1:1","helpers":True,
                           "title":"Варіант 3 · Ø90 / Ø60 × 100 · ліві краї суміщені"}})
            assert not sheet.isError, sheet.content
            return result.structuredContent, sheet.meta["sheet"]


result, sheet = asyncio.run(solve())
directory=Path(os.environ.get("TUTOR_QA_DIR","output/variant3-review"))
directory.mkdir(parents=True,exist_ok=True)
(directory/"variant3.svg").write_text(sheet["svg"],encoding="utf-8")
(directory/"variant3.pdf").write_bytes(b64decode(sheet["pdf"]))
(directory/"result.json").write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8")
with sync_playwright() as p:
    browser=p.chromium.launch()
    page=browser.new_page(viewport={"width":1000,"height":1100})
    errors=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    assert page.goto(result["fallback"]["viewer"]).ok
    assert result["condition_review"]["status"]=="conditions_checked"
    page.locator("#condition-review summary").click()
    expect(page.locator("#condition-status")).to_contain_text("Читання фото повідомлене моделлю")
    expect(page.locator("#condition-facts")).to_contain_text("Діаметр сфери")
    page.locator("#condition-review summary").click()
    # The first plane cannot reveal result points before the section curves exist.
    next_button=page.get_by_role("button",name="Далі",exact=True)
    next_button.click()
    expect(page.locator("#step")).to_contain_text("μᵢ")
    next_button.click()
    expect(page.locator("#step")).to_contain_text("μ₁")
    expect(page.locator('#svg [data-point="1"]')).to_have_count(0)
    next_button.click()
    expect(page.locator("#step")).to_contain_text("a₁")
    expect(page.locator('#svg [data-point="1"]')).to_have_count(0)
    next_button.click()
    expect(page.locator("#svg .guide").first).to_be_attached()
    next_button.click()
    expect(page.locator('#svg [data-point="1"]')).to_have_count(1)
    next_button.click()
    expect(page.locator('#svg [data-point="1"]')).to_have_count(2)
    page.screenshot(path=str(directory/"plane-transfer.png"),full_page=True)
    page.get_by_role("button",name="Повне креслення",exact=True).click()
    expect(page.locator("#svg")).not_to_contain_text("Π₃")
    expect(page.locator("#svg .guide").first).to_be_attached()
    expect(page.locator("#svg .construction").first).to_be_attached()
    labels=page.locator("#svg .point-label").all_text_contents()
    assert labels and not any("H1." in label or " +" in label for label in labels)
    assert any(" = " in label for label in labels), labels
    assert any("μ" in label for label in labels),labels
    page.screenshot(path=str(directory/"lesson.png"),full_page=True)
    page.get_by_role("button",name="Показати готовий аркуш").click()
    expect(page.locator("#sheet-preview svg")).to_be_visible()
    page.locator('[name="format"]').select_option("A3")
    page.locator('[name="scale"]').fill("1:1")
    page.locator('[name="title"]').fill("Варіант 3 · Ø90 / Ø60 × 100 · ліві краї суміщені")
    page.locator("#generate-sheet").click()
    expect(page.locator("#sheet-preview svg")).to_have_attribute("width","420mm")
    expect(page.locator("#sheet-preview svg")).not_to_contain_text("Профільна")
    page.locator("#sheet-preview").screenshot(path=str(directory/"sheet.png"))
    assert not errors, errors
    browser.close()
print("PASS left-aligned lesson, explicit coincident labels, guides and two-view A3 SVG/PDF")
print("Viewer: "+result["fallback"]["viewer"])
