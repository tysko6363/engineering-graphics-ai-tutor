"""Acceptance test for a photographed variant and the three teaching modes."""
from io import BytesIO
import math
import os
from urllib.parse import parse_qs, urlsplit

from PIL import Image
from playwright.sync_api import expect, sync_playwright


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 390, "height": 844})
    base = os.environ.get("TUTOR_URL", "http://127.0.0.1:5173")
    fixture = page.request.get(f"{base}/api/photo/demo/b").json()["recognition"]
    fixture.update(
        kind="round-section", selected_variant=17, available_variants=[16, 17, 18],
        variant_evidence="Wariant 17 | R=5 | H=10 | x=2", source_views=["Вигляд спереду"],
    )
    fixture["inputs"].update(solid="cone", operation="section", radius=5, height=10,
                             center={"x": 0, "y": 0, "z": 0},
                             plane_origin={"x": 2, "y": 0, "z": 0},
                             plane_normal={"x": 1, "y": 0, "z": 0})
    requests = []

    def analyze(route):
        params = parse_qs(urlsplit(route.request.url).query)
        requests.append(params)
        selected = params.get("variant") == ["17"]
        recognition = fixture if selected else {**fixture, "kind": "unclear", "selected_variant": None}
        route.fulfill(json={"source": "photo", "status": "ready" if selected else "needs-clarification",
                            "selection_required": not selected, "recognition": recognition,
                            "clarifications": [] if selected else ["Виберіть потрібний варіант."]})

    page.route("**/api/photo/analyze*", analyze)
    page.goto(base)
    page.get_by_role("button", name="Розв’язати з фотографії").click()
    buffer = BytesIO()
    Image.new("RGB", (160, 100), "white").save(buffer, "PNG")
    page.get_by_label("Завантажити фото").set_input_files(
        {"name": "variants.png", "mimeType": "image/png", "buffer": buffer.getvalue()})
    analyze_button = page.get_by_role("button", name="Аналізувати фото")
    expect(analyze_button).to_be_disabled()
    page.get_by_role("checkbox", name="Підтверджую один платний запит").check()
    analyze_button.click()
    expect(page.get_by_text("Виберіть потрібний варіант.")).to_be_visible()
    expect(analyze_button).to_be_disabled()
    confirm = page.get_by_role("button", name="Підтвердити й розв’язати")
    expect(confirm).to_have_count(0)
    page.get_by_role("button", name="Варіант №17", exact=True).click()
    page.get_by_role("button", name="Виділити ділянку").click()
    preview = page.get_by_role("img", name="Попередній перегляд завдання")
    preview.scroll_into_view_if_needed()
    bounds = preview.bounding_box()
    x, y = bounds["x"], bounds["y"]
    page.mouse.move(x + 24, y + 20)
    page.mouse.down()
    page.mouse.move(x + 136, y + 80, steps=3)
    page.mouse.up()
    page.get_by_role("checkbox", name="Підтверджую один платний запит").check()
    analyze_button.click()
    expect(page.get_by_text("Варіант №17 · Wariant 17", exact=False)).to_be_visible()
    page.get_by_text("Діагностика розпізнавання", exact=True).click()
    expect(page.get_by_text("Параметри з фото до перевірки:", exact=True)).to_be_visible()
    assert requests == [{"confirm": ["true"]}, {"variant": ["17"], "crop": ["150,200,850,800"], "confirm": ["true"]}]
    expect(page.get_by_label("Геометричне тіло", exact=True)).to_have_value("cone")
    confirm.click()
    expect(page.get_by_text("ГОТОВЕ КРЕСЛЕННЯ", exact=True)).to_be_visible()
    page.get_by_text("Діагностика математичного розв’язку", exact=True).click()
    expect(page.get_by_text("Параметри, які отримав рушій:", exact=True)).to_be_visible()
    expect(page.get_by_text("Обчислений результат:", exact=True)).to_be_visible()
    page.get_by_label("Додати еталонне креслення").set_input_files(
        {"name": "reference.png", "mimeType": "image/png", "buffer": buffer.getvalue()})
    reference = page.get_by_role("img", name="Завантажене еталонне креслення")
    expect(reference).to_be_visible()
    assert reference.get_attribute("src").startswith("blob:")
    page.get_by_role("button", name="Прибрати еталон").click()
    expect(reference).to_have_count(0)
    drawing = page.get_by_role("img", name="Проєкції геометричної задачі")
    profile = drawing.locator('[data-view="right"]')
    expect(profile.locator('polygon[data-role="result"]')).to_have_count(1)
    expect(drawing.locator('[data-role="construction"]')).to_have_count(0)
    page.get_by_role("button", name="Покрокова побудова", exact=True).click()
    expect(profile.locator('polygon[data-role="result"]')).to_have_count(0)
    page.get_by_role("button", name="Наступний крок").click()
    expect(drawing.locator('[data-role="construction"]').first).to_be_attached()
    page.get_by_role("button", name="Для ватману", exact=True).click()
    expect(page.get_by_role("heading", name="Інструменти")).to_be_visible()
    expect(page.get_by_text("радіуса 5 мм", exact=False)).to_be_visible()
    page.get_by_role("button", name="Автоматичний розв’язок").click()
    expect(page.get_by_text("Гіперболічний переріз", exact=True)).to_be_visible()
    assert any(math.isclose(float(mark.get_attribute("data-v")), -6)
               for mark in profile.locator("circle").all())

    page.get_by_role("button", name="Еталонні задачі", exact=True).click()
    page.get_by_role("button", name="Розв’язати еталон").click()
    expect(drawing.locator('[data-view="right"] circle')).to_have_attribute("data-u", "3")
    browser.close()
    print("PASS photo variant selection, manual crop, solver, three modes and benchmark library")
