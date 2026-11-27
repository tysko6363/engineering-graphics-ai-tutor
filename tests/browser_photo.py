"""Browser coverage for the photo workflow, with the recognition route mocked."""
import os
from io import BytesIO

from PIL import Image
from playwright.sync_api import expect, sync_playwright


def image_file(name, format_name, mime_type):
    buffer = BytesIO()
    Image.new("RGB", (40, 40), "white").save(buffer, format_name)
    return {"name": name, "mimeType": mime_type, "buffer": buffer.getvalue()}


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 390, "height": 844})
    base_url = os.environ.get("TUTOR_URL", "http://127.0.0.1:5173")
    demo_b = page.request.get(f"{base_url}/api/photo/demo/b").json()
    recognized = demo_b["recognition"]
    recognized["language"] = "pl"
    recognized["transcription"] = "Wyznacz punkt przecięcia prostej z płaszczyzną."
    recognized["inputs"]["b"]["z"] = None
    recognized["inputs"]["a"]["z"] = 20
    mocked = {"source": "photo", "status": "needs-clarification", "recognition": recognized,
              "clarifications": ["Уточніть висоту точки B."]}
    uploads = []
    solves = []

    def fake_recognition(route):
        uploads.append((route.request.headers["content-type"], route.request.post_data_buffer))
        route.fulfill(json=mocked)

    def record_solve(route):
        solves.append(route.request.post_data_json)
        route.continue_()

    page.route("**/api/photo/analyze*", fake_recognition)
    page.route("**/api/geometry/solve", record_solve)
    page.goto(base_url)
    page.get_by_role("button", name="Розв’язати з фотографії").click()
    upload = page.get_by_label("Завантажити фото")
    analyze = page.get_by_role("button", name="Аналізувати фото")
    confirm = page.get_by_role("button", name="Підтвердити й розв’язати")
    preview = page.get_by_role("img", name="Попередній перегляд завдання")
    drawing = page.get_by_role("img", name="Проєкції геометричної задачі")

    upload.set_input_files({"name": "bad.txt", "mimeType": "text/plain", "buffer": b"bad"})
    expect(page.get_by_role("alert")).to_contain_text("JPG")
    expect(analyze).to_be_disabled()
    photo = image_file("zadanie.png", "PNG", "image/png")
    upload.set_input_files(photo)
    expect(preview).to_be_visible()
    page.get_by_role("checkbox", name="Підтверджую один платний запит").check()
    analyze.click()
    expect(page.get_by_text("Уточніть висоту точки B.")).to_be_visible()
    assert uploads == [("image/png", photo["buffer"])]
    page.get_by_text("Текст з фото · Польська").click()
    expect(page.get_by_text(recognized["transcription"], exact=True)).to_be_visible()
    expect(drawing).to_have_count(0)
    assert solves == []
    expect(page.get_by_label("Точка B, мм z")).to_have_value("")
    confirm.click()
    assert solves == []
    page.get_by_label("Точка A, мм z").fill("10")
    page.get_by_label("Точка B, мм z").fill("70")
    confirm.click()
    page.get_by_role("button", name="Показати повний розв’язок").click()
    expect(drawing.locator('[data-view="front"] circle[data-label="P"]')).to_have_attribute("data-v", "-40")
    expect(page.get_by_role("list", name="Координати результату в міліметрах")).to_have_text("(40; 30; 40) мм")
    assert solves[0]["a"]["z"] == 10 and solves[0]["b"]["z"] == 70

    mocked["status"] = "unsupported"
    mocked["recognition"]["kind"] = "unsupported"
    upload.set_input_files(image_file("inne.webp", "WEBP", "image/webp"))
    expect(drawing).to_have_count(0)
    expect(preview).to_be_visible()
    page.get_by_role("checkbox", name="Підтверджую один платний запит").check()
    analyze.click()
    expect(page.get_by_text("Тип задачі поки не підтримується")).to_be_visible()
    expect(confirm).to_have_count(0)
    assert uploads[-1][0] == "image/webp"

    for label, kind, selector in [
        ("A · Відрізок", "segment", '[data-view="top"] polyline[data-role="result"]'),
        ("B · Пряма й площина", "line-plane", '[data-view="top"] circle[data-label="P"]'),
        ("C · Переріз", "section", '[data-view="top"] polygon[data-role="result"]'),
    ]:
        page.get_by_role("button", name=label, exact=True).click()
        expect(page.get_by_text("Демонстраційні дані", exact=True)).to_be_visible()
        confirm.click()
        page.get_by_role("button", name="Показати повний розв’язок").click()
        expect(drawing.locator(selector)).to_have_count(1)
        assert solves[-1]["kind"] == kind
    assert len(uploads) == 2
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    browser.close()
    print("PASS photo in Chromium: upload, Polish text, corrections, unsupported, demos and real SVG")
