"""Offline construction demos and a mocked chat follow-up in Chromium."""
import os

from playwright.sync_api import expect, sync_playwright


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.goto(os.environ.get("TUTOR_URL", "http://127.0.0.1:5173"))
    page.get_by_role("button", name="Чат із репетитором", exact=True).click()
    page.get_by_role("button", name="Приклад 2", exact=True).click()
    expect(page.get_by_role("heading", name="Точні результати")).to_be_visible()
    expect(page.get_by_text('H · ["2","3","7"]', exact=True)).to_be_visible()
    page.get_by_role("button", name="Показати повний розв’язок").click()
    drawing = page.get_by_role("img", name="Проєкції геометричної задачі")
    expect(drawing.locator('[data-view="front"] circle[data-label="H"]')).to_have_attribute("data-v", "-7")
    expect(drawing.locator('[data-view="right"] circle[data-label="H"]')).to_have_attribute("data-u", "-3")

    requests = []

    def reply(route):
        requests.append(route.request.post_data_json)
        route.fulfill(json={"status": "explain", "message": "H належить обом площинам.",
                            "plan": None, "result": None})

    page.route("**/api/construction/chat", reply)
    page.get_by_label("Ваше повідомлення").fill("Чому точка H лежить на прямій?")
    submit = page.get_by_role("button", name="Надіслати", exact=True)
    expect(submit).to_be_disabled()
    page.get_by_role("checkbox", name="Підтверджую один запит до OpenAI").check()
    submit.click()
    expect(page.get_by_text("H належить обом площинам.", exact=True)).to_be_visible()
    assert len(requests) == 1 and requests[0]["previous_plan"]["outputs"] == ["AB", "H", "AH"]
    expect(drawing.locator('[data-view="right"] circle[data-label="H"]')).to_have_count(1)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    browser.close()
    print("PASS compositional construction in Chromium: exact result, three views, contextual follow-up")
