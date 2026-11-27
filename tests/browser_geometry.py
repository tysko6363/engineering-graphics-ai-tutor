"""Run with both servers up and Playwright Chromium installed."""
import math
import os

from playwright.sync_api import expect, sync_playwright


def svg_points(stroke):
    return [tuple(map(float, pair.split(","))) for pair in stroke.get_attribute("points").split()]


def center(mark):
    return float(mark.get_attribute("cx")), float(mark.get_attribute("cy"))


with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 390, "height": 844})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(os.environ.get("TUTOR_URL", "http://127.0.0.1:5173"))
    page.get_by_role("button", name="Геометричні задачі").click()
    kind = page.get_by_label("Тип задачі")
    scheme = page.get_by_label("Схема проєктування")
    solve = page.get_by_role("button", name="Розв’язати задачу")
    complete = page.get_by_role("button", name="Показати повний розв’язок")
    drawing = page.get_by_role("img", name="Проєкції геометричної задачі")
    front = drawing.locator('[data-view="front"]')
    top = drawing.locator('[data-view="top"]')

    kind.select_option("point")
    page.get_by_label("Точка A, мм x").fill("-4")
    page.get_by_label("Точка A, мм y").fill("-3")
    page.get_by_label("Точка A, мм z").fill("5")
    scheme.select_option("third-angle")
    solve.click()
    expect(page.get_by_role("heading", name="Знайдіть проєкції точки A")).to_be_visible()
    expect(drawing.locator("[data-view]").first).to_have_attribute("data-view", "top")
    expect(drawing.locator("[data-guide]")).to_have_count(0)
    page.get_by_role("button", name="Наступний крок").click()
    expect(drawing.locator("[data-guide]")).to_have_count(1)
    expect(front.locator('circle[data-label="A"]')).to_have_attribute("data-u", "4")
    expect(front.locator('circle[data-label="A"]')).to_have_attribute("data-v", "-5")
    expect(top.locator('circle[data-label="A"]')).to_have_attribute("data-v", "-3")

    scheme.select_option("first-angle")
    kind.select_option("segment")
    solve.click()
    complete.click()
    for view in (front, top):
        a = center(view.locator('circle[data-label="A"]'))
        b = center(view.locator('circle[data-label="B"]'))
        assert svg_points(view.locator('polyline[data-role="result"]')) == [a, b]
    a_front, b_front = svg_points(front.locator('polyline[data-role="result"]'))
    a_top, b_top = svg_points(top.locator('polyline[data-role="result"]'))
    assert a_front[0] == a_top[0] and b_front[0] == b_top[0]
    scale = (a_front[0] - b_front[0]) / 60
    assert scale > 0
    assert math.isclose((a_front[1] - b_front[1]) / 60, scale)
    assert math.isclose((b_top[1] - a_top[1]) / 40, scale)
    page.get_by_role("button", name="Попередній крок").click()
    expect(front.locator('polyline[data-role="result"]')).to_have_count(0)

    kind.select_option("line-plane")
    solve.click()
    complete.click()
    expect(front.locator('circle[data-label="P"]')).to_have_attribute("data-v", "-40")
    expect(top.locator('circle[data-label="P"]')).to_have_attribute("data-v", "30")
    result = page.get_by_role("list", name="Координати результату в міліметрах")
    expect(result).to_have_text("(40; 30; 40) мм")
    for view in (front, top):
        a = center(view.locator('circle[data-label="A"]'))
        b = center(view.locator('circle[data-label="B"]'))
        hit = center(view.locator('circle[data-label="P"]'))
        assert all(math.isclose(p, (x + y) / 2) for p, x, y in zip(hit, a, b))

    page.get_by_label("Точка B, мм z").fill("10")
    solve.click()
    complete.click()
    expect(page.get_by_text("Паралельні, перетину немає", exact=True)).to_be_visible()
    page.get_by_label("Нормаль площини z").fill("0")
    solve.click()
    expect(page.get_by_role("alert")).to_contain_text("ненульовим")
    page.get_by_role("button", name="Завантажити приклад").click()

    kind.select_option("section")
    for solid, expected in [
        ("prism", {(10, 10), (10, 50), (70, 10), (70, 50)}),
        ("pyramid", {(25, 20), (25, 40), (55, 20), (55, 40)}),
    ]:
        page.get_by_label("Тіло", exact=True).select_option(solid)
        solve.click()
        complete.click()
        expect(result.get_by_role("listitem")).to_have_count(4)
        contour = top.locator('polygon[data-role="result"]')
        marks = top.locator("circle")
        assert set(svg_points(contour)) == {center(mark) for mark in marks.all()}
        assert {(-float(mark.get_attribute("data-u")), float(mark.get_attribute("data-v")))
                for mark in marks.all()} == expected

    before = drawing.get_attribute("viewBox")
    page.get_by_role("button", name="Збільшити масштаб").click()
    assert drawing.get_attribute("viewBox") != before
    page.get_by_role("button", name="Почати спочатку").click()
    expect(page.get_by_role("heading", name="Спроєктуйте ребра тіла")).to_be_visible()
    expect(drawing).to_have_attribute("viewBox", before)
    expect(top.locator('polygon[data-role="result"]')).to_have_count(0)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert not errors, errors
    browser.close()
    print("PASS geometry in Chromium: A/B/C, view order, SVG coordinates, degenerate result, validation, controls")
