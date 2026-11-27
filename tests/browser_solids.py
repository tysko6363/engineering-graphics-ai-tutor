"""Browser acceptance test for three-view solid sections."""
import os

from playwright.sync_api import expect, sync_playwright


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.goto(os.environ.get("TUTOR_URL", "http://127.0.0.1:5173"))
    page.get_by_role("button", name="Тіла й перерізи").click()
    choose = page.get_by_label("Геометричне тіло", exact=True)
    submit = page.get_by_role("button", name="Побудувати переріз")
    complete = page.get_by_role("button", name="Показати повний розв’язок")
    drawing = page.get_by_role("img", name="Проєкції геометричної задачі")
    front = drawing.locator('[data-view="front"]')
    top = drawing.locator('[data-view="top"]')
    right = drawing.locator('[data-view="right"]')
    scheme = page.get_by_label("Схема проєктування")

    def layout(view):
        title = view.locator("text").first
        return float(title.get_attribute("x")), float(title.get_attribute("y"))

    submit.click()
    expect(drawing.locator("[data-view]")).to_have_count(3)
    assert layout(right)[0] < layout(front)[0]
    assert layout(top)[1] > layout(front)[1]
    assert layout(right)[1] == layout(front)[1]
    expect(front.locator('[data-role="center"]').first).to_have_css('stroke-dasharray', '12px, 3px, 2px, 3px')
    complete.click()
    expect(page.get_by_text("Коло", exact=True)).to_be_visible()
    expect(top.locator('polygon[data-role="result"]')).to_have_count(1)
    page.get_by_text("Готове креслення на ватмані",exact=True).click()
    page.get_by_label("Формат",exact=True).select_option("A3")
    page.get_by_label("Масштаб",exact=True).fill("1:1")
    page.get_by_role("button",name="Сформувати аркуш").click()
    expect(page.get_by_alt_text("Попередній перегляд готового аркуша")).to_be_visible()
    with page.expect_download() as exported:
        page.get_by_role("link",name="Завантажити SVG").click()
    assert 'width="420mm"' in exported.value.path().read_text(encoding="utf-8")
    page.get_by_label("Вимірювання",exact=True).select_option("distance")
    page.get_by_label("Лінійка на аркуші").evaluate("""svg=>{for(const [x,y] of [[25,25],[75,25]]){
      const p=new DOMPoint(x,y).matrixTransform(svg.getScreenCTM());
      svg.dispatchEvent(new MouseEvent('click',{clientX:p.x,clientY:p.y,bubbles:true}));
    }}""")
    expect(page.get_by_text("Координати на аркуші:",exact=False)).to_contain_text("мм у проєкції")
    page.get_by_text("Порівняти з університетським зразком",exact=True).click()
    for label,value in (("Код задачі з умови","ГР 02.02"),("Варіант умови","1"),
                        ("Код задачі зі зразка","ГР 02.02"),("Варіант зразка","2")):
        page.get_by_label(label,exact=True).fill(value)
    page.get_by_role("button",name="Звірити внесені дані").click()
    expect(page.get_by_text("Звірку зупинено: код або варіант задачі відрізняється.")).to_be_visible()
    page.get_by_text("Готове креслення на ватмані",exact=True).click()
    scheme.select_option("third-angle")
    submit.click()
    expect(right).to_be_visible()
    assert layout(right)[0] > layout(front)[0]
    assert layout(top)[1] < layout(front)[1]

    choose.select_option("cone")
    page.get_by_label("Радіус, мм", exact=True).fill("5")
    page.get_by_label("Висота тіла, мм", exact=True).fill("10")
    for x, z, nx, nz, label in [
        (0, 4, 0, 1, "Коло"), (0, 5, 1, 1, "Еліптичний переріз"),
        (0, 3, 2, 1, "Параболічний переріз"), (2, 0, 1, 0, "Гіперболічний переріз"),
    ]:
        page.get_by_label("Точка площини, мм x").fill(str(x))
        page.get_by_label("Точка площини, мм z").fill(str(z))
        page.get_by_label("Нормаль площини x").fill(str(nx))
        page.get_by_label("Нормаль площини z").fill(str(nz))
        submit.click()
        complete.click()
        expect(page.get_by_text(label, exact=True)).to_be_visible()
        expect(right.locator('polygon[data-role="result"]')).to_have_count(1)

    choose.select_option("prism")
    page.get_by_label("Вершини основи").fill("0 0\n5 0\n5 5\n4 5\n4 1\n1 1\n1 5\n0 5")
    page.get_by_label("Точка площини, мм x").fill("0")
    page.get_by_label("Точка площини, мм y").fill("3")
    page.get_by_label("Нормаль площини x").fill("0")
    page.get_by_label("Нормаль площини y").fill("1")
    submit.click()
    expect(front.locator('[data-hidden="true"]').first).to_have_class("geometry-stroke geometry-given geometry-hidden")
    complete.click()
    expect(page.get_by_text("Кілька компонентів перерізу", exact=True)).to_be_visible()
    expect(front.locator('polygon[data-role="result"]')).to_have_count(2)
    expect(drawing.locator('[data-guide="S1"] line')).to_have_count(2)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    browser.close()
    print("PASS solids: three views, hidden lines, conics and disconnected contours")
