"""Run after starting scripts/dev.sh; requires Python playwright + Chromium."""
import os
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.goto(os.environ.get('TUTOR_URL', 'http://127.0.0.1:5173'))
    page.get_by_role('button', name='Почати побудову').click()
    page.get_by_role('heading', name='Проведіть вісь x₁₂').wait_for()
    back = page.get_by_role('button', name='Назад')
    assert back.is_disabled()
    next_button = page.get_by_role('button', name='Наступний крок')
    next_button.click()
    page.get_by_role('heading', name='Відкладіть абсцису').wait_for()
    next_button.click()
    page.get_by_role('heading', name='Побудуйте фронтальну проєкцію A₂').wait_for()
    front = page.locator('svg circle[fill="#087e8b"]')
    assert front.get_attribute('cx') == '320'
    assert front.get_attribute('cy') == '155'
    page.get_by_role('button', name='Показати повний результат').click()
    assert next_button.is_disabled()
    assert page.locator('svg circle[fill="#e27839"]').get_attribute('cy') == '355'
    back.click()
    assert page.locator('svg circle[fill="#e27839"]').count() == 0
    svg = page.get_by_role('img', name='Покрокове комплексне креслення точки A')
    before = svg.get_attribute('viewBox')
    page.get_by_role('button', name='Збільшити масштаб').click()
    assert svg.get_attribute('viewBox') != before
    page.get_by_role('button', name='Скинути масштаб').click()
    assert svg.get_attribute('viewBox') == before
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    browser.close()
    print('PASS mobile lesson: API, steps, SVG coordinates, full result, zoom')
