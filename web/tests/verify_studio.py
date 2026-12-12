"""Live checks for the studio's responsive layout and research flows."""
import os

from playwright.sync_api import expect, sync_playwright

from browser_support import launch_browser

BASE = os.environ.get("STUDIO_URL", "http://127.0.0.1:5173").rstrip("/")
SCOPE = "team=Wolves+Esports&map=sunset"


def check_layout(page):
    for theme in ("light", "dark"):
        page.get_by_role("radio", name="浅色" if theme == "light" else "深色").click()
        expect(page.locator("html")).to_have_attribute("data-theme", theme)
        for width in (1440, 834, 390, 320):
            page.set_viewport_size({"width": width, "height": 900})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (page.url, width)
            assert page.locator(".ts-rate, .ts-review-row").evaluate_all(
                "els => els.every(el => el.scrollWidth <= el.clientWidth + 1)"
            ), (page.url, width)
    page.set_viewport_size({"width": 1280, "height": 900})


def verify(page):
    page.goto(f"{BASE}/?view=home&{SCOPE}")
    rows = page.locator(".ts-review-select")
    expect(rows.nth(1)).to_be_visible()
    expect(page.locator(".ts-rate").first).to_contain_text("个百分点")
    check_layout(page)
    rows.nth(1).click()
    expect(rows.nth(1)).to_have_attribute("aria-pressed", "true")
    number = rows.nth(1).locator(".ts-rnum").inner_text()
    expect(page.locator(".ts-review aside h2")).to_contain_text(number)
    expect(page.locator(".ts-map-hud-br")).to_be_visible()
    page.get_by_role("button", name="进入回放").click()
    expect(page.locator(".ts-film-head h1")).to_contain_text(number)
    expect(page.locator(".ts-film-score-pill")).to_be_visible()

    page.goto(f"{BASE}/?view=home&{SCOPE}")
    expect(rows.first).to_be_visible()
    page.route("**/api/analysis/rounds?**", lambda route: route.fulfill(status=503, body="{}"))
    page.get_by_role("radio", name="防守").click()
    expect(page.get_by_role("alert")).to_contain_text("回合加载失败")
    expect(rows).to_have_count(0)
    expect(page.locator(".ts-map-hud-br")).to_have_count(0)
    page.unroute("**/api/analysis/rounds?**")
    page.get_by_role("button", name="重试", exact=True).click()
    expect(rows.first).to_be_visible()
    page.get_by_role("button", name="战队研究").click()
    expect(page.locator(".ts-rate")).to_have_count(6)
    expect(page.get_by_role("radio", name="防守")).to_be_checked()
    check_layout(page)

    page.goto(f"{BASE}/?view=team&{SCOPE}&tier=VCT")
    reset = page.get_by_role("button", name="清除更多筛选")
    expect(reset).to_be_enabled()
    reset.click()
    expect(reset).to_be_disabled()
    expect(page.locator(".ts-rate").first).to_be_enabled()

    page.route("**/api/vlr/player-filters**", lambda route: route.fulfill(status=503, body="{}"))
    page.goto(f"{BASE}/?view=player&source=vlr")
    expect(page.locator(".ps-status-error").first).to_be_visible()
    page.unroute("**/api/vlr/player-filters**")
    page.locator(".ps-status-error button").first.click()
    expect(page.locator(".ps-coverage")).to_contain_text("名选手")
    expect(page.locator(".ps-directory-table tbody tr").first).to_be_visible()
    check_layout(page)
    page.get_by_role("button", name="近 30 天").click()
    page.locator(".ps-scope-line button").click()
    expect(page.locator(".ps-scope-line")).to_have_count(0)


if __name__ == "__main__":
    expect.set_options(timeout=45000)
    with sync_playwright() as playwright:
        browser = launch_browser(playwright)
        page = browser.new_page()
        page.set_default_timeout(45000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        verify(page)
        assert not errors, errors
        browser.close()
        print("Studio browser checks passed")
