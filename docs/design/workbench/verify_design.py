"""Browser checks and screenshots for the standalone design proposal."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "screenshots"
URL = (ROOT / "index.html").as_uri()
OUT.mkdir(exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    results = []
    checks = []

    def visit(view):
        page.goto(URL + "#view=" + view)
        page.locator("#view h1").wait_for()

    def current():
        return page.evaluate("history.state.state")

    visit("home")
    page.select_option("#hv-team", "JD Gaming")
    page.select_option("#hv-map", "haven")
    page.check('[name="research-mode"][value="self"]')
    page.locator(".hv-primary").click()
    assert current()["team"] == "JD Gaming" and current()["mode"] == "self"
    expect(page.locator('[data-tm-field="team"]')).to_have_value("JD Gaming")
    checks.append("Homepage passes team, map and research mode into the workspace")

    for section in ["tempo", "situations", "samples", "overview"]:
        page.locator(f'[data-tm-tab="{section}"]').click()
        assert current()["section"] == section
    checks.append("All team research tabs are reachable")

    page.locator('[data-tm-tab="spatial"]').click()
    page.locator('[data-tm-alive="3"]').click()
    expect(page.locator('[data-tm-formation="0"]')).to_contain_text("A侧 2 · 中区 1")
    page.locator('[data-tm-player="4"]').click()
    page.locator('[data-tm-time="60"]').click()
    page.locator('[data-tm-formation="0"]').click()
    page.locator('[data-tm-mapmode="dots"]').click()
    page.locator('[data-tm-evidence]').click()
    expect(page.locator("#evidence-dialog")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("#evidence-dialog")).not_to_be_visible()
    assert page.evaluate("document.activeElement.hasAttribute('data-tm-evidence')")
    page.locator('[data-tm-evidence]').click()
    saved = current()
    page.locator('[data-dialog-round]').first.click()
    source = page.evaluate("history.state.source")
    expect(page.locator(".av-console-heading h2")).to_contain_text("Titan Esports Club")
    expect(page.locator('[data-av-field="replaySeries"] option:checked')).to_contain_text("Titan Esports Club")
    page.reload()
    page.locator('[data-av-action="return"]').first.click()
    for field in ["route", "team", "map", "time", "selected", "alive", "formation", "viewMode"]:
        assert current()[field] == saved[field], (field, current(), saved)
    assert abs(page.evaluate("scrollY") - source["scrollY"]) < 3
    page.go_back()
    assert current()["route"] == "replay"
    page.go_forward()
    assert current()["route"] == "spatial"
    checks.append("Spatial selection, evidence dialog, reload and return preserve context and scroll")
    checks.append("Browser back and forward restore the research route")

    page.locator('[data-tm-action="no-players"]').click()
    expect(page.locator(".map-empty")).to_be_visible()
    expect(page.locator('[data-tm-evidence]')).to_be_disabled()
    page.locator('[data-tm-action="all-players"]').click()
    checks.append("Empty spatial selection disables source actions")

    visit("player")
    page.locator('[data-av-search]').fill("echo")
    expect(page.locator(".av-player-name h2")).to_contain_text("echo")
    page.locator('[data-av-round]').first.click()
    expect(page.locator(".av-console-heading p")).to_contain_text("选手 echo")
    assert current()["player"] == "echo"
    checks.append("Filtered player identity carries into round review")

    page.locator('[data-av-time="58"]').first.click()
    attack = float(page.locator(".av-moment-prob strong").inner_text().replace("%", ""))
    page.locator('[data-av-side="def"]').click()
    defense = float(page.locator(".av-moment-prob strong").inner_text().replace("%", ""))
    assert abs(attack + defense - 100) < .01
    page.locator('[data-av-cursor]').evaluate("el => { el.value='98'; el.dispatchEvent(new Event('input',{bubbles:true})); }")
    expect(page.locator(".av-moment-event")).to_contain_text("拆包")
    page.locator('[data-av-cursor]').dispatch_event("change")
    assert current()["cursor"] == 98
    checks.append("Event selection, live cursor and attack/defense probability stay synchronized")

    visit("home")
    page.locator('[data-home-route="replay"]').click()
    expect(page.locator('[data-av-action="return"]').first).to_contain_text("返回工作台")
    page.locator('[data-av-action="return"]').first.click()
    assert current()["route"] == "home"
    checks.append("Independent replay returns to the homepage")

    visit("team")
    for status in ["loading", "empty", "error"]:
        page.select_option('[data-shell-field="uiStatus"]', status)
        expect(page.locator(".state-panel")).to_be_visible()
        page.locator('[data-shell-action="normal-state"]').click()
        expect(page.locator(".page-heading")).to_be_visible()
    checks.append("Loading, empty and error previews recover")
    with page.expect_download() as download_info:
        page.locator('[data-tm-action="export"]').click()
    download = download_info.value
    assert "demo" in download.suggested_filename
    assert "设计演示样本" in Path(download.path()).read_text(encoding="utf-8-sig")
    checks.append("CSV download is explicitly marked as demonstration data")
    for width, height in [(1440, 1000), (390, 844)]:
        page.set_viewport_size({"width": width, "height": height})
        for view in ["home", "team", "spatial", "player", "replay"]:
            page.goto("about:blank")
            page.goto(URL + "#view=" + view)
            page.locator("#view h1").wait_for()
            page.screenshot(path=str(OUT / f"{view}-{width}.png"), full_page=True)
            result = page.evaluate("""() => ({
                route: new URLSearchParams(location.hash.slice(1)).get('view'),
                width: innerWidth,
                pageWidth: document.documentElement.scrollWidth,
                brokenImages: [...document.images].filter(i => !i.complete || !i.naturalWidth).length,
                heading: document.querySelector('#view h1').textContent
            })""")
            assert result["brokenImages"] == 0, result
            assert result["pageWidth"] <= width, result
            results.append(result)
    browser.close()
    report = {"interactions": checks, "pages": results, "errors": errors}
    (OUT / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    assert not errors, errors
