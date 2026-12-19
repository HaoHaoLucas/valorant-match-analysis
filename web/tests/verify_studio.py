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

    check_replay_and_drawer(page)


def check_replay_and_drawer(page):
    import re

    # EvidenceDrawer focus must remain on the EXACT clicked checkbox after toggle
    page.goto(f"{BASE}/?view=team&{SCOPE}")
    trade_btn = page.get_by_role("button", name=re.compile("补枪率"))
    expect(trade_btn).to_be_visible()
    trade_btn.click()
    expect(page.locator(".ts-dialog.drawer")).to_be_visible()
    cb = page.locator(".ts-dialog.drawer input[type='checkbox']").first
    expect(cb).to_be_visible()
    cb.focus()
    cb.evaluate("el => el.setAttribute('data-e2e-focus', '1')")
    cb.click()
    page.wait_for_timeout(150)
    assert page.evaluate("document.activeElement?.getAttribute('data-e2e-focus') === '1'"), "EvidenceDrawer stole focus from clicked checkbox"
    # Spatial sample transition regression: trade_rate samples (with pick) -> spatial source rounds
    page.get_by_role("button", name="样本表", exact=True).click()
    expect(page.locator(".ts-dialog.drawer")).to_have_count(0)
    expect(page.locator("#source-rounds .ts-round-row").first).to_be_visible()
    expect(page.locator("#source-rounds .ts-result").first).to_contain_text(re.compile("已补|未补"))
    sample_cb = page.locator("#source-rounds input[type='checkbox']").first
    sample_cb.check()
    expect(page.get_by_role("button", name=re.compile("进入回放"))).to_be_visible()
    page.get_by_role("tab", name=re.compile("空间")).click()
    source_btn = page.get_by_role("button", name="查看来源回合")
    expect(source_btn.first).to_be_visible()
    source_btn.first.click()
    expect(page.locator("#source-rounds")).to_contain_text("空间筛选")
    expect(page.locator("#source-rounds [data-round-key]").first).to_be_visible()
    results = page.locator("#source-rounds .ts-result").all_inner_texts()
    assert results and all(t not in ("已补", "未补") for t in results), results
    expect(page.get_by_role("button", name=re.compile("进入回放"))).to_have_count(0)

    # Non-reloading R8 -> R9 switch: wheel zoom and ResizeObserver MUST rebind to the new Canvas node
    page.set_viewport_size({"width": 1280, "height": 900})
    page.goto(f"{BASE}/?view=replay&map=360-m1&round=8")
    expect(page.locator(".ts-film-head h1")).to_contain_text("R08")
    expect(page.locator(".ts-map-canvas")).to_be_visible()
    page.locator(".ts-film-rounds .ts-round-tile", has_text="9").first.click()
    expect(page.locator(".ts-film-head h1")).to_contain_text("R09")
    canvas = page.locator(".ts-map-canvas")
    expect(canvas).to_be_visible()
    box = canvas.bounding_box()
    assert box is not None
    zoom_loc = page.locator(".ts-map-zoom")
    zoom_before = zoom_loc.inner_text()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(0, -240)
    expect(zoom_loc).not_to_have_text(zoom_before)
    zoom_after = zoom_loc.inner_text()
    zoom_match = re.search(r"(\d+(?:\.\d+)?)\s*[×x]", zoom_after)
    assert zoom_match and float(zoom_match.group(1)) > 1.0, (
        f"Wheel zoom failed after R8->R9 switch: before={zoom_before!r} after={zoom_after!r}"
    )
    page.set_viewport_size({"width": 1000, "height": 800})
    page.wait_for_timeout(200)
    dpr_ok = page.evaluate("""() => {
        const c = document.querySelector('.ts-map-canvas');
        if (!c) return { ok: false, reason: 'missing' };
        const expected = Math.round(c.clientWidth * (window.devicePixelRatio || 1));
        return { ok: Math.abs(c.width - expected) <= 2, width: c.width, expected, clientWidth: c.clientWidth };
    }""")
    assert dpr_ok["ok"], f"ResizeObserver failed after R8->R9 switch: {dpr_ok}"

    # Standalone Replay modal suppresses Ctrl+K and closes on Escape
    page.set_viewport_size({"width": 1280, "height": 900})
    page.goto(f"{BASE}/?view=replay&map=360-m1&round=11&event_t=47.5")
    expect(page.locator(".ts-film-head h1")).to_contain_text("R11")
    page.get_by_role("button", name="事件胜率").click()
    expect(page.locator(".ts-dialog")).to_be_visible()
    page.keyboard.press("Control+k")
    page.wait_for_timeout(120)
    assert page.locator("#ts-global-search").count() == 0, "Ctrl+K must be suppressed while Replay modal is open"
    page.keyboard.press("Escape")
    expect(page.locator(".ts-dialog")).to_have_count(0)

    # Picker modal Radix Select portal opens cleanly inside ModalFrame
    page.get_by_role("button", name="选场", exact=True).click()
    expect(page.locator(".ts-dialog")).to_be_visible()
    ev_trigger = page.get_by_role("combobox", name="赛事")
    ev_trigger.click()
    expect(page.locator("[role='listbox']")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("[role='listbox']")).to_have_count(0)
    page.keyboard.press("Escape")
    expect(page.locator(".ts-dialog")).to_have_count(0)

    # Medium-width & mobile horizontal telestrator rail bounds check (11 buttons, no clipping, scrollable to end)
    for vw in (820, 768, 681, 390):
        page.set_viewport_size({"width": vw, "height": 844})
        page.goto(f"{BASE}/?view=replay&map=360-m1&round=11&event_t=47.5")
        expect(page.locator(".ts-film-head h1")).to_contain_text("R11")
        page.get_by_role("button", name="画板").click()
        expect(page.locator(".ts-telestrator-rail")).to_be_visible()
        rail_check = page.evaluate("""() => {
            const rail = document.querySelector('.ts-telestrator-rail');
            const wrap = document.querySelector('.ts-film-map-wrap');
            if (!rail || !wrap) return { ok: false, reason: 'missing' };
            const rb = rail.getBoundingClientRect(), wb = wrap.getBoundingClientRect();
            const btns = Array.from(rail.querySelectorAll('button'));
            const clipped = btns.filter(b => {
                const bb = b.getBoundingClientRect();
                return bb.top < wb.top - 1 || bb.bottom > wb.bottom + 1;
            }).length;
            rail.scrollLeft = rail.scrollWidth;
            const last = btns[btns.length - 1].getBoundingClientRect();
            const reachable = last.right <= rb.right + 2;
            return {
                ok: btns.length === 11 && rb.top >= wb.top - 1 && rb.bottom <= wb.bottom + 1 && rb.width > rb.height && clipped === 0 && reachable,
                count: btns.length, clipped, reachable, rw: rb.width, rh: rb.height
            };
        }""")
        assert rail_check["ok"], (vw, rail_check)

    # Conflict map raw replay degrades to A/B, displays warning banner, and preserves CSS Grid geometry
    for vw, vh in ((1280, 720), (1440, 900)):
        page.set_viewport_size({"width": vw, "height": vh})
        page.goto(f"{BASE}/?view=replay&map=528-m1&round=1")
        expect(page.get_by_role("status").filter(has_text="队序冲突")).to_be_visible()
        geom = page.evaluate("""() => {
            const stage = document.querySelector('.ts-film-stage')?.getBoundingClientRect();
            const canvas = document.querySelector('.ts-map-canvas')?.getBoundingClientRect();
            const footer = document.querySelector('.ts-timeline')?.getBoundingClientRect();
            return {
                ok: Boolean(stage && canvas && footer) && stage.height >= 280 && canvas.height >= 220 && footer.bottom <= innerHeight + 1,
                stageH: stage?.height, canvasH: canvas?.height, footerB: footer?.bottom, vh: innerHeight
            };
        }""")
        assert geom["ok"], ((vw, vh), geom)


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
