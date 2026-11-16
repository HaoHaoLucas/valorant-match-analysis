"""Live API browser acceptance for FIELDWORK. Run from repository root."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright, expect

OUT = Path(__file__).resolve().parents[2] / "docs/design/applied-screenshots"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:5174/"
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    context = browser.new_context(viewport={"width":1440,"height":1000})
    page = context.new_page()
    page.set_default_timeout(45000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(BASE)
    expect(page.get_by_role("heading",name="战队研究室",exact=True)).to_be_visible()
    expect(page.locator("html")).to_have_attribute("data-theme","light")
    page.get_by_label("研究战队",exact=True).select_option("Wolves Esports")
    expect(page.get_by_label("研究地图")).to_be_enabled()
    page.get_by_label("研究地图").select_option("sunset")
    page.get_by_role("button",name="进入战队研究").click()
    expect(page.locator(".fw-metrics button")).to_have_count(4)
    page.locator('.fw-tabs button').filter(has_text="空间观察").click()
    expect(page.locator(".hm-players")).to_be_visible(timeout=120000)
    page.get_by_label("行动后秒数",exact=True).fill("30")
    page.get_by_label("行动后秒数",exact=True).dispatch_event("change")
    page.wait_for_timeout(500)
    before = page.locator(".hm-canvas-wrap canvas").evaluate("el=>el.toDataURL()")
    state = page.url
    page.get_by_label("颜色主题").select_option("dark")
    expect(page.locator("html")).to_have_attribute("data-theme","dark")
    page.wait_for_timeout(300)
    after = page.locator(".hm-canvas-wrap canvas").evaluate("el=>el.toDataURL()")
    assert before != after, "Canvas theme did not change"
    assert page.url == state, "Theme mutated research URL"
    page.reload()
    expect(page.locator("html")).to_have_attribute("data-theme","dark")
    expect(page.locator(".hm-players")).to_be_visible(timeout=120000)
    expect(page.get_by_label("行动后秒数",exact=True)).to_have_value("30")
    page.get_by_role("button",name="查看来源回合 ↗",exact=True).click()
    expect(page.locator("#source-rounds")).to_be_visible()
    expect(page.locator("#source-rounds li").first).to_be_visible()
    source_url = page.url
    page.locator("#source-rounds li button").first.click()
    expect(page.locator(".fw-replay-console svg.recharts-surface")).to_be_visible(timeout=120000)
    page.get_by_label("回合时间游标").fill("20")
    page.get_by_label("回合时间游标").dispatch_event("change")
    page.wait_for_timeout(200)
    assert "event_t=20" in page.url
    replay_url = page.url
    page.reload()
    expect(page.get_by_label("回合时间游标")).to_have_value("20",timeout=120000)
    page.locator(".fw-return").first.click()
    expect(page.locator("#source-rounds")).to_be_visible()
    expect(page.locator("#source-rounds li").first).to_be_visible(timeout=120000)
    assert "source=space" in page.url
    page.locator('.fw-tabs button').filter(has_text="空间观察").click()
    expect(page.get_by_label("行动后秒数",exact=True)).to_have_value("30")
    page.get_by_label("颜色主题").select_option("system")
    page.emulate_media(color_scheme="light")
    expect(page.locator("html")).to_have_attribute("data-theme","light")
    page.emulate_media(color_scheme="dark")
    expect(page.locator("html")).to_have_attribute("data-theme","dark")
    checks = []
    routes = {"home":BASE,"team":BASE+"?view=team&team=Wolves+Esports&map=sunset", "spatial":BASE+"?view=team&panel=spatial&team=Wolves+Esports&map=sunset&t=30", "player":BASE+"?view=player&source=vlr", "replay":replay_url}
    for width in [1440,1280,834,390]:
        page.set_viewport_size({"width":width,"height":1000 if width>600 else 844})
        for theme in ["light","dark"]:
            for name,url in routes.items():
                page.goto(url)
                page.get_by_label("颜色主题").select_option(theme)
                if name=="home": expect(page.get_by_role("button",name="进入战队研究")).to_be_enabled()
                if name=="team": expect(page.locator(".fw-metrics button")).to_have_count(4)
                if name=="spatial": expect(page.locator(".hm-players")).to_be_visible(timeout=120000)
                if name=="player": expect(page.locator('[data-workspace="player"] tbody tr').first).to_be_visible(timeout=120000)
                if name=="replay": expect(page.get_by_label("回合时间游标")).to_be_visible(timeout=120000)
                page.wait_for_timeout(450)
                page.screenshot(path=str(OUT/f"{name}-{theme}-{width}.png"),full_page=True)
                report=page.evaluate("""()=>({width:innerWidth,pageWidth:document.documentElement.scrollWidth,brokenImages:[...document.images].filter(i=>i.getClientRects().length && (!i.complete||!i.naturalWidth)).length})""")
                report.update(page=name,theme=theme)
                checks.append(report)
                print(json.dumps(report),flush=True)
                assert report["pageWidth"] <= width, report
                assert not report["brokenImages"], report
    (OUT/"verification.json").write_text(json.dumps({"pages":checks,"errors":errors,"interactions":"Live source round, reload/return, spatial state, Canvas repaint, system theme and replay cursor passed"},ensure_ascii=False,indent=2),encoding="utf-8")
    assert not errors,errors
    browser.close()
