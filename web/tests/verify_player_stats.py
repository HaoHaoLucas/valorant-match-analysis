"""Live player UI acceptance: run API on 8001 and Vite on 5174."""
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

OUT = Path(__file__).resolve().parents[2] / "docs/design/player-stats-screenshots"
BASE = "http://127.0.0.1:5174/?view=player&source=vlr"
OUT.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    page.set_default_timeout(20000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(BASE)
    expect(page.locator(".ps-directory-table tbody tr")).to_have_count(30)
    expect(page.locator(".ps-directory-sample")).to_contain_text("1,502")
    page.get_by_role("button", name="下一页", exact=True).click()
    expect(page.locator(".ps-pagination")).to_contain_text("第 2 / 13 页")
    page.get_by_label("搜索选手名称").fill("Jinggg")
    expect(page.locator(".ps-directory-table tbody tr")).to_have_count(1)
    page.get_by_role("button", name="打开 Jinggg 的主页", exact=True).click()
    expect(page.get_by_role("heading", name="Jinggg", exact=True)).to_be_visible()
    expect(page.locator(".ps-match")).to_have_count(8)
    first_match = page.locator(".ps-match summary").first.inner_text()
    page.get_by_role("button", name="下一页", exact=True).click()
    expect(page.locator(".ps-pagination")).to_contain_text("第 2 /")
    expect(page.locator(".ps-match summary").first).not_to_have_text(first_match)
    page.reload()
    expect(page.get_by_role("heading", name="Jinggg", exact=True)).to_be_visible()
    expect(page.locator(".ps-pagination")).to_contain_text("第 2 /")
    page.get_by_role("button", name="上一页", exact=True).click()
    page.locator(".ps-match summary").first.click()
    expect(page.locator(".ps-match[open] .ps-match-body table")).to_be_visible()
    page.get_by_role("tab", name="特工数据", exact=False).click()
    expect(page.locator(".ps-agent-table tbody tr").first).to_be_visible()
    page.locator(".ps-agent-table .ps-agent-action").first.click()
    expect(page.locator(".ps-agent-pool button")).to_have_count(1)
    page.get_by_role("button", name="重置", exact=True).click()
    page.get_by_role("combobox", name="赛事", exact=True).click()
    page.locator('[role="option"][data-value="2683"]').click()
    expect(page.locator(".ps-profile-context")).to_contain_text("1 个赛事")
    page.get_by_label("开始日期", exact=True).fill("2027-01-01")
    expect(page.get_by_role("heading", name="这位选手在当前范围内没有出场数据")).to_be_visible()
    expect(page.get_by_role("heading", name="Jinggg", exact=True)).to_be_visible()
    page.get_by_label("结束日期", exact=True).fill("2026-01-01")
    expect(page.get_by_role("alert")).to_contain_text("开始日期不能晚于结束日期")
    page.get_by_role("button", name="重置", exact=True).click()
    page.get_by_role("button", name="返回选手目录", exact=False).click()
    expect(page.locator(".ps-directory-table tbody tr")).to_have_count(1)
    expect(page.get_by_label("搜索选手名称")).to_have_value("Jinggg")
    page.get_by_role("button", name="重置", exact=True).click()
    page.get_by_role("tab", name="特工总览", exact=False).click()
    expect(page.locator(".ps-agent-table tbody tr")).to_have_count(29)
    page.locator(".ps-agent-table .ps-agent-action").first.click()
    expect(page.locator(".ps-directory-table tbody tr").first).to_be_visible()
    expect(page.get_by_role("combobox", name="特工", exact=True)).not_to_have_text("全部特工")
    # An actual retry button must recover from a failed request.
    page.route("**/api/vlr/player-directory?**", lambda route: route.fulfill(status=503, body='{}'), times=1)
    page.get_by_label("搜索选手名称").fill("Jinggg")
    expect(page.get_by_role("alert")).to_be_visible()
    page.get_by_role("button", name="重新加载", exact=True).click()
    expect(page.get_by_role("alert")).to_have_count(0)
    checks = []
    for width in (1440, 834, 390):
        for theme in ("light", "dark"):
            page.set_viewport_size({"width": width, "height": 1000 if width > 600 else 844})
            for view, url in (("directory", BASE), ("profile", BASE + "&vlr_player=7378")):
                page.goto(url)
                page.get_by_label("颜色主题").select_option(theme)
                if view == "directory":
                    expect(page.locator(".ps-directory-table tbody tr")).to_have_count(30)
                else:
                    expect(page.get_by_role("heading", name="Jinggg", exact=True)).to_be_visible()
                    expect(page.locator(".ps-match")).to_have_count(8)
                page.screenshot(path=str(OUT / f"{view}-{theme}-{width}.png"), full_page=True)
                report = page.evaluate("""()=>({width:innerWidth,pageWidth:document.documentElement.scrollWidth,brokenImages:[...document.images].filter(i=>i.getClientRects().length&&(!i.complete||!i.naturalWidth)).length})""")
                report.update(view=view, theme=theme)
                checks.append(report)
                assert report["pageWidth"] <= width, report
                assert report["brokenImages"] == 0, report
    assert not errors, errors
    result = {"pages": checks, "errors": errors, "interactions": "directory pagination/search, profile pagination/reload, map details, event/date/agent filters, preserved empty profile, invalid dates, global agents, failure retry"}
    (OUT / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    browser.close()
