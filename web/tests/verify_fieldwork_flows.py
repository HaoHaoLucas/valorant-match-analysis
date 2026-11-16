"""Additional real-data navigation and error-state checks."""
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from playwright.sync_api import sync_playwright, expect

BASE="http://127.0.0.1:5174/"
OUT=Path(__file__).resolve().parents[2]/"docs/design/applied-screenshots"
OUT.mkdir(parents=True, exist_ok=True)
def params(page): return parse_qs(urlparse(page.url).query,keep_blank_values=True)

with sync_playwright() as p:
    browser=p.chromium.launch()
    page=browser.new_page(viewport={"width":1440,"height":1000})
    page.set_default_timeout(45000)
    errors=[]
    page.on("pageerror",lambda e: errors.append(str(e)))
    page.goto(BASE+"?view=team&team=Wolves+Esports&map=sunset&panel=spatial&t=30")
    expect(page.locator(".hm-players")).to_be_visible(timeout=120000)
    page.locator(".hm-player").last.click()
    page.locator(".hm-counts button").filter(has_text="3 人").click()
    page.locator(".hm-formation").first.click()
    page.get_by_role("button",name="选手散点",exact=True).click()
    saved=params(page)
    page.reload()
    expect(page.locator(".hm-players")).to_be_visible(timeout=120000)
    expect(page.locator(".hm-player.is-selected")).to_have_count(4)
    for key in ["players","alive","formation","layer","t"]: assert params(page)[key]==saved[key],key
    page.get_by_role("button",name="清空",exact=True).click()
    expect(page.locator(".hm-player.is-selected")).to_have_count(0)
    page.reload()
    expect(page.locator(".hm-players")).to_be_visible(timeout=120000)
    expect(page.locator(".hm-player.is-selected")).to_have_count(0)
    expect(page.locator(".hm-map-empty")).to_contain_text("选择至少一名")
    page.locator('.fw-tabs button').filter(has_text="表现概览").click()
    expect(page.locator(".fw-metrics button")).to_have_count(4)
    page.locator(".fw-metrics button").nth(1).click()
    expect(page.locator("#source-rounds li").first).to_be_visible()
    assert params(page)["situation"]==["round_wr"]
    count=page.locator("#source-rounds li").count()
    assert count>0
    page.locator("#source-rounds li button").first.click()
    expect(page.get_by_label("回合时间游标")).to_be_visible(timeout=120000)
    assert params(page)["map"][0].endswith("-m1") or "-m" in params(page)["map"][0]
    link=page.url
    other=browser.new_page()
    other.goto(link)
    expect(other.get_by_role("button",name="返回战队研究",exact=False)).to_be_visible(timeout=120000)
    other.locator(".fw-return").first.click()
    expect(other.locator("#source-rounds li").first).to_be_visible(timeout=120000)
    assert params(other)["situation"]==["round_wr"]
    other.close()
    page.go_back()
    expect(page.locator("#source-rounds li").first).to_be_visible(timeout=120000)
    assert page.locator("#source-rounds li").count()==count
    page.go_forward()
    expect(page.get_by_label("回合时间游标")).to_be_visible(timeout=120000)
    page.get_by_label("回合时间游标").fill("20")
    atk=float(page.locator(".fw-moment strong").inner_text().replace("%",""))
    page.get_by_role("group",name="胜率视角").get_by_role("button",name="防守",exact=True).click()
    defense=float(page.locator(".fw-moment strong").inner_text().replace("%",""))
    assert abs(atk+defense-100)<.11,(atk,defense)
    page.reload()
    expect(page.get_by_role("group",name="胜率视角").get_by_role("button",name="防守",exact=True)).to_have_attribute("aria-pressed","true")

    page.goto(BASE+"?view=player&source=rib&tier=VCT&team=Wolves+Esports&q=Spring")
    expect(page.locator('[data-workspace="player"] tbody tr').first).to_be_visible(timeout=120000)
    page.locator('[data-workspace="player"] tbody tr').first.click()
    expect(page.locator('[data-workspace="player"] tbody tr[data-selected]').first).to_be_visible(timeout=120000)
    expect(page.locator('[data-workspace="player"] h2').filter(has_text="Spring")).to_be_visible(timeout=120000)
    player=params(page)["player"]
    page.locator('[data-workspace="player"] button[data-round-key]').first.click()
    expect(page.get_by_label("回合时间游标")).to_be_visible(timeout=120000)
    page.locator(".fw-return").first.click()
    expect(page.locator('[data-workspace="player"] h2').filter(has_text="Spring")).to_be_visible(timeout=120000)
    assert params(page)["player"]==player
    assert params(page)["q"]==["Spring"]

    page.goto(BASE+"?view=team&team=Wolves+Esports&map=sunset&panel=tempo")
    expect(page.get_by_text("首次接触",exact=True)).to_be_visible()
    expect(page.locator(".recharts-bar").first).to_be_visible()
    page.locator('.fw-tabs button').filter(has_text="关键局面").click()
    expect(page.get_by_role("heading",name="关键局面",exact=True)).to_be_visible()
    page.locator('[data-workspace="team"] section[aria-label="筛选条件"] [data-slot="select-trigger"]').first.click()
    expect(page.locator('[data-slot="select-content"]')).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator('[data-slot="select-content"]')).not_to_be_visible()
    with page.expect_download() as info:
        page.get_by_role("link",name="导出当前分析 CSV").click()
    assert info.value.failure() is None
    page.locator('.fw-sidebar-foot button').click()
    expect(page.locator(".fw-app > .fw-dialog")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator(".fw-app > .fw-dialog")).not_to_be_visible()
    assert page.locator('.fw-sidebar-foot button').evaluate("el=>el===document.activeElement")

    page.route("**/api/analysis?*",lambda route:route.fulfill(status=503,content_type="application/json",body='{"detail":"QA unavailable"}'))
    page.goto(BASE+"?view=team&team=Wolves+Esports&map=sunset")
    expect(page.get_by_role("alert")).to_contain_text("QA unavailable")
    page.unroute("**/api/analysis?*")
    page.get_by_role("button",name="重新加载分析").click()
    expect(page.locator(".fw-metrics button")).to_have_count(4)
    expect(page.get_by_role("alert")).to_have_count(0)
    page.goto(BASE+"?view=player&source=rib&q=NoSuchPlayer_Fieldwork_QA")
    expect(page.get_by_text("没有足够样本的选手",exact=True)).to_be_visible(timeout=120000)
    assert not errors,errors
    (OUT/"flows.json").write_text(json.dumps({"passed":["spatial stable player IDs and all filters reload","empty selection reload","metric samples and cross-tab source return","browser back/forward","attack defense probability complement","player search identity return","tempo and situations","select portal and dialog focus","real CSV download","request error retry","player empty state"],"errors":errors},ensure_ascii=False,indent=2),encoding="utf-8")
    browser.close()
    print("Extended live workflows passed")
