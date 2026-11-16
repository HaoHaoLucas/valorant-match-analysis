"""Read-only browser verification of separate RIB and visual utility times."""
from playwright.sync_api import sync_playwright, expect
from .store import ROOT, atomic_json


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto("http://127.0.0.1:5173/?view=replay&map=270-m1&round=2&event_t=15", wait_until="networkidle")
        response = page.request.get("http://127.0.0.1:5173/api/maps/270-m1/rounds/2/enrichment").json()
        cast = next(c for c in response["casts"] if c["ability_id"] == "dark-cover")
        panel = page.get_by_role("region", name="技能与大招补充数据")
        panel.get_by_role("button", name="疑难复核", exact=True).click()
        panel.get_by_role("button", name="补充烟", exact=True).click()
        page.screenshot(path=str(ROOT/"research/ui-timing-before-association.png"), full_page=True)
        panel.get_by_label("关联 RIB 施放").select_option(cast["id"])
        expect(panel.get_by_label("选手")).to_have_value(cast["player_id"])
        expect(panel.get_by_label("技能标识", exact=True)).to_have_value(cast["ability_id"])
        panel.get_by_role("button", name="增加生效区间", exact=True).click()
        timing = panel.get_by_label("技能时序来源", exact=True)
        expect(timing).to_contain_text(f"距施放 {(15000-cast['action_ms'])/1000:.3f} s")
        expect(timing).to_contain_text("首次画面可见：15.000 s")
        expect(timing).to_contain_text("部署：未知")
        timing.get_by_role("button", name=f"{cast['action_ms']/1000:.3f} s", exact=True).click()
        expect(page.get_by_role("slider", name="回合时间游标")).to_have_value(str(cast["action_ms"]/1000))
        panel.locator(".ve-detail").screenshot(path=str(ROOT/"research/ui-timing.png"))
        after = page.request.get("http://127.0.0.1:5173/api/maps/270-m1/rounds/2/enrichment").json()
        assert after["revision"] == response["revision"]
        assert after["casts"] == response["casts"]
        assert not errors
        atomic_json(ROOT/"reports/browser-timing.json", {
            "separate_cast_and_visual_times": True, "cast_link_sets_identity": True,
            "no_fixed_delay_subtraction": True, "cast_cursor_sync": True,
            "raw_casts_unchanged": True, "writes": 0, "browser_errors": errors,
        })
        print("RIB/visual timing browser checks passed; no annotations written.", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
