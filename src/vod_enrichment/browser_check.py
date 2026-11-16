"""Local browser interaction checks against the real running application."""
import json
import re
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
from .store import ROOT,atomic_json


def main():
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True)
        page=browser.new_page(viewport={'width':1440,'height':1000})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto('http://127.0.0.1:5173/?view=replay&map=270-m1&round=2&event_t=15',wait_until='networkidle',timeout=60000)
        panel=page.get_by_role('region',name='技能与大招补充数据')
        panel.wait_for(timeout=30000)
        panel.scroll_into_view_if_needed()
        panel.screenshot(path=str(ROOT/'research/ui-light-panel.png'))
        result={'loaded_real_round':panel.is_visible(),'players':panel.locator('.ve-player').count(),'browser_errors':errors}
        page.get_by_role('combobox',name='颜色主题').select_option('dark')
        page.wait_for_timeout(250)
        panel.screenshot(path=str(ROOT/'research/ui-dark-panel.png'))
        result['dark_theme']=page.locator('html').get_attribute('data-theme')=='dark'
        slider=page.get_by_role('slider',name='回合时间游标')
        slider.fill('20');slider.dispatch_event('input')
        page.wait_for_timeout(400)
        result['cursor_query_sync']='event_t=20' in page.url
        panel.get_by_role('button',name='疑难复核',exact=True).click()
        result['review_tracks']=panel.locator('.ve-track-row').count()
        panel.get_by_role('button',name='补充烟',exact=True).click()
        result['new_smoke_editor']=panel.get_by_text('烟半径（底图百分比）',exact=True).is_visible()
        result['evidence_element']=panel.locator('video').count()==1
        video=panel.locator('video')
        page.wait_for_timeout(1500)
        result['video_ready_state']=video.evaluate('(v)=>v.readyState')
        result['video_error']=video.evaluate('(v)=>v.error?.message ?? null')
        page.screenshot(path=str(ROOT/'research/ui-review.png'),full_page=True)
        # Draft-only changes exercise dragging without modifying real annotations.
        target=panel.locator('.ve-shape.is-selected circle').first
        box=target.bounding_box()
        if box:
            page.mouse.move(box['x']+box['width']/2,box['y']+box['height']/2)
            page.mouse.down();page.mouse.move(box['x']+box['width']/2+25,box['y']+box['height']/2+10,steps=4);page.mouse.up()
            result['dragged_draft']=True
        page.get_by_role('button',name='关闭详情',exact=True).click()
        slider.fill('-5');slider.dispatch_event('input');page.wait_for_timeout(250)
        page.reload(wait_until='networkidle');panel.wait_for()
        result['negative_cursor_refresh']=float(slider.input_value())==-5
        # Route only enrichment writes/reads to an actual API with a scratch artifact store.
        qa_pattern=re.compile(r'/api/maps/270-m1/rounds/2/enrichment(?:/corrections)?$')
        page.route(qa_pattern,lambda route: route.fulfill(response=route.fetch(url=route.request.url.replace(':5173',':8002'))))
        page.reload(wait_until='networkidle');panel.wait_for()
        slider.fill('15');slider.dispatch_event('input');page.wait_for_timeout(250)
        panel.get_by_role('button',name='疑难复核',exact=True).click()
        panel.locator('.ve-player > button').first.click()
        before_points=panel.get_by_label('当前点数',exact=True).input_value()
        panel.get_by_label('当前点数',exact=True).fill('0' if before_points!='0' else '1')
        panel.get_by_label('复核依据',exact=True).fill('Automated browser QA in isolated scratch store')
        panel.get_by_role('button',name='保存修正',exact=True).click()
        panel.get_by_text('已保存，修正历史已记录。',exact=True).wait_for()
        result['save_correction']=panel.get_by_label('当前点数',exact=True).input_value()!=before_points
        panel.locator('summary').filter(has_text='修正历史').click()
        panel.get_by_role('button',name='撤销这次修正',exact=True).last.click()
        expect(panel.get_by_label('当前点数',exact=True)).to_have_value(before_points,timeout=15000)
        result['undo_correction']=True
        page.get_by_role('button',name='关闭详情',exact=True).click()
        page.set_viewport_size({'width':390,'height':844})
        panel.scroll_into_view_if_needed();page.screenshot(path=str(ROOT/'research/ui-narrow.png'),full_page=True)
        result['narrow_horizontal_overflow']=page.evaluate('document.documentElement.scrollWidth>innerWidth')
        page.reload(wait_until='networkidle');panel.wait_for()
        result['deep_link_refresh']=panel.locator('.ve-player').count()==10
        page.unroute(qa_pattern)
        page.route('**/api/maps/270-m1/rounds/2/enrichment',lambda route:route.fulfill(status=422,json={'detail':'QA: damaged sidecar'}))
        page.reload(wait_until='networkidle')
        result['partial_failure']=page.get_by_text('QA: damaged sidecar',exact=True).is_visible() and page.get_by_role('heading',name='关键事件',exact=True).is_visible()
        page.unroute('**/api/maps/270-m1/rounds/2/enrichment')
        # Pilot rounds are now all processed; select a genuinely untouched published round.
        from src.api import catalog_index
        catalog={row['map_id']:row for row in catalog_index.load_catalog()}
        absent=next(row for row in catalog_index.usable_rounds().to_dict('records')
                    if row['map_id'] in catalog and catalog_index.resolve_map_path(catalog[row['map_id']])
                    and not (ROOT/'maps'/row['map_id']/f"r{int(row['round_num']):03d}"/'automatic.json').exists())
        page.goto(f"http://127.0.0.1:5173/?view=replay&map={absent['map_id']}&round={int(absent['round_num'])}",wait_until='networkidle')
        result['unprocessed_round_status']=page.get_by_text('本回合暂无视频补充数据；下方站位来自已有回放。',exact=True).is_visible()
        result['unprocessed_round_probe']={'map_id':absent['map_id'],'round_num':int(absent['round_num'])}
        atomic_json(ROOT/'reports/browser.json',result)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        browser.close()


if __name__=='__main__':main()
