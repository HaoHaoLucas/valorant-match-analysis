"""Exercise current location API and real Edge UI without editing review logs."""
import json
from pathlib import Path
from urllib.request import urlopen
from playwright.sync_api import sync_playwright, expect

OUT=Path('exports/vod_enrichment/validation/omen-locations-v1')
BASE='http://127.0.0.1:5173'


def run():
    with urlopen(BASE+'/api/maps/270-m1/rounds/2/enrichment',timeout=90) as f:data=json.load(f)
    result=data['omen_locations'];untimed=next(r for r in result['rows'] if not r['estimate'])
    timed=next(r for r in result['rows'] if r['estimate'])
    checks=[];errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,channel='msedge')
        page=browser.new_page(viewport={'width':1440,'height':1000},accept_downloads=True)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(BASE+'/?view=replay&map=270-m1&round=2',wait_until='domcontentloaded')
        panel=page.get_by_role('region',name='Omen 回合落点总览')
        expect(panel).to_be_visible(timeout=90000)
        mode=panel.get_by_label('烟位显示方式');expect(mode).to_have_value('overview')
        expect(panel.locator('svg [data-location-id]')).to_have_count(len(result['rows']))
        def export():
            with page.expect_download() as d:panel.get_by_role('button',name='导出本回合落点 JSON').click()
            return json.loads(Path(d.value.path()).read_text(encoding='utf-8'))
        assert export()['rows']==result['rows'];checks+=['default overview','all positions visible','API/export equality']
        index=next(i for i,r in enumerate(result['rows']) if r['id']==untimed['id'])
        panel.locator('.ve-location-list button').nth(index).click()
        expect(panel.locator('.ve-location-detail')).to_have_attribute('data-location-id',untimed['id'])
        page.wait_for_function("ms=>{const v=document.querySelector('.ve-location-detail video');return v&&v.readyState>=2&&!v.seeking&&Math.abs(v.currentTime-ms/1000)<.1}",arg=untimed['evidence'][0]['video_ms'],timeout=60000)
        checks+=['untimed point selectable','source video actually decoded and sought']
        page.reload(wait_until='domcontentloaded')
        expect(panel.locator('.ve-location-detail')).to_have_attribute('data-location-id',untimed['id'],timeout=90000)
        checks.append('location deep link survives refresh')
        panel.get_by_label('烟位归属筛选').select_option('unknown')
        expect(panel.locator('svg [data-location-id]')).to_have_count(sum(not r['player_id'] for r in result['rows']))
        panel.get_by_label('烟位归属筛选').select_option('all')
        mode.select_option('timed')
        slider=page.get_by_label('回合时间游标',exact=True)
        def seek(ms):
            slider.evaluate("(el,v)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,v);el.dispatchEvent(new Event('input',{bubbles:true}));el.dispatchEvent(new Event('change',{bubbles:true}));}",str(ms/1000))
        marker=panel.locator(f'svg [data-location-id="{timed["id"]}"]')
        seek(timed['estimate']['start_ms']+50);expect(marker).to_have_count(1)
        seek(min(data['action_end_ms'],timed['estimate']['end_ms'])+50);expect(marker).to_have_count(0)
        expect(panel.locator('.ve-location-list button')).to_have_count(len(result['rows']))
        mode.select_option('overview');expect(panel.locator('svg [data-location-id]')).to_have_count(len(result['rows']))
        checks+=['owner filters','timed start/end','untimed rows retained','overview independent of replay time']
        for theme in ('light','dark'):
            page.get_by_label('颜色主题',exact=True).select_option(theme)
            for width in (1440,390):
                page.set_viewport_size({'width':width,'height':1000});panel.scroll_into_view_if_needed()
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
                assert panel.locator('.ve-location-list').evaluate("el=>[...el.querySelectorAll('button')].every(b=>[...b.children].every(c=>c.getBoundingClientRect().bottom<=b.getBoundingClientRect().bottom+1))")
                panel.screenshot(path=str(OUT/f'locations-{theme}-{width}.png'))
                checks.append(f'{theme} {width}px no horizontal overflow')
        page.get_by_role('button',name='第 3 回合，',exact=False).click()
        expect(panel.locator('.ve-location-detail')).to_have_count(0,timeout=90000)
        expect(mode).to_have_value('overview')
        checks.append('round switch resets selection and mode')
        old=data['omen_smokes']['rows'][0]['cast_id']
        page.goto(BASE+f'/?view=replay&map=270-m1&round=2&omen_smoke={old}',wait_until='domcontentloaded')
        expect(page.locator('.ve-omen-detail')).to_have_attribute('data-cast-id',old,timeout=90000)
        checks.append('legacy per-cast deep link')
        oldpoint=data['smoke_position_candidates'][0]
        page.goto(BASE+f'/?view=replay&map=270-m1&round=2&smoke_position={oldpoint["id"]}',wait_until='domcontentloaded')
        expect(page.get_by_label('烟位 X',exact=True)).to_have_value(str(oldpoint['samples'][0]['point'][0]),timeout=90000)
        checks.append('legacy position edit deep link')
        browser.close()
    assert not errors,errors
    (OUT/'browser.json').write_text(json.dumps({'passed':True,'checks':checks,'errors':errors},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(checks,ensure_ascii=False))


if __name__=='__main__':run()
