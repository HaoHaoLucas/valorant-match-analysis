"""Real API/preview/export checks, without writing review journals."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def run(base, output):
    with urlopen(base+'/api/maps/270-m1/rounds/2/enrichment',timeout=60) as response:
        data=json.load(response)
    candidate=data['omen_smokes_candidate']
    item=next(r for r in candidate['rows'] if r['track_ids'])
    assert data['omen_smokes']['selection_mode']=='legacy_until_acceptance'
    checks=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,channel='msedge')
        page=browser.new_page(viewport={'width':1440,'height':1000},accept_downloads=True)
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(f"{base}/?view=replay&map=270-m1&round=2&omen_smoke={item['cast_id']}",wait_until='domcontentloaded')
        preview=page.get_by_role('checkbox',name='预览原生追踪对照结果（不替换默认）')
        expect(preview).not_to_be_checked(timeout=60000)
        panel=page.get_by_role('region',name='Omen 施放与烟位')
        def exported():
            with page.expect_download() as d:panel.get_by_role('button',name='导出本回合 Omen JSON').click()
            return json.loads(Path(d.value.path()).read_text(encoding='utf-8'))
        assert exported()['rows']==data['omen_smokes']['rows']
        preview.check()
        expect(panel.locator('.ve-omen-detail')).to_have_attribute('data-cast-id',item['cast_id'])
        expect(panel.locator('.ve-omen-detail')).to_contain_text('此观测不是生效时间')
        assert exported()['rows']==candidate['rows']
        checks+=['default remains legacy','preview export equals live candidate API','arrival and activation labelled separately']
        slider=page.get_by_label('回合时间游标',exact=True)
        def seek(ms):
            slider.evaluate("(el,v)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,v);el.dispatchEvent(new Event('input',{bubbles:true}));el.dispatchEvent(new Event('change',{bubbles:true}));}",str(ms/1000))
        marker=page.locator(f'.ve-omen-estimates [data-cast-id="{item["cast_id"]}"]')
        seek(item['estimate']['start_ms']+50);expect(marker).to_have_count(1)
        panel.get_by_role('checkbox',name='显示低置信归属').uncheck();expect(marker).to_have_count(0)
        panel.get_by_role('checkbox',name='显示低置信归属').check();expect(marker).to_have_count(1)
        seek(item['estimate']['end_ms']+50);expect(marker).to_have_count(0)
        checks.append('partial paths obey estimated lifecycle and low-confidence filter')
        supported=next(r for r in candidate['rows'] if r['basis']=='flight_partial' and r['confidence']=='supported')
        panel.locator('.ve-omen-casts button').nth(candidate['rows'].index(supported)).click()
        expect(panel.locator('.ve-omen-detail')).to_contain_text('归属有标记或路径支持')
        expect(panel.locator('.ve-omen-detail')).to_contain_text('部分原生路径')
        seek(supported['estimate']['start_ms']+50)
        panel.get_by_role('checkbox',name='显示低置信归属').uncheck()
        expect(page.locator(f'.ve-omen-estimates [data-cast-id="{supported["cast_id"]}"]')).to_have_count(1)
        panel.get_by_role('checkbox',name='显示低置信归属').check()
        checks.append('supported partial path remains visible when low confidence hidden')
        panel.locator('.ve-omen-casts button').nth(candidate['rows'].index(item)).click()
        panel.get_by_role('button',name='烟位证据 1 ·',exact=False).click()
        page.wait_for_function("ms=>{const v=document.querySelector('.ve-omen-detail video');return v&&v.readyState>=2&&!v.seeking&&Math.abs(v.currentTime-ms/1000)<.05}",arg=item['evidence'][0]['video_ms'],timeout=60000)
        checks.append('new native path evidence seeks source video')
        output.parent.mkdir(parents=True,exist_ok=True)
        for theme in ('light','dark'):
            page.get_by_label('颜色主题',exact=True).select_option(theme)
            for width in (1440,390):
                page.set_viewport_size({'width':width,'height':1000})
                panel.scroll_into_view_if_needed()
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
                panel.screenshot(path=str(output.with_name(f'cast-{theme}-{width}.png')))
                checks.append(f'{theme} {width}px')
        preview.uncheck();assert exported()['rows']==data['omen_smokes']['rows']
        preview.check()
        page.get_by_role('button',name='第 3 回合，',exact=False).click()
        expect(preview).not_to_be_checked(timeout=60000)
        expect(page.locator('.ve-omen-detail')).to_have_count(0)
        checks.append('round switch resets preview and cast selection')
        assert not errors,errors
        output.write_text(json.dumps({'checks':checks,'page_errors':errors,'manual_writes':False},ensure_ascii=False,indent=2),encoding='utf-8')
        browser.close()
    return checks


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',default='http://127.0.0.1:5173')
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    print(json.dumps(run(args.base,args.output),ensure_ascii=False))
