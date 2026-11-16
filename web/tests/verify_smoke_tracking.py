"""Read-only real API/video QA for the Omen position/appearance workflow."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def run(base, output):
    with urlopen(base+'/api/maps/270-m1/rounds/2/enrichment',timeout=60) as response:
        data=json.load(response)
    item=next(p for p in data['smoke_position_candidates'] if p.get('appearance')
              and p['association']['candidate_cast_ids']==['270-m1-r2-e509'])
    legacy=next((alias for alias in item['legacy_ids'] if alias.startswith('smoke-body-')),item['id'])
    href=base+'/?'+urlencode({'view':'replay','map':'270-m1','round':2,'smoke_position':legacy})
    checks=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,channel='msedge')
        page=browser.new_page(viewport={'width':1440,'height':1000})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(href,wait_until='domcontentloaded',timeout=60000)
        panel=page.locator('details.ve-smoke-positions')
        expect(panel).to_be_visible(timeout=60000)
        expect(panel).to_contain_text('小地图烟体出现：原视频')
        expect(panel).to_contain_text('消散时间仍待核验')
        checks.append('old body ID resolves to recovered Omen center')
        for label,evidence in zip(('出现前标记帧','出现后烟体帧'),item['appearance']['evidence']):
            panel.get_by_role('button',name=label,exact=True).click()
            page.wait_for_function("ms=>{const v=document.querySelector('.ve-smoke-positions video');return v&&v.readyState>=2&&!v.seeking&&Math.abs(v.currentTime-ms/1000)<.035}",arg=evidence['video_ms'],timeout=60000)
            assert panel.locator('video').evaluate('(v)=>v.videoWidth===1920&&v.error===null')
            checks.append(label+' seeks native source')
        page.reload(wait_until='domcontentloaded')
        expect(panel).to_contain_text('小地图烟体出现：原视频',timeout=60000)
        checks.append('alias deep link survives refresh')
        for theme in ('light','dark'):
            page.get_by_label('颜色主题',exact=True).select_option(theme)
            for width in (1440,390):
                page.set_viewport_size({'width':width,'height':1000})
                panel.scroll_into_view_if_needed()
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
                output.parent.mkdir(parents=True,exist_ok=True)
                panel.screenshot(path=str(output.with_name(f'smoke-tracking-{theme}-{width}.png')))
                checks.append(f'{theme} {width}px')
        # A draft geometry edit must immediately invalidate its old timing.
        page.get_by_label('烟位 X',exact=True).fill('15')
        expect(panel).not_to_contain_text('小地图烟体出现：原视频')
        expect(panel.get_by_role('button',name='出现后烟体帧',exact=True)).to_have_count(0)
        checks.append('draft geometry edit clears stale appearance; no write submitted')
        assert not errors,errors
        output.write_text(json.dumps({'checks':checks,'page_errors':errors,'manual_writes':False},ensure_ascii=False,indent=2),encoding='utf-8')
        browser.close()
    return checks


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',default='http://127.0.0.1:5173')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(run(args.base,args.output),ensure_ascii=False))
