"""Real replay/API/video checks. These are UI checks, not accuracy labels."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def run(base, output, channel=None):
    with urlopen(base+'/api/maps/270-m1/rounds/2/enrichment',timeout=60) as response:
        data=json.load(response)
    utility=next(u for u in data['utility_instances'] if u.get('cast_id')=='270-m1-r2-e681' and u.get('geometry_frames'))
    features=utility['attribution']['features']['omen_flight']
    path=next(s for o in data['ability_observations'] for s in o.get('visual_spatial',[]) if s['id']==features['path_id'])
    estimate=next(r for r in data['omen_arrivals']['records'] if r['path_id']==path['id'] and r['cast_id']==utility['cast_id'])
    assert estimate['status']=='inferred' and estimate['predicted_video_ms'] is not None
    assert len([u for u in data['utility_instances'] if u.get('geometry_frames') and u.get('attribution',{}).get('group_id')==utility['attribution']['group_id']])==1
    legacy=utility['legacy_ids'][0]
    href=base+'/?'+urlencode(dict(view='replay',map='270-m1',round=2,utility=legacy,event_t=utility['geometry_frames'][0]['action_ms']/1000))
    checks=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,**({'channel':channel} if channel else {}))
        page=browser.new_page(viewport={'width':1440,'height':1000})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(href,wait_until='domcontentloaded',timeout=60000)
        detail=page.get_by_label('Omen 烟动画证据',exact=True)
        expect(detail).to_be_visible(timeout=60000)
        expect(detail.get_by_text('生效未知',exact=True)).to_be_visible()
        expect(detail.get_by_label('Omen 距离到达推算',exact=True)).to_be_visible()
        expect(detail.get_by_text('按距离推算飞行耗时',exact=False)).to_contain_text(f"{estimate['travel_ms']/1000:.3f} s")
        points=detail.locator('.ve-ability-visual circle')
        expect(points).to_have_count(len(path['samples']))
        for i,s in enumerate(path['samples']):
            assert abs(float(points.nth(i).get_attribute('cx'))-s['point'][0])<1e-8
            assert abs(float(points.nth(i).get_attribute('cy'))-s['point'][1])<1e-8
        checks.extend(['legacy ID deep link','single merged instance','native plot coordinates unchanged'])
        video=page.locator('.ve-detail').filter(has=detail).locator('video')
        page.wait_for_function("()=>{const v=document.querySelector('.ve-detail .ve-evidence video');return v && v.readyState>=2 && !v.seeking;}",timeout=60000)
        for label,pts in [('定位预计到达',estimate['predicted_video_ms']),
                          ('查看移动动画',path['samples'][0]['video_ms']),
                          ('定位动画到达',features['arrival_video_window_ms'][1]),
                          ('定位烟体首次可见',features['appearance_video_window_ms']['latest_ms'])]:
            detail.get_by_role('button',name=label,exact=True).click()
            page.wait_for_function("target=>Math.abs(document.querySelector('.ve-detail .ve-evidence video').currentTime-target)<.02",arg=pts/1000,timeout=15000)
            checks.append(label)
        expect(detail.locator('.ve-omen-footprint')).to_have_count(1)
        points.first.focus();points.first.press('Enter')
        page.wait_for_function("target=>Math.abs(document.querySelector('.ve-detail .ve-evidence video').currentTime-target)<.02",arg=path['samples'][0]['video_ms']/1000)
        expect(detail.locator('.ve-omen-footprint')).to_have_count(0)
        checks.append('sample keyboard seek and no footprint before observation')
        before=video.evaluate('el=>el.currentTime')
        page.get_by_label('下一原生帧',exact=True).click()
        page.wait_for_function("target=>Math.abs(document.querySelector('.ve-detail .ve-evidence video').currentTime-target)<.01",arg=before+path['evidence'][0]['frame_ms']/1000)
        checks.append('native frame stepping')
        page.reload(wait_until='domcontentloaded');expect(detail).to_be_visible(timeout=60000)
        checks.append('legacy deep link refresh')
        for theme in ['light','dark']:
            page.get_by_label('颜色主题',exact=True).select_option(theme)
            page.wait_for_function('theme=>document.documentElement.dataset.theme===theme',arg=theme)
            for width in [1440,390]:
                page.set_viewport_size({'width':width,'height':1000})
                detail.scroll_into_view_if_needed()
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),(theme,width)
                expect(detail).to_be_visible()
                output.parent.mkdir(parents=True,exist_ok=True)
                detail.screenshot(path=str(output.with_name(f'omen-{theme}-{width}.png')))
                checks.append(f'{theme} {width}px')
        assert not errors,errors
        browser.close()
    result={'source':'real API and native source video','recognition_accuracy':'not_assessed',
            'map_id':'270-m1','round_num':2,'utility_id':utility['id'],'legacy_id':legacy,
            'cast_id':utility['cast_id'],'samples':len(path['samples']),'passed':checks,'errors':errors}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',default='http://127.0.0.1:5173')
    parser.add_argument('--channel')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[2] / 'exports/vod_enrichment/validation/omen-browser.json')
    args=parser.parse_args()
    print(json.dumps(run(args.base,args.output,args.channel),ensure_ascii=False))
