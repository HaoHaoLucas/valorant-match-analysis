"""Read-only native smoke ownership and colour-evidence navigation check."""
import json
from playwright.sync_api import sync_playwright,expect
from .store import ROOT,atomic_json
from .storage import cache_root


def main():
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True);page=browser.new_page(viewport={'width':1440,'height':1000})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        data=page.request.get('http://127.0.0.1:8001/api/maps/270-m1/rounds/2/enrichment').json()
        item=next(u for u in data['utility_instances'] if u['id']=='visual-smoke-148698-500')
        start=(item['geometry_frames'][0]['action_ms']+1)/1000
        page.goto(f'http://127.0.0.1:5173/?view=replay&map=270-m1&round=2&event_t={start}',wait_until='networkidle',timeout=60000)
        panel=page.get_by_role('region',name='技能与大招补充数据');panel.wait_for(timeout=30000)
        panel.get_by_label('归属选手筛选',exact=True).select_option('10612')
        result={'owner_label': 'v1c · omen' in panel.inner_text(),'smoke_visible':panel.locator('.ve-shape circle').count()>0,
                'no_invented_activation':item['active_intervals']==[]}
        panel.locator('.ve-track-row > button').filter(has_text='dark-cover').first.click()
        evidence=panel.get_by_label('归属过程证据');result['colour_evidence_buttons']=evidence.get_by_role('button').count()
        ev=item['attribution']['evidence'][0]
        evidence.get_by_role('button',name='归属证据 1',exact=True).click()
        video=panel.locator('video')
        page.wait_for_function('''({ms})=>{const v=document.querySelector('.ve-evidence video');return v&&v.readyState>=2&&!v.seeking&&Math.abs(v.currentTime-ms/1000)<.05}''',arg={'ms':ev['video_ms']},timeout=30000)
        segment=next(s for s in data['alignment'] if s['kind']=='live' and s['video_start_ms']<=ev['video_ms']<s['video_end_ms'])
        at=segment['action_start_ms']+(ev['video_ms']-segment['video_start_ms'])/(segment['video_end_ms']-segment['video_start_ms'])*(segment['action_end_ms']-segment['action_start_ms'])
        slider=page.get_by_role('slider',name='回合时间游标')
        result.update(native_video_decoded=video.evaluate('(v)=>v.videoWidth===1920&&v.error===null'),
                      evidence_cursor_sync=abs(float(slider.input_value())-at/1000)<.02,
                      evidence_video_ms=video.evaluate('(v)=>v.currentTime*1000'))
        page.get_by_role('button',name='关闭详情',exact=True).click()
        panel.get_by_label('技能地图图层',exact=True).select_option('activation')
        result['activation_layer_empty']=panel.locator('.ve-shape').count()==0
        panel.get_by_label('技能地图图层',exact=True).select_option('ownership')
        for theme in ('light','dark'):
            page.get_by_role('combobox',name='颜色主题').select_option(theme)
        page.set_viewport_size({'width':390,'height':844});result['narrow_no_overflow']=not page.evaluate('document.documentElement.scrollWidth>innerWidth')
        page.reload(wait_until='networkidle');panel.wait_for();result['deep_link_refresh']=abs(float(slider.input_value())-at/1000)<.02
        result['browser_errors']=errors
        dest=cache_root(ROOT).parent/'smoke-transition-evidence/browser.png';panel.screenshot(path=str(dest))
        atomic_json(ROOT/'reports/smoke-transition-browser.json',result);print(json.dumps(result),flush=True)
        browser.close()
        assert all(v for k,v in result.items() if isinstance(v,bool)),result
        assert not errors,result


if __name__=='__main__':main()
