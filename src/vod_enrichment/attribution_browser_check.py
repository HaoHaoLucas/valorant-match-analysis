"""Exercise ownership review against native pilot data in an isolated API store."""
import json
import re
from playwright.sync_api import sync_playwright, expect
from .store import ROOT, atomic_json


def main():
    result = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width':1440, 'height':1000})
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        pattern = re.compile(r'/api/maps/270-m1/rounds/2/enrichment(?:/corrections)?$')
        page.route(pattern, lambda route: route.fulfill(response=route.fetch(url=route.request.url.replace(':5173', ':8002'))))
        endpoint = 'http://127.0.0.1:8002/api/maps/270-m1/rounds/2/enrichment'
        before = page.request.get(endpoint).json()
        items = before['utility_instances']
        target = next(u for u in items if (u.get('attribution') or {}).get('status')=='inferred' and u['category']=='wall')
        group = [u for u in items if (u.get('attribution') or {}).get('group_id')==target['attribution']['group_id']]
        start = target['geometry_frames'][0]['action_ms']/1000
        page.goto(f'http://127.0.0.1:5173/?view=replay&map=270-m1&round=2&event_t={start}', wait_until='networkidle', timeout=60000)
        panel = page.get_by_role('region', name='技能与大招补充数据')
        panel.wait_for(timeout=30000)
        result['ten_players'] = panel.locator('.ve-player').count()==10
        result['grouped_tracks'] = panel.locator('.ve-track-row').count()
        panel.get_by_label('归属选手筛选', exact=True).select_option(target['player_id'])
        result['player_filter'] = panel.locator('.ve-track-row').count()==1
        panel.get_by_label('归属特工筛选', exact=True).select_option('viper')
        result['agent_filter'] = panel.locator('.ve-track-row').count()==1
        result['observed_geometry_visible'] = panel.locator('.ve-shape').count()>0
        panel.get_by_label('技能地图图层',exact=True).select_option('activation')
        result['unknown_activation_stays_empty'] = panel.locator('.ve-shape').count()==0
        panel.get_by_label('技能地图图层',exact=True).select_option('ownership')
        panel.get_by_role('button',name='疑难复核',exact=True).click()
        panel.locator('.ve-track-row > button').first.click()
        result['evidence_video'] = panel.locator('video').count()==1
        panel.get_by_role('button',name='标记归属无法判断',exact=True).click()
        panel.get_by_label('复核依据',exact=True).fill('Isolated automated ownership group save/undo QA; not a real annotation')
        panel.get_by_role('button',name='保存修正',exact=True).click()
        panel.get_by_text('已保存，修正历史已记录。',exact=True).wait_for(timeout=30000)
        saved = page.request.get(endpoint).json()
        members = {u['id']:u for u in saved['utility_instances']}
        result['whole_group_unknown'] = all(members[u['id']]['player_id'] is None and members[u['id']]['attribution']['status']=='unknown' for u in group)
        result['geometry_activation_unchanged'] = all(members[u['id']]['geometry_frames']==u['geometry_frames'] and members[u['id']]['active_intervals']==u['active_intervals'] for u in group)
        result['rib_casts_unchanged'] = saved['casts']==before['casts']
        panel.locator('summary').filter(has_text='修正历史').click()
        panel.get_by_role('button',name='撤销这次修正',exact=True).last.click()
        expect(panel.get_by_label('归属选手',exact=True)).to_have_value(target['player_id'],timeout=30000)
        restored = page.request.get(endpoint).json()
        restored_ids = {u['id']:u for u in restored['utility_instances']}
        result['group_undo'] = all(restored_ids[u['id']]['attribution']==u['attribution'] and restored_ids[u['id']]['player_id']==u['player_id'] for u in group)
        page.get_by_role('button',name='关闭详情',exact=True).click()
        for theme in ('light','dark'):
            page.get_by_role('combobox',name='颜色主题').select_option(theme)
            panel.screenshot(path=str(ROOT/f'research/ownership-{theme}.png'))
        page.set_viewport_size({'width':390,'height':844})
        result['narrow_no_overflow'] = not page.evaluate('document.documentElement.scrollWidth>innerWidth')
        page.reload(wait_until='networkidle');panel.wait_for()
        result['deep_link'] = panel.locator('.ve-player').count()==10
        result['browser_errors'] = errors
        atomic_json(ROOT/'reports/attribution-browser.json',result)
        print(json.dumps(result),flush=True)
        browser.close()
        assert all(v for k,v in result.items() if isinstance(v,bool)), result
        assert not errors, errors


if __name__=='__main__':main()
