"""Live API and Chromium acceptance for combat/tempo. Services: 5174/8001."""
from pathlib import Path
import json
import re
from urllib.parse import urlencode, urlparse, parse_qs
from playwright.sync_api import sync_playwright, expect

expect.set_options(timeout=120000)

OUT=Path(__file__).resolve().parents[2]/'docs/design/event-screenshots'
OUT.mkdir(parents=True,exist_ok=True)
BASE='http://127.0.0.1:5174/'
report={'screenshots':[],'flows':[],'errors':[],'api':[]}
with sync_playwright() as p:
    browser=p.chromium.launch()
    context=browser.new_context(viewport={'width':1440,'height':1000})
    page=context.new_page();page.set_default_timeout(120000)
    page.on('pageerror',lambda e:report['errors'].append(str(e)))
    def goto(team,map,panel,**extra):
        page.goto(BASE+'?'+urlencode(dict(view='team',team=team,map=map,panel=panel,last_n=10,**extra)))
    def ready(selector):
        expect(page.locator(selector)).to_be_visible()
        expect(page.get_by_text('正在读取真实击杀与下包事件…')).to_have_count(0)
    for team,map in [('Wolves Esports','sunset'),('Team Heretics','lotus')]:
        response=context.request.get(BASE+'api/analysis/events?'+urlencode(dict(team=team,map=map,last_n=10,side='atk')),timeout=120000)
        assert response.ok,response.text()
        data=response.json();assert data['rounds'] and data['events']
        assert len({e['id'] for e in data['events']})==len(data['events'])
        assert all(e['side']=='atk' for e in data['events'])
        sites={s['id'] for s in data['regions']['sites']}
        assert sites==({'A','B','C'} if map=='lotus' else {'A','B'})
        report['api'].append({'map':map,'rounds':len(data['rounds']),'kills':sum(e['kind']=='kill' for e in data['events']),'plants':sum(e['kind']=='plant' for e in data['events']),'unassigned_kills':sum(e['kind']=='kill' and e['target_region']=='unknown' for e in data['events'])})
    goto('Wolves Esports','sunset','spatial')
    expect(page.locator('.hm-players')).to_be_visible()
    assert page.locator('.hm-main .ev-map-normal').bounding_box()['width']<=420
    page.locator('.hm-main').get_by_role('button',name='放大查看 ↗').click()
    expect(page.locator('dialog[open]')).to_be_visible()
    page.keyboard.press('Escape');expect(page.locator('dialog[open]')).to_have_count(0)
    page.get_by_label('行动后秒数',exact=True).fill('30')
    page.get_by_role('button',name='交火',exact=True).click()
    ready('.ev-summary')
    assert not page.locator('.hm-life-filters').is_visible()
    page.get_by_label('交火图层').select_option('dots')
    page.get_by_label('交火位置口径').select_option('actor')
    page.get_by_label('交火开始秒').fill('10');page.get_by_label('交火结束秒').fill('60')
    page.locator('.hm-players button').first.click()
    selected=page.locator('.hm-players button[aria-pressed=true]').count()
    expect(page.locator('.ev-hit').first).to_be_visible()
    page.locator('.ev-hit').first.click()
    expect(page.get_by_role('button',name='查看全部事件',exact=False)).to_be_visible()
    page.get_by_role('button',name='查看全部事件',exact=False).click()
    page.reload();ready('.ev-summary')
    expect(page.get_by_label('交火图层')).to_have_value('dots')
    expect(page.get_by_label('交火开始秒')).to_have_value('10')
    expect(page.get_by_label('交火结束秒')).to_have_value('60')
    assert page.locator('.hm-players button[aria-pressed=true]').count()==selected
    first=page.locator('.ev-evidence tbody tr').first
    event_time=float(first.locator('td').first.inner_text().rstrip('s'))
    first.get_by_role('button').click()
    expect(page.get_by_label('回合时间游标')).to_be_visible()
    assert abs(float(page.get_by_label('回合时间游标').input_value())-event_time)<.11
    page.get_by_role('button',name='返回空间观察',exact=False).click();ready('.ev-summary')
    expect(page.get_by_label('交火开始秒')).to_have_value('10')
    page.get_by_role('button',name='站位',exact=True).click();expect(page.get_by_label('行动后秒数',exact=True)).to_have_value('30')
    page.locator('.fw-tabs button').filter(has_text='进攻节奏').click();ready('.ev-site-cards')
    page.go_back();expect(page.get_by_label('行动后秒数',exact=True)).to_have_value('30')
    page.go_forward();ready('.ev-site-cards')
    report['flows'].append('map size/enlarge, shared selection, independent time, scatter evidence, reload, history and event-time replay return')
    for map,team in [('sunset','Wolves Esports'),('lotus','Team Heretics')]:
        goto(team,map,'tempo');ready('.ev-site-cards')
        expect(page.get_by_role('heading',name='各区域击杀节奏')).to_be_visible()
        expected=next(r['plants'] for r in report['api'] if r['map']==map)
        assert sum(int(v.split()[0]) for v in page.locator('.ev-site-cards strong').all_inner_texts())==expected
        cell=page.locator('.ev-matrix').first.locator('td button:not([disabled])').first
        cell.click();expect(page.locator('.ev-selected-evidence')).to_be_visible()
        assert page.locator('.ev-selected-evidence tbody tr').count()>0
        page.reload();ready('.ev-site-cards');expect(page.locator('.ev-selected-evidence')).to_be_visible()
        page.get_by_role('button',name='关闭明细').click()
        page.get_by_role('button',name='清空选手',exact=True).click()
        expect(page.get_by_text('当前选手范围没有进攻击杀事件。')).to_be_visible()
        expect(page).to_have_url(re.compile(r'tempo_players=(&|$)'))
        page.reload();ready('.ev-site-cards');expect(page.get_by_text('当前选手范围没有进攻击杀事件。')).to_be_visible()
        page.get_by_role('button',name='全选选手',exact=True).click()
        expect(page).to_have_url(re.compile(r'tempo_players=all'))
        page.reload();ready('.ev-site-cards')
        assert page.locator('.ev-player-picks button[aria-pressed=true]').count()>0
        page.get_by_label('节奏区域口径').select_option('actor')
        page.get_by_label('节奏显示单位').select_option('percent')
        report['flows'].append(map+' tempo sources, reload, empty players, position and units')
    goto('Wolves Esports','sunset','tempo',side='def')
    expect(page.get_by_text('当前筛选没有可用的进攻回合。',exact=False)).to_be_visible()
    report['flows'].append('defense selection does not silently use attacks')
    page.route('**/api/analysis/events?*',lambda route:route.fulfill(status=503,content_type='application/json',body='{"detail":"test failure"}'))
    goto('Wolves Esports','sunset','spatial',space_mode='combat')
    expect(page.get_by_role('button',name='重新加载事件')).to_be_visible()
    page.unroute('**/api/analysis/events?*')
    page.get_by_role('button',name='重新加载事件').click();ready('.ev-summary')
    page.locator('.hm-filters').get_by_role('button',name='清空',exact=True).click()
    expect(page).to_have_url(re.compile(r'players=(&|$)'))
    page.reload();ready('.ev-summary')
    assert page.locator('.hm-players button[aria-pressed=true]').count()==0
    report['flows'].append('events request failure/retry and combat empty player reload')
    for width in [1440,1280,834,390]:
        page.set_viewport_size({'width':width,'height':1000 if width>500 else 844})
        for theme in ['light','dark']:
            for name,panel,extra in [('stance','spatial',{}),('combat','spatial',{'space_mode':'combat'}),('tempo','tempo',{})]:
                goto('Team Heretics','lotus',panel,**extra)
                page.get_by_label('颜色主题').select_option(theme)
                if name=='combat':ready('.ev-summary')
                elif name=='tempo':ready('.ev-site-cards')
                else:expect(page.locator('.hm-players')).to_be_visible()
                page.wait_for_timeout(300)
                metrics=page.evaluate('''() => ({width:innerWidth,pageWidth:document.documentElement.scrollWidth,brokenImages:[...document.images].filter(i=>i.getClientRects().length && !i.naturalWidth).length})''')
                assert metrics['pageWidth']<=width,metrics
                assert not metrics['brokenImages'],metrics
                page.screenshot(path=str(OUT/f'{name}-{theme}-{width}.png'),full_page=True)
                report['screenshots'].append(dict(name=name,theme=theme,**metrics))
    assert not report['errors'],report['errors']
    browser.close()
(OUT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('Event browser acceptance passed:',len(report['screenshots']),'screenshots')
