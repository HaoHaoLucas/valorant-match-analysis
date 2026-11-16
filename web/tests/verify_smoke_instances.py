"""Real grouped read plus isolated fragment-edit/undo UI; no real corrections."""
import copy
import json
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright, expect
from src.vod_enrichment.smoke_locations import derive
from src.vod_enrichment.schema import SmokePositionCandidate

BASE='http://127.0.0.1:5173'
OUT=Path('exports/vod_enrichment/validation/smoke-instances-ui')
API='/api/maps/274-m2/rounds/21/enrichment'


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    with urlopen(BASE+API,timeout=90) as f:real=json.load(f)
    assert real['smoke_locations']['instance_grouping']['status']=='available'
    assert real['smoke_locations']['instance_count']<len(real['smoke_positions'])
    group=next(r for r in real['smoke_locations']['rows'] if len(r['member_position_ids'])>1)
    second=group['member_position_ids'][1]
    raw=next(r for r in real['smoke_positions'] if r['id']==second)
    state=copy.deepcopy(real);undo=[];checks=[];errors=[]
    def refresh():state['smoke_locations'],state['smoke_casts']=derive(state)
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,channel='msedge')
        page=browser.new_page(viewport={'width':1440,'height':1000},accept_downloads=True)
        page.on('pageerror',lambda e:errors.append(str(e)))
        url=BASE+'/?view=replay&map=274-m2&round=21&smoke_location='+second
        page.goto(url,wait_until='domcontentloaded')
        panel=page.get_by_role('region',name='全特工烟雾落点与施放')
        expect(panel.get_by_label('编辑原始观测片段',exact=True)).to_have_value(second,timeout=90000)
        expect(panel.get_by_label('烟位 X',exact=True)).to_have_value(str(raw['samples'][0]['point'][0]))
        checks.append('real instance API and legacy member deep link select the correct raw fragment')
        def response(route):
            if route.request.method=='POST':
                change=route.request.post_data_json
                assert change['expected_revision']==state['revision']
                if change['operation']=='revert':state['smoke_positions']=undo.pop()
                else:
                    undo.append(copy.deepcopy(state['smoke_positions']))
                    record=SmokePositionCandidate.model_validate(change['record']).model_dump(mode='json')
                    state['smoke_positions']=[record if r['id']==record['id'] else r for r in state['smoke_positions']]
                state['revision']+=1;refresh()
            route.fulfill(json=state)
        page.route('**'+API,response);page.route('**'+API+'/corrections',response)
        page.reload(wait_until='domcontentloaded')
        expect(panel.get_by_label('烟位 X',exact=True)).to_be_visible(timeout=90000)
        panel.get_by_label('烟位 X',exact=True).fill('42')
        panel.get_by_label('烟位复核依据',exact=True).fill('Isolated instance browser fixture, not a real correction')
        panel.get_by_role('button',name='保存烟位修正',exact=True).click()
        expect(panel.get_by_text('已保存烟位与归属修正',exact=True)).to_be_visible()
        expect(panel.get_by_text('部分观测已修改，相关合并暂停使用；人工修正已保留。',exact=True)).to_be_visible()
        assert state['smoke_locations']['instance_count']>real['smoke_locations']['instance_count']
        assert next(r for r in state['smoke_positions'] if r['id']==second)['samples'][0]['point'][0]==42
        panel.get_by_role('button',name='撤销烟位修正',exact=True).click()
        expect(panel.get_by_text('已撤销烟位修正',exact=True)).to_be_visible()
        assert state['smoke_locations']['instance_count']==real['smoke_locations']['instance_count']
        checks.append('editing a member suspends its group, preserves manual coordinates, undo restores the group')
        with page.expect_download() as download:panel.get_by_role('button',name='导出烟雾 JSON').click()
        exported=json.loads(Path(download.value.path()).read_text(encoding='utf-8'))
        assert exported['smoke_positions']==state['smoke_positions']
        assert exported['smoke_locations']==state['smoke_locations']
        checks.append('export contains both grouped results and original fragment evidence')
        for width in (1440,390):
            page.set_viewport_size({'width':width,'height':1000});panel.scroll_into_view_if_needed()
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            panel.screenshot(path=str(OUT/f'group-{width}.png'))
            checks.append(f'{width}px no horizontal overflow')
        browser.close()
    assert not errors,errors
    with urlopen(BASE+API,timeout=90) as f:after=json.load(f)
    assert after['revision']==real['revision'] and after['smoke_positions']==real['smoke_positions']
    result={'passed':True,'checks':checks,'errors':errors,'real_data_modified':False}
    (OUT/'browser.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':run()
