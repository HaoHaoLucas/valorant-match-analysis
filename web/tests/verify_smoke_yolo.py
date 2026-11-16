"""Real API empty-state + isolated browser fixture interactions; no label/model QA."""
import copy
import json
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright, expect
from src.vod_enrichment.smoke_locations import derive
from src.vod_enrichment.schema import SmokePositionCandidate

BASE='http://127.0.0.1:5173'
OUT=Path('exports/vod_enrichment/validation/smoke-yolo-ui')


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    with urlopen(BASE+'/api/maps/270-m1/rounds/2/enrichment',timeout=90) as f:real=json.load(f)
    assert real['smoke_casts'] and real['smoke_locations']['status'] in ('not_processed','available','stale')
    original=copy.deepcopy(real)
    c=next(c for c in real['casts'] if c['ability_id']=='dark-cover')
    point=copy.deepcopy(real['smoke_position_candidates'][0])
    point.update(id='browser-fixture-smoke',legacy_ids=[],compatible_ability_ids=['dark-cover'],
                 association={'status':'unknown','candidate_cast_ids':[c['id']],'reason':'Browser fixture only'},
                 cast_link_status='unresolved',supporting_path_ids=[],
                 detection_confidence=.8,center_basis='box_center_estimate')
    for sample in point['samples']:sample.update(action_ms=c['action_ms']+500,alignment_error_ms=1500)
    point=SmokePositionCandidate.model_validate(point).model_dump(mode='json')
    state=copy.deepcopy(real);state['smoke_positions']=[point]
    state['coverage']['yolo_smoke']={'status':'available','acceptance':'not_evaluated'}
    undo=[]
    def refresh():state['smoke_locations'],state['smoke_casts']=derive(state)
    refresh()
    checks=[];errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,channel='msedge')
        page=browser.new_page(viewport={'width':1440,'height':1000},accept_downloads=True)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(BASE+'/?view=replay&map=270-m1&round=2',wait_until='domcontentloaded')
        panel=page.get_by_role('region',name='全特工烟雾落点与施放')
        expect(panel).to_be_visible(timeout=90000)
        if real['smoke_locations']['status']=='not_processed':
            expect(panel.get_by_text('本回合尚无 YOLO 烟雾观测',exact=False)).to_be_visible()
        elif real['smoke_locations']['status']=='available':
            assert sum(len(r.get('member_position_ids',[r['id']])) for r in real['smoke_locations']['rows'])==len(real['smoke_positions'])
        checks.append('real API reads offline observations and retains raw casts')
        def response(route):
            if route.request.method=='POST':
                change=route.request.post_data_json
                assert change['expected_revision']==state['revision']
                if change['operation']=='revert':state['smoke_positions']=undo.pop()
                else:
                    assert change['collection']=='smoke_positions'
                    undo.append(copy.deepcopy(state['smoke_positions']))
                    state['smoke_positions']=[SmokePositionCandidate.model_validate(change['record']).model_dump(mode='json')]
                state['revision']+=1;refresh()
            route.fulfill(json=state)
        page.route('**/api/maps/270-m1/rounds/2/enrichment',response)
        page.route('**/api/maps/270-m1/rounds/2/enrichment/corrections',response)
        page.reload(wait_until='domcontentloaded')
        expect(panel.get_by_role('button',name='烟雾落点 1',exact=False)).to_be_visible(timeout=90000)
        panel.get_by_role('button',name='烟雾落点 1',exact=False).click()
        expect(panel.get_by_text('当前位置仅为检测框中心估计。')).to_be_visible()
        expect(panel.get_by_text('归属依据：时间唯一。',exact=True)).to_be_visible()
        assert state['smoke_locations']['rows'][0]['cast_id']==c['id']
        checks.append('Omen time-only association shown with explicit basis despite coarse clock and no path')
        expect(panel.get_by_label('烟位 X',exact=True)).to_have_value(str(point['samples'][0]['point'][0]))
        panel.get_by_label('烟位 X',exact=True).fill('42')
        panel.get_by_label('烟位复核依据',exact=True).fill('Browser fixture correction; not a real label')
        panel.get_by_role('button',name='保存烟位修正',exact=True).click()
        expect(panel.get_by_text('已保存烟位与归属修正',exact=True)).to_be_visible()
        assert state['smoke_locations']['rows'][0]['center_plot_percent'][0]==42
        panel.get_by_role('button',name='撤销烟位修正',exact=True).click()
        expect(panel.get_by_text('已撤销烟位修正',exact=True)).to_be_visible()
        assert state['smoke_positions'][0]['samples']==point['samples']
        checks+=['fixture candidate confirmation and edit','fixture undo restores original coordinates']
        with page.expect_download() as download:panel.get_by_role('button',name='导出烟雾 JSON').click()
        exported=json.loads(Path(download.value.path()).read_text(encoding='utf-8'))
        assert exported['smoke_locations']==state['smoke_locations'] and exported['smoke_casts']==state['smoke_casts']
        assert exported['smoke_locations']['rows'][0]['association_basis']=='time_unique'
        checks.append('export equals current UI payload')
        page.reload(wait_until='domcontentloaded')
        expect(panel.get_by_label('烟位 X',exact=True)).to_be_visible(timeout=90000)
        checks.append('generic smoke location deep link survives reload')
        panel.get_by_label('烟雾归属',exact=True).select_option('unknown')
        expect(panel.get_by_role('button',name='烟雾落点 1',exact=False)).to_have_count(0)
        panel.get_by_label('烟雾归属',exact=True).select_option('all')
        for theme in ('light','dark'):
            page.get_by_label('颜色主题',exact=True).select_option(theme)
            for width in (1440,390):
                page.set_viewport_size({'width':width,'height':1000});panel.scroll_into_view_if_needed()
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
                panel.screenshot(path=str(OUT/f'{theme}-{width}.png'))
                checks.append(f'{theme} {width}px no horizontal overflow')
        # The evidence component points at the actual registered native video.
        evidence=panel.locator('.ve-location-detail video')
        expect(evidence).to_be_visible()
        page.wait_for_function("ms=>{const v=document.querySelector('[aria-label=\"全特工烟雾落点与施放\"] .ve-location-detail video');return v&&v.readyState>=2&&!v.seeking&&Math.abs(v.currentTime-ms/1000)<.1}",arg=point['evidence'][0]['video_ms'],timeout=60000)
        checks.append('source video decoded and sought to evidence timestamp')
        review=Path('exports/vod_enrichment/yolo/review-packets/train-00000.html').resolve()
        page.goto(review.as_uri())
        expect(page.get_by_role('heading',name='烟雾数据集 · 源帧复核')).to_be_visible()
        page.get_by_role('button',name='导出已完成复核 JSON').click()
        expect(page.get_by_role('status')).to_have_text('尚无完成复核的源帧。')
        assert page.locator('#image').evaluate('img=>img.complete&&img.naturalWidth===415')
        page.screenshot(path=str(OUT/'annotation-review-mobile.png'),full_page=True)
        checks.append('source review page loads native crop and refuses pending export')
        # Browser-only annotations: never imported into the real dataset.
        canvas=page.locator('#canvas');bounds=canvas.bounding_box()
        page.mouse.move(bounds['x']+30,bounds['y']+30);page.mouse.down()
        page.mouse.move(bounds['x']+60,bounds['y']+60);page.mouse.up()
        page.locator('#instance').fill('browser-fixture-only');page.locator('#instance').dispatch_event('change')
        page.locator('#note').fill('Browser draft persistence test, not a real visual label')
        page.locator('#next').click();page.locator('#prev').click()
        expect(page.locator('#objects').get_by_role('button',name='标签 1',exact=False)).to_have_count(1)
        assert not page.locator('#complete').is_checked()
        page.locator('#reviewer').fill('Browser test fixture');page.locator('#complete').check();page.locator('#save').click()
        with page.expect_download() as download:page.locator('#download').click()
        records=json.loads(Path(download.value.path()).read_text(encoding='utf-8'))
        assert len(records)==1 and records[0]['annotations'][0]['instance_id']=='browser-fixture-only'
        page.locator('#objects').get_by_role('button',name='标签 1',exact=False).click()
        page.locator('#remove').click();page.reload()
        expect(page.locator('#objects').get_by_role('button',name='标签 1',exact=False)).to_have_count(0)
        page.locator('#download').click()
        expect(page.get_by_role('status')).to_have_text('尚无完成复核的源帧。')
        checks.append('annotation drafts survive navigation and reload; editing invalidates completed export')
        recovered=Path('exports/vod_enrichment/yolo/review-packets/134-m1-all-00000.html').resolve()
        page.goto(recovered.as_uri());page.locator('#at').click()
        page.wait_for_function("()=>{const v=document.querySelector('#video');return v.readyState>=2&&!v.seeking&&v.videoWidth===1920&&Math.abs(v.currentTime-65.41535)<.1}",timeout=60000)
        assert page.locator('#image').evaluate('img=>img.complete&&img.naturalWidth===380')
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        checks.append('recovered native video seeks correctly and 380px crop fits mobile annotation page')
        browser.close()
    assert not errors,errors
    with urlopen(BASE+'/api/maps/270-m1/rounds/2/enrichment',timeout=90) as f:after=json.load(f)
    assert after['revision']==original['revision'] and after['smoke_positions']==original['smoke_positions']
    (OUT/'browser.json').write_text(json.dumps({'passed':True,'scope':'UI fixtures, not detection accuracy','checks':checks,'errors':errors},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(checks,ensure_ascii=False))


if __name__=='__main__':run()
