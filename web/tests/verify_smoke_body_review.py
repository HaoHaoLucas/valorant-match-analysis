"""Actual local review page QA. All edits are disposable browser fixtures."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

ROOT=Path('exports/vod_enrichment/yolo/body-pilot').resolve()
OUT=ROOT/'review-validation'


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    info=json.loads((ROOT/'latest-review-packet.json').read_text())
    page_path=Path(info['page']);packet=json.loads((page_path.parent/'packet.json').read_text())
    checks=[];errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='msedge',headless=True)
        context=browser.new_context(viewport={'width':1440,'height':1100},accept_downloads=True)
        page=context.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('dialog',lambda dialog:dialog.accept())
        page.goto(page_path.as_uri(),wait_until='load')
        page.wait_for_function('document.querySelector("#image").naturalWidth>0 && document.querySelector("#video").readyState>=2')
        assert page.locator('#frameSelect option').count()==len(packet['images'])
        split=packet.get('review_split','train')
        assert split in ('train','val') and all(r['split']==split for r in packet['images'])
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        loaded=page.evaluate('''async()=>await Promise.all(packet.images.map(r=>new Promise(resolve=>{let i=new Image();i.onload=()=>resolve(i.naturalWidth===r.width);i.onerror=()=>resolve(false);i.src=r.image_url})))''')
        assert all(loaded)
        checks.append(f"{len(packet['images'])} {split}-only native images loaded")
        page.locator('#video').evaluate('(v)=>v.play()')
        page.wait_for_timeout(300);page.locator('#video').evaluate('(v)=>v.pause()')
        before=page.locator('#video').evaluate('(v)=>v.currentTime')
        page.locator('#backFrame').click();page.wait_for_timeout(120)
        back=page.locator('#video').evaluate('(v)=>v.currentTime');assert back<before
        page.locator('#forwardFrame').click();page.wait_for_timeout(120)
        assert page.locator('#video').evaluate('(v)=>v.currentTime')>back
        page.locator('#anchor').click();page.wait_for_timeout(100)
        assert abs(page.locator('#video').evaluate('(v)=>v.currentTime')-packet['images'][0]['clip']['anchor_s'])<.04
        checks.append('native-rate context video decodes, plays and steps to neighboring source timestamps')
        def state():return page.evaluate('JSON.parse(localStorage.getItem(key)||"{}")')
        def draw(x1,y1,x2,y2):
            box=page.locator('#canvas').bounding_box();r=packet['images'][int(page.locator('#frameSelect').input_value())]
            page.mouse.move(box['x']+x1/r['width']*box['width'],box['y']+y1/r['height']*box['height'])
            page.mouse.down();page.mouse.move(box['x']+x2/r['width']*box['width'],box['y']+y2/r['height']*box['height'],steps=5);page.mouse.up()
        first=packet['images'][0]['id'];original=len(packet['images'][0]['annotations'])
        page.locator('#addMode').click();draw(10,10,35,37)
        assert len(state()['frames'][first]['annotations'])==original+1
        page.locator('#selectMode').click();draw(22,22,27,27)
        moved=state()['frames'][first]['annotations'][-1]['box'];assert moved[0]>13
        draw(moved[2],moved[3],moved[2]+5,moved[3]+5)
        assert state()['frames'][first]['annotations'][-1]['box'][2]>moved[2]+3
        page.locator('#remove').click();assert len(state()['frames'][first]['annotations'])==original
        page.locator('#undo').click();assert len(state()['frames'][first]['annotations'])==original+1
        checks.append('create, move, resize, delete and undo use native image coordinates')
        page.locator('#showBoxes').uncheck();assert page.locator('#canvas rect').count()==0
        page.locator('#showBoxes').check();page.locator('#reviewer').fill('Browser QA fixture — not a real review')
        page.locator('#note').fill('Fixture only: verify draft persistence')
        page.locator('#next').click();page.locator('#prev').click();page.reload(wait_until='load')
        expect(page.locator('#note')).to_have_value('Fixture only: verify draft persistence')
        assert len(state()['frames'][first]['annotations'])==original+1
        page.locator('#decision').select_option('confirmed');page.locator('#complete').check();page.locator('#save').click()
        assert state()['frames'][first]['status']=='confirmed'
        with page.expect_download() as download:page.locator('#download').click()
        backup=OUT/'browser-fixture-backup.json';download.value.save_as(backup)
        exported=json.loads(backup.read_text());assert len(exported['reviews'])==1
        assert exported['reviews'][0]['image_sha256']==packet['images'][0]['image_sha256']
        assert exported['reviews'][0]['reviewed_at']
        page.locator('#note').fill('Edited after confirmation')
        assert state()['frames'][first]['status']=='draft'
        with page.expect_download() as download:page.locator('#download').click()
        edited=OUT/'browser-fixture-draft.json';download.value.save_as(edited)
        assert json.loads(edited.read_text())['reviews']==[]
        page.locator('#upload').set_input_files(str(backup))
        expect(page.locator('#message')).to_have_text('备份已恢复。')
        assert state()['frames'][first]['status']=='confirmed'
        checks.append('draft survives navigation/reload; edits invalidate confirmation; export and backup restore round-trip')
        page.locator('#decision').select_option('negative');page.locator('#complete').check();page.locator('#save').click()
        assert '仍有烟体框' in page.locator('#message').inner_text()
        page.locator('#decision').select_option('uncertain');page.locator('#note').fill('Fixture: severe occlusion')
        page.locator('#decision').select_option('uncertain');page.locator('#save').click()
        assert state()['frames'][first]['status']=='uncertain'
        assert state()['frames'][first]['fully_checked'] is False
        checks.append('negative labels reject remaining boxes; uncertain is explicit and not a negative')
        context.close()
        clean=browser.new_context(viewport={'width':1440,'height':1100})
        page=clean.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
        for width in (1440,390):
            page.set_viewport_size({'width':width,'height':1100})
            page.goto(page_path.as_uri(),wait_until='load')
            page.wait_for_function('document.querySelector("#image").naturalWidth>0')
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            page.locator('#zoom').select_option('3')
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            page.locator('#zoom').select_option('1')
            page.screenshot(path=str(OUT/f'review-{width}.png'),full_page=True)
            checks.append(f'{width}px layout and 3x zoom have no page overflow')
        clean.close();browser.close()
    assert not errors,errors
    (OUT/'browser-qa.json').write_text(json.dumps(dict(passed=True,checks=checks,errors=errors),indent=2))
    print(json.dumps(checks,ensure_ascii=False))


if __name__=='__main__':run()
