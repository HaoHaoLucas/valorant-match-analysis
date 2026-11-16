"""Source-only review UI QA in a disposable browser; never imports its fixture."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

OUT=Path('exports/vod_enrichment/yolo/circle-trial')


def run():
    errors=[];checks=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,channel='msedge')
        page=browser.new_page(viewport={'width':1440,'height':1000},accept_downloads=True)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((OUT/'reference.html').resolve().as_uri())
        assert page.locator('#window option').count()==24
        assert page.evaluate('source.prediction_exposed') is False
        assert page.locator('#cast option').count()==page.evaluate("source.windows[0].casts.filter(c=>c.category==='smoke').length+1")
        page.wait_for_function('document.getElementById("video").readyState>=2',timeout=60000)
        page.evaluate("document.getElementById('video').play()")
        page.wait_for_function('pts>0',timeout=30000)
        page.evaluate("document.getElementById('video').pause()")
        assert page.evaluate("document.getElementById('video').videoWidth")==1920
        source=page.evaluate('source.windows[0]')
        live=next(s for s in source['segments'] if s['kind']=='live')
        page.locator('#reviewer').fill('isolated-browser-fixture')
        page.locator('#crop').click(position={'x':100,'y':100})
        assert float(page.locator('#x').input_value())>=source['crop'][0]
        page.locator('#from').fill(str(live['video_start_ms']+100))
        page.locator('#to').fill(str(live['video_start_ms']+300))
        page.locator('#note').fill('Browser fixture only; never import')
        page.locator('#add').click()
        expect(page.locator('#instances article')).to_have_count(1)
        page.locator('#complete').check();page.locator('#save').click()
        expect(page.locator('#progress')).to_contain_text('1 / 24')
        page.reload()
        expect(page.locator('#instances article')).to_have_count(1)
        expect(page.locator('#complete')).to_be_checked()
        page.locator('#complete').uncheck()
        expect(page.locator('#progress')).to_contain_text('0 / 24')
        with page.expect_download() as download:page.locator('#export').click()
        exported=json.loads(Path(download.value.path()).read_text(encoding='utf-8'))
        assert exported['windows'][0]['fully_enumerated'] is False
        assert exported['prediction_exposed'] is False
        page.locator('#x').fill(str(source['crop'][0]+100))
        page.locator('#y').fill(str(source['crop'][1]+100))
        page.locator('#from').fill(str(live['video_start_ms']+100))
        page.locator('#to').fill(str(live['video_end_ms']+1000));page.locator('#add').click()
        expect(page.locator('#instances article')).to_have_count(1)
        expect(page.locator('#notice')).to_contain_text('同一个有效视频区间')
        checks.append('24 source-only windows; real video playback; center/interval entry; reload; invalidation; export; out-of-window rejection')
        for width in (1440,390):
            page.set_viewport_size({'width':width,'height':1000})
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            page.screenshot(path=str(OUT/f'reference-qa-{width}.png'),full_page=True)
            checks.append(f'{width}px no horizontal overflow')
        browser.close()
    assert not errors,errors
    result={'passed':True,'checks':checks,'errors':errors,'fixture_not_imported':True}
    (OUT/'reference-browser-qa.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':run()
