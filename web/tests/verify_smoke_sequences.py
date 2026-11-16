"""Native source review UI QA in isolated contexts; never imports fixture labels."""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright, expect
from src.vod_enrichment.smoke_dataset import read
from src.vod_enrichment.smoke_sequence_review import ROOT, validate_record


def run():
    pages=read(ROOT/'packets.json')['pages']
    source=Path(pages[0]['page']);packet=read(source.parent/'packet.json')
    out=ROOT/'qa';out.mkdir(parents=True,exist_ok=True)
    checks=[]
    with sync_playwright() as p:
        browser=p.chromium.launch()
        for name,width,height in [('desktop',1440,1000),('mobile',390,844)]:
            context=browser.new_context(viewport={'width':width,'height':height},accept_downloads=True)
            page=context.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(source.resolve().as_uri())
            page.wait_for_function("document.getElementById('image').naturalWidth>0")
            page.wait_for_function("document.getElementById('video').readyState>=1")
            expect(page.locator('#sequenceTools')).to_be_visible()
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            page.locator('#reviewer').fill('automated UI fixture - not training')
            page.locator('#decision').select_option('confirmed');page.locator('#complete').check();page.locator('#save').click()
            assert '实例 ID' in page.locator('#message').inner_text()
            # Test source-box deletion and undo without importing the result.
            count=page.locator('#objects button').count()
            page.locator('#objects button').first.click();page.locator('#remove').click()
            assert page.locator('#objects button').count()==count-1
            page.locator('#undo').click();assert page.locator('#objects button').count()==count
            page.locator('#objects button').first.click()
            page.locator('#objectClass').select_option('moving_marker');page.locator('#phase').select_option('moving')
            page.locator('#centerReadable').check();page.locator('#instance').fill('qa-smoke')
            page.locator('#decision').select_option('uncertain');page.locator('#note').fill('QA fixture only, do not import')
            page.locator('#save').click();assert '已保存' in page.locator('#message').inner_text()
            with page.expect_download() as download:page.locator('#download').click()
            path=out/f'{name}-fixture-export.json';download.value.save_as(path)
            data=read(path);assert len(data['reviews'])==1
            validate_record(data['reviews'][0],packet['images'][0],packet['review_split'])
            page.locator('#next').click();page.locator('#prev').click()
            assert page.locator('#decision').input_value()=='uncertain'
            page.reload();expect(page.locator('#decision')).to_have_value('uncertain')
            page.wait_for_function("document.getElementById('video').readyState>=1")
            t0=page.locator('#video').evaluate('(v)=>v.currentTime');page.locator('#forwardFrame').click()
            page.wait_for_function('(t)=>document.getElementById("video").currentTime>t',arg=t0)
            page.locator('#anchor').click()
            # Restore a backup into an independent browser with no progress.
            restored=browser.new_context(viewport={'width':width,'height':height})
            other=restored.new_page();other.goto(source.resolve().as_uri())
            other.locator('#upload').set_input_files(str(path))
            expect(other.locator('#decision')).to_have_value('uncertain')
            other.locator('#objects button').first.click()
            expect(other.locator('#objectClass')).to_have_value('moving_marker')
            expect(other.locator('#centerReadable')).to_be_checked()
            page.screenshot(path=str(out/f'{name}.png'),full_page=True)
            assert not errors,errors
            restored.close();context.close();checks.append(name)
            print(name,'PASS',flush=True)
        browser.close()
    (out/'browser.json').write_text(json.dumps(dict(checked=checks,page=str(source),
        checks=['layout','native_image','video_pts_step','class_phase_center','delete_undo',
                'identity_guard','save','reload','export_validation','restore'],
        fixture_not_for_training=True),indent=2),encoding='utf-8')


if __name__=='__main__':run()
