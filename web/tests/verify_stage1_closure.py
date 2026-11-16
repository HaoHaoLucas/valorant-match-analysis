"""Exercise every paired selection and every challenge/error jump in the real player."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from browser_support import launch_browser
from src.vod_enrichment.trajectory_stage1 import read, pin
from src.vod_enrichment import store


def verify(root):
    from playwright.sync_api import sync_playwright
    root=Path(root).resolve()
    frozen=read(root/'frozen-predictions.json')
    identity=read(root/'identity.json')
    images=root/'browser';images.mkdir(exist_ok=True)
    errors=[];selections=[];jumps=[]
    with sync_playwright() as pw:
        browser=launch_browser(pw)
        page=browser.new_page(viewport={'width':1440,'height':1050})
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((root/'review.html').as_uri(),wait_until='load',timeout=60000)
        for index,key in enumerate(identity['expected_pairs']):
            page.select_option('#source',key)
            page.wait_for_function('document.querySelector("#video").readyState>=2',timeout=60000)
            page.wait_for_function('!document.querySelector("#video").seeking',timeout=60000)
            ctx=page.evaluate('D.bundles[S.value].rounds[R.value]')
            buttons=page.locator('#windows button')
            for j in range(buttons.count()):
                label=buttons.nth(j).inner_text()
                target=page.evaluate('D.challenge_windows.filter(x=>x.asset_id===D.bundles[S.value].rounds[R.value].asset_id&&x.round_uid===R.value&&(!x.mode||x.mode===D.bundles[S.value].mode))')[j]['start_ms']
                buttons.nth(j).click()
                page.wait_for_function('!document.querySelector("#video").seeking',timeout=60000)
                actual=page.locator('#video').evaluate('(v)=>v.currentTime*1000')
                if abs(actual-target)>60:errors.append(f'{key}: jump {label}: {actual} != {target}')
                page.evaluate('draw(V.currentTime*1000)')
                if not page.locator('#pts').inner_text():errors.append(f'{key}: missing PTS')
                jumps.append(dict(source=key,label=label,target_ms=target,actual_ms=actual))
            # Seek to a real output state for paired evidence and visible overlay.
            target=page.evaluate('D.bundles[S.value].states.find(s=>s.view_valid&&s.players.some(p=>p.position))?.video_ms ?? D.bundles[S.value].states.find(s=>s.view_valid)?.video_ms ?? D.bundles[S.value].states[0].video_ms')
            page.locator('#video').evaluate('(v,t)=>v.currentTime=t/1000',target)
            page.wait_for_function('!document.querySelector("#video").seeking',timeout=60000)
            page.evaluate('draw(V.currentTime*1000)')
            fields=page.locator('#fields').inner_text()
            try:
                if len(json.loads(fields)['state']['players'])!=10:
                    errors.append(f'{key}: displayed state lacks ten players')
            except (ValueError,KeyError):
                errors.append(f'{key}: exact native sample not displayed: {fields[:100]}')
            if page.locator('#video').evaluate('(v)=>v.error!==null || v.videoWidth===0'):
                errors.append(f'{key}: video unavailable')
            if not page.locator('#differences').inner_text().strip():
                errors.append(f'{key}: paired mode evidence missing')
            for url in page.locator('#evidence-links a').evaluate_all('(links)=>links.map(a=>a.getAttribute("href"))'):
                if not (root/url).is_file():errors.append(f'{key}: broken evidence link {url}')
            page.screenshot(path=str(images/f'{index:02d}.png'))
            selections.append(key)
        browser.close()
    data=dict(producer=pin(__file__),prediction_sha256=frozen['predictions']['sha256'],review_sha256=pin(root/'review.html')['sha256'],
        selections=selections,jumps=jumps,jump_count=len(jumps),all_jumps_passed=not errors,
        challenge_count=len(read(identity['preflight']['path'])['selection_metadata']['challenges']),errors=errors)
    store.atomic_json(root/'browser-check.json',data)
    print(json.dumps(dict(selections=len(selections),jumps=len(jumps),errors=errors)))
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();r=verify(a.run)
    if r['errors']:raise SystemExit(1)
