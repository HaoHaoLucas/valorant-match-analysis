"""Check box-midpoint editing with disposable browser state, never real reviews."""
import argparse
import functools
import json
import tempfile
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

from src.vod_enrichment import trajectory_stage0 as stage
from src.vod_enrichment.challenge_selector import RangeRequestHandler, SelectorHTTPServer
from src.vod_enrichment.trajectory_review_ui import apply_box_center_ui

REPO = Path(__file__).resolve().parents[2]


def run(root, output):
    output.mkdir(parents=True, exist_ok=True)
    pages = stage.read(root / 'pages.json')
    protected = [root / name for name in ('run-manifest.json', 'selection.json', 'source-plan.json',
                 'setup-reviewed.json', 'acceptance-config.json', 'quality.json')]
    protected += [root / page['path'].replace('review.html', 'packet.json') for page in pages]
    before = {str(path): stage.sha256(path) for path in protected}
    old_fingerprint = stage.code_fingerprint()
    apply_box_center_ui(root)
    assert stage.code_fingerprint() == old_fingerprint
    entry = next(page for page in pages if ' / frame / blind' in page['scope'])
    packet = stage.read(root / entry['path'].replace('review.html', 'packet.json'))
    report = {'status': 'running', 'checks': [], 'page_errors': [], 'human_reference_imports': 0}

    def check(name, passed):
        report['checks'].append({'name': name, 'passed': bool(passed)})
        assert passed, name

    handler = functools.partial(RangeRequestHandler, directory=str(REPO))
    server = SelectorHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{server.server_address[1]}/'
    url = base + (root / entry['path']).relative_to(REPO).as_posix()
    try:
        with tempfile.TemporaryDirectory(prefix='box-center-', dir=output) as profile:
            with sync_playwright() as p:
                browser = p.chromium.launch_persistent_context(profile, channel='msedge', headless=True,
                    viewport={'width': 1440, 'height': 1000}, accept_downloads=True)
                page = browser.pages[0]
                page.on('pageerror', lambda error: report['page_errors'].append(str(error)))
                page.goto(url, wait_until='domcontentloaded')
                page.wait_for_function("document.querySelector('#image').naturalWidth > 0")
                page.wait_for_selector('#useBoxCenter')
                check('initial controls require a selected box', page.locator('#useBoxCenter').is_disabled())

                # Simulate an already saved manual point in this disposable profile only.
                page.evaluate("""() => {const f=current(); f.annotations=[{box:[20,20,60,60],
                    class_name:'player_icon',center_readable:true,center_px:[31,34],
                    player_slot:null,map_point:null,occlusion:'none',instance_id:''}];
                    f.status='confirmed'; f.fully_checked=true; persist(); selected=0;render()}""")
                page.reload(wait_until='domcontentloaded')
                check('existing manual point and status survive reload', page.evaluate(
                    "current().annotations[0].center_px.join(',')==='31,34' && current().status==='confirmed'"))

                def native_point(x, y):
                    box = page.locator('#canvas').bounding_box()
                    size = page.evaluate('({w:row().width,h:row().height})')
                    return box['x'] + x / size['w'] * box['width'], box['y'] + y / size['h'] * box['height']

                def draw(x1, y1, x2, y2):
                    page.wait_for_function("document.querySelector('#image').complete && document.querySelector('#image').naturalWidth > 0")
                    page.locator('#addMode').click()
                    page.locator('#canvas').scroll_into_view_if_needed()
                    page.mouse.move(*native_point(x1, y1))
                    page.mouse.down()
                    page.mouse.move(*native_point(x2, y2), steps=5)
                    page.mouse.up()

                def correct_center():
                    return page.evaluate("""() => {const a=current().annotations[selected];
                        return !!a && a.center_readable && a.center_method==='human_box_midpoint' &&
                            Math.abs(a.center_px[0]-(a.box[0]+a.box[2])/2)<1e-6 &&
                            Math.abs(a.center_px[1]-(a.box[1]+a.box[3])/2)<1e-6}""")

                draw(90, 70, 130, 110)
                check('new user-drawn box computes native midpoint', correct_center())
                check('geometry does not confirm a frame', page.evaluate("current().status==='draft' && !current().fully_checked"))
                page.locator('#zoom').select_option('2')
                draw(150, 100, 180, 140)
                check('zoomed canvas uses native pixels', correct_center() and page.evaluate(
                    'Math.abs(current().annotations[selected].center_px[0]-165)<1'))
                page.locator('#selectMode').click()
                box_center = page.evaluate('({x:(current().annotations[selected].box[0]+current().annotations[selected].box[2])/2,y:(current().annotations[selected].box[1]+current().annotations[selected].box[3])/2})')
                page.mouse.move(*native_point(box_center['x'], box_center['y']))
                page.mouse.down()
                page.mouse.move(*native_point(box_center['x']+8, box_center['y']+6), steps=4)
                page.mouse.up()
                check('moving a linked box updates its center', correct_center())
                page.locator('#x2').fill('195')
                page.locator('#x2').press('Tab')
                check('numeric box resize updates its center', correct_center())

                page.locator('#refX').fill('17.25')
                page.locator('#refX').press('Tab')
                check('manual coordinate overrides automatic linkage', page.evaluate(
                    "current().annotations[selected].center_px[0]===17.25 && !$('followBoxCenter').checked"))
                page.locator('#x2').fill('198')
                page.locator('#x2').press('Tab')
                check('manual center is preserved on later box edits', page.evaluate(
                    'current().annotations[selected].center_px[0]===17.25'))
                page.locator('#undo').click()
                check('undo preserves manual override', page.evaluate(
                    "current().annotations.at(-1).center_px[0]===17.25 && current().annotations.at(-1).center_method==='manual'"))
                page.locator('#objects button').last.click()
                page.locator('#useBoxCenter').click()
                check('existing box supports one-click center recalculation', correct_center())
                page.locator('#refCenter').uncheck()
                page.locator('#x2').fill('199')
                page.locator('#x2').press('Tab')
                check('unreadable center remains unknown after box changes', page.evaluate(
                    'current().annotations[selected].center_px===null && !current().annotations[selected].center_readable'))
                page.locator('#useBoxCenter').click()
                page.locator('#followBoxCenter').uncheck()
                check('automatic linkage can be disabled explicitly', not page.locator('#followBoxCenter').is_checked())
                page.locator('#followBoxCenter').check()
                check('automatic linkage can be enabled explicitly', correct_center())

                page.locator('#zoom').select_option('1')
                count = page.evaluate('current().annotations.length')
                page.locator('#addMode').click()
                page.mouse.click(*native_point(250, 250))
                check('empty click does not create an annotation', page.evaluate('current().annotations.length') == count)
                page.locator('#objects button').last.click()
                page.locator('#viewStatus').select_option('valid')
                page.evaluate("current().annotations.forEach(a=>a.occlusion='none')")
                page.locator('#reviewer').fill('QA box midpoint only, not a real reference')
                page.locator('#decision').select_option('confirmed')
                page.locator('#complete').check()
                page.locator('#save').click()
                check('explicit user save still required', page.evaluate("current().status==='confirmed'"))
                with page.expect_download() as download:
                    page.locator('#download').click()
                exported = output / 'synthetic-review.json'
                download.value.save_as(exported)
                data = stage.read(exported)
                check('export preserves midpoint and method', data['reviews'][0]['annotations'][-1]['center_method'] == 'human_box_midpoint')
                stage.validate_review(data['reviews'][0], packet['images'][0], stage.read(root / 'acceptance-config.json'))
                check('export passes existing reference validator', True)
                page.reload(wait_until='domcontentloaded')
                check('reload preserves confirmed midpoint', page.evaluate(
                    "current().status==='confirmed' && current().annotations.at(-1).center_method==='human_box_midpoint'"))
                page.locator('#objects button').last.click()
                page.locator('#x2').fill('200')
                page.locator('#x2').press('Tab')
                check('editing confirmed geometry returns to draft', page.evaluate(
                    "current().status==='draft' && !current().fully_checked"))
                page.screenshot(path=str(output / 'box-center-desktop.png'), full_page=True)
                page.set_viewport_size({'width': 390, 'height': 844})
                page.locator('#next').click()
                draw(60, 60, 90, 90)
                check('narrow viewport preserves native-coordinate mapping', correct_center() and page.evaluate(
                    'Math.abs(current().annotations[selected].center_px[0]-75)<1'))
                page.screenshot(path=str(output / 'box-center-mobile.png'), full_page=True)
                landmark = next(item for item in pages if ' / landmark / ' in item['scope'])
                page.goto(base + (root / landmark['path']).relative_to(REPO).as_posix(), wait_until='domcontentloaded')
                check('independent landmark controls remain unchanged', page.locator('#useBoxCenter').count() == 0)
                browser.close()
        check('no browser exceptions', not report['page_errors'])
        check('frozen files and packet identities unchanged', before == {str(path): stage.sha256(path) for path in protected})
        report['status'] = 'passed'
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = str(error)
        raise
    finally:
        server.shutdown()
        server.server_close()
        (output / 'browser-check.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.batch.resolve(), args.output.resolve())
