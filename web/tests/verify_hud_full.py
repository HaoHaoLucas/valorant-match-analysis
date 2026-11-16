"""Exercise actual file:// review artifacts, including video seeking and downloads."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def run(root):
    root = root.resolve()
    qa = root / 'qa'
    qa.mkdir(exist_ok=True)
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 1000}, accept_downloads=True)
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto((root / 'review.html').as_uri())
        page.wait_for_function('current !== null')
        page.wait_for_function('document.getElementById("video").readyState>=2', timeout=60000)
        assert page.locator('#slots tr').count() == 10
        index = page.evaluate('DATA.input.rounds.findIndex(r=>r.map_id==="274-m2" && r.round_num===17)')
        assert index >= 0
        page.select_option('#round', str(index))
        page.wait_for_function('current && current.map_id==="274-m2" && current.round_num===17')
        page.select_option('#category', 'human_corrected')
        assert page.locator('#audit button').count() == 7
        page.locator('#audit button').first.click()
        page.wait_for_function('document.getElementById("video").readyState>=2 && !document.getElementById("video").seeking', timeout=60000)
        assert page.evaluate('Math.abs(document.getElementById("video").currentTime-current.timeline[+document.getElementById("time").value].video_ms/1000)<.1')
        with page.expect_download() as download:
            page.click('#download')
        target = qa / 'downloaded-round.json'
        download.value.save_as(target)
        expected = json.loads((root / 'rounds/274-m2-r017.json').read_text(encoding='utf-8'))
        assert json.loads(target.read_text(encoding='utf-8')) == expected
        reasons = page.locator('#unknown option').count()
        if reasons > 1:
            page.select_option('#unknown', index=1)
            assert page.evaluate('Array.from(document.querySelectorAll("#slots td:nth-child(2)")).every(c=>c.className==="unknown")')
        page.select_option('#unknown', '')
        page.fill('#reviewer', 'browser_test_synthetic_not_reference')
        boundary = page.locator('#boundaries > div').first
        boundary.locator('[data-field=start_ms]').fill('1000')
        boundary.locator('[data-field=end_ms]').fill('1001')
        boundary.locator('[data-field=note]').fill('Synthetic persistence check; not a reviewed game boundary')
        page.click('#saveBoundaries')
        assert '已保存' in page.locator('#saved').inner_text()
        with page.expect_download() as draft:
            page.click('#downloadBoundaries')
        draft.value.save_as(qa / 'synthetic-boundary-draft.json')
        saved = json.loads((qa / 'synthetic-boundary-draft.json').read_text(encoding='utf-8'))
        assert all(not x['independent_reference'] and x['status'] == 'user_draft' for x in saved['items'])
        page.reload()
        page.wait_for_function('current !== null')
        page.select_option('#round', str(index))
        page.wait_for_function('current && current.map_id==="274-m2" && current.round_num===17')
        assert page.locator('#boundaries [data-field=start_ms]').first.input_value() == '1000'
        page.evaluate('localStorage.removeItem(reviewKey)')
        page.screenshot(path=str(qa / 'desktop.png'))
        page.set_viewport_size({'width': 390, 'height': 844})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(qa / 'mobile.png'))
        assert not errors, errors
        browser.close()
    result = {'status': 'passed', 'browser': 'msedge_headless', 'errors': errors,
              'checks': ['round_navigation', 'seven_manual_corrections', 'source_video_decode_and_seek',
                         'round_download_matches_artifact', 'unknown_filter', 'boundary_draft_restore_and_download',
                         'desktop_mobile_no_overflow'],
              'independent_accuracy_evaluated': False}
    (qa / 'browser-validation.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    run(parser.parse_args().run)
