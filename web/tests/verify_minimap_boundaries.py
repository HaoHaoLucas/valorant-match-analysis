"""Exercise the real draft page in isolated browser storage; no human imports."""
from pathlib import Path
import json

from playwright.sync_api import sync_playwright


def run():
    root = Path(__file__).resolve().parents[2] / 'exports/vod_enrichment/trajectory/stage0/draft-setup'
    out = root / 'qa'
    out.mkdir(exist_ok=True)
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 1000}, accept_downloads=True)
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto((root / 'setup.html').as_uri(), wait_until='load')
        page.get_by_role('button', name='第 13 回合', exact=True).first.click()
        card = page.locator('[data-source="270-m1"] section:visible .boundary-card').last
        card.locator('img').first.wait_for()
        page.wait_for_function('''() => [...document.querySelectorAll('.boundary-images img')].every(i => i.complete && i.naturalWidth>0)''')
        refinement = page.evaluate('data.boundary_proposals.sources["270-m1"].rounds["13"].end.candidates[0]')
        assert refinement['refinement']['status'] == 'native_refined'
        assert 0 < refinement['bracket_ms'][1] - refinement['bracket_ms'][0] < 50
        assert refinement['coarse_bracket_ms'][0] <= refinement['bracket_ms'][0]
        assert refinement['coarse_bracket_ms'][1] >= refinement['bracket_ms'][1]
        assert [image['video_ms'] for image in refinement['detail_images']] == refinement['bracket_ms']
        card.get_by_text('高频边界对照（点击图片定位）', exact=True).click()
        card.locator('details .boundary-images button').last.click()
        page.wait_for_function('''target => Math.abs(document.querySelector('video[data-map="270-m1"]').currentTime*1000-target)<1''', arg=refinement['bracket_ms'][1])
        initial = page.evaluate('state.inputs["270-m1"].rounds[1].video_end_ms')
        page.locator('[data-role=adopt-boundary][data-map="270-m1"][data-round="13"][data-boundary=end]').click()
        adopted = page.evaluate('state.inputs["270-m1"].rounds[1].video_end_ms')
        assert adopted != initial
        assert page.evaluate('!state.inputs["270-m1"].rounds[1].verified')
        page.reload(wait_until='load')
        assert page.evaluate('state.inputs["270-m1"].rounds[1].video_end_ms') == adopted
        assert page.locator('[data-source="274-m2"]').is_hidden()
        page.locator('[data-role=uncertain-boundary][data-map="270-m1"][data-round="13"][data-boundary=end]').click()
        assert page.evaluate('state.ui.decisions["270-m1:13:end"].status') == 'uncertain'
        with page.expect_download() as download:
            page.locator('#backup').click()
        backup = out / 'isolated-draft-backup.json'
        download.value.save_as(backup)
        exported = json.loads(backup.read_text(encoding='utf-8'))
        assert exported['progress']['inputs']['270-m1']['rounds'][1]['video_end_ms'] == adopted
        assert exported['progress']['ui']['decisions']['270-m1:13:end']['status'] == 'uncertain'
        page.locator('#draft-tools > summary').click()
        page.locator('#restore').set_input_files(str(backup))
        page.wait_for_function('state.ui.decisions["270-m1:13:end"].status === "uncertain"')
        page.locator('#draft-tools > summary').click()
        page.locator('#reviewer').fill('isolated test')
        page.locator('[data-source="270-m1"] [data-role=round-verified]').nth(1).click()
        assert not page.locator('[data-source="270-m1"] [data-role=round-verified]').nth(1).is_checked()
        page.screenshot(path=str(out / 'minimap-boundaries-desktop.png'), full_page=True)
        page.set_viewport_size({'width': 390, 'height': 844})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.get_by_role('button', name='haven · 274-m2', exact=True).click()
        page.get_by_role('button', name='第 2 回合', exact=True).last.click()
        assert page.locator('[data-source="270-m1"]').is_hidden()
        assert page.get_by_text('没有找到明确的小地图变化；下方保留旧索引供定位，不作为视觉检测结果。', exact=True).last.is_visible()
        page.screenshot(path=str(out / 'minimap-boundaries-mobile.png'), full_page=True)
        assert not errors, errors
        browser.close()
    report = {'status': 'passed', 'browser_errors': errors, 'real_reference_imports': 0,
              'checks': ['candidate thumbnails', 'native refinement and evidence PTS', 'adopt without verification', 'preserve after reload',
                         'uncertainty', 'backup/restore', 'source/round navigation', 'mobile overflow', 'abstention']}
    (out / 'minimap-boundaries-browser.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    run()
