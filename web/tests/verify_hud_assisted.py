"""Real local browser verification for the post-match assisted analysis page."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def run(root):
    root = root.resolve()
    output = root / 'qa'
    output.mkdir(exist_ok=True)
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        context = browser.new_context(viewport={'width': 1440, 'height': 1000}, accept_downloads=True)
        page = context.new_page()
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto((root / 'review.html').as_uri(), wait_until='load')
        page.wait_for_function('Array.from(document.querySelectorAll(".card img")).every(i=>i.naturalWidth>0)')
        assert page.locator('.card').count() == 10
        assert page.evaluate('data.independent_reference===false&&data.mode==="multi_source_assisted"')
        assert page.locator('#rosters tr').count() == 22
        expect(page.locator('#cards')).to_contain_text('Phoenix', ignore_case=True)
        with page.expect_download() as result:
            page.get_by_text('下载完整分析 JSON', exact=True).click()
        target = output / 'downloaded-analysis.json'
        result.value.save_as(target)
        assert json.loads(target.read_text(encoding='utf-8')) == json.loads((root / 'analysis-input.json').read_text(encoding='utf-8'))
        index = page.evaluate('data.hud_states.findIndex(r=>r.slots.some(s=>s.conflicts.length))')
        if index >= 0:
            page.locator('#conflictQueue button').first.click()
            assert page.locator('.card').count() > 0
            assert page.locator('.card').count() == page.locator('.card.conflict').count()
            expect(page.locator('#cards')).to_contain_text('待核对')
        else:
            expect(page.locator('#conflictQueue')).to_contain_text('没有待核对')
        resolutions = page.evaluate('data.resolutions?.length??0')
        if resolutions:
            page.get_by_text('已确认的修正（保留原始来源）', exact=True).click()
            page.locator('#resolutionQueue button').first.click()
            expect(page.locator('#cards')).to_contain_text('用户已确认，采用视频')
            expect(page.locator('#cards')).to_contain_text('RIB 原值：dead')
            assert page.evaluate('data.resolutions[0].independent_reference===false')
        expect(page.locator('#meta')).to_contain_text('非实测')
        page.locator('#conflictsOnly').uncheck()
        page.screenshot(path=str(output / 'assisted-desktop.png'))
        page.set_viewport_size({'width': 390, 'height': 844})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(output / 'assisted-mobile.png'))
        page.get_by_text('查看逐图阵容及来源核对', exact=True).click()
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        assert not errors, errors
        browser.close()
    result = {'status': 'passed', 'browser_errors': errors,
              'checks': ['Actual HUD evidence loads', 'Complete rosters and repaired Phoenix identity display',
                         'Downloaded analysis equals validated JSON', 'Conflict filtering', 'Desktop and mobile layout'],
              'reviewed_corrections': resolutions,
              'correction_checks': ['Global queue navigation', 'Reviewed life and original RIB both visible',
                                    'Time allowance labeled as not measured'],
              'independent_accuracy_evaluated': False}
    (output / 'browser-validation.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    run(parser.parse_args().run)
