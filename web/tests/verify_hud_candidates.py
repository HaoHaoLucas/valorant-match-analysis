"""Browser QA for assisted HUD review; never imports fixtures into references."""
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
        context = browser.new_context(viewport={'width': 1440, 'height': 1100}, accept_downloads=True)
        page = context.new_page()
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto((root / 'review.html').as_uri(), wait_until='load')
        page.wait_for_function('Array.from(document.querySelectorAll(".card img")).every(i=>i.naturalWidth>0)')
        assert page.locator('.card').count() == 10
        assert page.evaluate('data.rows.every(r=>r.slots.every(s=>s.player_uid===null&&s.team_uid===null))')
        page.locator('#reviewer').fill('Browser QA fixture - not human review')
        first = page.locator('.card').first
        name = first.locator('[data-field="name"]')
        name.fill('QA-only fixture')
        page.locator('#checked').check()
        page.reload(wait_until='load')
        expect(name).to_have_value('QA-only fixture')
        expect(page.locator('#checked')).to_be_checked()
        name.fill('Changed fixture')
        expect(page.locator('#checked')).not_to_be_checked()
        page.locator('#checked').check()
        with page.expect_download() as download:
            page.locator('#download').click()
        backup = output / 'assisted-browser-fixture.json'
        download.value.save_as(backup)
        value = json.loads(backup.read_text(encoding='utf-8'))
        assert value['review_kind'] == 'assisted_hud_correction'
        assert value['independent_reference'] is False and value['prediction_exposed'] is True
        page.locator('#next').click()
        page.locator('#previous').click()
        expect(name).to_have_value('Changed fixture')
        name.fill('Temporary fixture')
        page.locator('#restore').set_input_files(backup)
        expect(name).to_have_value('Changed fixture')
        page.screenshot(path=str(output / 'hud-desktop.png'))
        page.set_viewport_size({'width': 390, 'height': 844})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(output / 'hud-mobile.png'))
        # A restored backup must not be accepted for another immutable run.
        value['run_id'] = 'another-run'
        invalid = output / 'invalid-run-fixture.json'
        invalid.write_text(json.dumps(value), encoding='utf-8')
        page.locator('#restore').set_input_files(invalid)
        expect(page.locator('#status')).to_contain_text('其他运行版本')
        assert not errors, errors
        browser.close()
    result = {'status': 'passed', 'browser_errors': errors, 'real_reference_imports': 0,
              'checks': ['Native evidence images load', 'Corrections persist and invalidate review flag',
                         'Assisted-only export and restore', 'Cross-run backup rejected', 'Desktop and mobile widths']}
    (output / 'browser-validation.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    run(parser.parse_args().run)
