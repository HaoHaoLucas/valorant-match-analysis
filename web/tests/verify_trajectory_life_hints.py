"""Exercise assisted life hints in a fresh browser; never import synthetic reviews."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def run(batch, output):
    output.mkdir(parents=True, exist_ok=True)
    errors, checks = [], []
    pages = json.loads((batch / 'pages.json').read_text(encoding='utf-8'))
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 1000})
        page.on('pageerror', lambda error: errors.append(str(error)))
        for entry in pages:
            if entry['kind'] != 'frame' or entry['review_group'] != 'assisted':
                continue
            page.goto((batch / entry['path']).with_name('life-review.html').resolve().as_uri())
            page.wait_for_selector('#life9')
            assert page.evaluate('packet.images.length') == 40
            assert page.evaluate('packet.images.every(r=>r.life_assistance?.slots.length===10)')
            # Fresh proposals are drafts, mapped to stable roster indices, never screen indices.
            assert page.evaluate("current().status==='draft' && !current().fully_checked")
            assert page.evaluate("row().life_assistance.slots.every(s=>!s.player_slot||current().life_states[s.player_slot-1]===s.value)")
            assert page.locator('#life0').bounding_box()['x'] < page.locator('#life5').bounding_box()['x']
            assert page.locator('#life1').bounding_box()['y'] > page.locator('#life0').bounding_box()['y']
            # A user edit must persist across reload and be retained by unknown-only fill.
            index = page.evaluate('current().life_screen_slots.findIndex(Boolean)')
            assert index >= 0
            page.locator(f'#life{index}').select_option('dead')
            slot = page.evaluate(f'lifeSlot({index})')
            page.reload()
            assert page.evaluate(f'current().life_states[{slot-1}]') == 'dead'
            page.locator('#fillLifeHints').click()
            assert page.evaluate(f'current().life_states[{slot-1}]') == 'dead'
            # Export retains life provenance and the original packet identity.
            with page.expect_download() as downloaded:
                page.locator('#download').click()
            saved = Path(downloaded.value.path())
            payload = json.loads(saved.read_text(encoding='utf-8'))
            current_id = page.evaluate('row().id')
            assert payload['progress']['frames'][current_id]['life_hint_provenance']['sha256']
            assert payload['packet_id'] == page.evaluate('packet.packet_id')
            # Old-page exports are accepted by the new view (same frozen packet).
            page.goto((batch / entry['path']).resolve().as_uri())
            page.wait_for_selector('#life9')
            page.evaluate("current().life_states=Array(10).fill('unknown');current().life_states[0]='alive';persist()")
            with page.expect_download() as old_download:
                page.locator('#download').click()
            old_backup = output / f'{entry["map_id"]}-synthetic-compatibility.json'
            old_download.value.save_as(old_backup)
            page.goto((batch / entry['path']).with_name('life-review.html').resolve().as_uri())
            page.on('dialog', lambda dialog: dialog.accept())
            page.locator('#upload').set_input_files(str(old_backup))
            page.wait_for_function("current().life_states[0]==='alive' && current().life_states.slice(1).every(s=>s==='unknown')")
            page.locator('#lifeList').scroll_into_view_if_needed()
            page.screenshot(path=str(output / f'{entry["map_id"]}-life.png'))
            page.set_viewport_size({'width': 390, 'height': 844})
            assert page.locator('#life0').bounding_box()['x'] < page.locator('#life5').bounding_box()['x']
            page.screenshot(path=str(output / f'{entry["map_id"]}-mobile.png'))
            page.set_viewport_size({'width': 1440, 'height': 1000})
            checks.append({'map_id': entry['map_id'], 'frames': 40,
                           'draft_preserved': True, 'export_provenance': True})
        blind = next(e for e in pages if e['kind'] == 'frame' and e['review_group'] == 'blind')
        page.goto((batch / blind['path']).resolve().as_uri())
        assert page.evaluate('packet.images.every(r=>!r.life_assistance)')
        assert page.locator('#fillLifeHints').count() == 0
        browser.close()
    assert not errors, errors
    result = {'checks': checks, 'blind_isolated': True, 'page_errors': errors,
              'real_reference_imports': 0}
    (output / 'browser.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.batch.resolve(), args.output.resolve())
