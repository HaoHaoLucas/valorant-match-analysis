"""Isolated browser checks for display-only single-class model assistance."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from playwright.sync_api import sync_playwright

from browser_support import launch_browser


def shifted(box, dx=2, dy=0):
    return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / 'assistance-diagnostics'
    output.mkdir(exist_ok=True)
    pages = json.loads((root / 'packets.json').read_text(encoding='utf8'))
    page_path = Path(pages['pages'][0]['page'])
    packet = json.loads((page_path.parent / 'packet.json').read_text(encoding='utf8'))
    rings = json.loads((root / 'visual-assistance.json').read_text(encoding='utf8'))
    frame = packet['images'][0]
    hints = rings['rows'][frame['id']]['annotations']
    by_id = {item['annotation_id']: item for item in hints}
    unchanged_hint = next(item for item in hints if item['status'] == 'unchanged')
    adjusted_hint = next(item for item in hints if item['status'] == 'adjusted')
    unchanged = {'annotation_id': unchanged_hint['annotation_id'], 'box': unchanged_hint['original_box']}
    adjusted = {'annotation_id': adjusted_hint['annotation_id'], 'box': adjusted_hint['original_box']}
    suggested = shifted(unchanged['box'], 2, 0)
    conflict = shifted(adjusted['box'], 5, 0)
    occupied = [center(item['original_box']) for item in hints]
    missing_box = None
    for y in range(6, frame['height'] - 12, 24):
        for x in range(6, frame['width'] - 12, 24):
            candidate = [x, y, x + 18, y + 18]
            middle = center(candidate)
            if all(math.dist(middle, other) > 24 for other in occupied):
                missing_box = candidate
                break
        if missing_box:
            break
    assert missing_box, 'No empty area for a missing-candidate browser fixture'
    missing_id = f"miss:{frame['id']}:999"
    sidecar = {
        'version': 'player-icon-model-assistance-1',
        'model_sha256': 'synthetic-model-sha256',
        'sha256': 'synthetic-sidecar-sha256',
        'classes': ['player_icon'],
        'policy': {'confidence': .25, 'adjustment_confidence': .75,
                   'adjustment_center_px': 6, 'nearby_rib_px': 24,
                   'ring_conflict_px': 2, 'box_size_px': 18},
        'rows': {frame['id']: {
            'image_sha256': frame['image_sha256'], 'width': frame['width'], 'height': frame['height'],
            'annotations': [
                {'annotation_id': unchanged['annotation_id'],
                 'original_box': unchanged['box'], 'model_box': suggested,
                 'confidence': .93, 'center_distance_px': 2,
                 'ring_box': None, 'ring_status': 'unchanged',
                 'ring_center_distance_px': None, 'ring_priority': False,
                 'status': 'suggested', 'reason': 'synthetic non-conflict suggestion'},
                {'annotation_id': adjusted['annotation_id'],
                 'original_box': adjusted['box'], 'model_box': conflict,
                 'confidence': .90, 'center_distance_px': 5,
                 'ring_box': by_id[adjusted['annotation_id']]['box'],
                 'ring_status': 'adjusted',
                 'ring_center_distance_px': math.dist(
                     center(conflict), center(by_id[adjusted['annotation_id']]['box'])),
                 'ring_priority': True, 'status': 'conflict',
                 'reason': 'synthetic ring/model conflict'},
            ],
            'missing': [{'candidate_id': missing_id, 'box': missing_box,
                         'center': list(center(missing_box)), 'confidence': .81,
                         'nearest_rib_center_px': None, 'status': 'possible_missed',
                         'reason': 'synthetic possible missed avatar'}],
        }},
        'summary': {'adjustment_suggested': 1, 'adjustment_conflict': 1, 'possible_missed': 1},
        'review_status': 'pending',
    }
    errors = []
    checks = {}
    with sync_playwright() as p:
        browser = launch_browser(p)
        context = browser.new_context(viewport={'width': 1440, 'height': 1000})
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(page_path.as_uri(), wait_until='domcontentloaded')
        page.wait_for_function("$('image').complete && $('image').naturalWidth > 0")
        page.evaluate("""sidecar => {
            state={reviewer:'',frames:{}};localStorage.clear();packet.model_assistance=sidecar;
            for(const r of packet.images){
                delete r.initial_review;
                for(const a of r.annotations){
                    const h=packet.visual_hints?.rows?.[r.id]?.annotations?.find(x=>x.annotation_id===a.annotation_id);
                    if(h)a.box=clone(h.original_box);
                    delete a.visual_refinement;delete a.visual_refinement_reverted;delete a.model_suggestion;
                    Object.assign(a,{occlusion:'unknown',player_id:null,agent:null,team:null,identity_reviewed:false});
                }
            }
            load(0);
        }""", sidecar)
        assert page.locator('#modelAssistPanel').is_visible()
        auto = page.evaluate("""([id,box]) => {
            const a=current().annotations.find(x=>x.annotation_id===id);
            return {same:a.box.every((v,i)=>v===box[i]),meta:a.model_suggestion,
                    missingAdopted:current().annotations.some(x=>x.model_suggestion?.candidate_id)};
        }""", [unchanged['annotation_id'], suggested])
        assert auto['same'] and auto['meta']['applied'] is True, auto
        assert auto['meta']['image_sha256'] == frame['image_sha256']
        assert auto['meta']['model_sha256'] == 'synthetic-model-sha256'
        assert auto['meta']['original_box'] == unchanged['box'] and not auto['missingAdopted']
        checks['unstarted_frame_prefills_model_hint_without_missing_box'] = True

        assert page.locator(f'[data-model-candidate="{missing_id}"]').count() == 1
        before = page.evaluate('current().annotations.length')
        page.locator(f'[data-model-candidate="{missing_id}"]').click(force=True)
        adopted = page.evaluate("""() => {
            const a=current().annotations[selected];
            return {count:current().annotations.length,box:a.box,missing:a.model_suggestion?.missing_candidate,
                    candidate:a.model_suggestion?.candidate_id,occlusion:a.occlusion,player:a.player_id};
        }""")
        assert adopted['count'] == before + 1 and adopted['missing'] is True
        assert adopted['candidate'] == missing_id and adopted['player'] is None
        assert adopted['occlusion'] == 'unknown'
        assert abs(adopted['box'][2] - adopted['box'][0] - 18) < 1e-6
        page.locator('#revertModelHint').click()
        assert page.evaluate('current().annotations.length') == before
        checks['possible_missed_click_adopt_and_withdraw'] = True

        page.evaluate("""id => {selected=current().annotations.findIndex(a=>a.annotation_id===id);render();}""",
                      adjusted['annotation_id'])
        assert page.locator('#applyModelHint').is_disabled()
        assert '冲突' in page.locator('#modelAssistInfo').text_content()
        checks['ring_conflict_blocks_model_application'] = True

        page.evaluate("""id => {selected=current().annotations.findIndex(a=>a.annotation_id===id);render();}""",
                      unchanged['annotation_id'])
        page.locator('#revertModelHint').click()
        reverted = page.evaluate("current().annotations[selected]")
        assert reverted['box'] == unchanged['box'] and reverted['model_suggestion']['applied'] is False
        page.locator('#applyModelHint').click()
        assert page.evaluate('current().annotations[selected].box') == suggested
        page.locator('#modelAssistPanel').scroll_into_view_if_needed()
        page.screenshot(path=str(output / 'model-assistance-interface.png'))
        checks['per_box_model_revert_and_opt_in'] = True

        page.evaluate("""() => {
            const f=current(),a=f.annotations[0];a.box=[100,100,118,118];
            delete a.model_suggestion;f.status='draft';persist();load(0);
        }""")
        assert page.evaluate('current().annotations[0].box') == [100, 100, 118, 118]
        checks['existing_draft_not_auto_overwritten'] = True

        page.locator('#reviewer').fill('automated-disposable-model-check')
        page.locator('#allVisible').click()
        page.locator('#decision').select_option('confirmed')
        page.locator('#complete').check()
        page.locator('#save').click()
        assert page.evaluate('current().status') == 'confirmed'
        with page.expect_download() as download:
            page.locator('#download').click()
        exported = json.loads(Path(download.value.path()).read_text(encoding='utf8'))
        assert exported['packet_id'] == packet['packet_id']
        assert exported['model_assistance']['model_sha256'] == 'synthetic-model-sha256'
        assert page.evaluate("Object.keys(localStorage).find(k=>k.startsWith('body-review-'))") == \
            'body-review-' + packet['packet_id']
        checks['explicit_confirmation_export_and_original_storage_key'] = True
        context.close()
        browser.close()
    assert not errors, errors
    checks['page_errors'] = errors
    (output / 'model-assistance-check.json').write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
