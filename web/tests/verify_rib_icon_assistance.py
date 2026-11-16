"""Browser checks on a disposable context; never import into the user's batch."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import tempfile

from playwright.sync_api import sync_playwright

from src.vod_enrichment import player_icon_rib_review as review, rib_snapshot_training as training
from browser_support import launch_browser


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    pages = json.loads((root/'packets.json').read_text(encoding='utf8'))
    entry = pages['pages'][0]
    page_path = Path(entry['page'])
    packet = json.loads((page_path.parent/'packet.json').read_text(encoding='utf8'))
    hints = json.loads((root/'visual-assistance.json').read_text(encoding='utf8'))
    output = root/'assistance-diagnostics'
    output.mkdir(exist_ok=True)
    checks = {}
    errors = []
    with sync_playwright() as p:
        browser = launch_browser(p)
        context = browser.new_context(viewport={'width': 1440, 'height': 1000})
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(page_path.as_uri(), wait_until='domcontentloaded')
        page.wait_for_function("$('image').complete && $('image').naturalWidth > 0")
        confirmed = page.evaluate("""() => {
            const out=[];
            for(let i=0;i<packet.images.length;i++){
                load(i);const f=current();
                out.push({id:row().id,status:f.status,boxes:f.annotations.map(a=>a.box),
                          expected:packet.images[i].initial_review?.annotations.map(a=>a.box)||null});
            }
            return out;
        }""")
        assert all(item['status'] == 'confirmed' and item['boxes'] == item['expected'] for item in confirmed)
        checks['actual_confirmed_reviews_preserved'] = len(confirmed)
        # Continue on an in-memory unstarted copy so prefill mechanics remain testable.
        page.evaluate("""() => {state={reviewer:'',frames:{}};localStorage.clear();
            for(const r of packet.images){
                delete r.initial_review;
                for(const a of r.annotations){
                    const h=packet.visual_hints?.rows?.[r.id]?.annotations?.find(x=>x.annotation_id===a.annotation_id);
                    if(h)a.box=clone(h.original_box);
                    delete a.visual_refinement;delete a.visual_refinement_reverted;delete a.model_suggestion;
                    Object.assign(a,{occlusion:'unknown',player_id:null,agent:null,team:null,identity_reviewed:false});
                }
            }
            load(0);} """)
        changes = page.evaluate("""() => {
            let applied=0, total=0;
            for(let i=0;i<packet.images.length;i++){
                load(i);const f=current();
                if(f.status!=='draft'||f.fully_checked)throw Error('Auto-confirmed');
                for(const a of f.annotations){
                    total++;if(a.visual_refinement?.status==='adjusted'){
                        applied++;if(!iconSameBox(a.box,a.visual_refinement.box))throw Error('Hint not applied');
                    }
                    if(Math.abs(a.box[2]-a.box[0]-18)>1e-6||Math.abs(a.box[3]-a.box[1]-18)>1e-6)
                        throw Error(`Wrong dimensions frame=${i} id=${a.annotation_id} box=${a.box} method=${a.proposal_method}`);
                    if(a.player_id||a.identity_reviewed)throw Error('Auto identity');
                }
            }
            load(0);return {applied,total};
        }""")
        assert changes == {'applied': hints['summary']['adjusted'], 'total': 270}
        checks['all_frames_prefill_pending'] = changes
        page.wait_for_function("$('image').complete && $('image').naturalWidth > 0")
        selected = page.evaluate("current().annotations.findIndex(a=>a.visual_refinement?.status==='adjusted')")
        page.locator('#objects button').nth(selected).click()
        assert page.locator('#iconPreview').is_visible()
        before = page.evaluate('current().annotations[selected].box.slice()')
        page.locator('#iconPreview').focus()
        page.keyboard.press('ArrowRight')
        after = page.evaluate('current().annotations[selected].box.slice()')
        assert after == [before[0]+1, before[1], before[2]+1, before[3]]
        page.keyboard.press('Shift+ArrowDown')
        assert page.evaluate('current().annotations[selected].box[1]') == before[1]+5
        page.locator('#note').focus()
        no_move = page.evaluate('current().annotations[selected].box.slice()')
        page.keyboard.press('ArrowLeft')
        assert page.evaluate('current().annotations[selected].box') == no_move
        checks['keyboard_and_input_focus'] = True
        page.locator('#undo').click()
        page.locator('#objects button').nth(selected).click()
        assert page.evaluate('current().annotations[selected].box') == after
        page.locator('#revertIconRefinement').click()
        assert page.evaluate('iconSameBox(current().annotations[selected].box,current().annotations[selected].visual_refinement.original_box)')
        page.locator('#applyIconRefinement').click()
        assert page.evaluate('current().annotations[selected].box') == before
        page.locator('#iconPreview').click(position={'x': 145, 'y': 146})
        a = page.evaluate('clone(current().annotations[selected])')
        assert a['box'][2]-a['box'][0] == a['box'][3]-a['box'][1] == 18
        checks['magnifier_revert_and_undo'] = True
        # Adding and deleting a new object preserves original IDs and never reuses one.
        count = page.evaluate('current().annotations.length')
        page.locator('#addMode').click()
        page.locator('#canvas').click(position={'x': 10, 'y': 10})
        added = page.evaluate('clone(current().annotations[selected])')
        assert added['annotation_id'].startswith('manual:')
        assert added['box'][2]-added['box'][0] == 18
        page.locator('#remove').click()
        assert page.evaluate('current().annotations.length') == count
        checks['fixed_center_add_delete'] = True
        page.locator('#reviewer').fill('automated-disposable-check')
        page.locator('#decision').select_option('confirmed')
        page.locator('#complete').check()
        page.locator('#save').click()
        assert page.evaluate('current().status') == 'draft'  # unknown occlusion blocks confirmation
        page.locator('#allVisible').click()
        page.locator('#decision').select_option('confirmed')
        page.locator('#complete').check()
        page.locator('#save').click()
        assert page.evaluate('current().status') == 'confirmed'
        assert page.evaluate('current().annotations.every(a=>a.player_id===null)')
        checks['explicit_confirmation_with_unknown_identity'] = True
        # Exercise the idle boundary without sleeping for a minute.
        timing = page.evaluate("""() => {
            iconFlushTime();const now=performance.now();
            iconLastTick=now-5000;iconLastActivity=now-ICON_IDLE_MS-6000;iconTimeRunning=true;
            const before=current().active_review_ms;iconFlushTime(now);
            const idle=current().active_review_ms-before;
            iconLastTick=now-1000;iconLastActivity=now;iconTimeRunning=false;
            const pause=current().active_review_ms;iconFlushTime(now);
            return {idle,paused:current().active_review_ms-pause};
        }""")
        assert timing == {'idle': 0, 'paused': 0}, timing
        checks['idle_and_blur_excluded'] = True
        with page.expect_download() as download:
            page.locator('#download').click()
        export = json.loads(Path(download.value.path()).read_text(encoding='utf8'))
        assert export['reviews'][0]['review_duration_method'] == 'active_visible_v1'
        saved = copy.deepcopy(export['progress']['frames'][packet['images'][0]['id']]['annotations'])
        page.reload(wait_until='domcontentloaded')
        assert page.evaluate('current().annotations') == saved
        page.locator('#objects button').nth(selected).click()
        page.locator('#iconPreview').scroll_into_view_if_needed()
        page.screenshot(path=str(output/'interface.png'))
        checks['reload_preserves_edits'] = True
        # Import and freeze only in a disposable COPY; the real batch remains unreviewed.
        with tempfile.TemporaryDirectory(prefix='browser-validation-', dir=output) as temp:
            target = Path(temp)
            for name in ('selection.json', 'proposals.json', 'visual-assistance.json'):
                shutil.copyfile(root/name, target/name)
            shutil.copytree(root/'visual-assistance', target/'visual-assistance')
            folder = target/'review-packets'/packet['packet_id'][:20]
            folder.mkdir(parents=True)
            shutil.copyfile(page_path.parent/'packet.json', folder/'packet.json')
            incoming = target/'simulated-review.json'
            incoming.write_text(json.dumps(export), encoding='utf8')
            assert review.import_review(incoming, target)['imported'] == 1
            assert training.freeze(target)['splits'] == {'train': 1}
            page.evaluate("current().annotations[0].box=[100,100,118,118];persist()")
            page.once('dialog', lambda dialog: dialog.accept())
            page.locator('#upload').set_input_files(str(incoming))
            # Restore opens a confirmation when other frames exist; explicitly accept it.
            page.wait_for_function("$('message').textContent==='备份已恢复。'")
            assert page.evaluate('current().annotations') == saved
        checks['export_import_train_only_and_restore'] = True
        context.close()
        # Reopen a simulated legacy draft without assistance metadata; it must not move.
        legacy_context = browser.new_context()
        legacy = legacy_context.new_page()
        old = copy.deepcopy(export['progress'])
        first = old['frames'][packet['images'][0]['id']]
        first['annotations'] = copy.deepcopy(packet['images'][0]['annotations'])
        frame_hints = hints['rows'].get(packet['images'][0]['id'], {}).get('annotations', [])
        by_id = {item['annotation_id']: item for item in frame_hints}
        for annotation in first['annotations']:
            hint = by_id.get(annotation.get('annotation_id'))
            if hint:
                annotation['box'] = copy.deepcopy(hint['original_box'])
            annotation.pop('visual_refinement', None)
            annotation.pop('model_suggestion', None)
            annotation.update(occlusion='none', player_id=None, agent=None, team=None,
                              identity_reviewed=False)
        first['annotations'][0]['box'] = [100, 100, 118, 118]
        first['status'] = 'draft'
        key = 'body-review-'+packet['packet_id']
        legacy.add_init_script(f"localStorage.setItem({json.dumps(key)}, {json.dumps(json.dumps(old))});")
        legacy.on('pageerror', lambda error: errors.append(str(error)))
        legacy.goto(page_path.as_uri(), wait_until='domcontentloaded')
        assert legacy.evaluate('current().annotations[0].box') == [100, 100, 118, 118]
        idx = next(i for i, a in enumerate(first['annotations']) if a['rib_player_id'] ==
                   saved[selected]['rib_player_id'])
        legacy.locator('#objects button').nth(idx).click()
        assert legacy.locator('#applyIconRefinement').is_enabled()
        legacy.locator('#applyIconRefinement').click()
        assert legacy.evaluate('current().annotations[selected].visual_refinement.applied')
        assert legacy.evaluate('current().annotations[0].box') == [100, 100, 118, 118]
        checks['legacy_drafts_preserved_and_opt_in'] = True
        legacy_context.close()
        browser.close()
    assert not errors, errors
    checks['page_errors'] = errors
    (output/'browser-check.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
