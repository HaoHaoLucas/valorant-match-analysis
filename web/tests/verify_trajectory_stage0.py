"""Headless local reference-page QA.

The isolated fixture lives in a temporary batch. Downloaded browser JSON is never
imported into a real reference batch, and this script never marks stage 0 complete.
"""
import argparse
import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

from src.vod_enrichment import store
from src.vod_enrichment import trajectory_stage0 as stage


def write_video(path, color):
    import av
    import numpy as np
    from fractions import Fraction
    container = av.open(str(path), 'w')
    stream = container.add_stream('libx264', rate=60)
    stream.width, stream.height, stream.pix_fmt = 64, 64, 'yuv420p'
    stream.time_base = Fraction(1, 60)
    stream.options = {'crf': '32', 'preset': 'ultrafast'}
    try:
        for i in range(360):
            array = np.zeros((64, 64, 3), dtype=np.uint8)
            array[..., 0] = color
            array[..., 1] = i % 255
            frame = av.VideoFrame.from_ndarray(array, format='rgb24')
            frame.pts = i
            frame.time_base = Fraction(1, 60)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


def tolerant_decode(path, target_ms, end_ms):
    """Fixture decoder: keep a real frame even when the request sits between native PTS."""
    from src.vod_enrichment.media import frames
    found = next(frames(Path(path), target_ms, max(end_ms, target_ms + 1000), 1), None)
    if found is None:
        found = next(frames(Path(path), 0, 10000, 1))
        return target_ms, found[1]
    return found


def build_isolated_batch(directory):
    """Prepare a temporary batch. Fixture reviews stay in this directory."""
    directory = Path(directory)
    media = directory / 'media'
    media.mkdir(parents=True)
    videos = []
    for index, color in enumerate((20, 180)):
        path = media / f'v{index}.mp4'
        write_video(path, color)
        videos.append(path)
    sources = []
    rounds = [{'round_num': n, 'start_ms': start, 'end_ms': end} for n, start, end in ((2, 0, 1000), (13, 1200, 2200), (17, 2400, 3400))]
    for index, (mid, (split, name)) in enumerate(stage.MAPS.items()):
        sources.append({'map_id': mid, 'map_name': name, 'split': split, 'series_id': mid.split('-')[0],
                        'asset_id': f'asset{index}', 'source_video_id': f'v{index}', 'media_path': str(videos[index]),
                        'roi_px': [0, 0, 64, 64], 'prediction_exposed': True,
                        'registration_candidate': {'homography': [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
                        'rounds': rounds})
    original_decode = stage.decode_image
    stage.decode_image = tolerant_decode
    try:
        root = stage.prepare({'seed': 42, 'sources': sources, 'holdout_audit': {'status': 'eligibility_unverified', 'predictions_read': False}},
                             output=directory / 'batches', inventory=False)
    finally:
        stage.decode_image = original_decode
    packets = [stage.read(path) for path in (root / 'review-packets').glob('*/packet.json')]

    def fixture(item):
        row = {'id': item['id'], 'image_sha256': item['image_sha256'], 'status': 'negative', 'fully_checked': True,
               'reviewer': 'isolated browser fixture', 'reviewer_type': 'human', 'reviewed_at': '2026-10-23T00:00:00Z',
               'note': 'Disposable isolated fixture; never import into a real reference batch', 'annotations': [],
               'life_states': ['unknown'] * 10, 'view_status': 'valid', 'review_seconds': 1}
        if item['kind'] == 'clip':
            row.update(clip_fully_watched=True, scenario='ordinary', boundaries_checked_none_found=True, boundaries=[])
        return row

    for packet in packets:
        if packet.get('review_group') != 'blind' or packet['kind'] != 'frame':
            continue
        incoming = root / f'fixture-{packet["packet_id"][:8]}.json'
        store.atomic_json(incoming, {'version': stage.VERSION, 'packet_id': packet['packet_id'],
                                     'reviews': [fixture(item) for item in packet['images']]})
        stage.import_reviews(root, incoming)
    stage.propose(root, predict=lambda _image, **_kwargs: [{'box': [4, 4, 20, 20], 'raw_class': 'Ally_Omen', 'score': 0.5}],
                  frames_for=lambda item: [(item['video_ms'], item['image_path'])])
    stage.export_pages(root)
    return root


def run(root):
    pages = json.loads((root / 'pages.json').read_text(encoding='utf-8'))
    output = root / 'qa'; output.mkdir(exist_ok=True)
    errors, checks = [], []
    reviewed = stage.read(root / 'reviews.json')['rows']
    assert all('-clip-' not in key for key in reviewed)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        ctx = browser.new_context(viewport={'width': 1440, 'height': 1100}, accept_downloads=True)
        page = ctx.new_page(); page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('dialog', lambda d: d.accept())
        page.goto((root / 'review.html').as_uri(), wait_until='load')
        expect(page.locator('body')).to_contain_text('片段详细标注为可选项')
        assert any('/ frame / assisted' in entry['scope'] for entry in pages)
        checks.append('Assisted frame pages unlock after blind frames alone; optional clips remain unreviewed')
        def open_scope(fragment):
            entry = next(x for x in pages if fragment in x['scope'])
            page.goto((root / entry['path']).as_uri(), wait_until='load')
            page.wait_for_function('document.querySelector("#image").naturalWidth > 0')
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            return entry
        def open_kind(kind):
            return open_scope(f'/ {kind} /')
        def draw():
            page.locator('#addMode').click()
            rect = page.locator('#canvas').bounding_box()
            page.mouse.move(rect['x']+25, rect['y']+25); page.mouse.down()
            page.mouse.move(rect['x']+60, rect['y']+60, steps=5); page.mouse.up()
        # The landing page now prioritises assisted frames, so select the
        # blind audit page explicitly when checking blind-only payloads.
        open_scope('frame / blind')
        assert page.evaluate('''() => packet.review_group==="blind" && packet.images.every(r =>
            ["proposals","predictions","rib_cues","hud_cues","vlr_cues","identity_hints"].every(k => !(k in r)))''')
        page.wait_for_function('document.querySelector("#video").readyState>=2')
        draw()
        page.locator('#refCenter').check()
        page.locator('#refX').fill('30'); page.locator('#refX').press('Tab')
        page.locator('#refY').fill('32'); page.locator('#refY').press('Tab')
        assert page.evaluate('current().annotations[0].center_px') == [30, 32]
        page.locator('#occlusion').select_option('none')
        page.locator('#refSlot').select_option('1')
        page.locator('#life0').select_option('alive')
        page.locator('#viewStatus').select_option('valid')
        page.locator('#reviewer').fill('Browser fixture only - not a real reference')
        page.locator('#note').fill('Disposable browser QA fixture; never import into references')
        page.locator('#decision').select_option('confirmed'); page.locator('#complete').check(); page.locator('#save').click()
        assert page.evaluate('current().status') == 'confirmed'
        with page.expect_download() as result:
            page.locator('#download').click()
        backup = output / 'reference-browser-fixture.json'; result.value.save_as(backup)
        data = json.loads(backup.read_text(encoding='utf-8'))
        assert len(data['reviews']) == 1 and data['reviews'][0]['annotations'][0]['center_px'] == [30, 32]
        page.reload(wait_until='load')
        assert page.evaluate('current().annotations[0].center_px') == [30, 32]
        page.locator('#note').fill('Edited fixture')
        assert page.evaluate('current().status') == 'draft'
        page.locator('#upload').set_input_files(backup)
        expect(page.locator('#message')).to_contain_text('备份已恢复')
        assert page.evaluate('current().status') == 'confirmed'
        page.locator('#note').fill('Reimported fixture')
        page.locator('#decision').select_option('confirmed'); page.locator('#complete').check(); page.locator('#save').click()
        with page.expect_download() as result:
            page.locator('#download').click()
        reimport = output / 'reference-browser-reimport.json'; result.value.save_as(reimport)
        page.locator('#note').fill('Edited after reimport')
        assert page.evaluate('current().status') == 'draft'
        page.locator('#upload').set_input_files(reimport)
        expect(page.locator('#message')).to_contain_text('备份已恢复')
        assert page.evaluate('current().status') == 'confirmed'
        checks.append('Independent empty reference, explicit center, local identity/life, save/reload, export, restore and reimport')
        page.screenshot(path=str(output / 'frame-desktop.png'), full_page=True)
        page.set_viewport_size({'width': 390, 'height': 844})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(output / 'frame-mobile.png'), full_page=True)
        page.set_viewport_size({'width': 1440, 'height': 1100})
        open_kind('clip')
        expect(page.locator('h1')).to_contain_text('阶段 0 无需额外标注')
        page.wait_for_function('document.querySelector("#video").readyState>=2')
        t = page.locator('#video').evaluate('(v)=>v.currentTime')
        page.locator('#forwardFrame').click()
        page.wait_for_function('(t)=>document.querySelector("#video").currentTime>t', arg=t)
        page.locator('#watched').check(); page.locator('#noneFound').check(); page.locator('#scenario').select_option('crowded')
        page.locator('#addBoundary').click()
        assert page.evaluate('current().boundaries.length') == 1
        page.locator('#boundaries input[type=text]').fill('identity ambiguity fixture')
        page.locator('#boundaries input[type=text]').press('Tab')
        page.locator('#next').click(); page.locator('#prev').click()
        expect(page.locator('#scenario')).to_have_value('crowded')
        assert page.evaluate('current().boundaries[0].note') == 'identity ambiguity fixture'
        checks.append('Actual clip decodes and steps through source timestamps; temporal references persist')
        page.set_viewport_size({'width': 390, 'height': 844})
        open_kind('clip')
        page.wait_for_function('document.querySelector("#video").readyState>=2')
        mobile_time = page.locator('#video').evaluate('(v)=>v.currentTime')
        page.locator('#forwardFrame').click()
        page.wait_for_function('(t)=>document.querySelector("#video").currentTime>t', arg=mobile_time)
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        checks.append('Clip playback and frame step fit a phone-width viewport')
        page.set_viewport_size({'width': 1440, 'height': 1100})
        open_scope('frame / assisted')
        assert page.evaluate('''() => packet.review_group==="assisted" && packet.images.every(r =>
            "proposals" in r && "rib_cues" in r && "hud_cues" in r && "vlr_cues" in r && "identity_hints" in r &&
            r.reference_predictions_loaded===false && r.annotations.length===0)''')
        checks.append('Blind packets omit assisted fields; assisted packets keep proposals and cues as data')
        open_kind('landmark'); draw()
        page.wait_for_function('document.querySelector("#referenceOverview").naturalWidth>0')
        page.locator('#referenceOverview').click(position={'x': 60, 'y': 60})
        assert page.evaluate('current().annotations[0].map_point.length') == 2
        checks.append('Canonical map supports independent landmark coordinate picking')
        page.goto((root / 'setup.html').as_uri(), wait_until='load')
        assert page.locator('video').count() == 2
        assert page.locator('#sources table').count() >= 8
        page.locator('#reviewer').fill('Browser fixture only')
        with page.expect_download() as result:
            page.locator('#backup').click()
        result.value.save_as(output / 'setup-browser-fixture.json')
        assert page.evaluate('Object.values(state.inputs).every(x=>!x.roster_verified && x.roster.every(p=>p.name===null))')
        page.reload(wait_until='load')
        expect(page.locator('#reviewer')).to_have_value('Browser fixture only')
        page.set_viewport_size({'width': 390, 'height': 844})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        checks.append('Two-source setup forms load, remain unverified, persist and fit mobile width')
        ctx.close(); browser.close()
    if errors:
        raise AssertionError(errors)
    value = {'status': 'passed', 'checks': checks, 'browser_errors': errors,
             'real_reference_imports': 0, 'stage0_complete': False, 'model_accuracy_evaluated': False}
    (output / 'browser-validation.json').write_text(json.dumps(value, indent=2), encoding='utf-8')
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=Path)
    parser.add_argument('--isolated', action='store_true')
    args = parser.parse_args()
    if args.isolated:
        directory = Path(tempfile.mkdtemp(prefix='trajectory-stage0-'))
        root = build_isolated_batch(directory)
        print(json.dumps({'isolated_batch': str(root), 'real_reference_imports': 0}))
        run(root)
    else:
        if not args.batch:
            parser.error('--batch or --isolated is required')
        run(args.batch.resolve())
