import hashlib
import json

import pytest

from src.vod_enrichment import trajectory_stage1_outputs as outputs


def bundle():
    return {'schema_version': 'trajectory-2', 'mode': 'video_only',
            'rounds': {'r': {'round_uid': 'r', 'asset_id': 'asset',
                       'video_start_ms': 0, 'video_end_ms': 1000,
                       'spans': [{'video_start_ms': 0, 'video_end_ms': 1000,
                                  'kind': 'live', 'source': 'manual_video'}]}},
            'states': [{'state_id': 's', 'round_uid': 'r', 'video_ms': 123,
                        'mode': 'video_only', 'view_valid': True,
                        'players': [{'player_uid': str(i), 'life_state': 'unknown',
                                     'identity_status': 'unassigned', 'obs_status': 'unknown',
                                     'unknown_reason': 'no_evidence'} for i in range(10)]}]}


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


def test_report_does_not_claim_accuracy_or_completion():
    report = outputs.report({'source': bundle()})
    assert report['rows'][0]['player_sample_counts'] == {'unknown': 10}
    assert all(v['value'] is None for v in report['metrics'].values())
    assert not report['stage1_complete']


def test_check_requires_round_context():
    b = bundle()
    b['rounds'] = {}
    assert outputs.check({'source': b})['status'] == 'failed'


def test_review_embeds_pts_and_escapes_script(tmp_path):
    target = tmp_path / 'review.html'
    outputs.review({'source': bundle()}, {'source': '</script><script>alert(1)</script>'}, target)
    page = target.read_text(encoding='utf-8')
    assert 'requestVideoFrameCallback' in page
    assert 'm.mediaTime*1000' in page
    assert '</script><script>alert(1)' not in page
    assert 'No exact prediction' in page


def test_freeze_hash_verified_before_reference_read(tmp_path):
    p = write(tmp_path / 'predictions.json', {'source': bundle()})
    with pytest.raises(ValueError, match='SHA256'):
        outputs.evaluate(p, expected_sha256='0'*64, selection='absent',
                         reference='absent', slot_uids={})


def test_exact_pts_never_uses_nearest_frame(tmp_path):
    p = write(tmp_path / 'predictions.json', {'source': bundle()})
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    selection = write(tmp_path / 'selection.json', {'rows': [
        {'id': 'f', 'kind': 'frame', 'asset_id': 'asset', 'video_ms': 124,
         'image_sha256': 'pixels'}]})
    reference = write(tmp_path / 'reference.json', {'quality': {'stage0_complete': True},
        'selection_sha256': hashlib.sha256(selection.read_bytes()).hexdigest(),
        'reviews': {'rows': {'f': {'image_sha256': 'pixels', 'status': 'confirmed',
            'life_states': ['alive']*10, 'annotations': []}}}})
    result = outputs.evaluate(p, expected_sha256=digest, selection=selection,
        reference=reference, slot_uids={'asset': list(map(str, range(10)))}, expected_frames=1)
    assert result['rows'][0]['missing_exact_pts_frames'] == 1
    assert result['rows'][0]['life_accuracy'] == 0
    assert result['rows'][0]['life_unknown_fraction'] == 1
    assert not result['nearest_pts_matching']
    assert result['rows'][0]['metric_status']['identity_accuracy'] == 'unassessed'


def test_segments_break_unknown_gap(tmp_path):
    b = bundle()
    assert outputs.path_segments(b, 'r', '0') == []
    with pytest.raises(ValueError, match='gap'):
        outputs.path_segments(b, 'r', '0', max_gap_ms=0)


def test_observed_path_uses_tuple_coordinates_and_disconnects():
    import copy
    b = bundle()
    original = b['states'][0]
    player = original['players'][0]
    player.update(life_state='alive', life_segment_id='life', identity_status='assigned',
                  obs_status='observed', position=[20, 30], unknown_reason=None,
                  detection_ids=['d0'])
    b['observations'] = [{'obs_id': 'o0', 'asset_id': 'asset', 'round_uid': 'r',
        'video_ms': 123, 'roi_px': [0, 0, 100, 100], 'view_valid': True,
        'registration_version': 'v', 'detections': [
            {'detection_id': 'd0', 'center_px': [20, 30], 'center_plot': [20, 30]}]}]
    missing = copy.deepcopy(original)
    missing.update(state_id='s1', video_ms=200)
    missing['players'][0].update(obs_status='unknown', position=None,
        unknown_reason='occlusion', detection_ids=[])
    again = copy.deepcopy(original)
    again.update(state_id='s2', video_ms=300)
    again['players'][0]['detection_ids'] = ['d2']
    obs = copy.deepcopy(b['observations'][0])
    obs.update(obs_id='o2', video_ms=300)
    obs['detections'][0]['detection_id'] = 'd2'
    b['observations'].append(obs)
    b['states'].extend([missing, again])
    segments = outputs.path_segments(b, 'r', '0')
    assert len(segments) == 2
    assert segments[0][0]['position'] == [20, 30]
    assert segments[1][0]['video_ms'] == 300


def test_detector_mask_identity_and_unknown_confusion(tmp_path):
    b = bundle()
    for uid, did in [(0, 'd1'), (1, 'd0')]:
        b['states'][0]['players'][uid].update(life_state='alive', life_segment_id='L',
            identity_status='assigned', obs_status='observed', position=[10, 10],
            detection_ids=[did], unknown_reason=None)
    b['observations'] = [{'obs_id': 'o', 'asset_id': 'asset', 'round_uid': 'r',
        'video_ms': 123, 'roi_px': [100, 50, 100, 100], 'view_valid': True,
        'registration_version': 'v', 'detections': [
            {'detection_id': 'd'+str(i), 'center_px': c, 'center_plot': c}
            for i, c in enumerate([[10, 10], [30, 10], [70, 70], [95, 95]])]}]
    selection = write(tmp_path / 'selection.json', {'rows': [{
        'id': 'f', 'kind': 'frame', 'asset_id': 'asset', 'map_id': 'm1',
        'review_group': 'blind', 'video_ms': 123, 'image_sha256': 'pixels'}]})
    annotations = [dict(center_readable=True, center_px=c, player_slot=i+1)
                   for i, c in enumerate([[10, 10], [30, 10]])]
    annotations.append({'center_readable': False, 'box': [60, 60, 80, 80]})
    reference = write(tmp_path / 'reference.json', {
        'quality': {'stage0_complete': True},
        'selection_sha256': hashlib.sha256(selection.read_bytes()).hexdigest(),
        'reviews': {'rows': {'f': {'image_sha256': 'pixels', 'status': 'confirmed',
            'life_states': ['alive', 'dead'] + ['unknown']*8, 'annotations': annotations}}}})
    p = write(tmp_path / 'predictions.json', {'source': b})
    result = outputs.evaluate(p, expected_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        selection=selection, reference=reference, slot_uids={'asset': list(map(str, range(10)))},
        expected_frames=1)
    row = result['rows'][0]
    assert (row['detector_tp'], row['detector_fp'], row['detector_fn']) == (2, 1, 0)
    assert row['detector_unscorable_predictions'] == 1
    assert row['detector_recall'] == 1
    assert row['life_unknown_fraction'] == 0
    assert len(result['diagnostic_findings']) == 1
    finding = result['diagnostic_findings'][0]
    assert finding['video_ms'] == 123 and finding['mode'] == 'video_only'
    assert finding['issues'] == {'life_mismatch': 1, 'detector_false_positive': 1, 'identity_mismatch': 2}
    assert row['identity_accuracy'] == 0
    assert row['identity_coverage'] == 1
    assert row['life_confusion']['unknown']['unknown'] == 8
    assert row['life_correct'] == 1 and row['life_denominator'] == 2
    assert result['stratified_rows'][0]['map_id'] == 'm1'
    assert result['stratified_rows'][0]['review_group'] == 'blind'
    assert result['matching_policy']['match_center_px'] == 9


def test_one_to_one_matching_does_not_double_count(tmp_path):
    from src.vod_enrichment.player_icon_circle_v2 import _match_center, POLICY
    # A greedy nearest-first match would lose the second legal assignment.
    boxes = lambda cs: [{'box': [x-.5, y-.5, x+.5, y+.5]} for x, y in cs]
    result = _match_center(boxes([(1, 0), (-8, 0)]), boxes([(0, 0), (9, 0)]),
                           limit=POLICY['match_center_px'])
    assert result['tp'] == 2 and result['fp'] == 0 and result['fn'] == 0


def test_review_sampling_cell_executes_and_clears(tmp_path):
    import re
    import shutil
    import subprocess
    if not shutil.which('node'):
        pytest.skip('Node unavailable')
    target = tmp_path / 'review.html'
    outputs.review({'source': bundle()}, {'source': 'video.mp4'}, target)
    page = target.read_text(encoding='utf-8')
    functions = page[page.index('function blocked('):page.index('function draw(')]
    ctx = bundle()['rounds']['r']
    ctx.update(invalid_views=[], registration_interruptions=[])
    frames = [{'video_ms': 100, 'view_valid': True}, {'video_ms': 300, 'view_valid': True}]
    script = functions + '\nconst ctx=' + json.dumps(ctx) + ',fs=' + json.dumps(frames) + ';\n'
    script += '''
const assert=require('node:assert/strict');
assert.equal(sampleCell(fs,116.683,ctx).frame.video_ms,100);
assert.equal(sampleCell(fs,299,ctx).frame.video_ms,100);
assert.equal(sampleCell(fs,300,ctx).frame.video_ms,300);
assert.equal(sampleCell(fs,551,ctx).frame,null);
ctx.invalid_views=[{start_video_ms:320,end_video_ms:400,reason:'invalid_view'}];
assert.equal(sampleCell(fs,330,ctx).frame,null);
assert.equal(sampleCell(fs,410,ctx).frame,null);
'''
    subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True)
    js = tmp_path / 'review.js'
    js.write_text(re.findall(r'<script>(.*?)</script>', page, re.S)[0], encoding='utf-8')
    subprocess.run(['node', '--check', str(js)], check=True, capture_output=True, text=True)
    assert 'rx+d.center_px[0]' in page and 'ry+d.center_px[1]' in page
    assert 'paired exact PTS' in page and 'break_reasons' in page
