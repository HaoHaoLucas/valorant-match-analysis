import json

import pytest

from src.vod_enrichment.trajectory_reconstruction import main, sha
from src.vod_enrichment.trajectory_route_scoring import evaluate


def write(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')


@pytest.fixture
def inputs(tmp_path):
    mid, rid = 'test-m1', 'test-m1-r001'
    config, reference = tmp_path / 'config.json', tmp_path / 'review.json'
    reg = dict(rect=[10, 20, 200, 200], homography=[[.5, 0, -5], [0, .5, -10], [0, 0, 1]])
    write(config, {'sources': {mid: {'registration': {'rect': [0, 0, 1, 1]},
                                     'round_layouts': {'1': {'registration': reg}}}}})
    def player(uid, pixel, *, life='alive', status='assigned'):
        return dict(player_uid=uid, life_state=life, identity_status=status,
                    position=None if pixel is None else [v / 2 for v in pixel])

    players = [
        player('a', [10, 10], life='unknown', status='ambiguous'), player('b', [14, 10]),
        player('c', [38, 40]), player('d', [50, 40], life='dead'), player('e', [60, 40]),
        player('f', [80, 70]), player('g', [91, 70]), player('h', None)]
    write(tmp_path/'routes.json', dict(map_uid=mid, schema_version='trajectory-routes-v2',
          coordinate_space='plot_percent', roster=[{'player_uid':p['player_uid']} for p in players],
          frames=[dict(video_ms=t, round_uid=rid, players=players) for t in (10.25, 11.25)]))
    write(tmp_path/'receipt.json', dict(pipeline='v2', round_uid=rid, media_sha256='m'*64,
          routes_sha256=sha(tmp_path/'routes.json'), config_sha256=sha(config)))
    # First two centers require maximum-cardinality assignment; a greedy nearest pair loses a hit.
    targets = [dict(minimap_xy=[11, 10]), dict(minimap_xy=[6, 10]),
               dict(minimap_xy=[38, 40], player_uid='b', independent_uid_evidence='HUD and roster'),
               dict(minimap_xy=[50, 40])]
    frame = dict(video_ms=10.25, roi_px=[0, 0, 90, 90], whole_chip_inventory=False,
                 ignore_boxes=[[79, 69, 82, 72]], targets=targets)
    write(reference, dict(map_uid=mid, round_uid=rid, media_sha256='m'*64,
                          frames=[frame, {**frame, 'video_ms': 11.25, 'whole_chip_inventory': True}]))
    return tmp_path, config, reference


def test_native_cli_recovers_anonymous_centers_and_separates_inventory(inputs):
    run, config, ref = inputs
    out = run/'metrics.json'
    main(['score-routes', '--run', str(run), '--config', str(config),
          '--reference', str(ref), '--output', str(out)])
    report = json.loads(out.read_bytes())
    counts = report['geometry']
    assert (counts['matched'], counts['targets'], counts['outputs'], counts['masked']) == (6, 8, 10, 2)
    assert counts['alive_only_matched'] == 4
    assert counts['partial_inventory_unresolved'] == counts['confirmed_extra'] == 1
    assert counts['complete_inventory_precision'] == .75
    assert report['identity']['named_targets'] == report['identity']['wrong'] == 2
    assert report['identity']['correct'] == 0
    assert any(m['life_state'] == 'unknown' and m['distance_px'] == 4 for m in report['frames'][0]['matches'])


def test_identity_needs_independent_truth_and_unambiguous_association(inputs):
    run, config, ref = inputs
    data = json.loads(ref.read_bytes())
    f = data['frames'][0]
    data['frames'] = [f]
    f['targets'] = [dict(minimap_xy=[11, 10], player_uid='a')]
    write(ref, data)
    with pytest.raises(ValueError, match='independent identity'):
        evaluate(run, config, ref)
    f['targets'][0]['independent_uid_evidence'] = 'visible name'
    write(ref, data)
    report = evaluate(run, config, ref)
    assert report['identity']['ambiguous_geometry'] == 1
    assert report['geometry']['confirmed_extra'] is None


def test_no_nearest_pts_and_predictions_verified_first(inputs):
    run, config, ref = inputs
    data = json.loads(ref.read_bytes())
    data['frames'][0]['video_ms'] += .00001
    write(ref, data)
    with pytest.raises(ValueError, match='exact native PTS'):
        evaluate(run, config, ref)
    write(run/'routes.json', {})
    with pytest.raises(ValueError, match='freeze receipt mismatch'):
        evaluate(run, config, run/'absent.json')

def test_continuity_from_frozen_named_evidence(inputs):
    run, config, ref = inputs
    routes = json.loads((run/'routes.json').read_bytes())
    for f in routes['frames']:
        f['view_valid'] = True
    write(run/'routes.json', routes)
    receipt = json.loads((run/'receipt.json').read_bytes())
    receipt['routes_sha256'] = sha(run/'routes.json')
    write(run/'receipt.json', receipt)
    packet = json.loads(ref.read_bytes())
    packet['frames'][0]['targets'][2]['after_occlusion'] = True
    write(ref, packet)
    report = evaluate(run, config, ref)
    assert report['continuity']['longest_wrong_ms'] == 1
    assert report['continuity']['unresolved_occlusions'] == 1
    assert report['continuity']['assigned_transitions'] == 1
    assert report['frames'][0]['named_reviews'][0]['assigned_uid'] == 'c'
