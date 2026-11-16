"""Native transition evidence must add ownership without inventing activation."""
import copy
import json

import cv2
import numpy as np
import pytest

from src.vod_enrichment import store
from src.vod_enrichment.schema import Correction
from src.vod_enrichment.smoke_transition import augment, marker_features, transition


EV = {'asset_id': 'video1', 'video_ms': 300, 'frame_ms': 16.68}
QUALITY = {'status': 'candidate', 'method': 'observed', 'score': .5}
CONFIG = {'video': {'asset_id': 'video1', 'fps': 60}, 'minimap': {'rect': [0, 0, 400, 400]}}
NATIVE = {'rect': [0, 0, 400, 400], 'homography': [[.25, 0, 0], [0, .25, 0], [0, 0, 1]]}
SHAPE = {'kind': 'circle', 'center': [50, 50], 'radius': 5}


def sample(t, colour=None, grey=False):
    return {'video_ms': t, 'action_ms': t, 'marker_colour': colour, 'accepted': grey,
            'dark_disc': grey, 'core_std': 2 if grey else 20, 'radial_support': .9 if grey else 0}


def sequence(colour='teal'):
    return [sample(t, colour) for t in (0, 100, 200)] + [sample(t, grey=True) for t in (300, 400, 500)]


def utility(uid='v1', center=(20, 20)):
    return {'id': uid, 'category': 'smoke', 'player_id': None, 'ability_id': None, 'cast_id': None,
            'active_intervals': [], 'observed_intervals': [{'start_ms': 300, 'end_ms': 1800}],
            'geometry_frames': [{'action_ms': 300, 'valid_until_ms': 1800,
                                 'geometry': {'kind': 'circle', 'center': list(center), 'radius': 3},
                                 'evidence': EV, 'quality': QUALITY}], 'evidence': [EV], 'quality': QUALITY}


def inputs(*items):
    base = {'map_id': '270-m1', 'round_num': 1, 'generation': 'scan-v1',
            'ultimate_timeline': [], 'utility_instances': list(items or [utility()])}
    overlay = {'map_id': '270-m1', 'round_num': 1, 'version': 'ownership-1',
               'base_digest': store.digest(base), 'calibration': {'team_to_colour': {'A': 'teal', 'B': 'red'}},
               'updates': {u['id']: {'player_id': None, 'ability_id': None, 'cast_id': None,
                           'attribution': {'status': 'ambiguous', 'method': 'rule', 'group_id': u['id'],
                            'candidates': [], 'evidence': [], 'reason': 'No colour', 'features': {'accepted': True}}}
                           for u in base['utility_instances']}}
    return base, overlay


def cast(cid='c1', pid='1', ability='dark-cover', at=0):
    return {'id': cid, 'player_id': pid, 'ability_id': ability, 'action_ms': at, 'category': 'smoke'}


def context(*casts):
    return {'players': [{'player_id': '1', 'team': 'A'}, {'player_id': '2', 'team': 'B'},
                        {'player_id': '3', 'team': 'A'}], 'casts': list(casts or [cast()])}


def native_frame(kind):
    frame = np.full((400, 400, 3), 160, np.uint8)
    cv2.circle(frame, (200, 200), 20, (40, 40, 40), -1)
    if kind == 'ring':
        cv2.circle(frame, (200, 200), 16, (0, 0, 255), 4)
    elif kind == 'line':
        cv2.line(frame, (160, 200), (240, 200), (0, 0, 255), 4)
    return frame


def test_native_coloured_ring_is_distinct_from_a_wall_crossing_the_disc():
    static = np.zeros((400, 400), bool)
    ring = marker_features(native_frame('ring'), SHAPE, NATIVE, [], static)
    line = marker_features(native_frame('line'), SHAPE, NATIVE, [], static)
    assert ring['marker_colour'] == 'red'
    assert line['marker_colour'] is None


def test_a_player_portrait_at_the_ring_location_cannot_supply_colour():
    result = marker_features(native_frame('ring'), SHAPE, NATIVE, [(200, 200, 'A')], np.zeros((400, 400), bool))
    assert result['marker_colour'] is None


def test_sustained_ring_then_grey_disc_preserves_actual_evidence_times():
    result = transition(sequence())
    assert result['status'] == 'supported' and result['colour'] == 'teal'
    assert result['marker_video_ms'] == [0, 100, 200]
    assert result['marker_action_ms'] == 0
    assert result['grey_video_ms'][0] == 300


@pytest.mark.parametrize('samples', [
    [sample(0, 'red'), sample(300, grey=True), sample(500, grey=True)],
    [sample(0, 'red'), sample(100, 'teal'), sample(200, 'teal'), sample(300, grey=True), sample(500, grey=True)],
    [sample(0, 'red'), sample(100, 'red'), sample(200, 'red'), sample(1500, grey=True), sample(1700, grey=True)],
])
def test_single_frame_opposing_colours_or_long_unfolding_gap_abstain(samples):
    assert transition(samples)['status'] == 'unknown'


def test_grey_disc_before_the_marker_does_not_replace_sustained_grey_after_it():
    samples = [sample(-1000, grey=True), sample(-500, grey=True)]
    samples += [sample(t, 'red') for t in (0, 100, 200)] + [sample(300, grey=True)]
    assert transition(samples)['status'] == 'unknown'


def test_two_isolated_grey_frames_do_not_establish_a_continuous_disc():
    samples = [sample(t, 'red') for t in (0, 100, 200)]
    samples += [sample(300, grey=True), sample(1800, grey=True)]
    assert transition(samples)['status'] == 'unknown'


def test_persistently_coloured_dark_ring_is_not_a_transition_to_grey():
    samples = [sample(t, 'red') for t in (0, 100, 200)]
    samples += [sample(t, 'red', grey=True) for t in (300, 400, 500)]
    assert transition(samples)['status'] == 'unknown'


def test_colour_and_grey_cannot_bridge_inserted_replay_segments():
    samples=sequence()
    for row in samples:row['live_segment']=0 if row['marker_colour'] else 1
    assert transition(samples)['status']=='unknown'


def test_external_cache_location_preserves_default_and_rejects_relative_paths(tmp_path):
    from src.vod_enrichment.storage import cache_root
    assert cache_root(tmp_path)==tmp_path/'cache'
    target=tmp_path.parent/'external-vod-cache'
    (tmp_path/'storage.local.json').write_text(json.dumps({'cache_directory':str(target)}))
    assert cache_root(tmp_path)==target
    (tmp_path/'storage.local.json').write_text(json.dumps({'cache_directory':'../elsewhere'}))
    with pytest.raises(ValueError,match='absolute'):cache_root(tmp_path)


def test_opposing_omen_uses_round_calibration_and_never_changes_rib_or_geometry():
    base, overlay = inputs(); ctx = context(cast(), cast('c2', '2'))
    original = copy.deepcopy((base, overlay, ctx))
    result, _ = augment(base, overlay, CONFIG, ctx, {'v1': sequence()})
    assert result['updates']['v1']['player_id'] == '1'
    assert (base, overlay, ctx) == original
    assert base['utility_instances'][0]['active_intervals'] == []
    assert 'geometry_frames' not in result['updates']['v1']
    overlay['calibration']['team_to_colour'] = {'A': 'red', 'B': 'teal'}
    result, _ = augment(base, overlay, CONFIG, ctx, {'v1': sequence()})
    assert result['updates']['v1']['player_id'] == '2'


def test_nearer_omen_cast_cannot_remove_friendly_persistent_smoke_candidate():
    base, overlay = inputs()
    ctx = context(cast(at=0), cast('c2', '3', 'poison-cloud', -30000))
    result, _ = augment(base, overlay, CONFIG, ctx, {'v1': sequence()})
    patch = result['updates']['v1']
    assert patch['attribution']['status'] == 'ambiguous'
    assert patch['player_id'] is None and patch['cast_id'] is None
    assert len(patch['attribution']['candidates']) == 2


def test_same_player_multiple_casts_establishes_owner_but_not_exact_cast():
    base, overlay = inputs()
    result, _ = augment(base, overlay, CONFIG, context(cast(), cast('c2', at=-3000)), {'v1': sequence()})
    patch = result['updates']['v1']
    assert patch['player_id'] == '1' and patch['ability_id'] == 'dark-cover'
    assert patch['cast_id'] is None


def test_unknown_palette_cannot_be_resolved_by_unique_roster_agent():
    base, overlay = inputs(); overlay['calibration']['team_to_colour'] = {}
    result, _ = augment(base, overlay, CONFIG, context(), {'v1': sequence()})
    assert result['updates']['v1']['player_id'] is None


def test_conflicting_destinations_also_consider_previously_resolved_smokes():
    base, overlay = inputs(utility('old', (10, 10)), utility('new', (80, 80)))
    old = overlay['updates']['old']
    old.update(player_id='1', ability_id='dark-cover', cast_id='c1')
    old['attribution'].update(status='inferred', group_id='cast-c1')
    result, _ = augment(base, overlay, CONFIG, context(), {'new': sequence()})
    assert all(p['cast_id'] is None and p['attribution']['status'] == 'ambiguous'
               for p in result['updates'].values())


def test_transition_republication_preserves_a_manual_unknown_and_its_undo(tmp_path):
    base, _ = inputs(); store.write_automatic(base, tmp_path)
    directory = store.round_dir('270-m1', 1, tmp_path)
    raw = json.loads((directory / 'automatic.json').read_text())
    _, overlay = inputs(); overlay['base_digest'] = store.digest(raw)
    enriched, _ = augment(raw, overlay, CONFIG, context(), {'v1': sequence()})
    store.write_attribution('270-m1', 1, enriched, tmp_path)
    before, _ = store.load('270-m1', 1, tmp_path)
    manual = copy.deepcopy(before['utility_instances'][0])
    manual.update(player_id=None, ability_id=None, cast_id=None)
    manual['quality']['method'] = 'manual'
    manual['attribution'].update(status='unknown', method='manual')
    correction = Correction(expected_revision=0, generation=before['generation'], operation='upsert',
                            collection='utility_instances', record_id='v1', record=manual,
                            note='Observed overlap prevents ownership')
    store.append_correction('270-m1', 1, correction, tmp_path)
    store.write_attribution('270-m1', 1, enriched, tmp_path)
    after, history = store.load('270-m1', 1, tmp_path)
    assert after['utility_instances'][0]['player_id'] is None and len(history) == 1
    assert after['utility_instances'][0]['geometry_frames'] == before['utility_instances'][0]['geometry_frames']
    assert after['utility_instances'][0]['active_intervals'] == []
    undo = Correction(expected_revision=1, generation=after['generation'], operation='revert',
                      revert_revision=1, note='Undo ownership review')
    restored, _ = store.append_correction('270-m1', 1, undo, tmp_path)
    assert restored['utility_instances'][0]['player_id'] == '1'
