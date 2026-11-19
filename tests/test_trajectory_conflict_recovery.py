import copy
import math

import pytest

from src.vod_enrichment.trajectory_conflict_recovery import recover


def sample():
    frames = []
    for i in range(7):
        observed = i in (0, 6)
        s = dict(player_uid='p', life_state='alive', life_segment_id='life1',
                 conditional_alive=False, identity_status='assigned' if observed else 'ambiguous',
                 identity_candidates=[] if observed else ['p', 'other'],
                 position=[10.-i*.2, 53.-i*.1] if observed else [15., 50.],
                 position_source='observed' if observed else 'group_shared',
                 group_id=None if observed else 'group', observation_ids=[f'obs{i}'] if observed else [],
                 uncertainty=None if observed else dict(regions=[[[14, 49], [16, 49], [16, 51], [14, 51]]]),
                 provenance=dict(method='direct' if observed else 'offline_overlap_region'), revision=1)
        if not observed:
            s['provenance']['occlusion_anchor'] = dict(status='constraint_conflict_original_retained' if i == 4 else 'constrained', applied=i != 4)
        frames.append(dict(round_uid='round', video_ms=1000.+100*i, frame_id=f'f{i}',
                           view_valid=True, validity=dict(layout_valid=True, registration_valid=True), players=[s]))
    return dict(roster=[dict(player_uid='p')], frames=frames,
                provenance=dict(gap_parameters=dict(max_speed_percent_s=10., max_interpolation_ms=2000.)))


def test_complete_unsupported_gap_repaired_not_only_conflict_frames():
    doc = sample()
    original = copy.deepcopy(doc)
    out, audit = recover(doc)
    assert doc == original
    assert audit['counts']['repaired_intervals'] == 1
    assert audit['counts']['interpolated_cells'] == 5
    assert out['frames'][0] == doc['frames'][0] and out['frames'][-1] == doc['frames'][-1]
    for i, frame in enumerate(out['frames'][1:-1], 1):
        p = frame['players'][0]
        assert p['position'] == pytest.approx([10.-i*.2, 53.-i*.1])
        assert p['position_source'] == 'interpolated'
        assert p['identity_status'] == 'ambiguous' and p['group_id'] == 'group'
        assert p['life_state'] == 'alive' and not p['conditional_alive']
        assert p['provenance']['occlusion_anchor']['status'] == 'superseded_by_short_gap_interpolation'
        assert p['uncertainty']['confidence'] is None
        poly = p['uncertainty']['regions'][0]
        assert poly[0][0] <= p['position'][0] <= poly[1][0]
        assert poly[0][1] <= p['position'][1] <= poly[2][1]
    steps = [math.dist(a['players'][0]['position'], b['players'][0]['position']) for a, b in zip(out['frames'], out['frames'][1:])]
    assert max(steps) == pytest.approx(math.hypot(.2, .1))


@pytest.mark.parametrize('barrier', ['cut', 'layout', 'registration', 'death', 'revival', 'conditional', 'round', 'prior', 'null', 'tracked', 'human', 'cotracker', 'group', 'identity'])
def test_scope_changes_and_supported_evidence_block_entire_interval(barrier):
    doc = sample()
    f = doc['frames'][2]
    s = f['players'][0]
    if barrier == 'cut': f['validity']['cut'] = True
    if barrier == 'layout': f['validity']['layout_valid'] = False
    if barrier == 'registration': f['validity'].pop('registration_valid')
    if barrier == 'death': s['life_state'] = 'dead'
    if barrier == 'revival': s['life_segment_id'] = 'life2'
    if barrier == 'conditional': s['conditional_alive'] = True
    if barrier == 'round': f['round_uid'] = 'next'
    if barrier in ('prior', 'tracked'): s['position_source'] = 'prior_only' if barrier == 'prior' else 'tracked'
    if barrier == 'null': s['position'] = None
    if barrier == 'human': s['provenance']['human_confirmed'] = True
    if barrier == 'cotracker': s['provenance']['cotracker_refinement'] = dict(certificate={})
    if barrier == 'group': s['group_id'] = 'other_group'
    if barrier == 'identity': s['identity_candidates'] = ['other']
    out, audit = recover(doc)
    assert out['frames'] == doc['frames']
    assert not audit['counts'].get('repaired_intervals')


def test_no_conflict_no_repair_and_no_new_estimates_without_two_observations():
    doc = sample()
    doc['frames'][4]['players'][0]['provenance']['occlusion_anchor']['status'] = 'constrained'
    assert recover(doc)[0]['frames'] == doc['frames']
    doc = sample()
    doc['frames'][-1]['players'][0]['position_source'] = 'tracked'
    assert recover(doc)[0]['frames'] == doc['frames']


@pytest.mark.parametrize('kind', ['speed', 'duration', 'native_gap', 'reused_evidence'])
def test_teleport_long_gaps_and_reused_anchor_evidence_are_not_interpolated(kind):
    doc = sample()
    if kind == 'speed': doc['frames'][-1]['players'][0]['position'] = [80., 80.]
    if kind == 'duration': doc['provenance']['gap_parameters']['max_interpolation_ms'] = 500.
    if kind == 'native_gap':
        doc['frames'] = [f for i, f in enumerate(doc['frames']) if i not in (1, 2, 3)]
    if kind == 'reused_evidence': doc['frames'][-1]['players'][0]['observation_ids'] = ['obs0']
    assert recover(doc)[0]['frames'] == doc['frames']


def test_cotracker_repaired_historical_conflict_does_not_retrigger_fallback():
    doc = sample()
    doc['frames'][4]['players'][0]['provenance']['cotracker_refinement'] = dict(certificate={})
    out, audit = recover(doc)
    assert out['frames'] == doc['frames'] and audit['counts']['input_conflict_cells'] == 0


def test_reprocessing_preserves_repaired_states_and_duplicate_timeline_rejected():
    out, _ = recover(sample())
    again, _ = recover(out)
    assert again['frames'] == out['frames']
    doc = sample()
    doc['frames'][2]['video_ms'] = doc['frames'][1]['video_ms']
    with pytest.raises(ValueError): recover(doc)
