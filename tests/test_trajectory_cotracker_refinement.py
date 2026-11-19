import copy

import pytest

from src.vod_enrichment.trajectory_cotracker_refinement import (
    certificates, expanded_uncertainty, guard_joins, optimize,
)
from src.vod_enrichment.trajectory_path_fusion import inside


def fixture():
    frames = []
    detector, tracker = {}, {}
    for t in range(0, 501, 100):
        s = dict(player_uid='p', position=[10., 10.], position_source='group_shared',
                 life_state='alive', life_segment_id='life1', conditional_alive=False,
                 identity_status='ambiguous', observation_ids=[], provenance={},
                 uncertainty=dict(regions=[[[9, 9], [11, 9], [11, 11], [9, 11]]]))
        f = dict(round_uid='r', video_ms=float(t), view_valid=True,
                 validity=dict(layout_valid=True, registration_valid=True), players=[s])
        frames.append(f)
        k = ('r', float(t), 'p')
        tracker[k] = dict(round_uid='r', video_ms=float(t), player_uid='p', position=[20., 20.],
                         provenance=dict(method='cotracker_dual_anchor_consensus',
                                         chunk_overlap_consensus=True, anchor_source='frozen_current_raw_direct'))
        if t in (100, 400):
            detector[k] = dict(round_uid='r', video_ms=float(t), player_uid='p', position=[20.2, 20.],
                provenance=dict(evidence_id=f'd{t}', identity_binding=dict(
                    player_uid='p', candidate_uid='p', score=.99, margin=.9, strong_agent='omen')))
    doc = dict(roster=[dict(player_uid='p')], frames=frames)
    windows = [dict(round_uid='r', window_id='w', native_pts=[f['video_ms'] for f in frames])]
    return doc, windows, detector, tracker


def test_corroborated_track_overrides_inferred_region_only_between_anchors():
    args = fixture()
    original = copy.deepcopy(args)
    outputs, audit = optimize(*args)
    assert args == original
    assert not outputs['region-locked']
    assert {p['video_ms'] for p in outputs['supported']} == {100., 200., 300., 400.}
    assert all(p['position'] == [20., 20.] for p in outputs['supported'])
    assert audit['outside_region_supported'] == 4
    for p in outputs['supported']:
        assert p['provenance']['identity_proven'] is False
        assert p['provenance']['position_source_preserved'] == 'group_shared'
        assert any(inside(p['position'], r) for r in p['uncertainty']['regions'])
        assert p['uncertainty']['confidence'] is None
        assert p['uncertainty']['regions'][0] == original[0]['frames'][0]['players'][0]['uncertainty']['regions'][0]


@pytest.mark.parametrize('barrier', ['missing_tracker', 'contradiction', 'cut', 'dead', 'revival', 'conditional', 'invalid_layout', 'prior', 'null'])
def test_support_never_bridges_missing_contradictory_or_invalid_scope(barrier):
    doc, w, d, t = fixture()
    f = doc['frames'][2]
    s = f['players'][0]
    if barrier == 'missing_tracker':
        t.pop(('r', 200., 'p'))
    if barrier == 'contradiction':
        row = copy.deepcopy(d['r', 100., 'p'])
        row.update(video_ms=200., position=[70., 70.])
        d['r', 200., 'p'] = row
    if barrier == 'cut':
        f['validity']['cut'] = True
    if barrier == 'dead':
        s['life_state'] = 'dead'
    if barrier == 'revival':
        s['life_segment_id'] = 'revived'
    if barrier == 'conditional':
        s['conditional_alive'] = True
    if barrier == 'invalid_layout':
        f['validity']['layout_valid'] = False
    if barrier == 'prior':
        s['position_source'] = 'prior_only'
    if barrier == 'null':
        s['position'] = None
    assert not optimize(doc, w, d, t)[0]['supported']


def test_same_frame_or_reused_evidence_and_unbracketed_extrapolation_are_insufficient():
    doc, _, d, t = fixture()
    segment = [(f, f['players'][0]) for f in doc['frames']]
    assert not certificates(segment, {('r', 100., 'p'): d['r', 100., 'p']}, t)
    d['r', 400., 'p']['provenance']['evidence_id'] = 'd100'
    assert not certificates(segment, d, t)


def test_join_guard_rejects_whole_run_without_inventing_blended_positions():
    doc, w, d, t = fixture()
    out, _ = optimize(doc, w, d, t)
    assert out['supported'] and not out['supported-joined']
    segment = [(f, f['players'][0]) for f in doc['frames']]
    patches = {('r', 200., 'p'): dict(position=[10.1, 10.])}
    assert guard_joins(segment, patches) == (patches, 0)


def test_direct_and_human_anchors_remain_fixed_despite_corroboration():
    doc, w, d, t = fixture()
    doc['frames'][2]['players'][0].update(position_source='observed', identity_status='assigned', observation_ids=['direct'])
    doc['frames'][3]['players'][0]['provenance']['human_confirmed'] = True
    for rows in optimize(doc, w, d, t)[0].values():
        assert not {200., 300.} & {p['video_ms'] for p in rows}


def test_no_cross_window_certification_and_no_outside_edits():
    doc, w, d, t = fixture()
    w[0]['native_pts'] = [200., 300.]
    assert not optimize(doc, w, d, t)[0]['supported']


def test_uncertainty_envelope_does_not_invent_convex_hull_or_calibrated_confidence():
    s = fixture()[0]['frames'][0]['players'][0]
    u = expanded_uncertainty(s, [0., 100.])
    assert len(u['regions']) == 2 and not inside([50., 50.], u['regions'][-1])
    assert all(0 <= x <= 100 for r in u['regions'] for p in r for x in p)
    assert u['calibration_id'] is None and u['radius_percent'] is None
