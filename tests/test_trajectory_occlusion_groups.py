"""Overlap memberships require local raw identity and spatial boundary evidence."""
import copy
import pytest

from src.vod_enrichment.trajectory_occlusion_groups import build_occlusion_groups


ROSTER = [dict(player_uid=f'p{i}', agent=f'agent{i}', team_uid='A' if i < 5 else 'B')
          for i in range(10)]


def fixture(members=2, foreground=False, merge_times=(1200, 1400), exits=True):
    observations, raw, direct = [], {}, {}

    def add(t, locations):
        detections = []
        for n, (uid, xy) in enumerate(locations):
            did = f'd-{t}-{n}'
            detections.append(dict(detection_id=did, center_px=xy, center_plot=[v/4 for v in xy]))
            if uid is not None:
                raw[did] = dict(identity_probabilities={p['agent']: .99 if p['player_uid'] == uid else .001
                                                      for p in ROSTER},
                                readability_probability=.99, geometry_eligible=True,
                                native_pixel_sha256=did, video_ms=t)
                direct[did] = dict(player_uid=uid)
        observations.append(dict(round_uid='r1', video_ms=t, view_valid=True, detections=detections))

    positions = [[80, 100], [120, 100], [100, 125]][:members]
    for t in (0, 1000):
        add(t, [(f'p{i}', xy) for i, xy in enumerate(positions)])
    for t in merge_times:
        add(t, [('p0' if foreground else None, [100, 100])])
    if exits:
        for t in (merge_times[-1]+200, merge_times[-1]+1200):
            add(t, [(f'p{i}', xy) for i, xy in enumerate(positions)])
    return dict(observations=observations, states=[], rounds={}), raw, direct


def build(data, **kwargs):
    return build_occlusion_groups(*data, ROSTER, **kwargs)


def test_three_person_deficit_has_distinct_boundary_evidence_and_no_fake_positions():
    data = fixture(members=3)
    original = copy.deepcopy(data)
    out = build(data)
    assert data == original
    assert len(out['episodes']) == 1
    group = out['episodes'][0]
    assert group['member_uids'] == ['p0', 'p1', 'p2']
    assert not group['candidate_member_uids']
    assert all(h['position_status'] == 'group_shared' for h in out['frame_hints'])
    assert all(not h['identity_uniqueness_proven'] for h in out['frame_hints'])
    assert len(out['tracking_candidates']) == 2
    assert set(group['evidence_ids']) <= set(data[1])
    assert not out['labels_changed'] and not group['human_confirmed']


def test_no_raw_evidence_or_repeated_pixels_never_fills_missing_roster():
    bundle, raw, direct = fixture()
    assert not build((bundle, {}, direct))['episodes']
    for r in raw.values():
        r['native_pixel_sha256'] = 'same-crop'
    assert not build((bundle, raw, direct))['episodes']


def test_single_foreground_keeps_one_observation_and_hidden_peer_shared():
    out = build(fixture(foreground=True))
    for t in (1200, 1400):
        hints = [h for h in out['frame_hints'] if h['video_ms'] == t]
        assert [(h['player_uid'], h['position_status']) for h in hints] == [
            ('p0', 'observed'), ('p1', 'group_shared')]


def test_missing_exit_remains_candidate_and_creates_no_hard_graph_capacity():
    out = build(fixture(exits=False))
    assert out['episodes'][0]['member_uids'] == []
    assert out['episodes'][0]['candidate_member_uids'] == ['p0', 'p1']
    assert not out['tracking_candidates']
    assert 'one_sided_membership_evidence' in out['episodes'][0]['unresolved_reasons']


def test_backward_exit_support_recovers_candidates_without_inventing_entry():
    bundle, raw, direct = fixture()
    bundle['observations'] = [o for o in bundle['observations'] if o['video_ms'] >= 1200]
    out = build((bundle, raw, direct))
    group = out['episodes'][0]
    assert not group['entry_evidence']
    assert group['candidate_member_uids'] == ['p0', 'p1']
    assert not out['tracking_candidates']


def test_symmetric_merge_split_never_claims_unique_hidden_identity():
    bundle, raw, direct = fixture()
    # Swap exit sides while retaining each fresh raw identity.
    for o in bundle['observations']:
        if o['video_ms'] > 1400:
            o['detections'][0]['center_px'], o['detections'][1]['center_px'] = (
                o['detections'][1]['center_px'], o['detections'][0]['center_px'])
    out = build((bundle, raw, direct))
    assert out['episodes'][0]['membership_hypotheses'] == [['p0', 'p1']]
    assert all(h['position_status'] == 'group_shared' and not h['identity_uniqueness_proven']
               for h in out['frame_hints'])


def test_cut_blocks_both_forward_and_backward_membership():
    bundle, raw, direct = fixture()
    bundle['observations'].append(dict(round_uid='r1', video_ms=1300,
                                       view_valid=False, cut=True, detections=[]))
    # Each side lasts only one sample, below persistence threshold.
    assert not build((bundle, raw, direct))['episodes']


def test_death_removes_hidden_peer_immediately():
    bundle, raw, direct = fixture(merge_times=(1200, 1400, 1600))
    bundle['states'] = [dict(round_uid='r1', video_ms=1600,
                             players=[dict(player_uid='p1', life_state='dead')])]
    out = build((bundle, raw, direct))
    assert out['episodes']
    assert not [h for h in out['frame_hints'] if h['player_uid'] == 'p1' and h['video_ms'] >= 1600]


def test_sustained_foreground_carries_hidden_members_beyond_context_window():
    out = build(fixture(foreground=True, merge_times=tuple(range(1200, 6200, 200))))
    assert len(out['episodes']) == 1
    hints = [h for h in out['frame_hints'] if h['video_ms'] == 4000]
    assert {h['player_uid'] for h in hints} == {'p0', 'p1'}
    assert next(h for h in hints if h['player_uid'] == 'p1')['position_status'] == 'group_shared'


def test_anonymous_native_samples_ignore_old_uid_seeds_and_preserve_exact_pts():
    data = fixture()
    native = [dict(round_uid='r1', video_ms=1233.333, center_px=[100, 100],
                   position=[25, 25], player_uid='p9', candidate_uids=['p8'], track_id='collision')]
    out = build(data, native_samples=native)
    hints = [h for h in out['frame_hints'] if h['video_ms'] == 1233.333]
    assert {h['player_uid'] for h in hints} == {'p0', 'p1'}
    assert all(h['uncertainty']['confidence'] is None for h in hints)


def test_detector_gap_gets_expanding_region_and_stops_at_configured_gap():
    data = fixture(exits=False)
    for t in (1600, 1800, 3600):
        data[0]['observations'].append(dict(round_uid='r1', video_ms=t,
                                            view_valid=True, detections=[]))
    out = build(data)
    frames = out['episodes'][0]['frames']
    assert frames[-1]['video_ms'] == 1800
    assert frames[-1]['estimated'] and frames[-1]['region']['radius_px'] > frames[-2]['region']['radius_px']


def test_duplicate_detector_pile_is_not_counted_as_separate_visible_people():
    data = fixture()
    for obs in data[0]['observations']:
        if obs['video_ms'] in (1200, 1400):
            obs['detections'].extend([
                dict(detection_id=f'duplicate-{obs["video_ms"]}-{i}', center_px=[100+i, 100],
                     center_plot=[25+i/4, 25]) for i in (1, 2, 3)])
    out = build(data)
    assert len(out['episodes']) == 1
    assert out['episodes'][0]['member_uids'] == ['p0', 'p1']


def test_frozen_direct_abstention_is_not_reinterpreted_as_a_raw_anchor():
    bundle, raw, direct = fixture()
    for row in direct.values():
        row.update(player_uid=None, reason='same_frame_uid_collision')
    assert not build((bundle, raw, direct))['episodes']


def test_revival_needs_fresh_evidence_and_can_form_a_new_group():
    first = fixture(merge_times=(1200, 1400, 1600), exits=False)
    second = fixture(merge_times=(1200, 1400))
    # Shift a fresh full entry/merge/exit sequence beyond the revival.
    for obs in second[0]['observations']:
        obs['video_ms'] += 4000
        for d in obs['detections']:
            old = d['detection_id']; new = 'revived-'+old; d['detection_id'] = new
            if old in second[1]:
                first[1][new] = dict(second[1][old], native_pixel_sha256=new)
                first[2][new] = second[2][old]
    first[0]['observations'].extend(second[0]['observations'])
    first[0]['states'] = [dict(round_uid='r1', video_ms=t,
        players=[dict(player_uid='p1', life_state=state)]) for t, state in ((1600, 'dead'), (4000, 'alive'))]
    out = build(first)
    assert any(h['player_uid'] == 'p1' and h['video_ms'] == 5200 for h in out['frame_hints'])
    assert not any(h['player_uid'] == 'p1' and 1600 <= h['video_ms'] < 4000 for h in out['frame_hints'])


def test_alternating_one_icon_labels_cannot_bootstrap_a_group():
    data = fixture(exits=False)
    # Preserve strong per-UID raw evidence but remove co-visible, spatially
    # separate boundary witnesses. Every source crop is the same moving icon.
    for obs in data[0]['observations']:
        if obs['video_ms'] < 1200:
            for det in obs['detections']:
                det['center_px'] = [100, 100]
                det['center_plot'] = [25, 25]
    assert not build(data)['episodes']


def test_partial_split_and_remerge_keep_continuous_episode_with_frame_members():
    data = fixture(members=3, merge_times=(1200, 1400, 1600))
    obs = next(o for o in data[0]['observations'] if o['video_ms'] == 1400)
    did = 'partial-split-p2'
    obs['detections'].append(dict(detection_id=did, center_px=[100, 125], center_plot=[25, 31.25]))
    data[1][did] = dict(data[1]['d-1000-2'], native_pixel_sha256=did, video_ms=1400)
    data[2][did] = dict(player_uid='p2')
    out = build(data)
    group = next(g for g in out['episodes'] if g['start_ms'] == 1200 and g['end_ms'] == 1600)
    assert [f['member_uids'] for f in group['frames']] == [
        ['p0', 'p1', 'p2'], ['p0', 'p1'], ['p0', 'p1', 'p2']]


@pytest.mark.parametrize('identified', [True, False])
def test_two_distinct_centers_inside_one_avatar_diameter_are_not_missing_positions(identified):
    data = fixture()
    for obs in data[0]['observations']:
        if obs['video_ms'] not in (1200, 1400):
            continue
        obs['detections'] = []
        for i, x in enumerate((100, 112)):
            did = f'clear-{obs["video_ms"]}-{i}'
            obs['detections'].append(dict(detection_id=did, center_px=[x, 100],
                                         center_plot=[x/4, 25], detector_score=.99))
            if identified:
                data[1][did] = dict(data[1][f'd-1000-{i}'], native_pixel_sha256=did)
                data[2][did] = dict(player_uid=f'p{i}')
    assert not build(data)['episodes']


def test_two_resolved_centers_and_one_hidden_member_preserve_individual_hints():
    data = fixture(members=3)
    for obs in data[0]['observations']:
        if obs['video_ms'] not in (1200, 1400):
            continue
        obs['detections'] = []
        for i, x in enumerate((100, 112)):
            did = f'visible-{obs["video_ms"]}-{i}'
            obs['detections'].append(dict(detection_id=did, center_px=[x, 100], center_plot=[x/4, 25]))
            data[1][did] = dict(data[1][f'd-1000-{i}'], native_pixel_sha256=did)
            data[2][did] = dict(player_uid=f'p{i}')
    out = build(data)
    hints = {h['player_uid']:h for h in out['frame_hints'] if h['video_ms'] == 1200}
    assert hints['p0']['position_status'] == hints['p1']['position_status'] == 'observed'
    assert hints['p0']['position'] == [25, 25] and hints['p1']['position'] == [28, 25]
    assert hints['p2']['position_status'] == 'group_shared'
