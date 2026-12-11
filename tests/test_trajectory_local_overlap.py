"""Exercise the opt-in alternatives without changing a production route."""
from copy import deepcopy

from src.vod_enrichment.trajectory_decisions import Decisions

import pytest

from src.vod_enrichment.trajectory_local_overlap import resolve_local_overlaps


def crossing(*, swapped=True, shared=False, dense=True):
    frames = []
    times = (0, 100, 200, 300, 400) if dense else (0, 200, 400)
    for t in times:
        players = []
        for slot, uid in enumerate(('a', 'b')):
            root = t in (0, 400)
            observed = t % 200 == 0
            identity = slot ^ int(swapped and not root)
            x = 20 + 4*identity
            if t == 200 and shared:
                x = 22
            if not observed:
                x = 21 + 2 * slot if shared else 22 if swapped else x
            p = dict(player_uid=uid, life_state='alive', life_segment_id=uid, position=[x, 20],
                     identity_status='assigned' if root else 'ambiguous', break_before=False,
                     identity_candidates=[uid] if root else ['a', 'b'], life_observed_at_ms=slot)
            if observed:
                source = 'observed' if root else 'group_shared' if shared else 'tracked'
                did = 'shared' if source == 'group_shared' else f'{t}{uid}'
                p.update(position_source=source, method='v2_track_assignment', observation_ids=[did],
                         identity_support_ids=[did])
            else:
                p.update(position_source='interpolated', method='v2_bracket', observation_ids=[],
                         support_ids=[f'{t-100}{uid}', f'{t+100}{uid}'])
            players.append(p)
        frames.append(dict(video_ms=t, view_valid=True, players=players))
    return dict(frames=frames, roster=[dict(player_uid=u, team_uid='red') for u in ('a', 'b')])


def test_pair_alternatives_use_both_anchors_and_rebuild_support():
    routes = crossing()
    original = deepcopy(routes)
    report = resolve_local_overlaps({}, routes)
    assert routes == original
    assert report['windows_evaluated'] == report['windows_accepted'] == 1
    window, = report['windows']
    assert len(window['hypotheses']) == 2
    assert window['hypotheses'][0]['flips'] == [0, 1, 0]
    edits = {(e['video_ms'], e['player_uid']): e['replacement'] for e in report['proposals']}
    assert len(edits) == 6
    assert edits[200, 'a']['position'] == [20, 20]
    assert edits[200, 'b']['position'] == [24, 20]
    assert edits[200, 'a']['observation_ids'] == ['200b']
    assert edits[100, 'a']['support_ids'] == ['0a', '200b']
    assert edits[300, 'b']['support_ids'] == ['200a', '400b']
    assert all(p['identity_status'] == 'ambiguous' and p['life_observed_at_ms'] == int(uid == 'b')
               for (_, uid), p in edits.items())

    outcome = Decisions(routes, None).alternatives({"overlap": report})
    assert outcome["applied_cells"] == 6
    assert routes["frames"][2]["players"][0]["observation_ids"] == ["200b"]
    assert routes["frames"][1]["players"][0]["support_ids"] == ["0a", "200b"]


@pytest.mark.parametrize('guard', ['team', 'assigned', 'dead', 'life', 'cut', 'crowd', 'gap', 'vote',
                                   'bridge', 'surface', 'displacement', 'first', 'shared', 'already_correct'])
def test_safety_guards(guard):
    routes = crossing(swapped=guard != 'already_correct', shared=guard == 'shared')
    frame = routes['frames'][2]
    p = frame['players'][0]
    raw = {}
    if guard == 'team':
        routes['roster'][1]['team_uid'] = 'blue'
    elif guard == 'assigned':
        p['identity_status'] = 'assigned'
    elif guard == 'dead':
        p['life_state'] = 'dead'
    elif guard == 'life':
        p['life_segment_id'] = 'new'
    elif guard == 'cut':
        routes['frames'][1]['validity'] = dict(cut=True)
    elif guard == 'crowd':
        frame['players'].append(dict(p, player_uid='c', identity_status='assigned'))
    elif guard == 'gap':
        routes['frames'][-1]['video_ms'] = 1300
    elif guard == 'vote':
        raw = dict(observations=[dict(video_ms=200, view_valid=True, detections=[
            dict(detection_id='200a', visual_identity_scores={'a': .9, 'b': .01})])])
    elif guard == 'bridge':
        routes['frames'][1]['players'][0]['support_ids'] = ['external']
    elif guard == 'surface':
        routes['solver'] = dict(map_surface=True)
    elif guard == 'displacement':
        p['verified_displacement'] = {'kind': 'portal'}
    elif guard == 'first':
        routes['frames'] = routes['frames'][1:]
    assert not resolve_local_overlaps(raw, routes)['proposals']


def test_no_alternative_through_blocked_surface():
    class Blocked:
        def distance_at(self, position):
            return 4.

    result = resolve_local_overlaps({}, crossing(dense=False), surface=Blocked())
    assert not result['proposals']
    assert result['abstentions']['incompatible_bridge'] == 1


def test_competing_hypotheses_close_margin():
    routes = crossing(dense=False)
    a, b = routes['frames'][1]['players']
    a['position'][0] = 22.1
    b['position'][0] = 21.9
    report = resolve_local_overlaps({}, routes)
    assert report['abstentions']['close_margin'] == 1
    assert not report['proposals']
