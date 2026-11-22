import copy

import cv2
import numpy as np

from src.vod_enrichment import trajectory_route_spike as spike


def test_missing_card_template_skips_carrier_refinement():
    roster = [dict(player_uid=str(i)) for i in range(10)]
    source = dict(roster=roster, name_templates=[{}]*9+[None], avatar_diameter_px=20,
                  registration=dict(rect=[0,0,200,200],homography=np.eye(3).tolist()))
    assert spike._measure(dict(roster=roster),source,[]) == []


def test_minimap_symbol_rejects_plain_yellow_and_two_equal_glyphs():
    roi = np.zeros((100, 100, 3), np.uint8)
    cv2.circle(roi, (80, 30), 8, (0, 255, 255), -1)
    assert spike._minimap_glyph(roi, 18) is None
    icon = spike._glyph(16)
    h, w = icon.shape
    roi[25:25+h, 15:15+w, 1:] = icon[:, :, None]
    xy, score = spike._minimap_glyph(roi, 18)
    assert np.linalg.norm(np.subtract(xy, (15+w/2, 25+h/2))) < 2 and score > .6
    roi[65:65+h, 55:55+w, 1:] = icon[:, :, None]
    assert spike._minimap_glyph(roi, 18) is None


def test_only_calibrated_continuous_glyphs_can_replace_estimates(monkeypatch):
    times = list(range(0, 3100, 100))
    state = dict(player_uid='p', life_state='alive', identity_status='ambiguous', position=[90., 90.],
                 position_source='prior_only', observation_ids=[])
    frames = [dict(video_ms=t, view_valid=True, players=[copy.deepcopy(state)]) for t in times]
    measured = [dict(t=t, uid='p', xy=[20+t*.001, 30], score=.8, hud_score=.9,
                     life_segment=1, delta=[.35, -.42]) for t in times if t % 200 == 0]
    monkeypatch.setattr(spike, '_measure', lambda *_: measured)
    frames[5]['players'][0].update(position_source='observed', observation_ids=['direct'])
    frames[7]['players'][0]['provenance'] = {'human_confirmed': True}
    frames[10]['view_valid'] = False
    frames[20]['players'][0]['life_state'] = 'dead'
    source = dict(avatar_diameter_px=10, registration=dict(rect=[0,0,100,100], homography=np.eye(3)))
    route = dict(frames=frames)
    report = spike.apply(route, {}, source, [], None)
    assert report['spans'] and np.allclose(report['offset_in_diameters'], [.35, -.42])
    assert frames[2]['players'][0]['position_source'] == 'tracked'
    assert frames[3]['players'][0]['position_source'] == 'interpolated'
    assert [s['video_ms'] for s in frames[3]['players'][0]['support']] == [200, 400]
    assert frames[5]['players'][0]['observation_ids'] == ['direct']
    for i in (7, 10, 20):
        assert frames[i]['players'][0]['position'] == [90., 90.]


def test_offset_requires_agreeing_direct_controls_over_time():
    rows = [dict(t=i*500, delta=[.4, -.4]) for i in range(5)]
    assert np.allclose(spike._offset(rows), [.4, -.4])
    assert spike._offset(rows[:-1]) is None
    assert spike._offset([dict(r, t=r['t']/3) for r in rows]) is None
    rows[0]['delta'] = rows[1]['delta'] = [-.7, .7]
    assert spike._offset(rows) is None


def test_hidden_glyph_requires_continuously_verified_holder_and_two_established_tracks(monkeypatch):
    times = list(range(0, 4300, 100))
    source = dict(avatar_diameter_px=10, registration=dict(rect=[0,0,100,100], homography=np.eye(3)))
    measured = [dict(t=t, uid='p', xy=[20+t*.002, 30], score=.8, hud_score=.9,
                     life_segment=1, delta=[.35, -.42]) for t in times
                if t % 200 == 0 and not 1600 < t < 2600]

    def recover(cards, cut=False, readings=None):
        def measure(bundle, cfg, observations, witnessed):
            witnessed.update(cards)
            return measured if readings is None else readings
        monkeypatch.setattr(spike, '_measure', measure)
        state = dict(player_uid='p', life_state='alive', identity_status='ambiguous',
                     position=[90., 90.], position_source='prior_only', observation_ids=[])
        frames = [dict(video_ms=t, view_valid=not (cut and t == 2100),
                       players=[copy.deepcopy(state)]) for t in times]
        spike.apply(dict(frames=frames), {}, source, [], None)
        return frames[21]['players'][0]

    cards = {t: ('p', 1) for t in times if t % 200 == 0}
    fixed = recover(cards)
    assert fixed['position_source'] == 'interpolated'
    assert np.allclose(fixed['position'], [27.7, 25.8])
    assert [s['video_ms'] for s in fixed['support']] == [1600, 2600]
    assert recover(cards | {2000: ('q', 1)})['position_source'] == 'prior_only'
    assert recover({t:v for t,v in cards.items() if t != 2000})['position_source'] == 'prior_only'
    assert recover(cards, cut=True)['position_source'] == 'prior_only'
    assert recover(cards, readings=measured[:-7])['position_source'] == 'prior_only'

def test_isolated_carrier_conflict_requires_timed_glyph_and_teammate():
    uid = 'carrier'
    times = [100, 117, 134]
    carrier = dict(player_uid=uid, life_state='alive', life_segment_id='life',
                   position_source='interpolated', method='named_carrier_minimap_marker',
                   position=[10, 10], uncertainty=dict(radius_percent=1.5),
                   support=[dict(video_ms=t, source='named_carrier_spike') for t in (0, 200)])
    disputed = dict(player_uid=uid, life_state='alive', life_segment_id='life',
                    position_source='observed', position=[35, 25], observation_ids=['portrait'])
    peer = dict(player_uid='peer', life_state='alive', position_source='tracked', position=[35.1, 25])
    def apply(states, clock=times, peers=('peer',)):
        return spike._isolated_teammate_conflicts(states, clock, uid, peers, clock[0], clock[-1])
    frames = [dict(video_ms=t, view_valid=True, players=[copy.deepcopy(p), copy.deepcopy(peer)])
              for t, p in zip(times, (carrier, disputed, carrier))]
    corrected = copy.deepcopy(frames)
    assert apply(corrected) == 1
    state = corrected[1]['players'][0]
    assert state['position'] == [10, 10] and state['position_source'] == 'interpolated'
    assert state['observation_ids'] == [] and state['support'] == carrier['support']
    assert corrected[1]['players'][1] == peer
    for overrides in ({'provenance': {'human_confirmed': True}}, {'life_state': 'dead'},
                      {'verified_displacement': {'ability': 'teleport'}}, {'life_segment_id': 'other'}):
        protected = copy.deepcopy(frames)
        protected[1]['players'][0].update(overrides)
        assert apply(protected) == 0
    assert apply(copy.deepcopy(frames), peers=()) == 0
    assert apply(copy.deepcopy(frames), clock=[100, 150, 200]) == 0
    frames[1]['view_valid'] = False
    assert apply(frames) == 0
