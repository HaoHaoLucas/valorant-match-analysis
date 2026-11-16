"""Native Omen paths: gaps, simultaneous casts and source evidence contracts."""
import copy
import json

import cv2
import numpy as np
import pytest

from src.vod_enrichment import omen_flight as flight
from src.vod_enrichment import omen_smoke as smoke


def trajectory(*, start=1000, speed=100, end=20, colour='red'):
    return [{'video_ms':start+i*100, 'action_ms':start+i*100, 'alignment_error_ms':40,
             'x':30+min(i*speed/10,end), 'y':30, 'colour':colour, 'score':.9,
             'segment_id':'live'} for i in range(10)]


def cast(cid='cast', pid='1', t=800):
    return {'cast_id':cid,'player_id':pid,'ability_id':'dark-cover','agent':'omen',
            'cast_video_ms':t,'cast_action_ms':t,'alignment_error_ms':40}


PALETTE={'status':'calibrated','team_to_colour':{'A':'red','B':'teal'}}


def test_observation_gaps_and_unreadable_frames_never_bridge():
    values=trajectory(end=100)
    rows=[{'video_ms':p['video_ms'],'live':True,'segment_id':'live','candidates':[p]} for p in values]
    for replacement in ({'live':False},{'candidates':[]}):
        copy_rows=copy.deepcopy(rows);copy_rows[4].update(replacement)
        tracks=flight.track(copy_rows,max_gap_ms=250)
        assert len(tracks)==2
        assert tracks[0][-1]['video_ms']==1300
        assert tracks[1][0]['video_ms']==1500


def test_static_icons_and_crossing_markers_do_not_become_motion():
    rows=[{'video_ms':i*100,'candidates':[{'x':30,'y':30,'colour':'red'}]} for i in range(8)]
    assert not flight.track(rows,max_gap_ms=150)
    crossing=[{'video_ms':i*100,'candidates':[
        {'x':20+i*10,'y':20,'colour':'red'}, {'x':100-i*10,'y':20,'colour':'red'}]} for i in range(5)]
    found=flight.track(crossing,max_gap_ms=150,max_speed_px_s=110)
    assert len(found)==2
    assert all(t[-1]['video_ms']==300 for t in found)


def test_stop_requires_stationary_following_frames_and_does_not_make_activation():
    stopped=flight.motion_summary(trajectory())
    assert stopped['arrival'] is not None
    assert stopped['source_is_directly_observed'] is False
    assert 50<stopped['observed_speed_px_s']<110
    moving=flight.motion_summary(trajectory(end=100))
    assert moving['arrival'] is None
    assert 'active_intervals' not in stopped


def test_motion_colour_source_and_time_jointly_resolve_opposing_omens():
    rows=trajectory();summary=flight.motion_summary(rows)
    casts=[cast(),cast('other','2')]
    origins={'cast':{'point_px':[10,30],'team':'A'},'other':{'point_px':[10,30],'team':'B'}}
    association,detail=flight.associate(rows,summary,casts,PALETTE,origins)
    assert association['candidate_cast_ids']==['cast'] and association['status']=='inferred'
    assert detail['player_id']=='1'
    opposite={'status':'calibrated','team_to_colour':{'A':'teal','B':'red'}}
    assert flight.associate(rows,summary,casts,opposite,origins)[1]['player_id']=='2'


def test_same_player_continuous_casts_keep_player_but_not_exact_cast():
    rows=trajectory();summary=flight.motion_summary(rows)
    casts=[cast(),cast('second','1',900)]
    origins={c['cast_id']:{'point_px':[10,30],'team':'A'} for c in casts}
    association,detail=flight.associate(rows,summary,casts,PALETTE,origins)
    assert association['status']=='ambiguous'
    assert association['candidate_cast_ids']==['cast','second']
    assert detail['player_id']=='1' and detail['cast_id'] is None


def test_unknown_colour_or_source_does_not_claim_identity():
    rows=trajectory();summary=flight.motion_summary(rows)
    for palette,origins in [({'status':'unknown'}, {'cast':{'point_px':[10,30],'team':'A'}}), (PALETTE,{})]:
        association,detail=flight.associate(rows,summary,[cast()],palette,origins)
        assert association['status']=='ambiguous' and detail['player_id'] is None


def test_later_unmapped_cast_is_excluded_but_old_unknown_remains_ambiguous():
    rows=trajectory();summary=flight.motion_summary(rows)
    later={**cast('later','2',5000),'cast_video_ms':None,'alignment_error_ms':None}
    origins={'cast':{'point_px':[10,30],'team':'A'}, 'later':{'point_px':[10,30],'team':'A'}}
    a,_=flight.associate(rows,summary,[cast(),later],PALETTE,origins)
    assert a['candidate_cast_ids']==['cast']
    older={**later,'cast_action_ms':0}
    a,d=flight.associate(rows,summary,[cast(),older],PALETTE,origins)
    assert a['status']=='ambiguous' and d['player_id'] is None


def test_rib_source_not_copied_into_observed_path_and_no_fixed_delay():
    rows=trajectory(start=1500,end=100);summary=flight.motion_summary(rows)
    before=copy.deepcopy(rows)
    a,d=flight.associate(rows,summary,[cast(t=1000)],PALETTE,{'cast':{'point_px':[-20,30],'team':'A'}})
    assert a['status']=='inferred'
    assert d['candidates'][0]['inferred_departure_video_ms']==pytest.approx(1000)
    assert rows==before


def test_native_disc_can_cross_map_line_but_rejects_marker_portrait_and_plain_line():
    roi=np.full((100,100,3),140,np.uint8)
    cv2.circle(roi,(50,50),12,(70,70,70),-1)
    cv2.line(roi,(50,30),(50,70),(155,155,155),1)
    result=smoke.fit_disc(roi,[50,50])
    assert result is not None
    assert np.linalg.norm(np.array(result['center_px'])-[50,50])<=2
    assert result['radius_px']==pytest.approx(12,abs=1.5)
    marker=roi.copy();cv2.circle(marker,(50,50),7,(0,0,210),4)
    assert smoke.fit_disc(marker,[50,50]) is None
    portrait=roi.copy();cv2.rectangle(portrait,(43,43),(57,57),(240,240,240),-1)
    assert smoke.fit_disc(portrait,[50,50]) is None
    line=np.full_like(roi,140);cv2.line(line,(20,50),(80,50),(40,40,40),3)
    assert smoke.fit_disc(line,[50,50]) is None


def test_disc_runs_retain_unknown_gaps():
    rows=[{'video_ms':i*200,'live':True,'segment_id':0,'disc':{'radius_px':12}} for i in range(9)]
    rows[4]['disc']=None
    assert [[r['video_ms'] for r in run] for run in smoke.observed_runs(rows)]==[
        [0,200,400,600],[1000,1200,1400,1600]]


def test_holdout_never_enters_unfrozen_detector():
    with pytest.raises(ValueError,match='holdout'):
        flight.process_round('272-m1',1)
    with pytest.raises(ValueError,match='holdout'):
        smoke.process_round('272-m1',1)


def test_fast_continuous_native_motion_is_not_rejected_by_200_px_s_cutoff():
    rows = trajectory(speed=230, end=300)
    summary = flight.motion_summary(rows)
    assert summary['observed_speed_px_s'] > 200
    a, detail = flight.associate(rows, summary, [cast(t=900)], PALETTE,
                                {'cast': {'point_px': [7, 30], 'team': 'A'}})
    assert a['status'] == 'inferred' and detail['cast_id'] == 'cast'


def test_straight_teleport_and_nonmonotonic_pts_do_not_prove_a_cast():
    for kind in ('teleport', 'pts'):
        rows = trajectory(end=300)
        if kind == 'teleport':
            for row in rows[4:]: row['x'] += 90
        else: rows[4]['video_ms'] = rows[3]['video_ms']
        summary = flight.motion_summary(rows)
        a, detail = flight.associate(rows, summary, [cast()], PALETTE,
                                    {'cast': {'point_px': [10, 30], 'team': 'A'}})
        assert a['status'] != 'inferred' and detail['cast_id'] is None
