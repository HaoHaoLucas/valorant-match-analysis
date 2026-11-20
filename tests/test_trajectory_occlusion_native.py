import copy
import sys
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from src.vod_enrichment.trajectory_occlusion_native import plan_segments, export_segment
from src.vod_enrichment.trajectory_occlusion_native import decode_native_interval


def obs(t, points=((20, 20), (80, 80)), valid=True):
    return dict(round_uid='r1', video_ms=t, view_valid=valid, roi_px=[0, 0, 100, 100],
                obs_id=f'o{t}', detections=[dict(detection_id=f'd{t}-{i}', center_px=list(p))
                                          for i, p in enumerate(points)])


def timeline(n=13):
    return [dict(round_uid='r1', video_ms=i*1000, view_valid=True, validity=dict(cut=False)) for i in range(n)]


def test_periodic_anchors_and_invalid_tail_leave_full_grid_unsupported_tail():
    grid=timeline(); observations=[obs(i*1000) for i in range(12)]+[obs(12000, valid=False)]
    segments=plan_segments(observations,grid)
    assert [(s['start_index'],s['end_index']) for s in segments]==[(0,5),(5,10),(10,11)]
    assert len(grid)==13


def test_cuts_and_invalid_frames_never_get_crossing_segments():
    grid=timeline(); grid[5]['validity']['cut']=True;grid[9]['view_valid']=False
    segments=plan_segments([obs(i*1000) for i in range(13)],grid)
    assert [(s['start_index'],s['end_index']) for s in segments]==[(0,4),(6,8),(10,12)]


def test_overlap_events_restart_with_one_second_cooldown():
    grid=[dict(round_uid='r1',video_ms=i*200,view_valid=True,validity={}) for i in range(20)]
    observations=[obs(i*200,points=((20,20),(23,23))) for i in range(20)]
    segments=plan_segments(observations,grid)
    assert [s['start_index'] for s in segments]==[0,5,10,15]


def export_fixture():
    forward_anchor=obs(0,points=((20,20),));backward_anchor=obs(1000,points=((25,20),))
    seg=dict(segment_id='seg0',forward_anchor=forward_anchor,backward_anchor=backward_anchor)
    def row(i,q,x):return dict(source_frame_index=i,video_ms=i*1000,native_pts=i,
                               query_ids=[q],xy=[[x,20]],visible=[True])
    records=dict(forward=[row(0,'d0-0',20),row(1,'d0-0',24)],
                 backward=[row(1,'d1000-0',25),row(0,'d1000-0',21)])
    return seg,records,timeline(2),dict(registration=dict(homography=[[1,0,0],[0,1,0],[0,0,1]]))


def test_independent_directions_keep_actual_coordinates_and_no_identity():
    rows=export_segment(*export_fixture())
    assert len({r['candidate_id'] for r in rows})==4
    assert all(r['usable_for_position'] for r in rows)
    assert [r['center_px'][0] for r in rows]==[20,24,25,21]
    assert all('player_uid' not in r and 'candidate_uids' not in r for r in rows)


def test_disagreement_retains_raw_anonymous_geometry_for_groups_only():
    fixture=export_fixture();fixture[1]['backward'][1]['xy']=[[60,20]]
    rows=export_segment(*fixture)
    disagreed=[r for r in rows if r['video_ms']==0]
    assert all(not r['usable_for_position'] and r['usable_for_group_geometry'] for r in disagreed)
    assert {r['center_px'][0] for r in disagreed}=={20,60}


def test_anchor_spatial_failure_rejects_whole_query_and_invalid_frame_rejects_geometry():
    fixture=export_fixture();fixture[1]['forward'][0]['xy']=[[50,20]]
    fixture[2][1]['view_valid']=False
    rows=export_segment(*fixture)
    assert all(not r['usable_for_position'] for r in rows)
    assert not any(r['usable_for_group_geometry'] for r in rows if r['video_ms']==1000)


def test_ambiguous_equal_distance_matches_abstain_without_arbitrary_pairing():
    fixture=export_fixture()
    for row in fixture[1]['backward']:
        row['query_ids'].append('d1000-1');row['xy']=[[24,19],[24,21]];row['visible']=[True,True]
    fixture[0]['backward_anchor']['detections'].append(dict(detection_id='d1000-1',center_px=[24,21]))
    rows=export_segment(*fixture)
    assert not any(r['usable_for_position'] for r in rows if r['provenance']['direction']=='forward')


def _fake_native_video(monkeypatch, timestamps):
    class Frame:
        def __init__(self, pts): self.pts=pts
        def to_ndarray(self, format): return np.zeros((8,8,3),dtype=np.uint8)
    class Container:
        def __init__(self): self.streams=SimpleNamespace(video=[SimpleNamespace(time_base=Fraction(1,1000))])
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def seek(self,*args,**kwargs): pass
        def decode(self,stream): return iter(Frame(t) for t in timestamps)
    monkeypatch.setitem(sys.modules,'av',SimpleNamespace(open=lambda path:Container()))


def test_native_interval_metadata_need_not_equal_first_pts_and_clock_is_unchanged(monkeypatch):
    _fake_native_video(monkeypatch,[80,100,116,132,148])
    frames,times,pts,base,receipt=decode_native_interval('source',99.9,134,[0,0,8,8])
    assert pts==[100,116,132] and times==[100.,116.,132.] and base=='1/1000'
    assert len(frames)==3
    assert receipt['first_native_minus_requested_start_ms']==pytest.approx(.1)
    assert receipt['requested_end_minus_last_native_ms']==2
    assert receipt['preceding_native_video_ms']==80 and receipt['following_native_video_ms']==148
    assert not receipt['source_clock_modified'] and receipt['generated_frames']==0


def test_native_interval_keeps_fractional_source_endpoints_without_inventing_frames(monkeypatch):
    _fake_native_video(monkeypatch,[100,116,132])
    assert decode_native_interval('source',100.00000000001,132.0000000001,[0,0,8,8])[2]==[100,116,132]
    with pytest.raises(RuntimeError,match='No native PTS'):
        decode_native_interval('source',101,115,[0,0,8,8])


@pytest.mark.parametrize('timestamps',[[100,None,132],[100,116,116,132]])
def test_native_interval_rejects_missing_or_duplicate_native_pts(monkeypatch,timestamps):
    _fake_native_video(monkeypatch,timestamps)
    with pytest.raises(RuntimeError):
        decode_native_interval('source',99.9,134,[0,0,8,8])
