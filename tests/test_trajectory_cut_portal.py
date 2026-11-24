import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_displacements as portals


@pytest.mark.parametrize(('cut','exit_changes','flash','expected'), [
    (12,True,False,6), (6,True,False,None), (12,False,False,None), (12,True,True,None),
])
def test_portal_mouth_changes_within_one_shot(monkeypatch,cut,exit_changes,flash,expected):
    rng = np.random.default_rng(440)
    portrait = rng.integers(25,240,(15,15,3),dtype=np.uint8)
    background = rng.integers(35,75,(100,100,3),dtype=np.uint8)
    times = [16.*i for i in range(16)]
    frames = [dict(video_ms=t) for t in times]
    def crops(*args):
        for i,t in enumerate(times):
            im = background.copy()
            if i < 6:
                im[33:48,13:28] = portrait
            elif exit_changes:
                im[33:48,67:82] = portrait
            if flash and i >= 6:
                im = np.minimum(im.astype(int)+90,255).astype(np.uint8)
            yield t,im
    monkeypatch.setattr(portals.appearance,'_crops_at',crops)
    source = dict(media_path='clip',avatar_diameter_px=17,
                  registration=dict(rect=[0,0,100,100],homography=np.eye(3).tolist()))
    step = portals._portal_departure(source,frames,0,15,cut,[20,40],[74,40])
    assert (step[0] if step else None) == expected


def test_camera_cut_needs_independently_named_spatially_separated_players():
    times = [0.,100.,200.,300.]
    def roots(x):
        return [(1,dict(position=[x,5],observation_ids=['pre'])),
                (3,dict(position=[x+.2,5],observation_ids=['post']))]
    named = {uid:roots(x) for uid,x in [('carrier',6),('a',20),('b',20.5),('c',40),('d',75)]}
    named['jump'] = [(1,dict(position=[25,25],observation_ids=['old'])),
                     (3,dict(position=[80,80],observation_ids=['new']))]
    witnesses = portals._continuous_players(named,times,2,'carrier')
    assert [r['player_uid'] for r in witnesses] == ['a','c','d']
