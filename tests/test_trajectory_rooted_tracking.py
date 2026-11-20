from types import SimpleNamespace
from src.vod_enrichment.trajectory_rooted_tracking import shortest_pair,consistent_samples,verifiable_endpoint


def seed(t,name):
    return dict(video_ms=t,evidence_id=name,crop_sha256=name,position=[10,10],center_px=[10,10],epoch=('r','u',0))


def test_shortest_raw_pair_does_not_expand_to_whole_scope():
    rows=[seed(0,'a'),seed(500,'b'),seed(10000,'c'),seed(10300,'d'),seed(100000,'e')]
    pair=shortest_pair(rows,11000,12000)
    assert [s['evidence_id'] for s in pair]==['c','d']


def test_root_return_and_four_path_visibility_required():
    roots=[seed(0,'a'),seed(1,'b')]
    good=SimpleNamespace(xy=[[10,10],[10,10]],visible=[True,True])
    points,passed=consistent_samples([good,good],[good,good],roots,[0,1],0)
    assert all(passed) and points==[[10,10],[10,10]]
    bad=SimpleNamespace(xy=[[30,10],[10,10]],visible=[True,True])
    points,passed=consistent_samples([good,good],[bad,good],roots,[0,1],0)
    assert not all(passed) and points==[None,None]
    invisible=SimpleNamespace(xy=[[10,10],[10,10]],visible=[True,False])
    points,_=consistent_samples([good,invisible],[good,good],roots,[0,1],0)
    assert points[1] is None


def test_occluded_farthest_target_does_not_erase_verifiable_nearer_target():
    good=SimpleNamespace(xy=[[10,10],[11,10]],visible=[True,True])
    hidden=SimpleNamespace(xy=[[10,10],[11,10]],visible=[False,True])
    task=dict(round_uid='r',player_uid='u',native_pts=[0,100,200],null_pts=[0,100],roots=[seed(200,'a'),seed(500,'b')])
    assert verifiable_endpoint(task,[hidden,good,good],{})==1
    assert verifiable_endpoint(task,[hidden,hidden,good],{}) is None
    conflicting={('r','other'):[dict(video_ms=100,center_px=[10,10])]}
    assert verifiable_endpoint(task,[hidden,good,good],conflicting) is None
