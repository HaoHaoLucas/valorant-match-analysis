from types import SimpleNamespace
import numpy as np
from src.vod_enrichment.trajectory_visual_trials import consensus_positions, eligible, transform


def test_eligibility_preserves_invalid_and_dead_barriers():
    f={'view_valid':True,'players':[{'player_uid':'a','life_state':'dead','position':[1,2]},{'player_uid':'b','life_state':'unknown','position':[1,2]}]}
    assert not eligible(f,'a')
    assert eligible(f,'b')
    assert not eligible(dict(f,view_valid=False),'b')


def test_registration_roundtrip():
    r={'rect':[42,42,415,415],'homography':[[.24,0,-10],[0,.24,-10],[0,0,1]]}
    assert np.allclose(transform(transform([123,222],r),r,inverse=True),[123,222])


def test_consensus_requires_two_visible_agreeing_original_queries():
    q=[SimpleNamespace(player_uid='a'),SimpleNamespace(player_uid='a'),SimpleNamespace(player_uid='b')]
    rows=[SimpleNamespace(xy=[[1,2],[3,2],[1,2]],visible=[True,True,True]),
          SimpleNamespace(xy=[[1,2],[30,2],[1,2]],visible=[True,True,True]),
          SimpleNamespace(xy=[[1,2],[3,2],[1,2]],visible=[True,False,True])]
    assert consensus_positions(rows,q)==[{'a':[2,2]},{},{}]
