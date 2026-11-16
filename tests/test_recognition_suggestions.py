import numpy as np
from src.vod_enrichment.recognition_suggestions import appearance_feature,check_hint,propose_boundary


def test_boundary_retains_unknown_and_clear_dead_separately():
    rows=[dict(video_ms=0,state='alive'),dict(video_ms=200,state='unknown'),
          dict(video_ms=400,state='dead')]
    result=propose_boundary(rows)
    assert result['transition_candidate_ms']==200
    assert result['transition_candidate_state']=='unknown'
    assert result['first_clear_dead_ms']==400
    assert rows[1]['state']=='unknown'
    assert propose_boundary(rows[1:]) is None


def test_alive_reappearance_prevents_backdating_across_conflict():
    rows=[dict(video_ms=t,state=s) for t,s in [(0,'alive'),(200,'unknown'),(400,'alive'),(600,'dead')]]
    assert propose_boundary(rows)['transition_candidate_ms']==600
    assert propose_boundary(rows[:-1]) is None


def test_unsupported_hint_and_flat_image_cannot_gain_identity_from_single_class_bank():
    rgb=np.zeros((32,32,3),dtype=np.uint8)
    bank=dict(agent='sova',threshold=.5,templates=[dict(vector=appearance_feature(rgb).tolist())])
    assert check_hint(rgb,'sova',bank)['accepted'] is False
    assert check_hint(rgb,'chamber',bank)['agent'] is None
