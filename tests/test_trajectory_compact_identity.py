"""Real-pixel preprocessing and temporal abstention gates for compact trajectories."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from src.vod_enrichment.agent_identity_bundle_loader import compact_square_rgb128_v1, pixel_sha256
from src.vod_enrichment.trajectory_compact_identity import (
    CompactIdentity, native_square_crop, bind_frame_identity, aggregate_tracklet_identity,
)

ROSTER = [dict(player_uid='veto-A',agent='veto',team_uid='A'),
          dict(player_uid='sage-B',agent='sage',team_uid='B')]
POLICY = dict(time_bin_ms=200)


def classified(agent='veto',digest='hash',**extra):
    probs = {a:(.98 if a==agent else .01) for a in ('veto','sage','non_player')}
    return dict(identity_probabilities=probs,readability_probability=.99,native_pixel_sha256=digest,**extra)


def track(ids=('a','b','c'),times=(0,200,400),tid='t',**extra):
    return dict(tracklet_id=tid,samples=[dict(detection_id=did,video_ms=pts) for did,pts in zip(ids,times)],**extra)


def aggregate(rows,tracks=None,roster=ROSTER):
    return aggregate_tracklet_identity(tracks or [track()],rows,roster,policy=POLICY)


@pytest.mark.parametrize('spelling', ['kay/o', 'KAY/O', 'kayo'])
def test_kayo_model_class_binds_to_display_spelling_without_changing_roster(spelling):
    roster = [dict(player_uid='a', agent=spelling, team_uid='A')]
    scores = dict(identity_probabilities={'kayo': .99, 'unknown': .01}, readability_probability=.99)
    result = bind_frame_identity(scores, roster)
    assert result['player_uid'] == 'a' and result['candidate_agent'] == 'kayo'
    assert result['unsupported_roster_agents'] == []
    assert roster[0]['agent'] == spelling
    assert bind_frame_identity(dict(scores, readability_probability=.1), roster)['player_uid'] is None


def test_kayo_spelling_does_not_disambiguate_mirrored_players():
    roster = [dict(player_uid='a', agent='KAY/O', team_uid='A'), dict(player_uid='b', agent='kayo', team_uid='B')]
    scores = dict(identity_probabilities={'kayo': .99, 'unknown': .01}, readability_probability=.99)
    assert bind_frame_identity(scores, roster)['reason'] == 'mirror_agent_without_independent_team_binding'
    bound = bind_frame_identity(dict(scores, team_uid='A', team_binding_independent=True,
                                     team_binding_evidence_ids=['hud:A']), roster)
    assert bound['player_uid'] == 'a'


def test_native_measured_crop_preserves_source_pixels_and_reports_padding():
    frame=np.arange(40*40*3,dtype=np.uint8).reshape(40,40,3)
    crop,meta=native_square_crop(frame,[20,20],avatar_diameter_px=18,margin=1.1,measurement_id='rim18')
    assert crop.shape==(20,20,3)
    np.testing.assert_array_equal(crop,frame[10:30,10:30])
    assert meta['resampling']=='none' and meta['padding_ltrb']==[0,0,0,0]
    assert meta['source_box_xyxy']==[10,10,30,30] and meta['geometry_eligible']
    crop,meta=native_square_crop(frame,[2,3],avatar_diameter_px=18,margin=1.1,measurement_id='rim18')
    assert meta['padding_ltrb']==[8,7,0,0] and not meta['geometry_eligible']
    np.testing.assert_array_equal(crop[7:,8:],frame[:13,:12])
    assert np.all(crop[:7]==127)
    with pytest.raises(ValueError,match='margin'):
        native_square_crop(frame,[20,20],avatar_diameter_px=18,margin=.9,measurement_id='rim18')


def test_adapter_uses_exact_rgb128_once_and_preserves_raw_all_class_scores(monkeypatch):
    import src.vod_enrichment.agent_identity_bundle_train as training
    captured=[]
    class Model:
        def __call__(self,images):
            captured.append(images.clone())
            return dict(identity_logits=torch.tensor([[3.,1.,-2.]]*len(images)),
                        readability_logits=torch.tensor([2.]*len(images)))
    def load(checkpoint,**kwargs):
        assert kwargs==dict(expected_sha256='a'*64,device='cpu')
        return SimpleNamespace(classes=['veto','sage','non_player'],metadata={'test':True},model=Model())
    monkeypatch.setattr(training,'load_package',load)
    adapter=CompactIdentity('pinned.pt','a'*64)
    native=np.zeros((20,20,3),dtype=np.uint8)
    native[:,:,0]=11;native[:,:,1]=55;native[:,:,2]=201;native[::2,::2,1]=123
    rgb=Image.fromarray(native[:,:,::-1].copy())
    expected=np.asarray(compact_square_rgb128_v1(rgb)).transpose(2,0,1).copy()/255
    result=adapter.predict_batch([native,native])[0]
    np.testing.assert_allclose(captured[0][0].numpy(),expected,rtol=1e-7)
    assert result['native_pixel_sha256']==pixel_sha256(rgb)
    assert result['identity_logits']==dict(veto=3.,sage=1.,non_player=-2.)
    assert set(result['identity_probabilities'])=={'veto','sage','non_player'}
    assert result['candidate_agent']=='veto' and result['human_confirmed'] is False and not result['calibrated']
    assert adapter.predict_batch([])==[]
    with pytest.raises(ValueError,match='SHA256'):
        CompactIdentity('pinned.pt',None)
    with pytest.raises(ValueError,match='square'):
        adapter.predict_batch([native[:10]])


def test_later_clear_evidence_propagates_back_without_requiring_raw_uid():
    result=aggregate({'b':classified(digest='b'),'c':classified(digest='c')})
    bound=result['bindings'][0]
    assert bound['player_uid']=='veto-A' and bound['identity_status']=='candidate'
    assert bound['evidence_ids']==['b','c'] and bound['evidence_time_range_ms']==[200,400]
    assert bound['track_time_range_ms']==[0,400] and bound['backward_propagated_count']==1
    assert result['detection_bindings']['a']['player_uid']=='veto-A'
    assert not bound['human_confirmed'] and not bound['calibrated'] and not bound['active_enabled']


def test_strong_conflict_blocks_whole_track_even_when_majority_and_same_bin():
    rows={'a':classified(digest='a'),'b':classified(digest='b'),'c':classified('sage',digest='c')}
    result=aggregate(rows)
    assert result['bindings'][0]['reason']=='strong_identity_conflict'
    assert all(v['player_uid'] is None for v in result['detection_bindings'].values())
    t=track(times=(0,200,210))
    assert aggregate(rows,[t])['bindings'][0]['reason']=='strong_identity_conflict'


@pytest.mark.parametrize('overrides',[
    dict(readability_probability=.1),dict(geometry_eligible=False),dict(view_valid=False),
    dict(identity_probabilities={'non_player':.99,'veto':.01}),
    dict(identity_probabilities={'unknown':.99,'veto':.01}),
])
def test_unknown_nonplayer_unreadable_geometry_masks(overrides):
    raw=classified();raw.update(overrides)
    assert bind_frame_identity(raw,ROSTER)['player_uid'] is None


def test_unsupported_roster_agent_and_candidate_uid_are_not_invented():
    roster=ROSTER+[dict(player_uid='new-agent',agent='miks',team_uid='B')]
    result=bind_frame_identity(classified(),roster)
    assert result['unsupported_roster_agents']==['miks'] and result['player_uid']=='veto-A'
    assert bind_frame_identity(classified(candidate_uid='new-agent'),roster)['reason']=='candidate_uid_roster_mismatch'
    unrelated=[dict(player_uid='new-agent',agent='miks',team_uid='B')]
    assert bind_frame_identity(classified(),unrelated)['player_uid'] is None


def test_mirror_requires_independent_team_evidence_not_claimed_uid():
    mirror=ROSTER+[dict(player_uid='veto-B',agent='veto',team_uid='B')]
    raw=classified(candidate_uid='veto-A')
    assert bind_frame_identity(raw,mirror)['reason']=='mirror_agent_without_independent_team_binding'
    raw.update(team_uid='A',team_binding_independent=True,team_binding_evidence_ids=['named-hud-A'])
    assert bind_frame_identity(raw,mirror)['player_uid']=='veto-A'
    # Later independently team-bound observations can explain earlier ambiguous agent evidence.
    rows={'a':classified(digest='a'),'b':dict(raw,native_pixel_sha256='b'),'c':dict(raw,native_pixel_sha256='c')}
    assert aggregate(rows,roster=mirror)['detection_bindings']['a']['player_uid']=='veto-A'


def test_unique_agent_also_rejects_contradictory_independent_team():
    raw=classified(team_uid='B',team_binding_independent=True,team_binding_evidence_ids=['hud-B'])
    assert bind_frame_identity(raw,ROSTER)['reason']=='independent_team_roster_conflict'


def test_mirror_team_conflict_never_uses_majority():
    mirror=ROSTER+[dict(player_uid='veto-B',agent='veto',team_uid='B')]
    rows={did:classified(digest=did,team_uid=team,team_binding_independent=True,team_binding_evidence_ids=['hud-'+team])
          for did,team in [('a','A'),('b','A'),('c','B')]}
    assert aggregate(rows,roster=mirror)['bindings'][0]['reason']=='strong_identity_conflict'


@pytest.mark.parametrize('rows,times',[
    ({d:classified(digest='same') for d in ('a','b','c')},(0,200,400)),
    ({d:classified(digest=d) for d in ('a','b','c')},(0,10,20)),
    ({d:classified(digest=d,source_frame_sha256='same-frame') for d in ('a','b','c')},(0,200,400)),
])
def test_duplicate_crops_frames_or_one_time_bin_never_inflate_support(rows,times):
    result=aggregate(rows,[track(times=times)])
    assert result['bindings'][0]['reason']=='insufficient_distinct_temporal_support'
    assert result['bindings'][0]['player_uid'] is None


def test_simultaneous_tracks_cannot_claim_same_uid_but_different_assets_can():
    tracks=[track(('a','b'),(0,200),'first'),track(('c','d'),(0,200),'second')]
    rows={did:classified(digest=did) for did in ('a','b','c','d')}
    assert all(b['reason']=='overlapping_track_uid_conflict' for b in aggregate(rows,tracks)['bindings'])
    tracks[0]['asset_id']='clip1';tracks[1]['asset_id']='clip2'
    assert all(b['player_uid']=='veto-A' for b in aggregate(rows,tracks)['bindings'])
