from copy import deepcopy

from src.vod_enrichment.trajectory_stage1_life import offline_rows
from src.vod_enrichment.stage1_acceptance import audit_sampling, life_occupancy
from src.vod_enrichment.trajectory_stage1_adapter import video_bundle
from test_trajectory_stage1_adapter import fixture


def test_card_temporal_state_does_not_survive_layout_loss():
    from src.vod_enrichment.trajectory_stage1_life import CardLife
    card=CardLife.__new__(CardLife)
    old=object()
    card.trackers={'p':old};card.bindings={0:('p',100)};card.torch=None
    card.observe(None,dict(video_ms=200,layout='unverified'),[])
    assert card.trackers=={} and card.bindings=={}


def test_offline_integration_preserves_online_and_confirmation_time():
    rows=[]
    for pts,value in [(0,'unknown'),(200,'unknown'),(400,'dead')]:
        online=dict(value=value,reason='waiting_for_temporal_support' if value=='unknown' else 'confirmed',
                    candidate_start_ms=0,confirmed_at_ms=400 if value=='dead' else None)
        rows.append(dict(video_ms=pts,hud_life=dict(slots=[dict(slot_index=0,player_uid='p',v1_online=online)])))
    original=deepcopy(rows)
    assert offline_rows(rows)==2
    for a,b in zip(rows,original):
        assert a['hud_life']['slots'][0]['v1_online']==b['hud_life']['slots'][0]['v1_online']
    slot=rows[0]['hud_life']['slots'][0]
    assert slot['life_state']=='dead'
    assert slot['temporal_evidence']['evidence_available_at_ms']==400
    assert slot['temporal_evidence']['cold_start_event_time_unknown']


def test_duplicate_hud_identity_cannot_confirm_life():
    inp,e=fixture()
    e['evidence'][0]['hud_life']['slots']*=2
    p=video_bundle(inp,e).states[0].players[0]
    assert p.life_state=='unknown' and p.position is None


def test_sampling_audit_rejects_missing_live_state_and_silent_gap():
    inp,e=fixture()
    bundle=video_bundle(inp,e).model_dump(mode='json')
    assert not audit_sampling({'r':bundle})[0]['errors']  # trailing hole is in ledger
    bundle['states'].pop(0)
    assert 'live_observation_state_mismatch' in audit_sampling({'r':bundle})[0]['errors']
    bundle['observations'][1]['video_ms']=450
    bundle['ledger']=[]
    assert 'unrecorded_decode_gap' in audit_sampling({'r':bundle})[0]['errors']


def test_occupancy_never_counts_unobserved_tail_as_known():
    inp,e=fixture()
    bundle=video_bundle(inp,e).model_dump(mode='json')
    row=life_occupancy({'r':bundle})[0]
    assert sum(row['player_ms'].values())==4*200*10
