from src.vod_enrichment.hud_life_offline import backfill


def clip(rows):
    return dict(observations=[dict(video_ms=t,slots=[dict(slot_index=0,player_uid=uid,
        results=dict(v1=dict(value=v,reason=reason,**extra)))]) for t,uid,v,reason,extra in rows])


def test_confirmed_candidate_backfills_without_changing_online_history():
    original=clip([(0,'p','unknown','waiting_for_temporal_support',{}),
        (200,'p','unknown','waiting_for_temporal_support',{}),
        (400,'p','dead','confirmed',dict(candidate_start_ms=0,change_interval_ms=None))])
    result,n=backfill(original,'v1')
    assert n==2
    assert original['observations'][0]['slots'][0]['results']['v1']['value']=='unknown'
    x=result['observations'][0]['slots'][0]['offline_results']['v1']
    assert x['value']=='dead' and x['evidence_available_at_ms']==400
    assert x['cold_start_event_time_unknown']


def test_rejected_chain_and_conflict_are_not_backfilled():
    original=clip([(0,'p','unknown','waiting_for_temporal_support',{}),
        (200,'p','unknown','alive_dead_evidence_conflict',{}),
        (400,'p','unknown','waiting_for_temporal_support',{}),
        (800,'p','alive','confirmed',dict(candidate_start_ms=400))])
    result,n=backfill(original,'v1')
    assert n==1
    assert result['observations'][0]['slots'][0]['offline_results']['v1']['value']=='unknown'


def test_changed_identity_cannot_inherit_pending_chain():
    result,n=backfill(clip([(0,'a','unknown','waiting_for_temporal_support',{}),
        (400,'b','dead','confirmed',dict(candidate_start_ms=0))]),'v1')
    assert n==0


def test_unconfirmed_tail_stays_unknown():
    result,n=backfill(clip([(0,'p','unknown','waiting_for_temporal_support',{})]),'v1')
    assert n==0
