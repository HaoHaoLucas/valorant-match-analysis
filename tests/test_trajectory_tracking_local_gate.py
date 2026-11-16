from src.vod_enrichment.trajectory_tracking_local_gate import interval_status


def check(offset, bad=False, visible=True):
    return dict(processing_offset=offset, supported=True, candidate_to_observation_delta_ms=0.,
        points=[dict(query_id='q', model_visible=visible, reasons=['collision'] if bad else []),
                dict(query_id='other', model_visible=True, reasons=[])])


def test_conflict_only_rejects_its_query_adjacent_intervals():
    checks = [check(0), check(240), check(480, bad=True), check(720), check(960)]
    states = [interval_status(a,b,'q')[0] for a,b in zip(checks,checks[1:])]
    assert states == ['development_machine_consistent','rejected_local_machine_conflict',
                      'rejected_local_machine_conflict','development_machine_consistent']
    assert all(interval_status(a,b,'other')[0] == 'development_machine_consistent'
               for a,b in zip(checks,checks[1:]))


def test_unverified_gap_and_visibility_remain_uncertain():
    assert interval_status(check(0),check(241),'q')[0] == 'uncertain_local_machine_support'
    assert interval_status(check(0),check(240, visible=False),'q')[0] == 'uncertain_local_machine_support'
    endpoint = check(240)
    endpoint['candidate_to_observation_delta_ms'] = 133.
    assert interval_status(check(0),endpoint,'q')[0] == 'uncertain_local_machine_support'
