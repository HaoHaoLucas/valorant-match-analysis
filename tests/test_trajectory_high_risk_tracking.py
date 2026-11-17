from src.vod_enrichment.trajectory_high_risk_tracking import high_risk


def test_only_finite_prior_and_explicit_conflict_are_extra_targets():
    p=dict(life_state='unknown',position=[1,2],position_source='prior_only',provenance={})
    assert high_risk(p)
    assert not high_risk(dict(p,position=None))
    assert not high_risk(dict(p,life_state='dead'))
    assert not high_risk(dict(p,position_source='interpolated'))
    conflict=dict(p,position_source='interpolated',provenance={'constraint_conflict':True})
    assert high_risk(conflict)
    for source in ('observed','tracked'):
        assert not high_risk(dict(conflict,position_source=source))
