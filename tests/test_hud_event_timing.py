from src.vod_enrichment.hud_life_state import VisualLifeTracker


def test_confirmation_wait_does_not_shift_death_boundary():
    tracker=VisualLifeTracker(allow_rule_proxy=True)
    alive=dict(health=dict(value=100),health_bar_evidence=dict(active_candidate=True))
    dead=dict(health=dict(value=None),health_bar_evidence=dict(active_candidate=False),death_card=True)
    for t in (0,200,400):tracker.observe('p',None,t,alive,True)
    for t in (600,800):assert tracker.observe('p',None,t,dead,True)['value']=='unknown'
    result=tracker.observe('p',None,1000,dead,True)
    assert result['value']=='dead'
    assert result['candidate_start_ms']==600
    assert result['confirmed_at_ms']==1000
    assert result['change_interval_ms']==[400,600]


def test_cold_dead_confirmation_does_not_invent_death_event_time():
    tracker=VisualLifeTracker(allow_rule_proxy=True)
    dead=dict(health=dict(value=None),health_bar_evidence=dict(active_candidate=False),death_card=True)
    for t in (0,200,400,600,800):assert tracker.observe('p',None,t,dead,True)['value']=='unknown'
    result=tracker.observe('p',None,1000,dead,True)
    assert result['value']=='dead'
    assert result['confirmed_at_ms']==1000
    assert result['change_interval_ms'] is None
