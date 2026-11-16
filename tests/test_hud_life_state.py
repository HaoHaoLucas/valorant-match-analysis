import pytest
from src.vod_enrichment.hud_full_state import LifeTracker


def evidence(state, **extra):
    return dict(card_visual=dict(state=state, accepted=True, calibration_id='frozen-1'), **extra)


def test_cold_dead_start_requires_full_second_without_kill_and_has_segment():
    t = LifeTracker(policy='visual')
    raw = evidence('dead_visible')
    for pts in (0, 200, 400, 600, 800):
        assert t.observe('p', 'phoenix', pts, raw, True)['value'] == 'unknown'
    result = t.observe('p', 'phoenix', 1000, raw, True)
    assert result['value'] == 'dead'
    assert result['life_segment_id'] == 'p:life:1'
    assert result['change_interval_ms'] is None


def test_low_hp_conflict_and_unreadable_do_not_reuse_history():
    t = LifeTracker(policy='visual')
    for pts in (0, 200, 400):
        result = t.observe('p', 'omen', pts, dict(health={'value': 1}, health_bar_evidence={'active_candidate': True}), True)
    assert result['value'] == 'alive'
    result = t.observe('p', 'omen', 600, evidence('dead_visible', health={'value': 1}), True)
    assert result['internal_state'] == 'conflict'
    assert t.observe('p', 'omen', 800, {}, True)['value'] == 'unknown'


def test_event_boundary_confirmation_and_recovery_are_separate():
    t = LifeTracker(policy='visual')
    for pts in (0, 200, 400):
        t.observe('p', 'omen', pts, evidence('alive_visible'), True)
    for pts in (600, 800, 1000):
        result = t.observe('p', 'omen', pts, evidence('dead_visible'), True)
    assert result['change_interval_ms'] == [400, 600]
    assert result['confirmed_at_ms'] == 1000
    for pts in (1200, 1400, 1600):
        result = t.observe('p', 'omen', pts, evidence('alive_visible'), True)
    assert result['life_segment_id'] == 'p:life:2'
    assert result['transition'] == 'return_to_alive_unclassified'


def test_duplicate_out_of_order_and_gaps_cannot_create_support():
    t = LifeTracker(policy='visual')
    for pts in (0, 0, 0, 200, 100, 2000, 2200):
        assert t.observe('p', 'omen', pts, evidence('dead_visible'), True)['value'] == 'unknown'
    assert t.observe('p', 'omen', 2400, evidence('dead_visible'), True)['value'] == 'unknown'


def test_legacy_proxy_and_uncalibrated_visual_never_enable_cold_start():
    for raw in ({'death_card': True}, {'card_visual': {'state': 'dead_visible', 'accepted': True}}):
        t = LifeTracker(policy='visual')
        for pts in range(0, 2000, 200):
            assert t.observe('p', 'omen', pts, raw, True, kill_evidence=True)['value'] == 'unknown'


def test_special_state_only_blocks_its_window():
    t = LifeTracker(policy='visual')
    assert t.observe('p', 'phoenix', 0, evidence('dead_visible', special_state_unresolved=True), True)['value'] == 'unknown'
    for pts in range(200, 1400, 200):
        result = t.observe('p', 'phoenix', pts, evidence('dead_visible'), True)
    assert result['value'] == 'dead'


def test_opt_in_rule_candidate_cold_start_is_marked_uncalibrated():
    tracker = LifeTracker(policy='rule_candidate')
    raw = dict(death_card=True,health={'value':None},health_bar_evidence={'active_candidate':False})
    for pts in (0,200,400,600,800):
        assert tracker.observe('p','phoenix',pts,raw,True)['value']=='unknown'
    result=tracker.observe('p','phoenix',1000,raw,True)
    assert result['value']=='dead'
    assert result['experimental_rule_proxy'] is True
    assert result['reason']=='uncalibrated_death_proxy_rule_candidate'
    assert result['confirmed_at_ms']==1000


@pytest.mark.parametrize('extra',[{'health':{'value':1}},
    {'health_bar_evidence':{'active_candidate':True}}, {'special_state_unresolved':True}])
def test_rule_proxy_cannot_override_positive_health_bar_or_special_window(extra):
    tracker=LifeTracker(policy='rule_candidate')
    raw=dict(death_card=True,health={'value':None},health_bar_evidence={'active_candidate':False})
    raw.update(extra)
    for pts in range(0,1400,200):
        assert tracker.observe('p','phoenix',pts,raw,True)['value']!='dead'
