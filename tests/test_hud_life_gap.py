from src.vod_enrichment.hud_life_gap import GapTolerantLifeTracker


def dead(found=True):return dict(death_card=found,health={'value':None},health_bar_evidence={'active_candidate':False})
def alive(hp=1):return dict(health={'value':hp},health_bar_evidence={'active_candidate':True})


def test_short_proxy_hole_stays_unknown_and_does_not_add_positive_support():
    t=GapTolerantLifeTracker()
    for pts in (0,200,400):t.observe('p','omen',pts,alive(),True)
    for pts in (500,600):t.observe('p','omen',pts,dead(),True)
    gap=t.observe('p','omen',650,dead(False),True)
    assert gap['value']=='unknown' and gap['observed_positive_support_ms']==100
    assert t.observe('p','omen',700,dead(),True)['value']=='unknown'
    assert t.observe('p','omen',800,dead(),True)['value']=='unknown'
    assert t.observe('p','omen',900,dead(),True)['value']=='unknown'
    out=t.observe('p','omen',1000,dead(),True)
    assert out['value']=='dead' and out['observed_positive_support_ms']==400


def test_long_missing_window_and_positive_hp_reset_death_support():
    for change in ({'health':{'value':1}}, {'special_state_unresolved':True}):
        t=GapTolerantLifeTracker()
        for pts in (0,200,400):t.observe('p','omen',pts,alive(),True)
        for pts in (500,600):t.observe('p','omen',pts,dead(),True)
        raw=dead(False);raw.update(change)
        t.observe('p','omen',650,raw,True)
        assert t.observe('p','omen',700,dead(),True)['value']=='unknown'
        assert t.support['p']['credit_ms']==0
    t=GapTolerantLifeTracker()
    t.observe('p','omen',0,dead(),True);t.observe('p','omen',200,dead(False),True)
    assert t.players['p']['chain'] is None


def test_dense_resampling_cannot_complete_cold_start_in_less_positive_time():
    t=GapTolerantLifeTracker()
    for pts in range(0,1000,50):assert t.observe('p','phoenix',pts,dead(),True)['value']=='unknown'
    assert t.observe('p','phoenix',1000,dead(),True)['value']=='dead'
    assert t.observe('p','phoenix',1000,dead(),True)['value']=='unknown'


def test_boolean_hp_is_not_zero_and_identity_loss_cannot_bridge_support():
    t=GapTolerantLifeTracker();raw=dead();raw['health']['value']=False
    for pts in range(0,1400,100):assert t.observe('p','omen',pts,raw,True)['value']!='dead'
    t=GapTolerantLifeTracker()
    for pts in (0,200,400):t.observe('p','omen',pts,alive(),True)
    t.observe('p','omen',500,dead(),True)
    t.observe('p','omen',600,dead(False),True,identity_ok=False)
    assert t.players['p']['chain'] is None
