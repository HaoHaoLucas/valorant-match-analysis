from copy import deepcopy
import pytest
from src.vod_enrichment.hud_life_expansion import weak_positive_life


def raw():
    return dict(health=dict(value=1,score=.99),health_bar_evidence=dict(active_candidate=True),death_card=False)


def test_low_hp_is_valid_weak_alive_evidence():
    assert weak_positive_life(raw())


@pytest.mark.parametrize('value',[None,0,-1,101,True,1.5])
def test_missing_or_invalid_hp_never_creates_weak_life_label(value):
    r=raw();r['health']['value']=value
    assert not weak_positive_life(r)


@pytest.mark.parametrize('score',[None,True,float('nan'),float('inf'),.94])
def test_unreliable_numeric_score_is_not_training_truth(score):
    r=raw();r['health']['score']=score
    assert not weak_positive_life(r)


def test_conflicting_or_missing_visual_evidence_is_not_weak_alive():
    r=raw();r['death_card']=True
    assert not weak_positive_life(r)
    r=raw();r['health_bar_evidence']={}
    assert not weak_positive_life(r)
