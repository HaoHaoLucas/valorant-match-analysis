from pathlib import Path
import numpy as np
from src.vod_enrichment.hud_resource_display import ArmorDisplayPolicy
from src.vod_enrichment.recognition_review import sha

LAYOUT=Path(__file__).resolve().parents[1]/'src/vod_enrichment/hud_americas2026.json'


def test_blank_intact_active_armor_is_zero_with_explicit_semantic_provenance():
    p=ArmorDisplayPolicy(sha(LAYOUT));base=dict(value=None,reason='unreadable')
    out=p.apply(base,np.full((32,40,3),25,np.uint8),phase='active',card_visible=True)
    assert out['value']==0 and out['reading_method']=='blank_armor_display_means_zero'
    assert out['display_policy']['sources'][0]['type']=='user_confirmation'
    assert out['visual_observation']['kind']=='blank_no_numeric_glyph'
    assert base['value'] is None


def test_missing_occluded_wrong_layout_buy_and_numeric_failure_do_not_become_zero():
    p=ArmorDisplayPolicy(sha(LAYOUT));base={'value':None};blank=np.zeros((32,40,3),np.uint8)
    assert p.apply(base,blank,phase='active',card_visible=False)['value'] is None
    assert p.apply(base,blank,phase='unverified',card_visible=True)['value'] is None
    assert p.apply(base,blank,phase='preround',card_visible=True)['value'] is None
    assert p.apply(base,blank[:1],phase='active',card_visible=True)['value'] is None
    bright=blank.copy();bright[10:20,20:25]=255
    assert p.apply(base,bright,phase='active',card_visible=True)['value'] is None
    p.layout_sha256='different'
    assert p.apply(base,blank,phase='active',card_visible=True)['value'] is None


def test_existing_numeric_armor_is_preserved():
    p=ArmorDisplayPolicy(sha(LAYOUT));base=dict(value=25,score=.99)
    assert p.apply(base,np.zeros((32,40,3),np.uint8),phase='active',card_visible=True)==base
