import cv2
import numpy as np
from src.vod_enrichment.omen_detector_recall import peak_diagnostics
from src.vod_enrichment.omen_flight import candidates

def fixture(colour, background=0):
    template=np.zeros((27,27),np.float32)
    cv2.circle(template,(13,13),6,1,2)
    image=np.full((64,64,3),background,np.uint8)
    cv2.circle(image,(32,32),6,colour,2)
    return image,template

def test_low_saturation_teal_is_rejected_before_halo_and_diagnostic_is_read_only():
    image,template=fixture((160,180,140))
    before=image.copy()
    result=peak_diagnostics(image,template,'teal',[32,32])
    assert result['rejection_reasons']==['mask_template_below_0.50']
    assert result['counterfactual_raw_score']['lower_s_only']>.95
    assert not candidates(image,template,.50)
    assert np.array_equal(image,before)

def test_strong_red_diagnostic_agrees_with_detector():
    image,template=fixture((0,0,200))
    result=peak_diagnostics(image,template,'red',[32,32])
    assert not result['rejection_reasons']
    assert result['peak']['score']>.95
    assert any(p['colour']=='red' and p['x']==32 and p['y']==32 for p in candidates(image,template,.61))

def test_halo_and_contrast_failures_are_reported_separately_from_template():
    image,template=fixture((0,0,200),background=200)
    result=peak_diagnostics(image,template,'red',[32,32])
    assert result['peak']['score']>.95
    assert set(result['rejection_reasons'])=={'contrast_below_18','halo_dark_below_0.55'}
    assert not candidates(image,template,.50)
