import numpy as np
from src.vod_enrichment.hud_resource_model import ring_input,refine_ultimate


class Zero:
    def predict(self,image):
        return dict(state='zero_points',version='fixture-model',scores={'zero_points':.8,'positive_points':.2},accepted=False)


def test_fallback_never_overwrites_positive_full_or_missing_visual_evidence():
    frame=np.zeros((40,40,3),np.uint8)
    class Never:
        def predict(self,image):raise AssertionError('Model must not override existing detector')
    for base in [dict(points=3,ready=False,raw={'charges':3,'is_full':False}),
                 dict(points=None,ready=True,raw={'charges':7,'is_full':True}),
                 dict(points=None,ready=None,raw=None),dict(points=None,ready=None,raw={'error':'missing'})]:
        assert refine_ultimate(base,frame,Never())==base
    raw=dict(points=None,ready=None,raw=dict(charges=0,is_full=False))
    out=refine_ultimate(raw,frame,Zero())
    assert out['points']==0 and out['ready'] is False
    assert out['zero_model']['accepted'] is False
    assert raw['points'] is None


def test_nonzero_classification_cannot_invent_a_point_count():
    class Positive:
        def predict(self,image):return dict(state='positive_points',version='fixture')
    out=refine_ultimate(dict(points=None,ready=None,raw=dict(charges=0,is_full=False)),
        np.zeros((40,40,3),np.uint8),Positive())
    assert out['points'] is None and out['ready'] is None


def test_ring_input_masks_icon_and_preserves_native_annulus_pixels():
    image=np.full((46,46,3),50,np.uint8);other=image.copy();other[15:31,15:31]=255
    first=ring_input(image);second=ring_input(other)
    assert np.array_equal(first,second)
    assert np.all(first[23,23]==127)
    assert np.all(first[23,2]==50)
    assert np.array_equal(image,np.full((46,46,3),50,np.uint8))
