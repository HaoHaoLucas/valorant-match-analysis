import cv2
import numpy as np
import pytest
from src.vod_enrichment import omen_flight, omen_ring_shape as shape
from test_omen_detector_low_saturation import ring

CONFIG = dict(min_ring_fraction=.6, min_hollow_contrast=45)


def test_hollow_ring_survives_and_has_no_owner_or_time():
    image,template=ring()
    hits=shape.candidates(image,template,.5,**CONFIG)
    assert len(hits)==1 and hits[0]['shape']['hollow_contrast']>=45
    assert 'cast_id' not in hits[0] and 'confidence' not in hits[0]


@pytest.mark.parametrize('kind',['filled','spiral','portrait'])
def test_centre_texture_is_not_a_hollow_smoke_ring(kind):
    image,template=ring()
    colour=(180,180,148)
    if kind=='filled':cv2.circle(image,(40,40),6,colour,-1)
    elif kind=='spiral':
        cv2.line(image,(38,38),(42,42),colour,2)
        cv2.circle(image,(40,40),2,colour,-1)
    else:cv2.rectangle(image,(36,36),(44,44),(180,150,150),-1)
    assert not shape.candidates(image,template,.5,**CONFIG)


def test_original_red_and_teal_candidates_are_never_filtered():
    for colour in [(0,200,200),(90,180,200)]:
        image,template=ring(colour)
        old=omen_flight.candidates(image,template,.5)
        assert shape.candidates(image,template,.5,**CONFIG)==old


def test_clipped_feature_window_rejected_without_padding():
    image,_=ring(centre=(2,40))
    assert shape.features(image,{'x':2,'y':40}) is None
    assert not shape.accepted(None,**CONFIG)


def test_small_ring_occlusion_can_survive_without_fabricating_pixels():
    image,template=ring();image[32:37,32:37]=190;before=image.copy()
    assert shape.candidates(image,template,.5,**CONFIG)
    assert np.array_equal(image,before)


def test_completed_validation_refuses_overwrite(tmp_path, monkeypatch):
    from src.vod_enrichment import omen_shape_validate as validation
    out=tmp_path/'validation';out.mkdir()
    p=out/'results.json';p.write_text('{"passed": false}')
    monkeypatch.setattr(validation,'ROOT',tmp_path)
    with pytest.raises(ValueError, match='already evaluated'):
        validation.evaluate()
    assert p.read_text()=='{"passed": false}'


def test_frozen_development_refuses_retuning(tmp_path, monkeypatch):
    from src.vod_enrichment import omen_shape_benchmark as benchmark
    p=tmp_path/'parameter-freeze.json';p.write_text('{}')
    monkeypatch.setattr(benchmark,'ROOT',tmp_path)
    with pytest.raises(ValueError, match='already frozen'):
        benchmark.develop()
    assert p.read_text()=='{}'
