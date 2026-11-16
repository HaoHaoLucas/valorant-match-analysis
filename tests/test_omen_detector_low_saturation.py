import copy

import cv2
import numpy as np
import pytest

from src.vod_enrichment import omen_flight as flight
from src.vod_enrichment.omen_detector_acceptance import score_frame, select_parameter


def ring(hsv=(90,45,180), centre=(40,40)):
    template=np.zeros((27,27),np.float32)
    cv2.circle(template,(13,13),6,1,2)
    image=np.zeros((80,80,3),np.uint8)
    colour=tuple(int(x) for x in cv2.cvtColor(np.uint8([[hsv]]),cv2.COLOR_HSV2BGR)[0,0])
    cv2.circle(image,centre,6,colour,2)
    return image,template


@pytest.mark.parametrize('saturation',[30,40])
def test_low_saturation_real_candidates_are_detected_without_mutating_input(saturation):
    image,template=ring();before=image.copy()
    assert not flight.candidates(image,template,.5,teal_saturation_min=None)
    hits=flight.candidates(image,template,.5,teal_saturation_min=saturation)
    assert len(hits)==1
    assert [hits[0]['x'],hits[0]['y']]==[40,40]
    assert hits[0]['detector_branch']=='low_saturation'
    assert hits[0]['halo_dark']==1
    assert np.array_equal(before,image)


def test_original_teal_wins_duplicate_even_when_extra_has_a_score():
    image,template=ring((90,180,200))
    old=flight.candidates(image,template,.5,teal_saturation_min=None)
    new=flight.candidates(image,template,.5,teal_saturation_min=30)
    assert new==old and len(new)==1
    assert new[0]['detector_branch']=='original'


def test_red_peaks_are_unchanged_beside_new_teal_ring():
    image,template=ring((0,200,200),(20,40))
    teal,_=ring(centre=(60,40));image+=teal
    old=flight.candidates(image,template,.5,teal_saturation_min=None)
    new=flight.candidates(image,template,.5,teal_saturation_min=30)
    assert [p for p in new if p['colour']=='red']==[p for p in old if p['colour']=='red']
    assert any(p['colour']=='teal' for p in new)


@pytest.mark.parametrize('shape',['line','triangle','filled_portrait'])
def test_static_shapes_are_counted_as_false_positives_not_smoke_truth(shape):
    image,template=ring();image[:]=0
    colour=(180,180,148)
    if shape=='line':cv2.line(image,(10,40),(70,40),colour,2)
    elif shape=='triangle':cv2.fillPoly(image,[np.array([[40,30],[30,50],[50,50]])],colour)
    else:cv2.rectangle(image,(34,34),(46,46),colour,-1)
    hits=flight.candidates(image,template,.5,teal_saturation_min=30)
    if shape=='line':
        assert not hits
    else:
        # Known limitation of the unchanged template/halo. Acceptance must
        # count these candidates as errors; do not silently bless them.
        assert hits
        labels={'positives':[],'ignore_boxes':[], 'negative_regions':[{'kind':'avatar_or_direction','box':[20,20,60,60]}]}
        scored,matched=score_frame(hits,labels)
        assert not matched and all(h['evaluation']=='fp' for h in scored)


def test_small_roi_is_safe_and_edge_clipping_does_not_invent_a_centre():
    image,template=ring(centre=(2,40))
    assert flight.candidates(image[:20],template,.5,teal_saturation_min=30)==[]
    assert not flight.candidates(image,template,.5,teal_saturation_min=30)


def test_lower_saturation_does_not_bypass_halo_or_brightness():
    image,template=ring();image[np.all(image==0,axis=2)]=200
    assert not flight.candidates(image,template,.5,teal_saturation_min=30)
    dim,template=ring((90,45,60))
    assert not flight.candidates(dim,template,.5,teal_saturation_min=30)


def test_partial_overlap_remains_an_observation_without_ownership():
    image,template=ring()
    image[32:37,32:37]=190
    hits=flight.candidates(image,template,.5,teal_saturation_min=30)
    assert hits and all('cast_id' not in h and 'confidence' not in h for h in hits)


def test_one_prediction_cannot_credit_two_rings_and_unknowns_are_not_false_positives():
    labels={'positives':[{'colour':'teal','center_native_px':[10,10]}, {'colour':'teal','center_native_px':[14,10]}],
            'ignore_boxes':[[0,0,30,30]],'negative_regions':[]}
    found=[{'colour':'teal','x':11,'y':10},{'colour':'teal','x':22,'y':22}]
    rows,matched=score_frame(found,labels)
    assert len(matched)==1
    assert [r['evaluation'] for r in rows]==['tp','ignored']
    rows,_=score_frame([found[0],found[0],found[0]],labels)
    assert [r['evaluation'] for r in rows].count('fp')==1


def test_parameter_selection_rejects_recall_only_gain():
    base={c:{'precision':.8,'recall':.5,'fp':2,'target_hits':13} for c in ('red','teal')}
    variants={'original':{t:{'summary':copy.deepcopy(base)} for t in ('0.5','0.61')}}
    for s in (30,40,50):
        variants[str(s)]={t:{'summary':copy.deepcopy(base)} for t in ('0.5','0.61')}
        variants[str(s)]['red_original_candidates_retained']=True
        for t in ('0.5','0.61'):
            v=variants[str(s)][t]['summary']['teal'];v.update(target_hits=50,recall=.8,precision=.7,fp=30)
    result=select_parameter(variants,300)
    assert result['selected_saturation_min'] is None
    assert all(any('precision_regression' in r for r in d['reasons']) for d in result['decisions'])


@pytest.mark.parametrize('stage', ['development', 'holdout'])
def test_frozen_experiment_cannot_be_re_evaluated_after_holdout(tmp_path, stage):
    from src.vod_enrichment.omen_detector_acceptance import compare_development
    from src.vod_enrichment.omen_detector_holdout import evaluate
    results = tmp_path / 'holdout' / 'results.json'
    results.parent.mkdir()
    results.write_text('{"passed": false}', encoding='utf-8')
    before = results.read_bytes()
    with pytest.raises(ValueError, match='frozen|already evaluated'):
        (compare_development if stage == 'development' else evaluate)(tmp_path)
    assert results.read_bytes() == before
