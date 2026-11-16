import json

import pytest

from src.vod_enrichment import smoke_body_pilot as pilot


def test_duplicate_predictions_remain_false_positives_and_misses_remain_in_recall():
    rows=[dict(reference=[[0,0,20,20],[50,50,70,70]],
               yolo=[dict(box=[0,0,20,20]),dict(box=[0,0,20,20])]),
          dict(reference=[],yolo=[dict(box=[0,0,20,20])])]
    result=pilot.metrics(rows,'yolo')
    assert (result['tp'],result['fp'],result['fn'])==(1,2,1)
    assert result['recall_within_5px']==.5
    assert result['negative_frames_with_false_positive']==1


def test_center_error_is_in_native_pixels_and_not_scaled_network_pixels():
    result=pilot.metrics([dict(reference=[[0,0,30,30]],yolo=[dict(box=[6,0,36,30])])],'yolo')
    assert result['tp']==1
    assert result['center_p95_px']==6
    assert result['recall_within_5px']==0


def test_center_matching_does_not_penalize_baseline_search_radius_or_reuse_a_detection():
    reference=[[0,0,20,20],[1,0,21,20]]
    prediction=[[8,8,12,12]]
    assert pilot.match_boxes(reference,prediction)==[]
    assert len(pilot.match_centers(reference,prediction,5))==1


def fixture_sources(tmp_path, monkeypatch, same_series=False):
    from PIL import Image
    monkeypatch.setattr(pilot,'ROOT',tmp_path)
    root=tmp_path/'body-pilot';root.mkdir()
    (tmp_path/'images').mkdir()
    rows=[]
    for i,split in enumerate(('train','val')):
        image=tmp_path/'images'/f'{i}.png';Image.new('RGB',(64,64)).save(image)
        rows.append(dict(id=str(i),image=f'images/{i}.png',image_sha256=pilot.sha256(image),
                         width=64,height=64,series_id='1' if same_series else str(i),
                         asset_id=str(i),split=split,proposals=[]))
    (root/'selection.json').write_text(json.dumps(dict(images=rows)))
    (root/'manual-review.json').write_text(json.dumps({'0':[[20,20,10]],'1':[[20,20,10]]}))
    return root


def test_freeze_rejects_series_leakage(tmp_path,monkeypatch):
    root=fixture_sources(tmp_path,monkeypatch,True)
    with pytest.raises(ValueError,match='leakage'):
        pilot.freeze(root)


def test_snapshot_isolated_from_source_edits_but_rejects_frozen_label_changes(tmp_path,monkeypatch):
    root=fixture_sources(tmp_path,monkeypatch)
    dataset=pilot.freeze(root)
    (root/'manual-review.json').write_text('{}')
    manifest=pilot.verify(dataset)
    assert manifest['classes']==['smoke_body']
    assert manifest['rows'][0]['ability'] is None
    assert (dataset/'dataset.yaml').read_text().endswith('0: smoke_body\n')
    (dataset/manifest['rows'][0]['frozen_label']).write_text('')
    with pytest.raises(ValueError,match='modified'):
        pilot.verify(dataset)


def test_label_corrections_are_frozen_with_prediction_exposure(tmp_path,monkeypatch):
    root=fixture_sources(tmp_path,monkeypatch)
    corrections={'prediction_exposed':True,'validation_role':'development_only_not_blind_test'}
    (root/'label-corrections-v2.json').write_text(json.dumps(corrections))
    dataset=pilot.freeze(root)
    frozen=pilot.verify(dataset)
    assert frozen['label_corrections']==corrections
    (root/'label-corrections-v2.json').write_text('{}')
    assert pilot.verify(dataset)['label_corrections']==corrections
