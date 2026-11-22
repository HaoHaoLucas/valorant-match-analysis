import json
import pytest
from src.vod_enrichment.agent_identity_bundle_loader import file_sha256
from src.vod_enrichment.trajectory_compact_evaluate import evaluate


def save(path,data):
    path.write_text(json.dumps(data));return path


def test_missed_centers_and_false_positive_uid_remain_in_denominators(tmp_path):
    run=tmp_path/'run';run.mkdir()
    selection=save(tmp_path/'selection.json',dict(rows=[dict(kind='frame',map_id='map',video_ms=100,
        id='ref',image_sha256='image',image_path='image.png')]))
    reference=save(tmp_path/'reference.json',dict(selection_sha256=file_sha256(selection),
        quality=dict(stage0_complete=True),reviews=dict(rows={'ref':dict(image_sha256='image',status='confirmed',
        annotations=[dict(center_readable=True,player_slot=1,center_px=[5,5]),
                     dict(center_readable=True,player_slot=2,center_px=[90,90])])})))
    roster=[dict(player_uid='p1',agent='kay/o',team_uid='A'),dict(player_uid='p2',agent='omen',team_uid='B')]
    config=save(tmp_path/'config.json',dict(sources={'map':dict(roster=roster,
        registration=dict(rect=[10,20,100,100],homography=[[1,0,-10],[0,1,-20],[0,0,1]]))}))
    bindings={'d1':dict(player_uid='p1'),'d2':dict(player_uid='p2')}
    raw=dict(candidate_agent='kayo',score=.99,geometry={},readability_probability=1,
             team_uid='A',team_binding_independent=True,color_evidence=dict(label='red'))
    diagnostic=dict(map_id='map',round_uid='r1',video_ms=100,
        observation=dict(roi_px=[10,20,100,100],detections=[
            dict(detection_id='d1',center_px=[5,5]),dict(detection_id='d2',center_px=[50,50])]),
        classifications={'d1':raw,'d2':raw},direct_bindings=bindings,temporal_bindings=bindings,
        old_assignments=[dict(detection_id='d1',player_uid='p1')])
    save(run/'diagnostic-predictions.json',[diagnostic]);save(run/'predictions.json',{})
    save(run/'frozen.json',dict(diagnostics_sha256=file_sha256(run/'diagnostic-predictions.json'),
        predictions_sha256=file_sha256(run/'predictions.json'),inputs={str(config.resolve()):file_sha256(config)}))
    result=evaluate(run,selection,reference,config,tmp_path/'evaluation')
    row=next(r for r in result['summaries'] if r['scope']=='all' and r['method']=='compact_frame')
    assert row['uid_precision_including_detector_fp']==.5
    assert row['correct_uid_coverage']==.5 and row['detector_fn']==1
    accuracy=next(r for r in result['summaries'] if r['scope']=='all' and r['method']=='raw_agent_top1')
    assert accuracy['agent_top1_accuracy_on_matched']==1
    team=next(r for r in result['team_binding_on_matched_references'] if r['scope']=='all')
    assert team['matched_named_centers']==1 and team['team_correct']==1
    assert team['team_outputs']==1 and team['precision']==1
    refs=json.loads((tmp_path/'evaluation/natural-visible-references.json').read_text())
    assert len(refs)==2 and refs[1]['observation_id'] is None and refs[1]['position']==[90,90]
    save(run/'predictions.json',{'tampered':True})
    with pytest.raises(ValueError,match='Frozen predictions/config changed'):
        evaluate(run,selection,tmp_path/'reference-not-readable.json',config,tmp_path/'bad')
