import copy

from src.vod_enrichment.omen_distance_audit import difference_window,measure,summarize


def fixture():
    detail={'id':'path','cast_id':'cast','player_id':'p','first_video_ms':1000,
            'motion':{'observed_speed_px_s':100,'arrival':{'point_px':[100,0],'video_window_ms':[1990,2010]}}}
    cast={'cast_video_window_ms':{'earliest_ms':-500,'latest_ms':2500},'cast_video_ms':1000,
          'cast_action_ms':0,'alignment_error_ms':1500}
    path={'id':'path','evidence':[]}
    endpoint={'status':'observed','appearance_video_window_ms':{'earliest_ms':3490,'latest_ms':3510}}
    return detail,path,cast,endpoint


def test_distance_changes_travel_estimate_without_moving_cast_or_appearance():
    detail,path,cast,endpoint=fixture();before=copy.deepcopy(cast)
    near=measure(detail,path,cast,[50,0],endpoint);far=measure(detail,path,cast,[0,0],endpoint)
    assert near['distance_over_speed_ms']==500 and far['distance_over_speed_ms']==1000
    assert far['arrival_to_body_ms']=={'earliest_ms':1480,'latest_ms':1520}
    assert far['cast_to_arrival_ms']=={'earliest_ms':-510,'latest_ms':2510}
    assert cast==before and 'active_intervals' not in far


def test_censored_boundaries_unknown_source_and_duplicate_fragments():
    assert difference_window([None,1500],[1000,1100])=={'earliest_ms':None,'latest_ms':500}
    detail,path,cast,endpoint=fixture()
    assert measure(detail,path,None,None,endpoint)['status']=='unknown'
    known=measure(detail,path,cast,[0,0],endpoint)
    summary=summarize([known,{**known,'path_id':'fragment'}])
    assert summary['unique_cast_rows']==0 and summary['duplicate_cast_rows_excluded']==2
    assert summary['independent_accuracy'] is None
