import copy

from src.vod_enrichment.omen_report import smoke_counts


def test_counts_keep_cast_cues_fragments_and_complete_smokes_separate():
    item={'id':'a','category':'smoke','geometry_frames':[{}],'player_id':'p1','ability_id':'dark-cover',
          'cast_id':'c1','quality':{'status':'candidate'},'active_intervals':[],
          'attribution':{'status':'inferred','group_id':'g1','features':{'omen_flight':{'path_id':'path'}}}}
    data={'utility_instances':[item,{**copy.deepcopy(item),'id':'piece'},
                               {**copy.deepcopy(item),'id':'cast-cue','geometry_frames':[]}]}
    count=smoke_counts(data)
    assert count['visual_smoke_groups']==count['animation_attributed_smoke_groups']==1
    assert count['animation_exact_cast_groups']==1 and count['confirmed_smoke_groups']==0
    data['utility_instances'][1]['player_id']='other'
    count=smoke_counts(data)
    assert count.get('attributed_smoke_groups',0)==0 and count['ambiguous_smoke_groups']==1


def test_geometry_without_ownership_remains_in_report_denominator():
    item={'id':'a','category':'smoke','geometry_frames':[{}],'player_id':None,'ability_id':None,
          'attribution':{'status':'unknown','group_id':'g1','features':{}}}
    count=smoke_counts({'utility_instances':[item]})
    assert count['visual_smoke_groups']==1 and count['unknown_smoke_groups']==1
    assert count.get('attributed_smoke_groups',0)==0
