import copy

from src.vod_enrichment.alignment import Segment
from src.vod_enrichment.utility_temporal import candidate_graph, remap_ultimates, retrieval_windows, RULES
from src.vod_enrichment.utility_clock import exclude_unreadable
from src.vod_enrichment.utility_recovery import track


def item(uid='smoke',at=1648,center=(20,20),lower=None):
    return {'id':uid,'category':'smoke','geometry_frames':[{'action_ms':at,'valid_until_ms':at+200,
            'geometry':{'kind':'circle','center':center,'radius':3}}],
            'observed_intervals':[{'start_ms':at,'end_ms':at+1000}], 'evidence':[],
            'lifecycle_events':[{'kind':'first_seen','window':{'earliest_ms':lower,'latest_ms':at+1500}}]}


def cast(cid,pid,ability,at):
    return {'id':cid,'player_id':pid,'ability_id':ability,'action_ms':at,'category':RULES[ability].category}


def context(*casts):
    return {'players':[{'player_id':'omen','team':'A','agent':'omen'},
                        {'player_id':'viper','team':'A','agent':'viper'},
                        {'player_id':'opponent','team':'B','agent':'omen'}], 'casts':list(casts)}


def matching(items,ctx,colour='red'):
    return candidate_graph(items,ctx,{u['id']:{'accepted':True,'colour':colour} for u in items},
                           {'team_to_colour':{'A':'red','B':'teal'}},1500)


def test_115ms_same_team_casts_stay_ambiguous_and_do_not_change_rib():
    ctx=context(cast('a','omen','dark-cover',304),cast('b','viper','poison-cloud',419))
    before=copy.deepcopy(ctx);u=item();p=matching([u],ctx)['smoke']
    assert p['attribution']['status']=='ambiguous' and p['player_id'] is None
    assert ctx==before
    assert all(c['retained'] for c in p['attribution']['candidates'])


def test_alignment_uncertainty_keeps_later_cast_compatible():
    u=item(at=1000,lower=700)
    p=matching([u],context(cast('a','omen','dark-cover',3000)))['smoke']
    assert p['player_id']=='omen'  # within onset +1.5s and broad pre-window


def test_old_deployment_unknown_position_not_discarded_by_age():
    u=item(at=85000,lower=84500)
    p=matching([u],context(cast('a','omen','dark-cover',81698),cast('b','viper','poison-cloud',501)))['smoke']
    assert p['attribution']['status']=='ambiguous'


def test_same_player_many_casts_does_not_invent_exact_cast():
    p=matching([item()],context(cast('a','omen','dark-cover',0),cast('b','omen','dark-cover',1000)))['smoke']
    assert p['player_id']=='omen' and p['cast_id'] is None


def test_mutually_exclusive_smoke_destinations_are_not_greedily_assigned():
    rows=[item('a'),item('b',center=(60,60))]
    out=matching(rows,context(cast('x','omen','dark-cover',0)))
    assert all(p['attribution']['status']=='ambiguous' for p in out.values())


def test_colour_unknown_is_not_ownership_and_side_swap_changes_owner():
    ctx=context(cast('a','omen','dark-cover',0),cast('b','opponent','dark-cover',0))
    assert matching([item()],ctx,colour=None)['smoke']['player_id'] is None
    assert matching([item()],ctx,colour='teal')['smoke']['player_id']=='opponent'


def test_every_cast_has_retrieval_and_prevideo_deployment_is_not_extrapolated():
    segments=[Segment(10000,20000,-1000,9000,1500)]
    rows=retrieval_windows([cast('a','viper','poison-cloud',-50000),cast('b','omen','dark-cover',60000)],segments)
    assert rows[0]['deployment_video_ms'] is None and rows[0]['windows'][0]['start_ms']==10000
    assert rows[1]['windows']==[] and rows[1]['fallback']=='scan_all_live_segments'


def test_pause_segments_split_existing_ultimate_values_without_ocr():
    old=[{'video_start_ms':1000,'video_end_ms':6000,'action_start_ms':0,'action_end_ms':5000,'error_ms':1500,'kind':'live'}]
    new=[{'video_start_ms':1000,'video_end_ms':3000,'action_start_ms':-100,'action_end_ms':1900,'error_ms':100,'kind':'live'},
         {'video_start_ms':4000,'video_end_ms':6000,'action_start_ms':2900,'action_end_ms':4900,'error_ms':100,'kind':'live'}]
    rows=[{'id':'ult','player_id':'1','start_ms':0,'end_ms':5000,'points':7,'required':7,'ready':True,
           'quality':{'status':'candidate'},'evidence':[{'video_ms':1000,'frame_ms':16.6}]}]
    out=remap_ultimates(rows,old,new)
    assert len(out)==2 and all(r['points']==7 for r in out)
    assert out[0]['end_ms']==1900 and out[1]['start_ms']==2900
    assert out[0]['id']=='ult' and out[1]['id']!='ult'


def test_hidden_frames_are_excluded_without_reclassifying_them_as_end():
    record={'segments':[{'video_start_ms':0,'video_end_ms':2000,'action_start_ms':0,'action_end_ms':2000,'error_ms':1500,'kind':'live'}]}
    samples=[{'video_ms':t,'source_segment':0,'live':t not in (400,600,800)} for t in range(0,1600,200)]
    result=exclude_unreadable(record,samples)
    assert len(result['segments'])==2 and result['segments'][0]['video_end_ms']==400
    assert result['segments'][1]['video_start_ms']==1000


def test_tracking_never_bridges_header_cutaway_and_keeps_neon_components():
    def shape(y):return {'category':'wall','geometry':{'kind':'polyline','points':[[10,y],[50,y]]},'center':[30,y],'features':{'accepted':True}}
    samples=[{'video_ms':t,'action_ms':t,'source_segment':0 if t<600 else 1,'shapes':[shape(20),shape(30)]} for t in range(0,1200,200)]
    tracks=track({'samples':samples})
    assert len(tracks)==4


def test_no_skill_rule_invents_active_boundaries_from_duration():
    assert len(RULES)==8 and not any(r.active_appearance_validated for r in RULES.values())
    assert RULES['poison-cloud'].repeatable and RULES['toxic-screen'].repeatable
