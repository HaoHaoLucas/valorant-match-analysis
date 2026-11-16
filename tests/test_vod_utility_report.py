from src.vod_enrichment.utility_report import identity_counts


def instance(uid='one'):
    return {'id':uid,'player_id':'1','ability_id':'dark-cover','cast_id':'cast1',
            'geometry_frames':[{'quality':{'status':'candidate'}}],'quality':{'status':'candidate'},
            'attribution':{'status':'inferred','group_id':'same-cast-site','reason':'observed'},'active_intervals':[]}


def test_identity_complete_is_not_research_confirmed():
    summary=identity_counts({'utility_instances':[instance(),instance('fragment')]})
    assert summary['groups']==1 and summary['identity_complete_groups']==1
    assert summary['complete_skill_groups']==0 and summary['exact_cast_groups']==1
    assert summary['by_ability']['dark-cover']['inferred']==1


def test_conflicting_group_and_cast_only_cues_do_not_inflate_results():
    a,b=instance(),instance('two');b['player_id']='2'
    summary=identity_counts({'utility_instances':[a,b,{'id':'rib','geometry_frames':[]}]})
    assert summary['resolved_groups']==summary['exact_cast_groups']==0
    assert summary['groups']==1 and summary['ambiguous']==1
