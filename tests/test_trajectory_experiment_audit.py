import copy
import pytest

from src.vod_enrichment.trajectory_experiment_audit import compare, index, validate_patches, summarize


def bundle():
    roster=[{'player_uid':f'p{i}'} for i in range(10)]
    return {'map_uid':'m','roster':roster,'frames':[{'round_uid':'r','video_ms':1000.1,
        'players':[dict(p,position=[10.,10.],position_source='group_shared',life_state='alive') for p in roster]}]}


def ref(uid='p0'):
    return dict(round_uid='r',video_ms=1000.1,player_uid=uid,position=[10.,10.])


def test_all_representatives_and_missing_retained():
    old=bundle();new=copy.deepcopy(old)
    new['frames'][0]['players'][0].update(position=None,position_source='prior_only')
    rows,_=compare(old,new,[ref(),ref('p1')]);s=summarize(rows)
    assert s['before']['scored']==2
    assert s['after']['reference_cells']==2
    assert s['after']['missing']==1
    assert s['after']['within3_fraction']==.5
    assert s['after']['fixed_denominator_mean_error'] is None
    assert s['after']['fixed_denominator_p95_error'] is None
    assert s['after']['fixed_denominator_max_error'] is None
    assert s['after']['threshold_counts']['3']['total_failures']==1
    assert s['after']['threshold_counts']['3']['missing_failures']==1
    assert s['finite_paired_subset']['reference_cells']==1
    assert s['finite_paired_subset']['excluded_missing_cells']==1


@pytest.mark.parametrize('mutation',['pts','uid','duplicate_frame','duplicate_uid'])
def test_alignment_guards(mutation):
    old=bundle();new=copy.deepcopy(old);f=new['frames'][0]
    if mutation=='pts':f['video_ms']+=1e-6
    if mutation=='uid':
        new['roster'][0]['player_uid']='other';f['players'][0]['player_uid']='other'
    if mutation=='duplicate_frame':new['frames'].append(copy.deepcopy(f))
    if mutation=='duplicate_uid':f['players'][1]['player_uid']='p0'
    with pytest.raises(ValueError):compare(old,new,[ref()])


def test_reference_guards():
    b=bundle()
    with pytest.raises(ValueError):compare(b,b,[ref(),ref()])
    r=ref();r['video_ms']+=1e-8
    with pytest.raises(ValueError):compare(b,b,[r])


@pytest.mark.parametrize('mutation',['unknown','duplicate','nonfinite','outside','dead','invalid','null','provenance'])
def test_patch_guards(mutation):
    b=bundle();patch=dict(round_uid='r',video_ms=1000.1,player_uid='p0',position=[11,11],provenance={'method':'test'})
    patches=[patch]
    if mutation=='unknown':patch['video_ms']+=1e-6
    if mutation=='duplicate':patches.append(copy.deepcopy(patch))
    if mutation=='nonfinite':patch['position']=[float('nan'),10]
    if mutation=='outside':patch['position']=[101,10]
    if mutation=='dead':b['frames'][0]['players'][0]['life_state']='dead'
    if mutation=='invalid':b['frames'][0]['view_valid']=False
    if mutation=='null':b['frames'][0]['players'][0]['position']=None
    if mutation=='provenance':patch['provenance']={}
    cells,frames=index(b)
    with pytest.raises(ValueError):validate_patches(patches,cells,frames)


@pytest.mark.parametrize('field,value',[('layout_valid',False),('registration_valid',False),('cut',True)])
def test_patch_validity_guards(field,value):
    b=bundle();b['frames'][0]['validity']={field:value};cells,frames=index(b)
    p=dict(round_uid='r',video_ms=1000.1,player_uid='p0',position=[11,11],provenance={'method':'test'})
    with pytest.raises(ValueError):validate_patches([p],cells,frames)


def test_no_promotion_and_known_source():
    b=bundle();cells,frames=index(b)
    p=dict(round_uid='r',video_ms=1000.1,player_uid='p0',position=[11,11],provenance={'method':'test'})
    for source in ('observed','tracked','made_up'):
        p['position_source']=source
        with pytest.raises(ValueError):validate_patches([p],cells,frames)


def test_order_and_frame_identity_guards():
    old=bundle();new=copy.deepcopy(old)
    new['frames'][0]['players'].reverse()
    with pytest.raises(ValueError):compare(old,new,[ref()])
    new=copy.deepcopy(old);new['frames'][0]['frame_id']='changed'
    with pytest.raises(ValueError):compare(old,new,[ref()])
