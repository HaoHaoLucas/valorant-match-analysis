import copy
import pytest
from src.vod_enrichment.trajectory_roster_completion import complete, validate_candidates


def inputs():
    roster=[dict(player_uid=str(i),agent='agent'+str(i),team_uid='team') for i in range(10)]
    frames=[];records=[]
    for j,t in enumerate([0,100,200,300]):
        frames.append(dict(round_uid='r',video_ms=t,view_valid=True,players=[dict(player_uid=str(i),
            life_state='unknown',life_segment_id=None) for i in range(10)]))
        ds=[];raws={};bindings={}
        for i in range(10):
            did=f'{j}:{i}';xy=[20+i%5*60,20+i//5*100];ds.append(dict(detection_id=did,center_px=xy,
                center_plot=[x/4 for x in xy],detector_score=.99))
            raws[did]=dict(identity_probabilities={'agent'+str(i):.8 if i==9 else .99,
                'non_player':.01,'other':.19 if i==9 else 0},readability_probability=.99,
                geometry={'geometry_eligible':True,'center_px':xy},native_pixel_sha256=f'crop:{j}:{i}',
                source_frame_sha256=f'frame:{j}',source_pixel_hash_contract='native_minimap_bgr_bytes',
                video_ms=t,detection_id=did,score=.8 if i==9 else .99,margin=.61 if i==9 else .98)
            bindings[did]=dict(player_uid=None if i==9 else str(i))
        records.append(dict(round_uid='r',video_ms=t,observation=dict(round_uid='r',video_ms=t,
            view_valid=True,detections=ds),classifications=raws,bindings=bindings))
    return roster,frames,records


def run(data):
    roster,frames,records=data
    return complete(records,roster,frames,avatar_diameter_px=18)


def test_multiframe_completion_retains_all_ten_real_centers_and_raw_immutable():
    data=inputs();before=copy.deepcopy(data);out=run(data)
    assert data==before and len(out['candidates'])==4 and len(out['groups'])==1
    assert all(c['player_uid']=='9' and c['conditional_alive'] and c['identity_status']=='candidate' for c in out['candidates'])
    assert all(len(f['centers'])==10 for f in out['groups'][0]['frames'])
    assert validate_candidates(out,data[2],data[0],data[1],avatar_diameter_px=18)==out['candidates']
    out['candidates'][0]['position']=[50,50]
    with pytest.raises(ValueError,match='mismatch'):validate_candidates(out,data[2],data[0],data[1],avatar_diameter_px=18)


@pytest.mark.parametrize('mutation',['one_frame','static_pixels','near_duplicate','identity_conflict','binding_conflict','nonplayer','invalid','latched_dead'])
def test_reject_unsupported_roster_hypothesis(mutation):
    data=inputs();roster,frames,records=data
    if mutation=='one_frame':records[:]=records[:1]
    if mutation=='latched_dead':frames[0]['players'][0]['life_state']='dead'
    for row in records:
        raw=row['classifications'][str(row['video_ms']//100)+':9']
        if mutation=='static_pixels':
            for rr in row['classifications'].values():rr['native_pixel_sha256']='same'
        if mutation=='near_duplicate':row['observation']['detections'][9]['center_px']=row['observation']['detections'][0]['center_px']
        if mutation=='identity_conflict':raw['identity_probabilities']={'wrong':.99,'non_player':.01}
        if mutation=='binding_conflict':row['bindings'][str(row['video_ms']//100)+':0']['player_uid']='1'
        if mutation=='nonplayer':raw['identity_probabilities']={'agent9':.1,'non_player':.9}
        if mutation=='invalid':row['observation']['view_valid']=False
    assert not run(data)['candidates']


def test_positive_alive_clears_death_but_unknown_never_revives():
    data=inputs();data[1][0]['players'][0]['life_state']='dead'
    assert not run(data)['candidates']
    data[1][1]['players'][0]['life_state']='alive'
    assert len(run(data)['candidates'])==3


@pytest.mark.parametrize('barrier',['cut','invalid','death_revival','new_segment'])
def test_all_ten_scopes_include_ineligible_intermediate_native_frames(barrier):
    data=inputs();roster,frames,records=data
    # Two eligible samples on each side cannot borrow the other side to
    # satisfy the 200ms confirmation span across an unseen middle barrier.
    middle=copy.deepcopy(frames[1]);middle['video_ms']=150
    if barrier=='cut':middle['validity']={'cut':True}
    if barrier=='invalid':middle['view_valid']=False
    if barrier=='death_revival':
        middle['players'][0]['life_state']='dead'
        frames[2]['players'][0]['life_state']='alive'
    if barrier=='new_segment':
        for f in frames:f['players'][0]['life_segment_id']='first'
        middle['players'][0]['life_segment_id']='second'
        for f in frames[2:]:f['players'][0]['life_segment_id']='second'
    frames.insert(2,middle)
    assert not run(data)['candidates']


def test_top_level_geometry_rejection_cannot_be_overridden_by_nested_flag():
    data=inputs()
    for row in data[2]:
        for raw in row['classifications'].values():raw['geometry_eligible']=False
    assert not run(data)['candidates']


@pytest.mark.parametrize('uid',[0,9])
def test_first_named_life_initializes_without_breaking_valid_native_scope(uid):
    data=inputs()
    for f in data[1][2:]:f['players'][uid]['life_segment_id']='first'
    assert len(run(data)['candidates'])==4
