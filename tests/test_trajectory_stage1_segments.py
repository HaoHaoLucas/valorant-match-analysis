from src.vod_enrichment import trajectory_stage1_adapter as adapter
from src.vod_enrichment.trajectory_schema import VideoInput
from test_trajectory_stage1_adapter import fixture


def prepared():
    inp,e=fixture()
    inp['roster'][0]['agent']='omen'
    e['agent_identity']=dict(method='template',threshold=.6,margin=0.)
    e['tracklets']=[dict(tracklet_id='raw',identity_status='unassigned',
        samples=[dict(video_ms=o['video_ms'],detection_id=o['detections'][0]['detection_id']) for o in e['observations']])]
    for index,row in enumerate(e['evidence']):
        row['hud_life']['slots'][0]['life_state']='alive'
        row['detections']=[dict(detection_id=f'd{index}',identity=dict(player_uid='0',
            agent_candidates=[dict(agent='omen',score=.8),dict(agent='viper',score=.4)],
            team_colour=dict(label='red'),team_bindings=dict(red=['A'])))]
    return inp,e


def test_abstention_splits_identity_without_discarding_valid_prefix():
    inp,e=prepared()
    e['evidence'][2]['detections'][0]['identity']['agent_candidates'][0]['score']=.5
    segments=adapter.independent_identity_segments(VideoInput.model_validate(inp),e)
    assert len(segments)==1
    assert [s['video_ms'] for s in segments[0]['samples']]==[100,300]
    b=adapter.video_bundle(inp,e)
    assert b.states[0].players[0].position==(20,30)
    assert b.states[2].players[0].position is None
    assert b.states[3].players[0].position is None  # Isolated match cannot become a segment.


def test_death_breaks_identity_segment():
    inp,e=prepared()
    e['evidence'][1]['hud_life']['slots'][0]['life_state']='dead'
    segments=adapter.independent_identity_segments(VideoInput.model_validate(inp),e)
    assert [[s['video_ms'] for s in t['samples']] for t in segments]==[[500,700]]


def test_exact_agent_ties_abstain_even_with_zero_margin():
    inp,e=prepared()
    for row in e['evidence']:
        row['detections'][0]['identity']['agent_candidates'][1]['score']=.8
    assert not adapter.independent_identity_segments(VideoInput.model_validate(inp),e)


def test_duplicate_uid_in_one_frame_is_not_assigned_twice():
    import copy
    inp,e=prepared()
    for row in e['evidence']:
        other=copy.deepcopy(row['detections'][0]);other['detection_id']+='-duplicate'
        row['detections'].append(other)
    assert not adapter.independent_identity_segments(VideoInput.model_validate(inp),e)
