import cv2
import numpy as np

from src.vod_enrichment import trajectory_route_disabled_kayo as disabled


def test_named_card_bar_shape_and_color():
    purple = np.uint8([[[132, 225, 250]]])
    bgr = cv2.cvtColor(purple, cv2.COLOR_HSV2BGR)[0, 0]
    card = np.zeros((90, 320, 3), np.uint8)
    card[37:44, 60:160] = bgr
    assert disabled._purple_bar(card, 2)
    assert disabled._purple_bar(cv2.flip(card, 1), 7)
    assert not disabled._purple_bar(card, 7)
    card[37:44, 60:160] = (10, 30, 240)
    assert not disabled._purple_bar(card, 2)
    card[:] = bgr
    assert not disabled._purple_bar(card, 2)


def test_marker_requires_a_compact_core_near_the_anchor():
    image = np.zeros((80,80,3),np.uint8)
    cv2.circle(image,(38,40),8,(15,10,140),-1)
    found = disabled._marker(image,(40,40),16)
    assert found[2] == 'red' and np.linalg.norm(np.subtract(found[1], (38,40))) <= 3
    assert disabled._marker(image,(62,55),16) is None
    image[:] = (15,10,140)
    assert disabled._marker(image,(40,40),16) is None
    image[:] = 0
    cv2.line(image,(33,33),(47,47),(15,10,140),1)
    cv2.line(image,(47,33),(33,47),(15,10,140),1)
    assert disabled._marker(image,(40,40),16) is None


def state():
    return dict(player_uid='p',life_state='alive',position_source='prior_only',identity_status='ambiguous',
                position=[70.,30.],observation_ids=[],life_segment_id='life-1')


def observed(s):
    s.update(position_source='observed',identity_status='assigned',observation_ids=['det'])


def test_anchor_is_reset_at_hidden_map_death_and_new_life():
    frames=[dict(video_ms=i*200,view_valid=True,players=[state()]) for i in range(9)]
    obs=[dict(video_ms=z['video_ms'],view_valid=True) for z in frames]
    for i in (0,1,4,5):
        observed(frames[i]['players'][0])
    frames[2].update(view_valid=False,validity={'cut':True})
    frames[3]['players'][0]['life_segment_id']=None
    frames[7]['players'][0]['life_state']='dead'
    normal=disabled._candidates(dict(frames=frames),obs,{'p':0})
    witnessed=disabled._candidates(dict(frames=frames),obs,{'p':0},lambda:{2})
    assert 600 not in normal and 600 in witnessed and 400 not in witnessed
    assert 1200 in normal and 1600 not in normal
    frames[7]['players'][0].update(life_state='alive',life_segment_id='life-2')
    assert 1400 not in disabled._candidates(dict(frames=frames),obs,{'p':0},lambda:{2})


def test_disabled_marker_preserves_life_human_and_unsupported_identity():
    frames=[dict(video_ms=i*100,view_valid=True,players=[state()]) for i in range(19)]
    span=dict(uid='p',color='red',anchor='named',bar_start=0,radius=2,points=[(i*200,[20.,20.]) for i in range(10)])
    cells=[f['players'][0] for f in frames]
    observed(cells[0])
    observed(cells[8])
    observed(cells[10])
    cells[10]['provenance']={'human_confirmed':True}
    cells[5]['life_state']='unknown'
    cells[13]['life_state']='dead'
    cells[15]['method']='outside_round'
    cells[16]['shared_observation_id']='group'
    result=disabled._place(dict(frames=frames),[span],lambda:set())
    assert len(result)==1 and result[0]['conflicting_assignments'][0]['observation_ids']==['det']
    assert cells[8]['position_source']=='tracked' and cells[8]['position']==[20.,20.]
    assert cells[9]['position_source']=='interpolated'
    assert cells[9]['support'][0]['anchor_observation']=='named'
    for i in (0,10,13,15,16):
        assert cells[i]['position']==[70.,30.]
    assert cells[5]['life_state']=='unknown' and cells[5]['conditional_alive']
