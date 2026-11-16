import copy
import json

import pytest
from PIL import Image

from src.vod_enrichment import player_icon_rib_review as review, store


def context():
    return dict(players=[dict(player_id='1', name='one', agent='omen', team='A')],
                life_states=[dict(player_id='1', action_ms=0, alive=True)],
                positions=[dict(player_id='1', action_ms=1000, valid_until_ms=2000, x=10, y=20)],
                map_name='split', geometry=dict(bounds={}))


def test_projection_uses_source_crop_not_new_calibration_crop(monkeypatch):
    from src.team_analysis import minimap
    monkeypatch.setattr(minimap, 'rib_to_plot', lambda x,y,*a: (x,y))
    ctx = context()
    calibration = dict(rect=[40,40,415,415], homography=[[1,0,-40],[0,1,-40],[0,0,1]])
    result = review.projected_players(ctx, 1050, calibration, [42,42,415,415], 415,415)
    assert result[0]['pixel'] == [8,18]
    assert result[0]['snapshot_delta_ms'] == -50
    assert result[0]['observed'] is False
    ctx['life_states'].append(dict(player_id='1', action_ms=1040, alive=False))
    assert not review.projected_players(ctx, 1050, calibration, [42,42,415,415],415,415)
    assert not review.projected_players(context(), 1700, calibration,[42,42,415,415],415,415)


def test_spatial_candidates_never_become_confirmed_identities():
    cues = [dict(player_id=str(i), pixel=[10+i,10], snapshot_delta_ms=20) for i in (1,2)]
    preds = [dict(box=[0,0,20,20],raw_class='Enemy_Tejo',score=.9)]
    a = review.proposals(preds,cues)[0]
    assert len(a['identity_candidates']) == 2
    assert a['player_id'] is None and a['agent'] is None and a['team'] is None
    assert not a['identity_reviewed']
    assert review.proposals([],cues) == []


def test_rib_boxes_keep_fixed_size_inside_frame_and_never_use_visual_predictions():
    cues = [dict(player_id='1', pixel=[30,40], snapshot_delta_ms=150),
            dict(player_id='2', pixel=[2,3], snapshot_delta_ms=-100)]
    boxes = review.rib_proposals(cues,64,64)
    assert boxes[0]['box'] == [19,29,41,51]
    assert boxes[1]['box'] == [0,0,22,22]
    fixed = review.rib_proposals(cues,64,64,18)
    assert fixed[0]['box'] == [21,31,39,49]
    assert fixed[1]['box'] == [0,0,18,18]
    for box in boxes:
        assert box['proposal_method'] == 'rib_projected_box_unreviewed'
        assert box['player_id'] is None and not box['identity_reviewed']
        assert 'score' not in box and 'raw_class' not in box
    with pytest.raises(ValueError):
        review.rib_proposals(cues,64,64,float('nan'))


def test_rib_batch_discards_visual_boxes_and_does_not_change_original_packet(tmp_path,monkeypatch):
    source=tmp_path/'original';source.mkdir()
    image=source/'frame.png';Image.new('RGB',(64,64)).save(image)
    row=dict(id='f',image_path=str(image),image_sha256=review.sha256(image),width=64,height=64,
             players=context()['players'],rib_cues=[dict(player_id='1',pixel=[30,40],snapshot_delta_ms=0)],
             action_ms=1000,alignment_error_ms=1500,
             annotations=[dict(box=[0,0,5,5],raw_class='Enemy_Tejo',score=.99)],
             initial_review={'reviewer':'previous'})
    store.atomic_json(source/'proposals.json',dict(rows=[row]))
    store.atomic_json(source/'selection.json',dict(model_sha256='old-model',images=[]))
    original=review.sha256(source/'proposals.json')
    monkeypatch.setattr(review,'write_pages',lambda root:review.read(root/'proposals.json'))
    target=tmp_path/'rib'
    result=review.prepare_rib(target,source)
    assert result['rows'][0]['annotations'][0]['box']==[19,29,41,51]
    assert len(result['rows'][0]['annotations'])==1
    assert 'initial_review' not in result['rows'][0]
    assert review.sha256(source/'proposals.json')==original
    assert 'model_sha256' not in review.read(target/'selection.json')
    with pytest.raises(ValueError,match='Frozen'):
        review.prepare_rib(target,source,30)


def test_selection_excludes_reserved_and_unreadable_and_spreads_frames():
    rows = [dict(id=str(i),map_id='270-m1', round_num=r, video_ms=t,
                 action_ms=t,source_covered=True,split='train',series_id='270',
                 source_video_id='v',image_sha256=str(i))
            for i,(r,t) in enumerate([(1,0),(2,0),(2,100),(2,2200),(2,5000),(3,0)])]
    rows[-1]['source_covered']=False
    selected,_ = review.choose_frames(rows,{'270-m1':20},{('270-m1',1)})
    assert [r['video_ms'] for r in selected] == [0,2200,5000]
    rows.append(dict(rows[1],id='bad',image_sha256='bad',split='val',round_num=4))
    with pytest.raises(ValueError,match='crosses'):
        review.choose_frames(rows,{'270-m1':20},set())


def packet(root):
    image=root/'source.png';Image.new('RGB',(64,64)).save(image)
    source=dict(id='f',image_path=str(image),image_sha256=review.sha256(image),
                split='train',width=64,height=64,source_covered=True,base_revision=None,
                players=context()['players'])
    store.atomic_json(root/'selection.json',dict(images=[source]))
    store.atomic_json(root/'proposals.json',dict(rows=[source]))
    p=dict(version=review.VERSION,review_split='train',images=[source],
           selection_sha256=review.sha256(root/'selection.json'))
    pid=store.digest(p);p['packet_id']=pid
    store.atomic_json(root/'review-packets'/pid[:20]/'packet.json',p)
    annotation=dict(class_name='player_icon',box=[1,2,20,22],occlusion='none',instance_id='',
                    player_id=None,agent=None,team=None,identity_reviewed=False)
    record=dict(id='f',image_sha256=source['image_sha256'],status='confirmed',
                reviewer='human',reviewer_type='human',fully_checked=True,note='',
                reviewed_at='2026-10-20T00:00:00Z',annotations=[annotation])
    return dict(version=review.VERSION,packet_id=pid,reviews=[record])


def send(root,data):
    store.atomic_json(root/'incoming.json',data)
    return review.import_review(root/'incoming.json',root)


def test_human_gate_unknown_identity_is_valid_and_stale_corrections_rejected(tmp_path):
    data=packet(tmp_path)
    with pytest.raises(ValueError,match='No complete'):
        review.freeze(tmp_path)
    assert send(tmp_path,data)['imported']==1
    assert send(tmp_path,data)['imported']==0
    frozen=review.freeze(tmp_path)
    assert frozen['frames']==1
    from pathlib import Path
    labels=list((Path(frozen['snapshot'])/'labels/train').glob('*.txt'))
    assert labels[0].read_text().startswith('0 ')
    correction=copy.deepcopy(data);correction['reviews'][0]['annotations'][0]['box']=[3,4,20,22]
    with pytest.raises(ValueError,match='Stale'):
        send(tmp_path,correction)
    correction['reviews'][0]['reviewed_at']='2026-10-20T00:01:00Z'
    assert send(tmp_path,correction)['imported']==1
    assert review.freeze(tmp_path)['snapshot']!=frozen['snapshot']


@pytest.mark.parametrize('changes',[
    dict(player_id='1',agent='omen',team='A',identity_reviewed=False),
    dict(player_id='1',agent='tejo',team='A',identity_reviewed=True),
    dict(player_id='1',agent='omen',team='B',identity_reviewed=True),
    dict(player_id=None,agent='omen'),
    dict(occlusion='unknown'),
])
def test_identity_and_visibility_validation(tmp_path,changes):
    data=packet(tmp_path);data['reviews'][0]['annotations'][0].update(changes)
    with pytest.raises(ValueError):
        send(tmp_path,data)
    assert not (tmp_path/'train-human-reviews.json').exists()


def test_import_is_atomic_and_unknown_frames_cannot_poison_labels(tmp_path):
    data=packet(tmp_path)
    bad=copy.deepcopy(data['reviews'][0]);bad['id']='foreign';data['reviews'].append(bad)
    with pytest.raises(ValueError):
        send(tmp_path,data)
    assert not (tmp_path/'train-human-reviews.json').exists()


def test_uncertain_excluded_and_confirmed_identity_retained(tmp_path):
    data=packet(tmp_path);r=data['reviews'][0]
    r.update(status='uncertain',fully_checked=False,note='Map absent')
    send(tmp_path,data)
    with pytest.raises(ValueError):
        review.freeze(tmp_path)
    r.update(status='confirmed',fully_checked=True,reviewed_at='2026-10-20T00:01:00Z')
    r['annotations'][0].update(player_id='1',agent='omen',team='A',identity_reviewed=True)
    send(tmp_path,data)
    frozen=review.freeze(tmp_path)
    from pathlib import Path
    manifest=json.loads((Path(frozen['snapshot'])/'manifest.json').read_text())
    assert manifest['rows'][0]['review']['annotations'][0]['player_id']=='1'
