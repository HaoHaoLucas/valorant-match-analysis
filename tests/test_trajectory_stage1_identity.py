import json
import pytest
from src.vod_enrichment import trajectory_stage1_identity as identity


def test_unreviewed_manifest_cannot_train(tmp_path):
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps({'samples':[{'sample_id':'unreviewed'}]}))
    with pytest.raises(ValueError, match='unverified label'):
        identity.train(path, tmp_path/'candidate')
    assert not (tmp_path/'candidate').exists()


def test_texture_excludes_ring():
    import numpy as np
    first = np.full((64,64,3),120,dtype=np.uint8)
    second = first.copy()
    second[:6] = (0,0,255)
    second[-6:] = (255,0,0)
    assert np.array_equal(identity.texture(first),identity.texture(second))
    assert np.array_equal(identity.texture(first)[:,:,0],identity.texture(first)[:,:,2])


def test_review_options_are_explicit():
    from pathlib import Path
    code = Path(identity.__file__).read_text(encoding='utf-8')
    assert '可辨认：确认下方特工' in code
    assert 'class="agent"' in code


def test_review_import_preserves_human_record_and_excludes_unclear(tmp_path):
    image=tmp_path/'crop.png';image.write_bytes(b'fixed crop bytes')
    def row(sid):
        return dict(sample_id=sid,map_id='270-m1',round_num=2,split='train',
            group_id='r2',image_path=str(image),image_sha256=identity.digest(image),
            purpose='agent_classifier',label='unknown',verified=False)
    original={'reference':{'sha256':'ref'},'samples':[row('clear'),row('unclear')]}
    batch=tmp_path/'batch';batch.mkdir()
    (batch/'review-manifest.json').write_text(json.dumps(original))
    reviewed=json.loads(json.dumps(original))
    for r in reviewed['samples']:
        r.update(verified=True,reviewer='human',reviewer_type='human')
    reviewed['samples'][0].update(label='omen',review_decision='clear',visually_identifiable=True)
    reviewed['samples'][1].update(review_decision='unclear',visually_identifiable=False)
    source=tmp_path/'human.json';source.write_text(json.dumps(reviewed))
    result=identity.import_reviews(source,batch,tmp_path/'accepted')
    assert len(result['samples'])==1
    assert result['excluded'][0]['reason']=='real_player_agent_unreadable'
    assert (tmp_path/'accepted/human-reviews.json').read_bytes()==source.read_bytes()
    reviewed['samples'][0]['round_num']=13
    source.write_text(json.dumps(reviewed))
    with pytest.raises(ValueError,match='protected sample metadata'):
        identity.import_reviews(source,batch,tmp_path/'tampered')


def test_template_feature_never_turns_constant_crop_into_confidence():
    import numpy as np
    from src.vod_enrichment.trajectory_stage1_templates import feature
    image=np.full((23,23,3),127,dtype=np.uint8)
    assert np.all(feature(image)==0)


def test_agent_assignment_requires_unambiguous_named_hud_team():
    from types import SimpleNamespace
    bind=identity.bind_agent
    roster=[SimpleNamespace(agent='omen',team_uid='a',player_uid='p1'),
            SimpleNamespace(agent='omen',team_uid='b',player_uid='p2')]
    args=dict(threshold=.6,margin=.1)
    scores={'omen':.8,'viper':.4}
    assert bind(scores,roster,{'label':'red'},{'red':{'a'}},**args)['player_uid']=='p1'
    assert bind(scores,roster,{'label':None},{'red':{'a'}},**args)['player_uid'] is None
    assert bind(scores,roster,{'label':'red'},{'red':{'a','b'}},**args)['player_uid'] is None
    assert bind(scores,roster,{'label':'red'},{'red':{'a'},'teal':{'a'}},**args)['player_uid'] is None
    assert bind({'non_player':.9,'omen':.1},roster,{'label':'red'},{'red':{'a'}},**args)['player_uid'] is None
    assert bind({'omen':.8,'viper':.79},roster,{'label':'red'},{'red':{'a'}},**args)['player_uid'] is None
