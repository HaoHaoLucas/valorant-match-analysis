import json
import numpy as np
import pytest

from src.vod_enrichment import trajectory_identity_anchors as anchors


def test_actual_scan_proposals_never_invent_player_bindings(tmp_path, monkeypatch):
    pytest.importorskip('cv2')
    media = tmp_path/'source.mp4'; media.write_bytes(b'fixture')
    def frames(*args, **kwargs):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[40:55, 40:55] = [0, 0, 255]
        yield kwargs.get('start_ms', 0)+100, image
    monkeypatch.setattr(anchors, 'sampled_crops', frames)
    source = dict(media_path=str(media), map_uid='m1', roster=[{'player_uid':'p1'}],
                  registration={'rect':[0, 0, 100, 100], 'homography':np.eye(3).tolist()})
    result = anchors.scan_identity_anchors(source, tmp_path/'out', dense_windows=1)
    assert result['schema_version'] == 'identity-anchor-set-1'
    assert result['by_player'] == {'p1': []}
    assert result['scan']['decoded_samples'] == {'coarse':1, 'dense':1}
    assert result['candidates']
    assert all(c['player_uid'] is None and not c['verified'] and not c['training_allowed'] for c in result['candidates'])
    assert json.loads((tmp_path/'out/anchor-set.json').read_text())['status'].startswith('awaiting_human')


def test_layout_gate_never_promotes_unconfirmed_map_time(tmp_path, monkeypatch):
    cv2 = pytest.importorskip('cv2')
    from src.vod_enrichment import smoke_layout
    raw = tmp_path/'raw'; (raw/'frames').mkdir(parents=True)
    image = np.zeros((100,100,3),dtype=np.uint8); image[40:55,40:55]=[0,0,255]
    for pts in (1000.,2000.,10000.):
        cv2.imwrite(str(raw/'frames'/f'{pts}.png'), image)
    doc=dict(media_sha256='fixture',candidates=[],by_player={'p1':[]},unbound_candidate_ids=[],scan={})
    (raw/'anchor-set.json').write_text(json.dumps(doc))
    (raw/'scan-ledger.jsonl').write_text('\n'.join(json.dumps({'phase':'coarse','video_ms':p}) for p in (1000.,2000.,10000.)))
    monkeypatch.setattr(smoke_layout,'template',lambda *a:None)
    monkeypatch.setattr(smoke_layout,'check',lambda *a:{'coordinate_transform_valid':True,'score':.5})
    source={'registration':{'rect':[0,0,100,100],'homography':np.eye(3).tolist()}}
    result=anchors.gate_anchor_layout(raw/'anchor-set.json',source,tmp_path/'gated',
        confirmed_intervals=[{'start_ms':900,'end_ms':1100,'round_uid':'r2'}])
    assert len(result['candidates'])==1
    assert result['candidates'][0]['video_ms']==1000
    assert len(result['partitions']['template_match_map_time_unconfirmed'])==2
    assert all(not p['verified'] and p['between_sample_validity']=='unknown' for p in result['map_interval_proposals'])
    assert len(result['map_interval_proposals'])==2  # eight-second unknown gap remains separate
