import json
import pytest
from src.vod_enrichment.recognition_samples import materialize
from src.vod_enrichment.recognition_review import sha


def test_materialization_rejects_wrong_batch_before_writing(tmp_path):
    batch = tmp_path/'batch'; batch.mkdir()
    imported = tmp_path/'import'; imported.mkdir()
    (batch/'review-manifest.json').write_text('{}')
    (imported/'human-manifest.json').write_text(json.dumps(dict(batch_manifest_sha256='wrong')))
    output = tmp_path/'output'
    with pytest.raises(ValueError, match='another review batch'):
        materialize(batch, imported, output)
    assert not output.exists()


def test_nonplayer_without_geometry_is_preserved_without_inventing_crop(tmp_path):
    batch = tmp_path/'batch'; batch.mkdir()
    imported = tmp_path/'import'; imported.mkdir()
    (batch/'review-manifest.json').write_text('{}')
    row = dict(task='agent', sample_id='negative', map_id='134-m1', split='train',
               round_num=2, prediction_seen=False, is_player=False, agent=None,
               agent_readable=False, files={}, notes='not a real icon')
    (imported/'human-manifest.json').write_text(json.dumps(dict(
        batch_manifest_sha256=sha(batch/'review-manifest.json'), samples=[row], sources={})))
    output = tmp_path/'output'
    materialize(batch, imported, output)
    result = json.loads((output/'samples.json').read_text())
    assert result['samples'] == []
    assert result['excluded'][0]['human_reference']['notes'] == 'not a real icon'
