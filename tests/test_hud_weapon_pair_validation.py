import json
from types import SimpleNamespace
import pytest
import src.vod_enrichment.hud_weapon_pair_validation as validation


def test_shadow_validation_rejects_training_source_overlap_before_scoring(tmp_path,monkeypatch):
    assets=tmp_path/'assets.json';assets.write_text(json.dumps({'broadcast_templates':[{'asset_id':'same-video'}]}))
    refs=tmp_path/'refs.json';refs.write_text(json.dumps({'references':[{'asset_id':'same-video','split':'calibration'}]}))
    predictions=tmp_path/'predictions.json';predictions.write_text(json.dumps({'rows':[]}))
    monkeypatch.setattr(validation,'WeaponReader',lambda *args:SimpleNamespace())
    with pytest.raises(ValueError,match='overlaps training'):validation.run(predictions,refs,assets,tmp_path/'output')
    assert not (tmp_path/'output').exists()


def test_shadow_validation_rejects_training_references_without_relabeling(tmp_path,monkeypatch):
    assets=tmp_path/'assets.json';assets.write_text(json.dumps({'broadcast_templates':[]}))
    refs=tmp_path/'refs.json';refs.write_text(json.dumps({'references':[{'asset_id':'new-video','split':'train'}]}))
    predictions=tmp_path/'predictions.json';predictions.write_text(json.dumps({'rows':[]}));original=refs.read_bytes()
    monkeypatch.setattr(validation,'WeaponReader',lambda *args:SimpleNamespace())
    with pytest.raises(ValueError,match='Held-out'):validation.run(predictions,refs,assets,tmp_path/'output')
    assert refs.read_bytes()==original
