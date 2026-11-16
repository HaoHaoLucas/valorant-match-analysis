import json
from pathlib import Path
import pytest

from src.vod_enrichment import omen_center_evaluate as evaluation


def test_evaluation_uses_raw_automation_retains_unknown_and_penalizes_conflicts(tmp_path, monkeypatch):
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    package = Path(evaluation.__file__).parent
    save(tmp_path/'validation/omen-centers/frozen-algorithm.json', {
        'detector_digest': evaluation.store.digest((package/'smoke_centers.py').read_text(encoding='utf-8')),
        'association_digest': evaluation.store.digest((package/'omen_positions.py').read_text(encoding='utf-8')),
        'position_version': 'test-version'})
    reference = tmp_path/'references.json'
    save(reference, {'scope': 'test', 'references': [
        {'map_id': '270-m1', 'round_num': n, 'landing_reference': None if n == 3 else [20, 30],
         'reference_video_ms': 1000, 'source_pts': [0, 1000], 'owner_reference': 'one'} for n in (1, 2, 3)]})
    save(tmp_path/'configs/270-m1.json', {'minimap': {'rect': [0, 0, 100, 100]}})
    def candidate(identifier, cast):
        return {'id': identifier, 'landing_status': 'body_supported',
                'samples': [{'point': [20, 30], 'video_ms': 1000}],
                'association': {'candidate_cast_ids': [cast], 'status': 'inferred'}}
    for n, candidates in [(1, []), (2, [candidate('right', 'c1'), candidate('wrong', 'c2')])]:
        folder = evaluation.store.round_dir('270-m1', n, tmp_path)
        save(folder/'smoke-positions.json', {'version': 'test-version', 'smoke_position_candidates': candidates})
        # A corrected published record must never boost the automatic score.
        save(folder/'published.json', {'smoke_position_candidates': [candidate('manual-correct', 'c1')]})
    monkeypatch.setattr(evaluation, 'context', lambda *args: {'casts': [
        {'id': 'c1', 'player_id': 'one'}, {'id': 'c2', 'player_id': 'two'}]})
    monkeypatch.setattr(evaluation, 'inverse_points', lambda points, cfg: points)
    result = evaluation.evaluate_launch(reference, tmp_path)
    assert result['sample_rounds'] == 3
    assert result['unknown_reference_episodes'] == 1
    assert result['center_detected'] == 1
    assert result['owner_correct'] == 0
    assert result['owner_wrong_or_conflicting'] == 1
    assert result['owner_unknown'] == 1
    assert result['false_positive_rate'] is None

    # A new algorithm uses the old references only as regression evidence;
    # it must not overwrite or relabel the frozen experiment.
    frozen_output=(tmp_path/'reports/omen-center-launch-regression.json').read_bytes()
    from src.vod_enrichment.omen_positions import VERSION
    for n in (1,2):
        path=evaluation.store.round_dir('270-m1',n,tmp_path)/'smoke-positions.json'
        overlay=json.loads(path.read_text());overlay['version']=VERSION;save(path,overlay)
    with pytest.raises(ValueError,match='requested algorithm version'):
        evaluation.evaluate_launch(reference,tmp_path)
    updated=evaluation.evaluate_launch(reference,tmp_path,candidate=True)
    assert updated['evaluation_kind']=='reused_reference_regression_not_blind_acceptance'
    assert (tmp_path/'reports/omen-center-launch-regression.json').read_bytes()==frozen_output
    assert (tmp_path/'reports/omen-center-launch-candidate.json').exists()
