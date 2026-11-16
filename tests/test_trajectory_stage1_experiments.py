import pytest
from src.vod_enrichment.trajectory_stage1_experiments import (
    audit_samples, detector_gate, identity_at_error_budget,
)


def sample(**changes):
    return dict(sample_id='a', map_id='270-m1', round_num=2, split='train',
        group_id='round2', image_sha256='abc', verified=True, reviewer_type='human',
        purpose='agent_classifier', label='omen', visually_identifiable=True, **changes)


def test_holdout_and_development_cannot_train():
    a = sample()
    a.update(round_num=13)
    b = sample()
    b.update(sample_id='b', map_id='274-m2', group_id='other', image_sha256='def')
    result = audit_samples([a, b])
    assert any('evaluation only' in e for e in result['errors'])
    assert any('cannot leave dev' in e for e in result['errors'])


def test_groups_and_duplicate_pixels_cannot_cross_splits():
    a, b = sample(), sample()
    b.update(sample_id='b', split='eval')
    errors = audit_samples([a, b])['errors']
    assert any('group_id crosses' in e for e in errors)
    assert any('image_sha256 crosses' in e for e in errors)


@pytest.mark.parametrize('changes', [dict(verified=False), dict(reviewer_type='assistant'),
    dict(visually_identifiable=False), dict(label='non_player'),
    dict(purpose='detector'), dict(label='unknown')])
def test_unsafe_training_labels_rejected(changes):
    row = sample()
    row.update(changes)
    assert audit_samples([row])['status'] == 'failed'


def test_confirmed_training_sample_passes():
    assert audit_samples([sample()])['status'] == 'passed'


def test_cli_manifest_audit(tmp_path, capsys):
    import json
    from src.vod_enrichment.trajectory_stage1 import main
    path = tmp_path / 'samples.json'
    path.write_text(json.dumps({'samples': [sample()]}), encoding='utf-8')
    assert main(['audit-samples', '--manifest', str(path)]) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'passed'
    row = sample()
    row['round_num'] = 13
    path.write_text(json.dumps({'samples': [row]}), encoding='utf-8')
    assert main(['audit-samples', '--manifest', str(path)]) == 2


def test_detector_requires_all_gates_and_same_evaluation():
    baseline = dict(evaluation_sha256='eval', recall=.8, false_positives_per_frame=1, center_p95_px=3)
    improved = dict(baseline, false_positives_per_frame=.5)
    assert detector_gate(baseline, [improved])['replace']
    for field, value in [('recall', .79), ('center_p95_px', 3.1), ('false_positives_per_frame', 1)]:
        assert not detector_gate(baseline, [dict(improved, **{field: value})])['replace']
    with pytest.raises(ValueError):
        detector_gate(baseline, [dict(improved, evaluation_sha256='different')])


def test_identity_compares_shared_error_budget_and_abstains_on_zero_coverage():
    curves = {'template': [dict(evaluation_sha256='eval', error_rate=.01, coverage=.4)],
              'resnet18': [dict(evaluation_sha256='eval', error_rate=.1, coverage=.9),
                           dict(evaluation_sha256='eval', error_rate=.01, coverage=.3)]}
    result = identity_at_error_budget(curves, error_budget=.01)
    assert result['resnet18']['coverage'] == .3
    assert result['template']['coverage'] == .4
    curves['template'][0]['coverage'] = 0
    assert identity_at_error_budget(curves, error_budget=.01)['template'] is None
