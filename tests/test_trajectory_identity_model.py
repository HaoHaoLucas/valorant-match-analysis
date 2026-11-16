import numpy as np

from src.vod_enrichment.trajectory_identity_model import audit_training_manifest, grouped_evaluation


def test_protected_and_machine_labels_cannot_supply_missing_classes():
    def row(sid, **kw):
        return dict(sample_id=sid, map_id='270-m1', round_num=2, split='train',
            group_id='270-m1-r002', image_sha256=sid, label='chamber',
            purpose='agent_classifier', reviewer='human', reviewer_type='human',
            verified=True, visually_identifiable=True, **kw)
    a = row('a'); a['round_num'] = 13
    b = row('b'); b['label_source'] = 'machine_proposal'
    c = row('c'); c['map_id'] = '274-m2'
    result, eligible = audit_training_manifest({'samples': [a, b, c]})
    assert not eligible
    assert 'chamber' in result['missing_classes']
    assert not result['training_ready_nine_classes']


def test_single_event_group_is_not_a_valid_holdout_measurement():
    result = grouped_evaluation(np.eye(2), ['omen', 'viper'], ['r2', 'r2'])
    assert result['accuracy'] is None
    assert result['supported_accuracy'] is None
    assert result['status'] == 'insufficient_event_groups'
    assert all(r['predicted'] is None for r in result['predictions'])


def test_group_holdout_excludes_every_neighboring_crop():
    features = np.array([[1., 0.], [1., 0.], [0., 1.]])
    result = grouped_evaluation(features, ['omen', 'omen', 'viper'], ['r2', 'r2', 'r3'])
    assert [r['predicted'] for r in result['predictions'] if r['event_group']=='r2'] == ['viper', 'viper']
    assert result['expected_class_unsupported'] == 3
