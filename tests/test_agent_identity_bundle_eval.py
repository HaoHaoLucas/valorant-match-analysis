import pytest

from src.vod_enrichment.agent_identity_bundle_eval import summarize


CLASSES = ['chamber', 'sova', 'non_player']


def row(sid, **changes):
    r = dict(sample_id=sid, split='train', trust='human', pool='strong_train',
             identity_mask=True, identity_target=0, agent='chamber', is_player=True,
             readability_mask=True, readability_target=1.)
    r.update(changes)
    return r


def prediction(agent='chamber', readable=.9):
    return dict(predicted_class=agent, readability_probability=readable, confidence=.8)


def test_masks_unknown_is_not_negative_and_weak_not_readability_truth():
    rows = [row('unknown', agent=None, identity_mask=False, identity_target=-100,
                pool='readability'),
            row('weak', trust='public_weak', pool='weak_train', readability_mask=False,
                readability_target=-1.),
            row('negative', is_player=False, agent=None, pool='negative',
                identity_target=2, readability_mask=False, readability_target=-1.)]
    pred = {'unknown': prediction('sova'), 'weak': prediction(readable=.1),
            'negative': prediction('non_player', .99)}
    result = summarize(rows, pred, CLASSES)['sections']
    assert result['human_training_diagnostic']['identity_supervised'] == 0
    assert result['readability_training_observation']['readability_supervised'] == 1
    assert result['weak_training_label_agreement']['readability_supervised'] == 0
    assert result['negative_training_observation']['readability_supervised'] == 0


def test_development_separate_and_absent_classes_null():
    rows = [row('train'), row('dev', split='development', pool='development')]
    report = summarize(rows, {'train': prediction(), 'dev': prediction('sova')}, CLASSES)
    assert report['sections']['human_training_diagnostic']['identity_correct'] == 1
    dev = report['sections']['human_development_observation']
    assert dev['identity_correct'] == 0
    assert dev['per_class'][0]['confusions'] == {'sova': 1}
    assert dev['per_class'][1]['accuracy'] is None
    assert 'macro_accuracy' not in dev
    assert report['independent_benchmark'] is False


def test_class_order_and_sample_identity_strict():
    rows, pred = [row('x')], {'x': prediction()}
    with pytest.raises(ValueError, match='Class order'):
        summarize(rows, pred, ['sova', 'chamber', 'non_player'])
    with pytest.raises(ValueError, match='outside model'):
        summarize(rows, {'x': prediction('veto')}, CLASSES)
    with pytest.raises(ValueError, match='sample IDs'):
        summarize(rows, {'other': prediction()}, CLASSES)
    with pytest.raises(ValueError, match='metadata'):
        summarize(rows, pred, ['chamber', 'non_player', 'sova'])
