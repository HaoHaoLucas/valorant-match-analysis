import torch
from PIL import Image
import pytest

from src.vod_enrichment.agent_identity_bundle_loader import PREPROCESSING_CONTRACT, file_sha256
from src.vod_enrichment.agent_identity_bundle_train import (
    BACKGROUND_FORMAT, BundleIdentityModel, FORMAT, NORMALIZATION, load_package, masked_losses,
    normalize, sampling_weights,
)


def test_masks_exclude_unknown_and_weak_weight_is_effective():
    logits = torch.tensor([[3., 0.], [0., 3.], [100., -100.]], requires_grad=True)
    readable = torch.tensor([0., 90., 0.], requires_grad=True)
    batch = dict(identity_mask=torch.tensor([True, True, False]),
                 readability_mask=torch.tensor([True, False, False]),
                 identity_target=torch.tensor([0, 0, -100]),
                 readability_target=torch.tensor([1., -1., -1.]),
                 sample_weight=torch.tensor([1., .5, 1.]))
    loss, identity, readability = masked_losses(dict(identity_logits=logits, readability_logits=readable), batch)
    expected = (torch.nn.functional.cross_entropy(logits[:1], torch.tensor([0])) +
                .5 * torch.nn.functional.cross_entropy(logits[1:2], torch.tensor([0]))) / 1.5
    assert torch.allclose(identity, expected)
    loss.backward()
    assert logits.grad[2].abs().sum() == 0
    assert readable.grad[1:].abs().sum() == 0
    assert readability > 0


def test_fully_masked_batch_has_finite_zero_loss_and_gradients():
    outputs = dict(identity_logits=torch.randn(2, 3, requires_grad=True), readability_logits=torch.randn(2, requires_grad=True))
    batch = dict(identity_mask=torch.tensor([False, False]), readability_mask=torch.tensor([False, False]),
                 identity_target=torch.tensor([-100, -100]), readability_target=torch.tensor([-1., -1.]),
                 sample_weight=torch.ones(2))
    loss, _, _ = masked_losses(outputs, batch)
    assert loss.item() == 0
    loss.backward()


def test_class_balancing_does_not_change_provenance():
    rows = [dict(identity_target=0, identity_mask=True, trust='public_weak'),
            dict(identity_target=0, identity_mask=True, trust='human'),
            dict(identity_target=1, identity_mask=True, trust='human'),
            dict(identity_target=-100, identity_mask=False, trust='human')]
    assert sampling_weights(rows).tolist() == [.5, .5, 1., 1.]
    assert rows[0]['trust'] == 'public_weak'


@pytest.mark.parametrize('package_format', [FORMAT, BACKGROUND_FORMAT])
def test_dynamic_classes_checkpoint_reload_and_native_inference(tmp_path, package_format):
    torch.set_num_threads(2)
    classes = ['chamber', 'omen', 'non_player']
    model = BundleIdentityModel(classes, background_specialists=package_format == BACKGROUND_FORMAT).eval()
    path = tmp_path / 'model.pt'
    metadata = dict(format=package_format, class_order=classes, normalization=NORMALIZATION,
                    preprocessing_contract=PREPROCESSING_CONTRACT, missing_target_agents=['veto'])
    torch.save(dict(metadata=metadata, model_state=model.state_dict()), path)
    predictor = load_package(path, expected_sha256=file_sha256(path))
    image = Image.new('RGB', (13, 13), (50, 120, 190))
    result = predictor.predict(image)
    assert list(result['identity_probabilities']) == classes
    assert sum(result['identity_probabilities'].values()) == pytest.approx(1.)
    assert not result['active_enabled'] and not result['calibrated']
    with pytest.raises(ValueError, match='hash mismatch'):
        load_package(path, expected_sha256='bad')
    with pytest.raises(ValueError, match='RGB square'):
        predictor.predict(Image.new('RGB', (13, 15)))
    with torch.inference_mode():
        source = torch.rand(2, 3, 128, 128)
        output = predictor.model(source)
        assert torch.equal(model(source)['identity_logits'], output['identity_logits'])
        if model.background_heads is not None:
            features = model.backbone(normalize(source))
            original = model.identity_head(features)
            assert torch.equal(output['identity_logits'][:, :-1], original[:, :-1])
            assert torch.equal(output['readability_logits'], model.readability_head(features).squeeze(-1))
            threshold = torch.logsumexp(original[:, :-1], dim=1)
            for weight in [threshold.min() - 1, threshold.max() + 1]:
                predictor.model.background_heads.weight.zero_()
                predictor.model.background_heads.bias.fill_(weight)
                expected = torch.where(weight >= threshold, original[:, -1].clamp_min(weight), original[:, -1])
                assert torch.equal(predictor.model(source)['identity_logits'][:, -1], expected)


def test_resume_mismatch_preserves_existing_receipts(tmp_path, monkeypatch):
    import src.vod_enrichment.agent_identity_bundle_train as training
    manifest = tmp_path / 'manifest.json'
    manifest.write_text('{}')
    records = tmp_path / 'records.jsonl'
    records.write_text('{}')
    out = tmp_path / 'run'
    out.mkdir()
    for name in ('run.json', 'snapshot.json', 'epochs.jsonl'):
        (out / name).write_text('preserve-existing-' + name)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    fake = type('FakeDataset', (), {
        'rows': [dict(sample_id='one', crop_sha256='a', native_crop_sha256='b', trust='human',
                      pool='strong_train', identity_mask=True, identity_target=0)],
        'classes': ['omen', 'non_player'],
        'manifest': dict(records='records.jsonl', target_agents=['omen']),
        '_path': lambda self, name: tmp_path / name,
        '__len__': lambda self: 1,
    })()
    monkeypatch.setattr(training, 'AgentIdentityBundleDataset', lambda *a, **k: fake)
    monkeypatch.setattr(training, 'VerifiedSnapshot', lambda ds: ds)
    monkeypatch.setattr(training, 'BundleIdentityModel', lambda *a, **k: torch.nn.Linear(1, 1))
    actual_hash = training.file_sha256
    monkeypatch.setattr(training, 'file_sha256', lambda path: 'f37072fd' + '0' * 56
                        if str(path).endswith('.pth') else actual_hash(path))
    resume = tmp_path / 'old.pt'
    torch.save(dict(metadata=dict(manifest_sha256='mismatch')), resume)
    with pytest.raises(ValueError, match='Resume contract mismatch'):
        training.train(manifest, out, resume=resume, device='cpu')
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
