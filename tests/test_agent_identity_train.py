"""Engineering fixtures only: no recognition accuracy/real-training claim."""
import hashlib
import json

import numpy as np
from PIL import Image
import pytest

from src.vod_enrichment import agent_identity_train as training


def row(**kwargs):
    return dict(review_state='human_verified', reviewer='fixture-reviewer', is_player=True,
                readability='readable', agent='omen', identity_eligible=True,
                alignment=dict(policy_version=training.ALIGNMENT_POLICY, accepted=True,
                               source_coordinate_space='downloaded_image_pixels',
                               center_xy=[9., 9.], diameter_px=10.,
                               ellipse_axes_px=[10., 10.], confidence=1., truncated=False,
                               geometry_verified=False, native_geometry_known=False, human_confirmed=True,
                               aligned_pixel_sha256=hashlib.sha256(str((128,128)).encode()+Image.new('RGB',(128,128),'white').tobytes()).hexdigest()), **kwargs)


def test_complete_classes_and_production_schedule():
    assert len(training.MODEL_AGENTS) == 29
    assert len(training.CLASSES) == 30
    assert {'veto', 'miks'} <= set(training.CLASSES)
    assert 'hush' not in training.CLASSES
    training.TrainConfig().validate()
    for options in ({'microbatch': 32}, {'warmup_epochs': 2}, {'seed': 12}, {'effective_batch': 16}):
        with pytest.raises(ValueError):
            training.TrainConfig(**options).validate()


def test_unreadable_players_never_background_or_identity():
    sample = row()
    sample.update(readability='unreadable', agent=None)
    assert training.targets(sample) == (-100, 0.)
    sample.update(is_player=False, agent='non_player', readability='unknown')
    assert training.targets(sample) == (29, -1.)
    sample.update(review_state='pending')
    assert training.targets(sample) == (-100, -1.)
    sample.update(review_state='human_verified', reviewer=None)
    assert training.targets(sample) == (-100, -1.)


def test_letterbox_preserves_aspect_and_context():
    image = Image.new('RGB', (40, 20), 'white')
    image.putpixel((0, 0), (255, 0, 0))
    pixels = np.array(training.letterbox_rgb(image))
    assert pixels.shape == (128, 128, 3)
    assert not pixels[:32].any() and not pixels[96:].any()
    assert pixels[32, 0, 0] == 255
    assert training.preprocess(training.letterbox_rgb(image)).shape == (3, 128, 128)
    with pytest.raises(ValueError, match='standardized'):
        training.preprocess(image)


def test_manifest_crop_and_hash_use_same_pixels(tmp_path):
    image = Image.new('RGB', (40, 20), 'red')
    path = tmp_path/'frame.png'
    image.save(path)
    crop = image.crop((3, 4, 12, 15))
    sample = dict(sample_id='fixture', image_path=str(path), image_sha256=training.sha256(path),
                  bbox_xyxy=[3, 4, 12, 15], pixel_sha256=hashlib.sha256(str(crop.size).encode()+crop.tobytes()).hexdigest(),
                  crop_route='negative_raw_bbox')
    assert training.load_crop(sample).size == (128, 128)
    sample['bbox_xyxy'] = [0, 0, 8, 8]
    with pytest.raises(ValueError, match='pixel hash'):
        training.load_crop(sample)


def test_first_pass_uses_unique_reviewed_quota_and_validation(monkeypatch):
    # Even 3,000 repeated rows cannot satisfy the unique crop quota.
    audit = dict(errors=[], readiness={a: dict(train=1, first_pass_missing=99, validation=0) for a in training.MODEL_AGENTS})
    monkeypatch.setattr(training, 'audit_manifest', lambda *a, **k: audit)
    manifest = dict(samples=[dict(row(), split='train') for _ in range(3000)])
    report = training.training_readiness(manifest)
    assert report['status'] == 'blocked'
    assert any('unique pixels' in str(e) for e in report['errors'])
    assert any('validation has no support' in str(e) for e in report['errors'])


def test_real_empty_readiness_is_failclosed():
    report = training.training_readiness(dict(version='agent-identity-data-1', samples=[]))
    assert report['status'] == 'blocked'
    assert any('miks' in str(e) for e in report['errors'])
    assert any('veto' in str(e) for e in report['errors'])


def test_loss_masks_unreadable_identity_but_supervises_readability():
    import torch
    logits = torch.zeros((2, 30), requires_grad=True)
    readable = torch.zeros(2, requires_grad=True)
    loss = training.multitask_loss((logits, readable, None), torch.tensor([-100, 2]), torch.tensor([0., 1.]))
    loss.backward()
    assert logits.grad[0].abs().sum() == 0
    assert logits.grad[1].abs().sum() > 0
    assert readable.grad[0] > 0 and readable.grad[1] < 0


def test_class_balanced_sampler_equalizes_identity_classes():
    rows = [row() for _ in range(5)]
    other = row(); other['agent'] = 'veto'
    rows.append(other)
    weights = training.balanced_weights(rows)
    assert sum(weights[:5]) == pytest.approx(weights[5])


def test_resnet_forward_backward_package_roundtrip_and_hash_guard(tmp_path):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = training.build_model(imagenet=False)
    model.eval()
    images = torch.randn(2, 3, 128, 128)
    outputs = model(images)
    assert outputs[0].shape == (2, 30)
    assert outputs[1].shape == (2,)
    assert outputs[2].shape == (2, 512)
    training.multitask_loss(outputs, torch.tensor([0, -100]), torch.tensor([1., 0.])).backward()
    assert model.readability.weight.grad.abs().sum() > 0
    training.export_package(model, tmp_path, architecture='resnet18', provenance={'kind': 'synthetic_engineering_fixture'})
    predictor = training.Predictor(tmp_path)
    output = predictor.predict(Image.new('RGB', (128, 128), 'white'), standardized=True, alignment=row()['alignment'])
    assert output['accepted'] is False and output['rejection_reason'] == 'uncalibrated'
    assert len(output['class_scores']) == 30 and len(output['embedding']) == 512
    assert sum(output['class_scores'].values()) == pytest.approx(1.)
    assert 'uid' not in output
    with (tmp_path/'model.pt').open('ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(ValueError, match='weights hash'):
        training.Predictor(tmp_path)


def test_convnext_candidate_forward_same_preprocessing():
    import torch
    torch.set_num_threads(2)
    model = training.build_model('convnext_tiny', imagenet=False).eval()
    with torch.inference_mode():
        result = model(training.preprocess(Image.new('RGB', (128, 128))).unsqueeze(0))
    assert result[0].shape == (1, 30) and result[2].shape == (1, 768)


def test_yolo_does_not_convert_crops_or_load_gpu_for_missing_frames(tmp_path):
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps({'samples': [row()]}))
    with pytest.raises(ValueError, match='full frames'):
        training.train_yolo(path, 'exports/vod_enrichment/agent-identity-test-not-created', weights='missing.pt')


def test_validation_cannot_mask_missing_class():
    import torch
    model = training.build_model(imagenet=False).eval()
    loader = [(torch.randn(1, 3, 128, 128), torch.tensor([0]), None)]
    with pytest.raises(ValueError, match='missing a class'):
        training.validation_macro_accuracy(model, loader, 'cpu')


def test_predict_freezes_pixels_without_accessing_reference_fields(tmp_path, monkeypatch):
    image = Image.new('RGB', (18, 18), 'red')
    image_path = tmp_path/'image.png'; image.save(image_path)
    pixel_hash = hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()

    class ReferenceGuard(dict):
        def __getitem__(self, key):
            if key in ('agent', 'readability', 'is_player', 'identity_eligible'):
                raise AssertionError('Reference field accessed during prediction')
            return super().__getitem__(key)

        def get(self, key, default=None):
            if key in self:
                return self[key]
            return default

    class PixelPredictor:
        metadata = dict(weights_sha256='fixture')
        policy = dict(status='uncalibrated')

        def __init__(self, *args, **kwargs):
            pass

        def predict(self, image, **geometry):
            assert geometry['standardized'] is True
            return dict(predicted_agent='miks', accepted=False, confidence=.1)

    samples = [ReferenceGuard(sample_id='fixture', split='independent_test', image_path=str(image_path),
                              image_sha256=training.sha256(image_path), pixel_sha256=pixel_hash,
                              crop_route='negative_raw_bbox',
                              agent='hidden-reference', readability='hidden-reference')]
    package = tmp_path/'package'; package.mkdir(); (package/'package.json').write_text('{}')
    manifest = tmp_path/'manifest.json'; manifest.write_text('{}')
    monkeypatch.setattr(training, 'read_json', lambda path: dict(samples=samples))
    monkeypatch.setattr(training, 'Predictor', PixelPredictor)
    monkeypatch.setattr(training, 'require_ignored_output', lambda path: path)
    metadata = training.predict_manifest(package, manifest, tmp_path/'predictions')
    assert metadata['reference_fields_accessed'] is False
    assert metadata['predictions_sha256'] == training.sha256(tmp_path/'predictions'/'predictions.json')


def test_yolo_prepares_exhaustive_full_frames_and_preserves_29_ids(tmp_path, monkeypatch):
    frames = []
    for split, color, series in [('train', 'red', 'fixture-train'), ('validation', 'blue', 'fixture-val')]:
        path = tmp_path/(split+'.png')
        Image.new('RGB', (640, 640), color).save(path)
        annotations = [dict(agent=agent, bbox_xyxy=[1, 2, 20, 30], geometry_eligible=True,
                            review_state='human_verified') for agent in training.MODEL_AGENTS]
        frames.append(dict(image_path=str(path), image_sha256=training.sha256(path), split=split,
                           group_id=series, series_id=series, previously_used=False, reviewer='fixture',
                           complete_annotations=True, geometry_eligible=True, review_state='human_verified',
                           annotations=annotations))
    manifest = tmp_path/'frames.json'; manifest.write_text(json.dumps(dict(yolo_frames=frames)))
    monkeypatch.setattr(training, 'require_ignored_output', lambda path: path)
    dataset = training.prepare_yolo(manifest, tmp_path/'dataset')
    config = json.loads(dataset.read_text())
    assert len(config['names']) == 29
    labels = (tmp_path/'dataset/labels/train/0000000.txt').read_text().splitlines()
    assert len(labels) == 29 and labels[-1].startswith('28 ')


def test_unaligned_players_are_masked_and_explicit_negatives_keep_own_route():
    sample = row(); sample['alignment'] = None
    assert training.targets(sample) == (-100, -1.)
    sample.update(crop_route='negative_raw_bbox')
    assert training.targets(sample) == (-100, -1.)  # raw route cannot bypass positive gate
    sample.update(readability='unreadable')
    assert training.targets(sample) == (-100, 0.)
    sample.update(is_player=False, agent='non_player', readability='unknown')
    assert training.targets(sample) == (29, -1.)


def test_review_training_pre_normalization_pixels_identical_and_no_raw_fallback(tmp_path, monkeypatch):
    from src.vod_enrichment.agent_identity_geometry import render_aligned_crop
    values = np.arange(160*160*3, dtype=np.uint8).reshape(160, 160, 3)
    source = Image.fromarray(values)
    path = tmp_path/'source.png'; source.save(path)
    bbox = [50, 55, 100, 105]
    crop = source.crop(bbox)
    sample = row(sample_id='geometry-fixture', image_path=str(path), image_sha256=training.sha256(path),
                 bbox_xyxy=bbox, pixel_sha256=hashlib.sha256(str(crop.size).encode()+crop.tobytes()).hexdigest())
    sample['alignment'].update(center_xy=[76., 81.], diameter_px=30., ellipse_axes_px=[30., 30.])
    review_pixels = render_aligned_crop(source, sample)
    sample['alignment']['aligned_pixel_sha256'] = hashlib.sha256(str(review_pixels.size).encode()+review_pixels.tobytes()).hexdigest()
    assert training.load_crop(sample).tobytes() == review_pixels.tobytes()
    captured = []
    monkeypatch.setattr(training, 'preprocess', lambda image, **kwargs: captured.append(image.tobytes()) or 'tensor')
    assert training.CropDataset([sample])[0][0] == 'tensor'
    assert captured == [review_pixels.tobytes()]
    sample['alignment']['aligned_pixel_sha256'] = 'corrupted'
    with pytest.raises(ValueError, match='aligned pixel hash'):
        training.load_crop(sample)
    sample['alignment']['accepted'] = False
    sample['alignment']['human_confirmed'] = False
    with pytest.raises(ValueError, match='alignment'):
        training.load_crop(sample)


def test_predict_standardized_input_does_not_crop_twice_and_raw_requires_geometry(monkeypatch):
    import torch
    class TinyModel(torch.nn.Module):
        def forward(self, tensor):
            return torch.zeros(1, 30), torch.zeros(1), torch.zeros(1, 4)
    predictor = training.Predictor.__new__(training.Predictor)
    predictor.model = TinyModel(); predictor.device = 'cpu'; predictor.policy = dict(status='uncalibrated', temperature=1.)
    image = Image.new('RGB', (128, 128), 'green')
    monkeypatch.setattr(training, 'render_aligned_crop', lambda *args: pytest.fail('double crop'))
    alignment = row()['alignment']
    alignment['aligned_pixel_sha256'] = hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
    assert predictor.predict(image, standardized=True, alignment=alignment)['rejection_reason'] == 'uncalibrated'
    alignment['human_confirmed'] = False
    assert predictor.predict(image, standardized=True, alignment=alignment)['rejection_reason'] == 'geometry_unconfirmed'
    with pytest.raises(ValueError, match='alignment'):
        predictor.predict(image)
    negative = predictor.predict(image, standardized=True, crop_route='negative_raw_bbox')
    assert negative['accepted'] is False and negative['rejection_reason'] == 'unaligned_negative_crop'


def test_legacy_preprocessing_explicitly_rejected(tmp_path):
    (tmp_path/'package.json').write_text(json.dumps(dict(preprocessing=dict(version='context-letterbox-rgb128-1'))))
    with pytest.raises(ValueError, match='legacy packages'):
        training.Predictor(tmp_path)


def test_machine_alignment_proposal_cannot_supervise_identity_or_claim_verified_geometry():
    sample = row()
    sample['alignment'].update(human_confirmed=False, geometry_verified=False)
    assert training.alignment_renderable(sample)
    assert not training.alignment_accepted(sample)
    assert training.targets(sample) == (-100, -1.)
    assert sample['alignment']['geometry_verified'] is False
