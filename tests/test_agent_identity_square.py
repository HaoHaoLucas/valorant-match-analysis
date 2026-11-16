import copy

import numpy as np
from PIL import Image
import pytest

from src.vod_enrichment import agent_identity_square as square


def row(sid='one', box=(10, 10, 30, 40)):
    return dict(sample_id=sid, bbox_xyxy=list(box))


def detection(x, y, score=0.9):
    return dict(box=[x-2, y-2, x+2, y+2], score=score)


def test_matching_quarantines_multiple_centers_and_shared_center():
    assert square.match_centers([row()], [detection(19, 25), detection(21, 25)])[0]['status'] == 'ambiguous_multiple_centers'
    matches = square.match_centers([row(), row('two', (11, 11, 31, 41))], [detection(20, 25)])
    assert all(m['status'] == 'ambiguous_shared_center' for m in matches)
    # A box that fails the distance gate still makes a shared detection ambiguous.
    matches = square.match_centers([row(), row('two', (19, 24, 39, 54))], [detection(20, 25)])
    assert matches[0]['status'] == 'ambiguous_shared_center'


def test_missing_or_off_center_detection_never_uses_label_center():
    assert square.match_centers([row()], [])[0] == dict(status='unmatched_no_center')
    assert square.match_centers([row()], [detection(11, 11)])[0]['status'] == 'unmatched_distance_gate'
    matched = square.match_centers([row()], [detection(21.5, 26.25)])[0]
    assert matched['status'] == 'matched'
    assert matched['center_xy'] == [21.5, 26.25]


@pytest.mark.parametrize('box,center', [([0, 0, 25, 36], [11.7, 17.3]),
                                       ([10.2, 20.8, 30.1, 80.5], [22.5, 51.1]),
                                       ([1, 1, 3, 3], [1, 1])])
def test_geometry_contains_label_and_preserves_center_with_half_pixel_rounding(box, center):
    bounds = square.square_geometry(box, center)
    assert bounds[2]-bounds[0] == bounds[3]-bounds[1]
    assert bounds[0] <= box[0] and bounds[1] <= box[1]
    assert bounds[2] >= box[2] and bounds[3] >= box[3]
    assert bounds[2]-bounds[0] >= max(box[2]-box[0], box[3]-box[1])*1.3
    assert abs((bounds[0]+bounds[2])/2-center[0]) <= 0.5
    assert abs((bounds[1]+bounds[3])/2-center[1]) <= 0.5


def test_native_crop_preserves_pixels_and_uses_only_neutral_padding():
    pixels = np.arange(6*8*3, dtype=np.uint8).reshape(6, 8, 3)
    result, padding = square.native_square(Image.fromarray(pixels), [-2, -1, 8, 9])
    actual = np.asarray(result)
    assert result.size == (10, 10) and padding == [2, 1, 0, 3]
    assert np.array_equal(actual[1:7, 2:10], pixels)
    assert np.all(actual[:1] == 127) and np.all(actual[7:] == 127)
    assert np.all(actual[:, :2] == 127)


def setup_run(tmp_path, monkeypatch):
    from src.vod_enrichment import trajectory_stage1_video as video
    pixels = np.random.default_rng(4).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    image = tmp_path/'input.png'
    Image.fromarray(pixels).save(image)
    samples = [dict(row(), image_path=str(image), image_sha256=square.digest(image),
                    agent=None, identity_eligible=False, geometry_eligible=False,
                    native_coordinates_recoverable=False, review_state='pending')]
    manifest = tmp_path/'source.json'
    square.write(manifest, dict(version='original', samples=samples))
    provenance = dict(model_sha256='test-model')
    monkeypatch.setattr(square, 'load_candidate', lambda _: ({}, provenance))
    calls = []
    monkeypatch.setattr(video, '_load_detector', lambda _: object())
    def detect(model, frame, device):
        assert np.array_equal(frame, pixels[:, :, ::-1])
        calls.append(1)
        return [detection(21, 26, 0.6)]
    monkeypatch.setattr(video, '_detect', detect)
    return manifest, samples, calls, pixels


def test_end_to_end_source_metadata_lossless_crop_and_cache(tmp_path, monkeypatch):
    manifest, samples, calls, pixels = setup_run(tmp_path, monkeypatch)
    before = copy.deepcopy(samples)
    out = tmp_path/'out'
    report = square.run(manifest=manifest, out=out, active='unused')
    result = square.read(out/'candidate.json')
    assert report['matched'] == 1 and len(calls) == 1
    assert report['matched_confidence_strata'] == {'candidate_0.25_to_0.75': 1}
    assert report['high_confidence_crop_candidates'] == 0
    assert report['low_confidence_crops_require_review'] == 1
    assert result['square_high_confidence_sample_ids'] == []
    derived = result['samples'][0].pop('square_crop')
    assert derived['confidence_tier'] == 'review_required'
    assert result['samples'] == before
    assert square.read(manifest)['samples'] == before
    bounds = derived['integer_bbox_xyxy']
    with Image.open(derived['path']) as crop:
        assert np.array_equal(np.asarray(crop), pixels[bounds[1]:bounds[3], bounds[0]:bounds[2]])
    assert derived['sha256'] == square.digest(derived['path'])
    assert 'image-rendering:pixelated' in (out/'gallery.html').read_text(encoding='utf-8')
    cached = square.run(manifest=manifest, out=tmp_path/'cached', active='unused', detections=out/'detections.json')
    assert cached['cached_images'] == 1 and cached['inference_images'] == 0 and len(calls) == 1
    with pytest.raises(ValueError, match='new or empty'):
        square.run(manifest=manifest, out=out, active='unused')


def test_cache_rejects_model_mismatch(tmp_path, monkeypatch):
    manifest, _, _, _ = setup_run(tmp_path, monkeypatch)
    receipt = tmp_path/'bad-cache.json'
    square.write(receipt, dict(version='agent-identity-square-detections-1', model={'model_sha256': 'wrong'}))
    with pytest.raises(ValueError, match='provenance mismatch'):
        square.run(manifest=manifest, out=tmp_path/'out', active='unused', detections=receipt)


def test_source_hash_mismatch_fails_before_inference(tmp_path, monkeypatch):
    manifest, _, calls, _ = setup_run(tmp_path, monkeypatch)
    content = square.read(manifest)
    content['samples'][0]['image_sha256'] = 'wrong'
    square.write(manifest, content)
    with pytest.raises(ValueError, match='Source image hash mismatch'):
        square.run(manifest=manifest, out=tmp_path/'out', active='unused')
    assert calls == []


def test_cached_detection_validation_rejects_invalid_boxes_and_scores():
    with pytest.raises(ValueError):
        square.validate_detections([detection(1, 1)], 64, 64, 0.25)
    with pytest.raises(ValueError):
        square.validate_detections([detection(20, 20, 0.1)], 64, 64, 0.25)


def test_source_bbox_pixel_hash_drift_rejected_before_inference(tmp_path, monkeypatch):
    manifest, _, calls, _ = setup_run(tmp_path, monkeypatch)
    content = square.read(manifest)
    content['samples'][0]['pixel_sha256'] = 'wrong'
    square.write(manifest, content)
    with pytest.raises(ValueError, match='bbox pixel hash mismatch'):
        square.run(manifest=manifest, out=tmp_path/'out', active='unused')
    assert not calls


def test_duplicate_source_image_only_inferred_once_and_pilot_preserves_all_rows(tmp_path, monkeypatch):
    manifest, samples, calls, pixels = setup_run(tmp_path, monkeypatch)
    second = dict(samples[0], sample_id='two', bbox_xyxy=[40, 40, 60, 60])
    another_image = tmp_path/'other.png'
    Image.fromarray(pixels).save(another_image)
    third = dict(samples[0], sample_id='three', image_path=str(another_image))
    square.write(manifest, dict(samples=samples+[second, third]))
    out = tmp_path/'pilot'
    report = square.run(manifest=manifest, out=out, active='unused', limit_images=1)
    result = square.read(out/'candidate.json')
    assert len(calls) == 1 and report['total_input_images'] == 2
    assert report['scope_images'] == 1 and report['scope_samples'] == 2
    assert report['out_of_scope_samples'] == 1
    assert len(result['samples']) == 3
    assert result['samples'][1]['square_crop']['status'] == 'unmatched_no_center'
    assert result['samples'][2]['square_crop'] == dict(status='out_of_scope')
