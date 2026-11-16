import copy
import math

import numpy as np
from PIL import Image
import pytest

from src.vod_enrichment import agent_identity_compact as compact
from src.vod_enrichment import agent_identity_square as square


def fixture(tmp_path):
    pixels = np.random.default_rng(13).integers(0, 256, (80, 100, 3), dtype=np.uint8)
    path = tmp_path/'source.png'
    image = Image.fromarray(pixels)
    image.save(path)
    rows = []
    detections = []
    for name, box, center, score in [('a', [10, 10, 30, 35], [20.25, 22.75], .9),
                                      ('b', [50, 15, 70, 55], [60, 35], .5)]:
        bounds = square.square_geometry(box, center)
        old, padding = square.native_square(image, bounds)
        old_path = tmp_path/f'{name}-old.png'
        bbox_path = tmp_path/f'{name}-bbox.png'
        old.save(old_path)
        image.crop(box).save(bbox_path)
        detector_box = [center[0]-9, center[1]-9, center[0]+9, center[1]+9]
        detections.append(dict(box=detector_box, score=score))
        rows.append(dict(sample_id=name, bbox_xyxy=box, image_path=str(path),
                         image_sha256=square.digest(path), image_pixel_sha256=square.pixel_hash(image),
                         pixel_sha256=square.pixel_hash(image.crop(box)), candidate_agent='test',
                         agent=None, identity_eligible=False, geometry_eligible=False,
                         review_state='pending', native_coordinates_recoverable=False,
                         square_crop=dict(status='matched', center_xy=center, detection_index=len(detections)-1,
                                          model_sha256='pinned', detector_bbox_xyxy=detector_box,
                                          model_score=score, path=str(old_path), sha256=square.digest(old_path),
                                          size_px=old.width, padding_ltrb=padding,
                                          source_image_sha256=square.digest(path),
                                          source_bbox_crop_path=str(bbox_path), source_bbox_crop_sha256=square.digest(bbox_path),
                                          confidence_tier='high_confidence_candidate' if score >= .75 else 'review_required')))
    rows.append(dict(rows[0], sample_id='unmatched', square_crop=dict(status='ambiguous_multiple_centers')))
    receipt = dict(version='agent-identity-square-detections-1', model=dict(model_sha256='pinned'),
                   images={str(path): dict(size=list(image.size), image_sha256=square.digest(path), detections=detections)})
    square.write(tmp_path/'detections.json', receipt)
    content = dict(version='square', samples=rows, square_provenance=dict(model=receipt['model'],
                   detections_sha256=square.digest(tmp_path/'detections.json')),
                   square_high_confidence_sample_ids=['a'])
    manifest = tmp_path/'candidate.json'
    square.write(manifest, content)
    return manifest, content, pixels


@pytest.mark.parametrize('box,center', [([10, 10, 30, 35], [20.25, 22.75]),
                                       ([10, 10, 30, 60], [20, 35])])
def test_geometry_center_rounding_and_conservative_scale(box, center):
    bounds, geometry = compact.compact_geometry(box, center)
    short, long = sorted([box[2]-box[0], box[3]-box[1]])
    expected = 1.05*long if long/short > 1.5 else 1.10*short
    assert bounds[2]-bounds[0] == bounds[3]-bounds[1] == math.ceil(expected)
    assert abs((bounds[0]+bounds[2])/2-center[0]) <= .5
    assert abs((bounds[1]+bounds[3])/2-center[1]) <= .5
    assert geometry['geometry_method'] == ('elongated_conservative' if long/short > 1.5 else 'short_bbox_compact')


def test_visual_clipping_switches_to_conservative_geometry():
    bounds, geometry = compact.compact_geometry([0, 0, 20, 25], [10, 12.5], ['visual_portrait_clipping'])
    assert geometry['geometry_method'] == 'elongated_conservative'
    assert bounds[2]-bounds[0] == 27


def test_native_source_pixels_metadata_and_original_artifacts_preserved(tmp_path):
    manifest, original, pixels = fixture(tmp_path)
    before_hashes = {p: square.digest(p) for p in tmp_path.glob('*.png')}
    original_manifest_hash = square.digest(manifest)
    out = tmp_path/'out'
    report = compact.run(manifest=manifest, out=out)
    result = square.read(out/'candidate.json')
    assert report['matched'] == 2 and report['detector_inference_images'] == 0
    assert report['source_pixel_equality_verified_count'] == 2
    assert report['existing_center_receipt_verified_count'] == 2
    assert report['geometry_methods'] == dict(short_bbox_compact=1, elongated_conservative=1)
    for row, old in zip(result['samples'], original['samples']):
        crop = row.pop('compact_crop')
        assert row == old
        if crop['status'] != 'matched':
            assert 'center_xy' not in crop and 'path' not in crop
            continue
        x1, y1, x2, y2 = crop['integer_bbox_xyxy']
        with Image.open(crop['path']) as image:
            assert np.array_equal(np.asarray(image), pixels[y1:y2, x1:x2])
        assert crop['center_xy'] == old['square_crop']['center_xy']
        assert crop['new_size_px'][0] < crop['old_size_px'][0]
        assert crop['confidence_tier'] == old['square_crop']['confidence_tier']
        assert crop['geometry_acceptance_established'] is False
    assert {p: square.digest(p) for p in before_hashes} == before_hashes
    assert square.digest(manifest) == original_manifest_hash
    assert result['square_provenance'] == original['square_provenance']
    gallery = (out/'gallery.html').read_text(encoding='utf-8')
    assert '128px' in gallery and 'Math.ceil(selected.length/40)' in gallery
    assert 'image-rendering:pixelated' in gallery and 'r.eligible' in gallery
    with pytest.raises(ValueError, match='new or empty'):
        compact.run(manifest=manifest, out=out)


def test_center_drift_and_receipt_drift_rejected(tmp_path):
    manifest, content, _ = fixture(tmp_path)
    content['samples'][0]['square_crop']['center_xy'][0] += .01
    square.write(manifest, content)
    with pytest.raises(ValueError, match='center/provenance'):
        compact.run(manifest=manifest, out=tmp_path/'drift')
    (tmp_path/'detections.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='receipt hash'):
        compact.run(manifest=manifest, out=tmp_path/'bad-receipt')


def test_known_suspect_preserves_model_confidence_but_requires_geometry_review(tmp_path):
    manifest, _, _ = fixture(tmp_path)
    flags = tmp_path/'visual.json'
    square.write(flags, dict(version='agent-identity-compact-visual-flags-1', samples={'a': ['visual_center_suspect']}))
    compact.run(manifest=manifest, out=tmp_path/'out', visual_flags=flags)
    crop = square.read(tmp_path/'out/candidate.json')['samples'][0]['compact_crop']
    assert crop['confidence_tier'] == 'high_confidence_candidate'
    assert crop['geometry_review_required'] is True
    assert crop['default_gallery_eligible'] is False


def test_boundary_padding_preserves_source_and_pilot_leaves_other_images_out_of_scope(tmp_path):
    manifest, content, pixels = fixture(tmp_path)
    with pytest.raises(ValueError):
        compact.compact_geometry([0, 0, 0, 1], [0, 0])
    other = tmp_path/'second.png'
    Image.fromarray(pixels).save(other)
    extra = copy.deepcopy(content['samples'][1])
    extra.update(sample_id='other', image_path=str(other))
    pristine = square.read(manifest)
    pristine['samples'].append(extra)
    square.write(manifest, pristine)
    report = compact.run(manifest=manifest, out=tmp_path/'pilot', limit_images=1)
    assert report['scope_images'] == 1 and report['out_of_scope_samples'] == 1
    crop = square.read(tmp_path/'pilot/candidate.json')['samples'][-1]['compact_crop']
    assert crop == dict(status='out_of_scope')


def test_boundary_compact_output_has_exact_source_pixels_and_neutral_padding(tmp_path):
    manifest, content, pixels = fixture(tmp_path)
    row = content['samples'][0]
    row['bbox_xyxy'] = [0, 0, 20, 25]
    row['pixel_sha256'] = square.pixel_hash(Image.fromarray(pixels).crop(row['bbox_xyxy']))
    old = row['square_crop']
    old['center_xy'] = [10.25, 12.75]
    old['detector_bbox_xyxy'] = [1.25, 3.75, 19.25, 21.75]
    Image.fromarray(pixels).crop(row['bbox_xyxy']).save(old['source_bbox_crop_path'])
    old['source_bbox_crop_sha256'] = square.digest(old['source_bbox_crop_path'])
    receipt = square.read(tmp_path/'detections.json')
    receipt['images'][row['image_path']]['detections'][0]['box'] = old['detector_bbox_xyxy']
    square.write(tmp_path/'detections.json', receipt)
    content['square_provenance']['detections_sha256'] = square.digest(tmp_path/'detections.json')
    square.write(manifest, content)
    compact.run(manifest=manifest, out=tmp_path/'out')
    crop = square.read(tmp_path/'out/candidate.json')['samples'][0]['compact_crop']
    assert crop['integer_bbox_xyxy'] == [-1, 2, 21, 24]
    assert crop['padding_ltrb'] == [1, 0, 0, 0]
    assert 'source_boundary_partial_crop' in crop['flags']
    with Image.open(crop['path']) as output:
        actual = np.asarray(output)
        assert np.all(actual[:, 0] == 127)
        assert np.array_equal(actual[:, 1:], pixels[2:24, :21])
