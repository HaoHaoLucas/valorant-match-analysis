"""Materialize imported human video references without promoting them to test data."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from pathlib import Path

import cv2
import numpy as np

from .recognition_crops import agent_crop
from .recognition_data import audit
from .recognition_review import read, sha, validate_review, check_source
from . import store


def materialize(batch, imported, output):
    batch, output = Path(batch), Path(output)
    reference = read(Path(imported)/'human-manifest.json')
    if sha(batch/'review-manifest.json') != reference['batch_manifest_sha256']:
        raise ValueError('Import belongs to another review batch')
    if output.exists():
        raise ValueError('Use a new output directory')
    # Validate every reference and evidence byte before creating outputs.
    for row in reference['samples']:
        validate_review(row)
        check_source(row['map_id'], row['split'], row['round_num'])
        for rel, digest in row['files'].items():
            if sha(batch/rel) != digest:
                raise ValueError(f'Evidence changed: {rel}')
    output.mkdir(parents=True)
    samples, geometry = [], []

    def emit(row, image, source, suffix, pts, **extra):
        if image is None or not image.size:
            raise ValueError('Empty source image')
        target = output/'images'/f'{row["sample_id"]}-{suffix}.png'
        target.parent.mkdir(exist_ok=True)
        if not cv2.imwrite(str(target), image):
            raise OSError(target)
        result = deepcopy(row)
        result.pop('files', None)
        result.update(sample_id=f'{row["sample_id"]}-{suffix}', review_unit_id=row['sample_id'],
            video_ms=pts, image_path=str(target.resolve()), image_sha256=sha(target),
            pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            source_image_sha256=sha(source), source_image_path=str(source.resolve()), **extra)
        samples.append(result)
        return result

    for row in reference['samples']:
        if row['task'] == 'agent':
            if row['is_player'] is False:
                # No confirmed geometry: retain the decision, never invent a negative crop.
                continue
            source = batch/row['context_path']
            frame = cv2.imread(str(source))
            crop = agent_crop(frame, row['center_px'], row['diameter_px'])
            result = emit(row, crop['native_bgr'], source, 'native', row['video_ms'],
                          crop_metadata=crop['metadata'])
            for name, gray in [('rgb', False), ('gray', True)]:
                derived = agent_crop(frame, row['center_px'], row['diameter_px'], grayscale=gray)
                path = output/'images'/f'{row["sample_id"]}-{name}.png'
                cv2.imwrite(str(path), cv2.cvtColor(derived['texture_rgb'], cv2.COLOR_RGB2BGR))
                result[f'{name}_texture_path'] = str(path.resolve())
                result[f'{name}_texture_sha256'] = sha(path)
            result['ring_sectors'] = crop['ring']
            # This proposal is RIB-guided, not detector output.
            delta = np.asarray(row['center_px'])-row['proposal_center_px']
            geometry.append(dict(sample_id=row['sample_id'], proposal_kind='rib_projection',
                offset_px=float(np.linalg.norm(delta)), diameter_px=row['diameter_px']))
        else:
            roles = {row['annotation_video_ms']: ['annotation']}
            for key in ('last_alive_ms', 'first_dead_ms'):
                if row.get(key) is not None:
                    roles.setdefault(row[key], []).append(key)
            for index, (pts, names) in enumerate(roles.items()):
                entry = next(f for f in row['timeline'] if f['video_ms'] == pts)
                source = batch/entry['card_path']
                state = row['life_state'] if 'annotation' in names else (
                    'alive' if 'last_alive_ms' in names else 'dead')
                # Boundary labels do not imply card appearance/readability labels.
                extra = dict(reference_roles=names, life_state=state,
                    player_uid=row.get('player_uid') or f'human:{row["team_name"]}:{row["player_name"]}',
                    identity_basis='human_video_name_and_team', timeline_root=str(batch.resolve()))
                if 'annotation' not in names:
                    extra.update(card_state='unreadable_or_transition', readable=False,
                                 appearance_label_available=False)
                emit(row, cv2.imread(str(source)), source, f'hud-{index}', pts, **extra)
    manifest = dict(version='recognition-samples-1', sources=reference['sources'], samples=samples,
        reference_sha256=sha(Path(imported)/'human-manifest.json'),
        excluded=[dict(sample_id=r['sample_id'], reason='nonplayer_without_confirmed_crop_geometry',
                       human_reference=r) for r in reference['samples']
                  if r['task'] == 'agent' and r['is_player'] is False],
        purpose='training_and_development_only', independent_acceptance=False)
    report = audit(manifest)
    report.update(review_units=len(reference['samples']), crops_by_task=dict(Counter(r['task'] for r in samples)),
        proposal_geometry=geometry, detector_crop_comparison='pending: RIB proposals are not detector centers',
        slot_binding='pending independent OCR inference; human identity is reference only',
        temporal_diagnostics='pending video inference; endpoint labels must not be propagated to context')
    store.atomic_json(output/'samples.json', manifest)
    store.atomic_json(output/'audit.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('batch', 'imported', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    result = materialize(**vars(args))
    print({k:v for k,v in result.items() if k != 'proposal_geometry'})
