"""Preserve human local labels while materializing auditable native RGB squares.

No model inference, ring masking, resampling, split reassignment or training occurs.
Historical patches without a verified circle are retained whole with square padding.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from .agent_identity_data import MODEL_AGENTS
from .agent_identity_square import digest, pixel_hash


AGENTS = set(MODEL_AGENTS) - {'miks', 'hush'}
VERSION = 'agent-identity-local-native-1'


def human_square(original, legacy):
    """Validate full-frame coordinates by reproducing the existing native patch."""
    center, diameter = original.get('center_px'), original.get('diameter_px')
    metadata = original.get('crop_metadata', {})
    if (not original.get('center_confirmed') or not original.get('source_image_path')
            or center is None or diameter is None):
        side = max(legacy.size)
        padding = [(side-legacy.width)//2, (side-legacy.height)//2]
        square = Image.new('RGB', (side, side), (127, 127, 127))
        square.paste(legacy, padding)
        return square, dict(method='legacy_crop_letterbox_native', scale_verified=False,
                            coordinate_space='legacy_patch_pixels', source_box_xyxy=None,
                            center_xy=None, diameter_px=None, padding_offset_xy=padding,
                            resampling='none')
    if len(center) != 2 or not all(math.isfinite(float(v)) for v in [*center, diameter]) or diameter <= 0:
        raise ValueError('Invalid confirmed human circle')
    if metadata.get('version') != 'agent-crop-1' or metadata.get('center') != center or metadata.get('diameter') != diameter:
        raise ValueError('Circle differs from original crop metadata')
    source_path = Path(original['source_image_path'])
    if digest(source_path) != original['source_image_sha256']:
        raise ValueError('Original frame hash mismatch')
    with Image.open(source_path) as opened:
        frame = opened.convert('RGB')
    old_box = metadata.get('native_box')
    if (not isinstance(old_box, list) or len(old_box) != 4
            or frame.crop(old_box).size != legacy.size
            or frame.crop(old_box).tobytes() != legacy.tobytes()):
        raise ValueError('Original source coordinates do not reproduce the human patch')
    cx, cy = center
    if not (0 <= cx < frame.width and 0 <= cy < frame.height):
        raise ValueError('Human center outside verified source frame')
    side = math.ceil(diameter * 1.10)
    left, top = math.floor(cx-side/2+0.5), math.floor(cy-side/2+0.5)
    box = [left, top, left+side, top+side]
    # PIL outside crops default to black; use the explicit shared padding instead.
    clipped = [max(0, left), max(0, top), min(frame.width, left+side), min(frame.height, top+side)]
    square = Image.new('RGB', (side, side), (127, 127, 127))
    square.paste(frame.crop(clipped), (clipped[0]-left, clipped[1]-top))
    return square, dict(method='human_center_diameter_compact_native', scale_verified=True,
                        coordinate_space='verified_original_context_frame_pixels',
                        center_xy=center, diameter_px=diameter, source_box_xyxy=box,
                        clipped_source_box_xyxy=clipped, side_multiplier=1.10,
                        old_native_box_xyxy=old_box, old_patch_reproduced_exactly=True,
                        source_path=str(source_path.resolve()), source_sha256=digest(source_path),
                        resampling='none')


def targets(row):
    player = row.get('is_player')
    readable = row.get('agent_readable')
    agent = row.get('agent') if row.get('agent') in AGENTS else None
    return dict(agent=agent, is_player=player,
                readability=('readable' if readable else 'unreadable') if player is True and isinstance(readable, bool) else None,
                identity_eligible=player is True and readable is True and agent is not None,
                target_masks=dict(agent=player is False or (player is True and readable is True and agent is not None),
                                  is_player=isinstance(player, bool),
                                  readability=player is True and isinstance(readable, bool)))


def contact_sheet(out, rows):
    paths = []
    for start in range(0, len(rows), 48):
        page = rows[start:start+48]
        sheet = Image.new('RGB', (1000, math.ceil(len(page)/8)*126), '#242830')
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(page):
            x, y = (index % 8)*125, (index//8)*126
            with Image.open(row['native_path']) as opened:
                preview = opened.resize((88, 88), Image.Resampling.NEAREST)
            sheet.paste(preview, (x+18, y))
            label = row['agent'] or ('non_player' if row['is_player'] is False else row['readability'] or 'unknown')
            draw.text((x+3, y+90), f'{start+index+1} {label}', fill='white')
            draw.text((x+3, y+105), f"{row['native_size_px'][0]}px {row['split']}", fill='white')
        path = out/f'contact-sheet-{start//48+1:02d}.png'
        sheet.save(path)
        paths.append(str(path))
    return paths


def run(*, manifest, out):
    manifest, out = Path(manifest).resolve(), Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a new or empty output directory')
    source_hash = digest(manifest)
    source = json.loads(manifest.read_text(encoding='utf-8'))
    if source.get('version') != 'local-clean-inventory-1':
        raise ValueError('Expected cleaned local human inventory')
    rows, excluded, seen = [], [], set()
    out.mkdir(parents=True, exist_ok=True)
    (out/'native').mkdir()
    for index, source_row in enumerate(source['samples']):
        if source_row['sample_id'] in seen:
            raise ValueError('Duplicate local sample id')
        seen.add(source_row['sample_id'])
        original = source_row['original_record']
        if not (source_row.get('human_confirmation_preserved') is True
                and original.get('verified') is True and original.get('reviewer_type') == 'human'):
            raise ValueError('Expected confirmed human label')
        path = Path(source_row['image_path'])
        if digest(path) != source_row['verified_image_sha256']:
            raise ValueError('Human source image hash mismatch')
        with Image.open(path) as opened:
            image = opened.convert('RGB')
        row = dict(sample_id=source_row['sample_id'], origin='local_human', split=source_row['split'],
                   original_split=source_row['split'], label_trust='human',
                   map_id=source_row['map_id'], series_id=source_row['series_id'],
                   round_num=source_row['round_num'], event_block=source_row['event_block'],
                   domain=source_row['crop_domain'], cleaning_bucket=source_row['cleaning_bucket'],
                   prediction_seen=source_row.get('historical_prediction_seen'),
                   previously_used=original.get('previously_used'),
                   provenance=dict(input_manifest_path=str(manifest), input_manifest_sha256=source_hash,
                                   source_manifest_sha256=source_row['source_manifest_sha256'],
                                   original_image_path=str(path), original_image_sha256=digest(path),
                                   original_pixel_sha256=source_row.get('pixel_sha256'),
                                   original_exact_pixel_sha256=source_row.get('exact_pixel_sha256'),
                                   original_record=copy.deepcopy(original),
                                   provenance_records=copy.deepcopy(source_row.get('provenance_records', []))))
        if source_row['crop_domain'] != 'minimap_avatar':
            row.update(native_path=None, exclusion_reason='hud_life_separate_task',
                       agent=None, is_player=None, readability=None,
                       target_masks=dict(agent=False, is_player=False, readability=False))
            excluded.append(row)
            continue
        square, geometry = human_square(original, image)
        # Review IDs contain colons on Windows; keep the unchanged ID in JSON.
        target = out/'native'/f'{index:04d}.png'
        square.save(target)
        row.update(targets(source_row))
        row.update(native_path=str(target), native_sha256=digest(target), pixel_sha256=pixel_hash(square),
                   native_size_px=list(square.size), crop=geometry)
        row['crop'].setdefault('source_path', str(path))
        row['crop'].setdefault('source_sha256', digest(path))
        with Image.open(target) as saved:
            if saved.mode != 'RGB' or saved.size != square.size or pixel_hash(saved) != row['pixel_sha256']:
                raise ValueError('Native output pixel verification failed')
        rows.append(row)
    if digest(manifest) != source_hash:
        raise ValueError('Input manifest changed during normalization')
    result = dict(version=VERSION, source_manifest_path=str(manifest), source_manifest_sha256=source_hash,
                  preprocessing='native_rgb_square_no_resampling', samples=rows, excluded=excluded,
                  summary=dict(input_rows=len(seen), native_rows=len(rows), hud_excluded=len(excluded),
                               by_agent=dict(Counter(r['agent'] for r in rows if r['agent'])),
                               by_split=dict(Counter(r['split'] for r in rows)),
                               crop_methods=dict(Counter(r['crop']['method'] for r in rows)),
                               output_hash_and_pixel_checks=len(rows)),
                  contact_sheets=contact_sheet(out, rows))
    (out/'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    result = run(manifest=args.manifest, out=args.out)
    print(json.dumps(result['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
