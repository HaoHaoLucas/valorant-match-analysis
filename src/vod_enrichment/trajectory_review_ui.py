"""Apply geometry-only review controls without changing frozen data or packet IDs.

Run after exporting pages: python -m src.vod_enrichment.trajectory_review_ui --batch PATH
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote

from . import store, trajectory_stage0 as stage

SCRIPT_TAG = '<script data-trajectory-box-center src="{src}"></script>'


def apply_box_center_ui(root: Path) -> dict:
    root = root.resolve()
    stage.verify_batch(root)
    source = Path(__file__).with_name('trajectory_box_center.js')
    script = source.read_bytes()
    digest = hashlib.sha256(script).hexdigest()
    directory = root / 'review-ui'
    directory.mkdir(exist_ok=True)
    asset = directory / 'box-center.js'
    asset.write_bytes(script)
    pages = stage.read(root / 'pages.json')
    changed = []
    for page in pages:
        if ' / landmark / ' in page['scope']:
            continue
        path = stage.contained(root, page['path'])
        text = path.read_text(encoding='utf-8')
        relative = quote(Path(os.path.relpath(asset, path.parent)).as_posix(), safe='/.-')
        tag = SCRIPT_TAG.format(src=relative)
        if 'data-trajectory-box-center' not in text:
            if '</html>' not in text:
                raise ValueError(f'Missing HTML closing tag: {path}')
            path.write_text(text.replace('</html>', tag + '\n</html>'), encoding='utf-8')
        changed.append(page['path'])
    result = {
        'version': 'trajectory-review-box-center-1', 'batch_id': root.name,
        'ui_asset_sha256': digest, 'source': str(source),
        'pages': changed, 'packet_ids_changed': False,
        'frozen_data_changed': False, 'human_reviews_created': 0,
        'center_method': 'human_box_midpoint',
        'note': 'Opt-in UI rendering helper; centers require human frame confirmation.',
    }
    store.atomic_json(directory / 'manifest.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(apply_box_center_ui(args.batch), ensure_ascii=False))


if __name__ == '__main__':
    main()
