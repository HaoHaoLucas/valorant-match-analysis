"""Pinned, optional Valoscribe detectors; no scraper, tracker, or package install."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

LOCK = Path(__file__).with_name('valoscribe.lock.json')
DEFAULT_CACHE = Path('exports/vod_enrichment/dependencies/valoscribe')


def lock_data():
    return json.loads(LOCK.read_text(encoding='utf-8'))


def blob_sha(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def verify(root):
    root = Path(root).resolve()
    for item in lock_data()['files']:
        target = (root / item['path']).resolve()
        if not target.is_relative_to(root):
            raise ValueError('Invalid dependency path')
        if not target.is_file() or blob_sha(target.read_bytes()) != item['sha']:
            raise ValueError(f'Missing or modified pinned dependency: {item["path"]}; run fetch')
    return root


def fetch(cache=DEFAULT_CACHE):
    lock = lock_data()
    root = Path(cache) / lock['commit']

    def download(item):
        target = root / item['path']
        if target.exists():
            if blob_sha(target.read_bytes()) != item['sha']:
                raise ValueError(f'Existing dependency modified: {target}')
            return
        url = f'https://raw.githubusercontent.com/SphinxNumberNine/valoscribe/{lock["commit"]}/{item["path"]}'
        req = urllib.request.Request(url, headers={'User-Agent': 'vlr-hud-candidates'})
        with urllib.request.urlopen(req, timeout=60) as response:
            data = response.read()
        if len(data) != item['size'] or blob_sha(data) != item['sha']:
            raise ValueError(f'Dependency hash mismatch: {item["path"]}')
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(data)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, lock['files']))
    return verify(root)


def load(root, config):
    root = verify(root)
    existing = sys.modules.get('valoscribe')
    if existing and not Path(existing.__file__).resolve().is_relative_to(root):
        raise ValueError('Another Valoscribe version is already loaded')
    sys.path.insert(0, str(root / 'src'))
    from valoscribe.detectors.cropper import Cropper
    from valoscribe.detectors.active_round_agent_detector import ActiveRoundAgentDetector
    from valoscribe.detectors.ability_detector import AbilityDetector
    from valoscribe.detectors.ultimate_detector import UltimateDetector
    cropper = Cropper(config)
    return cropper, ActiveRoundAgentDetector(cropper), AbilityDetector(cropper), UltimateDetector(cropper)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['fetch', 'check'])
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    result = fetch(args.cache) if args.command == 'fetch' else verify(args.cache / lock_data()['commit'])
    print(json.dumps({'dependency': str(result), 'commit': lock_data()['commit']}))
