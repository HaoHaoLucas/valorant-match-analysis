"""Bind existing HUD/RIB assistance to frozen assisted frames, never to references."""
import argparse
import json
from collections import Counter
from pathlib import Path

from .agent_names import agent_key
from . import store
from .trajectory_stage0 import read, sha256, immutable_json, verify_batch, contained


def frame_hint(item, frame, roster):
    for key in ('id', 'map_id', 'round_num', 'asset_id'):
        if frame[key] != item[key]:
            raise ValueError(f'Life hint source mismatch: {key}')
    if abs(frame['video_ms'] - item['video_ms']) > .1:
        raise ValueError('Life hint PTS mismatch')
    if item['kind'] != 'frame' or item['review_group'] != 'assisted':
        raise ValueError('Life hints require assisted frames')
    slots = sorted(frame['slots'], key=lambda s: s['screen_slot'])
    if [s['screen_slot'] for s in slots] != list(range(10)):
        raise ValueError('Expected ten unique HUD slots')
    result = []
    for index, slot in enumerate(slots):
        if slot['screen_side'] != ('left' if index < 5 else 'right'):
            raise ValueError('Unexpected HUD side order')
        matches = [i + 1 for i, p in enumerate(roster)
                   if slot.get('name') and p.get('name', '').casefold() == slot['name'].casefold()
                   and agent_key(slot.get('agent')) == agent_key(p.get('agent'))]
        stable = matches[0] if len(matches) == 1 and slot.get('player_uid') else None
        value = slot['life']['value'] if stable and not slot.get('conflicts') else 'unknown'
        if value not in ('alive', 'dead', 'unknown'):
            raise ValueError('Unexpected life state')
        result.append({'screen_slot': index + 1, 'player_slot': stable,
                       'name': slot.get('name'), 'agent': slot.get('agent'),
                       'value': value, 'life_evidence': slot['life'],
                       'conflicts': slot.get('conflicts', [])})
    counts = Counter(s['player_slot'] for s in result if s['player_slot'])
    for slot in result:
        if counts[slot['player_slot']] > 1:
            slot.update(player_slot=None, value='unknown')
    return {'slots': result, 'status': 'proposal', 'auto_verified': False,
            'image_sha256': item['image_sha256'], 'video_ms': item['video_ms'],
            'roster': [{'player_slot': i + 1, 'name': p.get('name'), 'agent': p.get('agent')}
                       for i, p in enumerate(roster)]}


def build(batch, analysis):
    batch, analysis = Path(batch).resolve(), Path(analysis).resolve()
    manifest, selection = verify_batch(batch)
    data = read(analysis / 'analysis-input.json')
    run = read(analysis / 'run-manifest.json')
    if data['manifest_sha256'] != sha256(analysis / 'run-manifest.json'):
        raise ValueError('Analysis manifest changed')
    hud = store.ROOT / 'trajectory' / 'hud-candidates' / run['hud_run_id']
    hm = read(hud / 'run-manifest.json')
    if (sha256(hud / 'run-manifest.json') != run['hud_manifest_sha256'] or
            sha256(hud / 'candidates.json') != run['candidates_sha256'] or
            hm['batch_manifest_sha256'] != sha256(batch / 'run-manifest.json') or
            hm['selection_sha256'] != sha256(batch / 'selection.json')):
        raise ValueError('HUD source is not this frozen batch')
    observations = {r['id']: r for r in read(hud / 'candidates.json')['rows']}
    frames = {r['id']: r for r in data['hud_states']}
    rows = {}
    for item in selection['rows']:
        if item['kind'] != 'frame' or item['review_group'] != 'assisted':
            continue
        observation = observations[item['id']]
        if observation['selection_item_sha256'] != store.digest(item):
            raise ValueError('HUD selection binding changed')
        for path, digest in observation['evidence_files'].items():
            if sha256(contained(hud, path)) != digest:
                raise ValueError('HUD evidence changed')
        roster = read(batch / 'inputs' / f'{item["map_id"]}.json')['roster']
        rows[item['id']] = frame_hint(item, frames[item['id']], roster)
    result = {'version': 'trajectory-life-hints-1', 'batch_id': batch.name,
              'selection_sha256': sha256(batch / 'selection.json'),
              'analysis_path': str(analysis / 'analysis-input.json'),
              'analysis_sha256': sha256(analysis / 'analysis-input.json'),
              'status': 'proposal', 'auto_verified': False, 'rows': rows}
    immutable_json(batch / 'life-hints.json', result)
    return {'frames': len(rows), 'known': sum(s['value'] != 'unknown' for r in rows.values() for s in r['slots']),
            'unbound': sum(s['player_slot'] is None for r in rows.values() for s in r['slots'])}


def load_for_display(batch):
    path = batch / 'life-hints.json'
    if not path.exists():
        return {}
    data = read(path)
    if data['batch_id'] != batch.name or data['selection_sha256'] != sha256(batch / 'selection.json'):
        raise ValueError('Life hint batch binding changed')
    return {key: {**row, 'provenance': {'path': str(path.resolve()), 'sha256': sha256(path),
                                     'analysis_sha256': data['analysis_sha256']}}
            for key, row in data['rows'].items()}


def export_pages(batch):
    """Create an additive view, leaving frozen packets and their original pages intact."""
    batch = Path(batch).resolve()
    _, selection = verify_batch(batch)
    hints = load_for_display(batch)
    items = {r['id']: r for r in selection['rows']}
    extension = Path(__file__).with_name('trajectory_life_review.js').read_text(encoding='utf-8')
    landing = (batch / 'review.html').read_text(encoding='utf-8')
    for page in read(batch / 'pages.json'):
        if page['kind'] != 'frame' or page['review_group'] != 'assisted':
            continue
        original = contained(batch, page['path'])
        packet = read(original.parent / 'packet.json')
        relevant = {}
        for row in packet['images']:
            hint = hints[row['id']]
            if (hint['image_sha256'] != row['image_sha256'] or
                    hint['video_ms'] != row['video_ms'] or items[row['id']]['review_group'] != 'assisted'):
                raise ValueError('Life hint frame binding changed')
            relevant[row['id']] = hint
        html = original.read_text(encoding='utf-8')
        injection = '\nconst lifeHints=' + json.dumps(relevant, ensure_ascii=False).replace('<', '\\u003c') + ';\n' + extension
        if html.count('\nload(0);') != 1:
            raise ValueError('Unexpected review entrypoint')
        target = original.with_name('life-review.html')
        target.write_text(html.replace('\nload(0);', injection + '\nload(0);'), encoding='utf-8')
        landing = landing.replace(page['path'], target.relative_to(batch).as_posix())
    (batch / 'life-review.html').write_text(landing, encoding='utf-8')
    return str(batch / 'life-review.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--analysis', type=Path, required=True)
    args = parser.parse_args()
    print(build(args.batch, args.analysis))
    print(export_pages(args.batch))
