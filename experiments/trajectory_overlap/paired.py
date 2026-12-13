"""Read archived route exports in place and rescore an in-memory overlap alternative."""
import argparse
from collections import Counter
import json
from pathlib import Path

from src.vod_enrichment.trajectory_adaptive_schedule import pixel_transform
from src.vod_enrichment.trajectory_continuity import identity_continuity
from src.vod_enrichment.trajectory_local_overlap import resolve_local_overlaps
from src.vod_enrichment.trajectory_reconstruction import read, sha
from src.vod_enrichment.trajectory_route_export import _native_round_number
from src.vod_enrichment.trajectory_route_scoring import _metrics, _score_frame, evaluate


def compare(folder):
    digest = read(folder / 'receipt.json')['config_sha256']
    config = next((p for p in sorted(folder.glob('*.json')) if sha(p) == digest), None)
    if not config:
        raise ValueError(f'Missing original config for {folder.name}')
    reference = folder / 'review.json'
    baseline = evaluate(folder, config, reference)
    routes = read(folder / 'routes.json')
    raw = folder / 'raw.json'
    if raw.exists():
        if read(folder / 'receipt.json').get('raw_sha256') != sha(raw):
            raise ValueError('Unverified raw evidence')
        evidence = read(raw)
    else:
        evidence = {}
    audit = resolve_local_overlaps(evidence, routes)
    frames = {f['video_ms']: f for f in routes['frames']}
    for item in audit['proposals']:
        players = frames[item['video_ms']]['players']
        slot = next(i for i, p in enumerate(players) if p['player_uid'] == item['player_uid'])
        players[slot] = item['replacement']

    mid = routes['map_uid']
    number = str(_native_round_number(mid, baseline['round_uid']))
    source = read(config)['sources'][mid]
    registration = {**source, **source.get('round_layouts', {}).get(number, {})}['registration']
    project = pixel_transform(registration)
    roster = {p['player_uid'] for p in routes['roster']}
    rows = [_score_frame(frames[r['video_ms']], r, project, registration['rect'], roster)
            for r in read(reference)['frames']]
    metrics = _metrics(rows)
    metrics['continuity'] = identity_continuity(rows, routes['frames'])
    return dict(round_uid=baseline['round_uid'], route_sha256=baseline['routes_sha256'],
                reference_sha256=baseline['reference_sha256'], raw_present=bool(evidence),
                reviewed_frames=len(rows), baseline={key: baseline[key] for key in metrics},
                alternative=metrics, audit=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    reports = [compare(p.parent) for p in sorted(args.root.glob('*/review.json'))]
    if not reports:
        raise ValueError('No review packets')
    summary = Counter()
    for r in reports:
        for key in ('windows_evaluated', 'windows_accepted'):
            summary[key] += r['audit'][key]
        summary['reviewed_frames'] += r['reviewed_frames']
        summary['targets'] += r['baseline']['geometry']['targets']
        for arm in ('baseline', 'alternative'):
            summary[arm] += r[arm]['geometry']['matched']
        summary.update(r['audit']['abstentions'])
    print(dict(summary))
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(dict(summary=dict(summary), rounds=reports), stream, indent=2)


if __name__ == '__main__':
    main()
