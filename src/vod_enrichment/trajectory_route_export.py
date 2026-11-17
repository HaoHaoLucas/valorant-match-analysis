"""Build one immutable native route export and its interactive local map."""
from __future__ import annotations

import base64
from collections import Counter
import hashlib
import json
import math
import tempfile
from pathlib import Path

from . import trajectory_route_appearance as appearance
from . import trajectory_route_surface, trajectory_route_fragments, trajectory_route_portrait_bank, trajectory_routes
from . import trajectory_route_continuity, trajectory_route_displacements, trajectory_route_roster
from .trajectory_reconstruction import map_image, read, sha
from .store import atomic_json


def compact_json(path, value):
    # The enclosing directory is new. A receipt is published last.
    path.write_text(json.dumps(value, separators=(',', ':'), ensure_ascii=False, allow_nan=False), encoding='utf-8')


def measure(bundle):
    counts = Counter(dict.fromkeys(('player_frames', 'located', 'nondead', 'dead', 'unknown_life',
                                    'identity_ambiguous_or_unassigned', 'steps_above_3', 'adjacent_finite_pairs',
                                    'above_motion_envelope', 'verified_displacements_above_envelope'), 0))
    by_source = Counter()
    previous = {}
    for f in bundle['frames']:
        t = f['video_ms']
        for p in f['players']:
            source = p.get('position_source')
            loc = p.get('position')
            old = previous.get(p['player_uid'])
            good = appearance.valid(f)
            if old and good and old[2] and loc is not None and old[1] is not None and t-old[0] <= 300:
                counts['adjacent_finite_pairs'] += 1
                distance = math.dist(old[1], loc)
                if distance > 3.:
                    counts['steps_above_3'] += 1
                if distance > trajectory_routes.SPEED*(t-old[0])+1.e-7:
                    counts['above_motion_envelope'] += 1
                    if p.get('verified_displacement'):
                        counts['verified_displacements_above_envelope'] += 1
            previous[p['player_uid']] = t, loc, good
            counts['player_frames'] += 1
            if p['life_state'] == 'dead':
                counts['dead'] += 1
                continue
            counts['nondead'] += 1
            counts['located'] += loc is not None
            counts['unknown_life'] += p['life_state'] == 'unknown'
            counts['identity_ambiguous_or_unassigned'] += p['identity_status'] != 'assigned'
            by_source[source or 'missing'] += 1
    return dict(frames=len(bundle['frames']), **counts, position_sources=dict(by_source))


def _viewer_frames(bundle, roster):
    result = []
    last = {}
    for f in bundle['frames']:
        players = {p['player_uid']: p for p in f['players']}
        cells = []
        for uid in roster:
            p = players[uid]
            xy = p.get('position')
            gap = p.get('break_before', False)
            old = last.get(uid)
            if old:
                gap |= f['video_ms']-old[0] > 300 or old[1] != f['round_uid']
                gap |= bool(p.get('life_segment_id') and old[2] and old[2] != p['life_segment_id'])
            last[uid] = (f['video_ms'], f['round_uid'], p.get('life_segment_id'))
            cells.append([round(v, 3) for v in xy] if xy is not None else [None, None])
            cells[-1].extend([p.get('position_source'), p['identity_status'], p['life_state'],
                              bool(gap or not appearance.valid(f)), (p.get('uncertainty') or {}).get('radius_percent'),
                              p.get('method', 'input_reconstruction'),
                              [roster.index(u) for u in (p.get('identity_candidates') or []) if u in roster],
                              (p.get('verified_displacement') or {}).get('ability') or
                              (p.get('verified_displacement') or {}).get('portal')])
        result.append(cells)
    return result


def write_viewer(path, baseline, routes, source):
    roster = [p['player_uid'] for p in routes['roster']]
    image = map_image(source)
    page_data = dict(roster=routes['roster'], round=routes['frames'][0]['round_uid'],
                     pts=[f['video_ms'] for f in routes['frames']], before=_viewer_frames(baseline, roster),
                     after=_viewer_frames(routes, roster), video=Path(source['media_path']).resolve().as_uri(),
                     map=('data:image/png;base64,' + base64.b64encode(image.read_bytes()).decode() if image else None))
    payload = json.dumps(page_data, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    template = Path(__file__).with_name('trajectory_route_view.html').read_text(encoding='utf-8')
    path.write_text(template.replace('__DATA__', payload), encoding='utf-8')


def run(reconstruction, config, output, *, cached=None, cache_sha256=None,
        observation_path=None, transitions_path=None, portrait_rounds=()):
    reconstruction, config, output = map(Path, (reconstruction, config, output))
    if output.exists():
        raise FileExistsError(output)
    if bool(cached) != bool(cache_sha256):
        raise ValueError('A reused appearance file requires its SHA-256')
    baseline_sha, config_sha = sha(reconstruction), sha(config)
    bundle = read(reconstruction)
    trajectory_routes._check_bundle(bundle)
    source = read(config)['sources'][bundle['map_uid']]
    media_sha = sha(Path(source['media_path']))
    if source.get('media_sha256', media_sha) != media_sha:
        raise ValueError('Source video digest mismatch')
    inputs = dict(reconstruction_sha256=baseline_sha, config_sha256=config_sha, media_sha256=media_sha,
                  search_sha256=sha(Path(appearance.__file__)))
    if cached:
        raw = Path(cached).read_bytes()
        if hashlib.sha256(raw).hexdigest() != cache_sha256:
            raise ValueError('Appearance cache digest mismatch')
        evidence = json.loads(raw)
        if evidence.get('inputs') != inputs or evidence.get('derived_portrait_evidence'):
            raise ValueError('Appearance evidence does not match this input, video, config and search code')
    else:
        evidence = appearance.search(bundle, source)
        evidence['inputs'] = inputs
    observations = bundle.get('observations', [])
    supplementary = {}
    base_evidence = json.dumps(evidence, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    peers = [read(p) for p in portrait_rounds]
    for peer in peers:
        trajectory_routes._check_bundle(peer)
    if peers:
        supplementary['portrait_round_sha256'] = [sha(p) for p in portrait_rounds]
        evidence = trajectory_route_portrait_bank.extend(bundle, source, evidence, peers)
    evidence = trajectory_route_fragments.scan(bundle, source, evidence, peers)
    automatic_events = []
    if observation_path:
        doc = read(observation_path)
        if (doc.get('asset_id') != bundle['asset_id'] or doc.get('round_uid') != bundle['frames'][0]['round_uid']
                or doc.get('mode') != 'video_only' or doc.get('registration') != source['registration']):
            raise ValueError('Video detections belong to a different asset, round, mode or registration')
        observations = doc['observations']
        supplementary['observations_sha256'] = sha(observation_path)
        automatic_events = trajectory_route_displacements.find(bundle, source, doc.get('evidence', []))
    events = read(transitions_path) if transitions_path else []
    if transitions_path:
        supplementary['transitions_sha256'] = sha(transitions_path)
    supplied_ids = {(e['player_uid'], e['video_ms']) for e in events}
    events = events + [e for e in automatic_events if (e['player_uid'], e['video_ms']) not in supplied_ids]
    centers = trajectory_route_roster.read_centers(bundle, source, observations)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.route-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'round'
        stage.mkdir()
        (stage/'appearance-cache.json').write_text(base_evidence, encoding='utf8')
        compact_json(stage / 'appearance.json', {**evidence, 'derived_portrait_evidence': True})
        compact_json(stage / 'team-centers.json', centers)
        compact_json(stage / 'movement-events.json', events)
        surface = trajectory_route_surface.load(source, bundle['frames'])
        routes = trajectory_routes.recover(bundle, evidence, centers=centers, events=events, surface=surface)
        routes['surface'] = dict(enabled=surface is not None, overview_sha256=source['registration'].get('overview_sha256'),
                                 counts=dict(surface.counts) if surface is not None else {})
        routes['provenance'] = dict(input_reconstruction_sha256=baseline_sha, appearance_file='appearance.json',
                                    appearance_sha256=sha(stage/'appearance.json'),
                                    team_centers_sha256=sha(stage/'team-centers.json'), supplementary=supplementary,
                                    movements_sha256=sha(stage/'movement-events.json'),
                                    code_sha256={Path(m.__file__).name: sha(Path(m.__file__)) for m in
                                                 (trajectory_routes, trajectory_route_continuity, trajectory_route_roster,
                                                  trajectory_route_displacements, trajectory_route_portrait_bank, trajectory_route_fragments, trajectory_route_surface)},
                                    external_positions_read_by_route_stage=False)
        compact_json(stage / 'routes.json', routes)
        write_viewer(stage / 'routes.html', bundle, routes, source)
        result = dict(round_uid=routes['frames'][0]['round_uid'], inputs=inputs,
                      routes_sha256=sha(stage/'routes.json'), appearance_cache_sha256=sha(stage/'appearance-cache.json'),
                      provenance=routes['provenance'],
                      before=measure(bundle), after=measure(routes), reference_labels_read=False)
        atomic_json(stage / 'receipt.json', result)
        stage.rename(output)
    return result
