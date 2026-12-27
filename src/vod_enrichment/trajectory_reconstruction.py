"""Versioned offline reconstruction CLI; frozen Stage 1 evidence is read-only."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import math
from pathlib import Path

from .media_digest import media_sha256
from .store import atomic_json, digest


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def round_source(source, number):
    """Resolve the same per-round layout for capture and native evidence."""
    if type(number) is not int or number < 1:
        raise ValueError("Expected a one-based round number")
    override = source.get("round_layouts", {}).get(str(number), {})
    allowed = {"registration", "name_templates", "avatar_diameter_px", "crop_margin",
               "hud_layout", "hud_card_profile", "killfeed_layout", "minimap_team_uid",
               "replay_wordmarks", "observer_hud"}
    if not isinstance(override, dict) or set(override) - allowed:
        raise ValueError("Unknown round layout field")
    return {**source, **override}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def map_image(source):
    """Use only the overview whose digest matches the registration template."""
    expected = source.get('registration', {}).get('overview_sha256')
    if expected:
        for path in (Path(__file__).resolve().parents[2] / 'web/public/minimaps').glob('*.png'):
            if sha(path) == expected:
                return path
    return None


def native_timeline(media_path, start_ms, end_ms):
    """Read presentation timestamps without allocating BGR images."""
    import av
    times = []
    with av.open(str(media_path)) as container:
        stream = container.streams.video[0]
        container.seek(max(0, int(start_ms / 1000 / float(stream.time_base))),
                       stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            pts = float(frame.pts * stream.time_base) * 1000
            if pts < start_ms - .001:
                continue
            if pts >= end_ms:
                break
            if not times or pts > times[-1]:
                times.append(pts)
    if not times:
        raise ValueError('No decoded native timestamps')
    return times


def prepare_initialization(predictions_path, output, *, anchor_set_path=None):
    """Draft proposals, never convert machine assignments into human labels."""
    predictions = read(predictions_path)
    maps = {}
    round_contexts = {}
    for key, bundle in predictions.items():
        if bundle.get('mode') != 'video_only':
            continue
        map_uid = key.split(':', 1)[0]
        round_contexts.setdefault(map_uid, {}).update(bundle.get('rounds', {}))
        players = maps.setdefault(map_uid, {})
        detections = {d['detection_id']: d for o in bundle.get('observations', [])
                      if o.get('view_valid') for d in o.get('detections', [])}
        # One initialization session per map may use different clear frames for
        # different players. Each anchor retains its own PTS and round boundary.
        for state in sorted(bundle['states'], key=lambda s: s['video_ms']):
            for player in state['players']:
                uid = player['player_uid']
                item = players.setdefault(uid, {'player_uid': uid, 'verified': False,
                    'label_source': 'machine_proposal', 'anchor': None, 'proposal': None})
                position = player.get('position')
                if position is None and player.get('identity_status') == 'assigned':
                    candidates = [detections[d].get('center_plot') for d in player.get('detection_ids', []) if d in detections]
                    if len(candidates) == 1:
                        position = candidates[0]
                if item['proposal'] is None and position is not None:
                    item['proposal'] = {'video_ms': state['video_ms'],
                        'round_uid': state['round_uid'], 'position': position,
                        'detection_ids': player.get('detection_ids', [])}
    result = {'version': 'trajectory-initialization-draft-1',
              'source_sha256': sha(predictions_path), 'ready': False,
              'maps': {m: list(p.values()) for m, p in maps.items()},
              'rounds_by_map': round_contexts,
              'note': 'Machine proposals require explicit initialization confirmation; not training labels.'}
    if anchor_set_path:
        anchor_set = read(anchor_set_path)
        if anchor_set.get('schema_version') != 'identity-anchor-set-1':
            raise ValueError('Expected identity-anchor-set-1')
        map_uid = anchor_set['map_uid']
        if map_uid not in result['maps']:
            raise ValueError('Anchor set map is not in source predictions')
        candidates = {c['candidate_id']: c for c in anchor_set['candidates']}
        result['anchor_set_sha256'] = sha(anchor_set_path)
        result['anchor_sets'] = {map_uid: anchor_set}
        for player in result['maps'][map_uid]:
            chosen = anchor_set.get('by_player', {}).get(player['player_uid'], [])
            player['proposals'] = [candidates[c] for c in chosen if c in candidates]
            if player['proposals']:
                player['proposal'] = player['proposals'][0]
            # Unbound candidates remain unbound; no fabricated per-UID rankings.
            player['identity_ranking_available'] = bool(chosen)
    atomic_json(Path(output), result)
    return result


def load_initialization(path, predictions_path):
    """Consume explicit human confirmations; a machine draft is never ready."""
    data = read(path)
    if data.get('version') != 'trajectory-initialization-1' or data.get('ready') is not True:
        raise ValueError('Initialization requires a confirmed trajectory-initialization-1 document')
    if data.get('source_sha256') != sha(predictions_path):
        raise ValueError('Initialization source hash mismatch')
    if not str(data.get('reviewer', '')).strip():
        raise ValueError('Initialization requires reviewer provenance')
    predictions = read(predictions_path)
    maps = {}
    for map_uid, players in data.get('maps', {}).items():
        bundles = [b for k, b in predictions.items()
                   if k.split(':', 1)[0] == map_uid and b.get('mode') == 'video_only']
        if not bundles:
            raise ValueError('Initialization map has no video-only source')
        roster = {p['player_uid'] for b in bundles for s in b['states'] for p in s['players']}
        if len(players) != 10 or {p['player_uid'] for p in players} != roster:
            raise ValueError('Initialization requires ten unique source player UIDs')
        anchors = []
        for p in players:
            a = p.get('anchor')
            if p.get('verified') is not True or p.get('label_source') != 'human_initialization' or not a:
                raise ValueError('Every initialization anchor needs explicit human confirmation')
            xy = a.get('position')
            if not isinstance(xy, list) or len(xy) != 2 or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 100 for v in xy):
                raise ValueError('Initialization position must be finite plot percent')
            t = a.get('video_ms')
            if not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t) or t < 0:
                raise ValueError('Initialization requires finite source video PTS')
            if a.get('scope') == 'map_identity' or a.get('candidate_id'):
                anchor_set = data.get('anchor_sets', {}).get(map_uid, {})
                match = next((c for c in anchor_set.get('candidates', []) if c['candidate_id'] == a.get('candidate_id')
                              and abs(c['video_ms']-t) < .001), None)
                if not match or not match.get('crop_sha256') or sha(match['crop_path']) != match['crop_sha256']:
                    raise ValueError('Map identity template requires a hash-verified native candidate crop')
                partition = match.get('map_partition')
                if partition == 'unknown_map':
                    raise ValueError('Unknown-map candidate cannot initialize map identity')
                if partition == 'template_match_map_time_unconfirmed' and a.get('map_frame_confirmed') is not True:
                    raise ValueError('Unconfirmed map time requires explicit native frame map confirmation')
                if match.get('frame_sha256') and sha(match['frame_path']) != match['frame_sha256']:
                    raise ValueError('Map identity native frame hash mismatch')
            if a.get('scope') != 'map_identity' and not any(b.get('rounds', {}).get(a.get('round_uid'), {}).get('video_start_ms', float('inf')) <= t <
                         b.get('rounds', {}).get(a.get('round_uid'), {}).get('video_end_ms', -1) for b in bundles):
                raise ValueError('Initialization PTS must belong to source round')
            anchors.append({**a, 'player_uid': p['player_uid'], 'source': 'human_initialization',
                            'evidence_id': 'initialization:' + digest([map_uid, p['player_uid'], a]),
                            'reviewer': data['reviewer']})
        maps[map_uid] = anchors
    if not maps:
        raise ValueError('Initialization contains no confirmed maps')
    return maps


def run(predictions_path, output, *, config_path=None, mode='video_only',
        sampling='native', keys=None, tracking_path=None, initialization_path=None, resume=False,
        association_backend='auto', schema_version='trajectory-reconstruction-1', validity_path=None, media_digests=None):
    from .trajectory_reconstruction_solver import reconstruct_bundle
    from .trajectory_reconstruction_schema import validate_reconstruction
    from .trajectory_reconstruction_review import review
    predictions_path, output = Path(predictions_path).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError('Use a new output directory; previous evidence is never overwritten')
    predictions = read(predictions_path)
    config = read(config_path) if config_path else {}
    tracking = read(tracking_path) if tracking_path else {}
    initialization = load_initialization(initialization_path, predictions_path) if initialization_path else {}
    validity = read(validity_path) if validity_path else {}
    identity = {'source': str(predictions_path), 'source_sha256': sha(predictions_path),
                'config_sha256': sha(config_path) if config_path else None,
                'tracking_sha256': sha(tracking_path) if tracking_path else None,
                'initialization_sha256': sha(initialization_path) if initialization_path else None,
                'validity_sha256': sha(validity_path) if validity_path else None,
                'schema_version': schema_version,
                'media_sha256': {m: media_sha256(s['media_path'], media_digests) for m, s in config.get('sources', {}).items()
                                 if s.get('media_path') and any(k.startswith(m+':') for k in (keys or predictions))},
                'association_backend': association_backend,
                'mode': mode, 'sampling': sampling, 'keys': keys,
                'code': {p.name: sha(p) for p in [*Path(__file__).parent.glob('trajectory_reconstruction*.py'),
                                                Path(__file__).parent / 'schema.py', Path(__file__).parent / 'store.py']}}
    run_id = digest(identity)
    if resume:
        old = read(output / 'manifest.json')
        if old != {'run_id': run_id, **identity}:
            raise ValueError('Resume inputs or reconstruction code hashes changed')
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'manifest.json', {'run_id': run_id, **identity})
    reports, timelines = [], {}
    for key, bundle in predictions.items():
        if mode != 'both' and bundle.get('mode') != mode:
            continue
        if keys and key not in keys:
            continue
        started = time.monotonic()
        map_uid = key.split(':', 1)[0]
        source = config.get('sources', {}).get(map_uid, {})
        timeline = None
        if sampling == 'native':
            if not source.get('media_path'):
                raise ValueError(f'Native sampling requires media config for {map_uid}')
            timeline = []
            for rid, context in bundle['rounds'].items():
                cache_key = (map_uid, rid)
                if cache_key not in timelines:
                    timelines[cache_key] = native_timeline(source['media_path'],
                        context['video_start_ms'], context['video_end_ms'])
                timeline.extend(timelines[cache_key])
        directory = output / hashlib.sha256(key.encode()).hexdigest()[:16]
        receipt = directory / 'receipt.json'
        if resume and receipt.exists():
            completed = read(receipt)
            if completed['key'] != key or sha(directory / 'reconstruction.json') != completed['sha256']:
                raise ValueError('Completed reconstruction hash mismatch')
            validate_reconstruction(read(directory / 'reconstruction.json'))
            if not (directory / 'review.html').is_file():
                raise ValueError('Completed reconstruction review missing')
            reports.append(completed['report'])
            continue
        sidecar = reconstruct_bundle(bundle, timeline_pts_ms=timeline,
            tracking_candidates=tracking.get(key),
            config={'run_id': run_id, 'map_uid': map_uid,
                    'association_backend': association_backend,
                    'schema_version': schema_version,
                    'frame_validity': validity.get(key, validity.get('frames', [])),
                    'initialization_anchors': initialization.get(map_uid, [])})
        sidecar = validate_reconstruction(sidecar)
        directory.mkdir(exist_ok=True)
        atomic_json(directory / 'reconstruction.json', sidecar)
        review(sidecar, directory / 'review.html',
            video_src=Path(source['media_path']).resolve().as_uri() if source.get('media_path') else None,
            map_image_src=map_image(source),
            registration=source.get('registration'))
        rows = [p for f in sidecar['frames'] for p in f['players']]
        from collections import Counter
        report = {'key': key, 'file': str(directory / 'reconstruction.json'),
                  'frames': len(sidecar['frames']), 'players': len(rows),
                  'sources': dict(Counter(p.get('position_source') for p in rows)),
                  'nondead': sum(p['life_state'] != 'dead' for p in rows),
                  'estimated_nondead': sum(p['life_state'] != 'dead' and p.get('position') is not None for p in rows),
                  'tracking_player_records': sum(p.get('position_source') == 'tracked' for p in rows),
                  'seconds': time.monotonic() - started, 'accuracy_accepted': False}
        reports.append(report)
        atomic_json(receipt, {'key': key, 'sha256': sha(directory / 'reconstruction.json'), 'report': report})
        atomic_json(output / 'progress.json', reports)
    if not reports:
        raise ValueError('No selected bundles')
    if sha(predictions_path) != identity['source_sha256']:
        raise ValueError('Frozen source changed during reconstruction')
    result = {'version': 'trajectory-reconstruction-run-1', 'run_id': run_id,
              'bundles': reports, 'sampling': sampling, 'source_unchanged': True,
              'tracking_used': any(r['tracking_player_records'] > 0 for r in reports), 'accuracy_accepted': False,
              'scope': 'Development reconstruction; estimate completeness is not position accuracy'}
    atomic_json(output / 'report.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare-initialization')
    prepare.add_argument('--predictions', required=True, type=Path)
    prepare.add_argument('--output', required=True, type=Path)
    prepare.add_argument('--config', type=Path)
    prepare.add_argument('--review-output', type=Path)
    prepare.add_argument('--anchor-set', type=Path)
    execute = sub.add_parser('run')
    execute.add_argument('--predictions', required=True, type=Path)
    execute.add_argument('--output', required=True, type=Path)
    execute.add_argument('--config', type=Path)
    execute.add_argument('--mode', choices=['video_only', 'rib_assisted', 'both'], default='video_only')
    execute.add_argument('--sampling', choices=['native', 'source'], default='native')
    execute.add_argument('--key', action='append')
    execute.add_argument('--tracking', type=Path)
    execute.add_argument('--initialization', type=Path)
    execute.add_argument('--resume', action='store_true')
    execute.add_argument('--association-backend', choices=['auto', 'cp_sat', 'greedy'], default='auto')
    execute.add_argument('--schema-version', choices=['trajectory-reconstruction-1', 'trajectory-reconstruction-2'], default='trajectory-reconstruction-1')
    execute.add_argument('--validity', type=Path)
    routes = sub.add_parser('routes', help='Recover player paths from a registered native video round')
    routes.add_argument('--reconstruction', required=True, type=Path)
    routes.add_argument('--config', required=True, type=Path)
    routes.add_argument('--output', required=True, type=Path)
    routes.add_argument('--round-uid', help='Select one round from a multi-round native bundle')
    routes.add_argument('--appearance', type=Path, help='Reuse a frozen native portrait search')
    routes.add_argument('--appearance-sha256')
    routes.add_argument('--camera-models', type=Path, help='Pinned center and portrait models for camera-boundary evidence')
    routes.add_argument('--no-overlap-arcs', dest='overlap_arcs', action='store_false',
                        default=None, help='Disable exposed circular arc recovery for a paired route comparison')
    routes.add_argument('--center-recheck-models', type=Path,
                        help='Recheck isolated native candidates with a digest-pinned center detector')
    routes.add_argument('--native-positions', action=argparse.BooleanOptionalAction, default=None,
                        help='Associate detector centers by repeated portraits and read intervening native motion')
    routes.add_argument('--route-prior', type=Path, help='Aggregate movement prior trained on other series of this map')
    routes.add_argument('--observations', type=Path, help='Stage 1 video-evidence.json for this round')
    routes.add_argument('--portrait-round', action='append', default=[], type=Path,
                        help='Another registered native round of this same video and roster')
    routes.add_argument('--transitions', type=Path, help='Verified native skill/portal displacement records')
    for command in (routes, execute):
        command.add_argument('--media-digests', type=Path, help='Trusted batch media digest manifest')
    routes.add_argument('--pipeline', choices=('v2','legacy'), default='v2')
    routes.add_argument('--observer-continuity', action=argparse.BooleanOptionalAction, default=True,
                        help='Use continuity on full observer V2 rounds (disable for original V2)')
    routes.add_argument('--models', type=Path, help='V2 broadcast model manifest')
    routes.add_argument('--device', default='cpu')
    score = sub.add_parser('score-routes', help='Score frozen V2 routes on reviewed native minimap centers')
    score.add_argument('--run', required=True, type=Path, help='Round export containing routes.json and receipt.json')
    score.add_argument('--config', required=True, type=Path, help='Original broadcast source configuration')
    score.add_argument('--reference', required=True, type=Path, help='Reviewed native ROI frames for this round')
    score.add_argument('--output', required=True, type=Path, help='New JSON report path')
    graph = sub.add_parser('associate-tracking', help='Build/solve an actual native candidate graph without GPU')
    graph.add_argument('--predictions', required=True, type=Path)
    graph.add_argument('--tracking', required=True, type=Path)
    graph.add_argument('--output', required=True, type=Path)
    graph.add_argument('--initialization', type=Path)
    graph.add_argument('--key', action='append')
    graph.add_argument('--top-k', type=int, default=5)
    graph.add_argument('--time-limit', type=float, default=30.)
    args = parser.parse_args(argv)
    if args.command == 'routes':
        from .trajectory_route_export import run as export_routes
        result = export_routes(args.reconstruction, args.config, args.output,
                               pipeline=args.pipeline, models=args.models, device=args.device,
                               observer_continuity=args.observer_continuity,
                               media_digests=read(args.media_digests) if args.media_digests else None,
                               cached=args.appearance, cache_sha256=args.appearance_sha256,
                               observation_path=args.observations, transitions_path=args.transitions,
                               portrait_rounds=args.portrait_round, round_uid=args.round_uid, route_prior=args.route_prior,
                               camera_models=args.camera_models, native_positions=args.native_positions,
                               center_recheck_models=args.center_recheck_models, overlap_arcs=args.overlap_arcs)
    elif args.command == 'score-routes':
        from .trajectory_route_scoring import evaluate
        if args.output.exists():
            raise FileExistsError(args.output)
        report = evaluate(args.run, args.config, args.reference)
        atomic_json(args.output, report)
        result = {key: report[key] for key in ('geometry', 'identity')}
    elif args.command == 'prepare-initialization':
        result = prepare_initialization(args.predictions, args.output, anchor_set_path=args.anchor_set)
        if args.review_output:
            from .trajectory_reconstruction_review import initialization_review
            initialization_review(result, read(args.config) if args.config else {}, args.review_output)
    elif args.command == 'associate-tracking':
        from .trajectory_association_graph import build_graph, solve_graph, materialize_tracking, machine_observation_anchors
        if args.output.exists():
            raise ValueError('Association output must be a new directory')
        predictions, tracking = read(args.predictions), read(args.tracking)
        initial = load_initialization(args.initialization, args.predictions) if args.initialization else {}
        args.output.mkdir(parents=True)
        mapped, reports = {}, []
        for key, rows in tracking.items():
            if args.key and key not in args.key:
                continue
            bundle = predictions[key]
            roster = bundle.get('roster') or sorted({p['player_uid'] for s in bundle['states'] for p in s['players']})
            rows = [{**r, 'candidate_id': r.get('candidate_id', f'candidate-{i}')} for i, r in enumerate(rows)]
            machine_anchors = machine_observation_anchors(bundle, rows)
            association = build_graph(rows, roster, anchors=[*initial.get(key.split(':', 1)[0], []), *machine_anchors])
            solved = solve_graph(association, top_k=args.top_k, time_limit_s=args.time_limit)
            association['solver'] = solved
            token = hashlib.sha256(key.encode()).hexdigest()[:16]
            atomic_json(args.output / f'{token}-graph.json', association)
            if not solved['solutions']:
                raise ValueError('Association has no feasible solution')
            mapped[key], changes = materialize_tracking(association, solved['solutions'][0])
            atomic_json(args.output / f'{token}-identity-changes.json', changes)
            reports.append(dict(key=key, fragments=len(association['nodes']), temporal_edges=len(association['edges']),
                                conflicts=len(association['conflicts']), assignment_variables=solved['assignment_variables'],
                                selected_edges=len(solved['solutions'][0]['selected_edges']),
                                top_k_returned=solved['top_k_returned'], identity_changes=len(changes),
                                human_confirmed_initialization=bool(initial), accuracy_accepted=False))
        atomic_json(args.output / 'tracking.json', mapped)
        result = dict(schema_version='trajectory-association-run-1', reports=reports,
                      source_sha256=sha(args.predictions), tracking_sha256=sha(args.tracking),
                      accuracy_accepted=False)
        atomic_json(args.output / 'report.json', result)
    else:
        result = run(args.predictions, args.output, config_path=args.config,
                     mode=args.mode, sampling=args.sampling, keys=args.key, tracking_path=args.tracking,
                     initialization_path=args.initialization, resume=args.resume,
                     association_backend=args.association_backend, schema_version=args.schema_version,
                     validity_path=args.validity,
                     media_digests=read(args.media_digests) if args.media_digests else None)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
