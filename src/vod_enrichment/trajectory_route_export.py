"""Build one immutable native route export and its interactive local map."""
from __future__ import annotations

import base64
from collections import Counter
import hashlib
import html
import json
import math
import re
import tempfile
from pathlib import Path

from . import trajectory_route_appearance as appearance
from . import trajectory_route_arcs, trajectory_route_competing_centers, trajectory_route_deaths
from . import trajectory_route_visible_gaps, trajectory_route_prior_recheck, trajectory_route_icon_continuity
from . import trajectory_route_overlay, trajectory_route_portrait_controls
from . import trajectory_route_crowd_portraits, trajectory_route_residual_portraits, trajectory_route_team_regions
from . import trajectory_route_camera_gap, trajectory_route_clock_prefix, trajectory_route_camera_peers
from . import trajectory_route_prior, trajectory_route_bridge_motion, trajectory_route_portrait_sequences
from . import trajectory_route_killfeed, trajectory_route_motion_curve, trajectory_route_peer_motion, trajectory_route_occluded_portrait
from . import trajectory_route_flow, trajectory_route_surface, trajectory_route_fragments, trajectory_route_portrait_bank, trajectory_routes
from . import trajectory_route_continuity, trajectory_route_displacements, trajectory_route_overlap, trajectory_route_portal_gallery, trajectory_route_roster
from .trajectory_reconstruction import map_image, read, sha
from .media_digest import media_sha256
from .store import atomic_json
from .trajectory_alias_review import AliasReviewRequired, require_resolved


def compact_json(path, value):
    # The enclosing directory is new. A receipt is published last.
    path.write_text(json.dumps(value, separators=(',', ':'), ensure_ascii=False, allow_nan=False), encoding='utf-8')


INSTALLED_MODELS = Path(__file__).resolve().parents[2] / 'release' / 'models.json'


def resolve_v2_models(models, config, source):
    if models is not None:
        return Path(models)
    if source.get('models'):
        return Path(config).parent / source['models']
    if INSTALLED_MODELS.is_file():
        return INSTALLED_MODELS
    raise ValueError('Production V2 requires a broadcast model manifest (--models)')


def measure(bundle):
    counts = Counter(dict.fromkeys(('player_frames', 'located', 'nondead', 'dead', 'unknown_life',
                                    'identity_ambiguous_or_unassigned', 'steps_above_3', 'adjacent_finite_pairs',
                                    'above_motion_envelope', 'verified_displacements_above_envelope'), 0))
    by_source = Counter()
    previous = {}
    camera_estimated = 0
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
                    if p.get('icon_departure'):
                        counts['icon_departures_above_envelope'] += 1
                    if p.get('verified_displacement'):
                        counts['verified_displacements_above_envelope'] += 1
            previous[p['player_uid']] = t, loc, good
            counts['player_frames'] += 1
            if p['life_state'] == 'dead':
                counts['dead'] += 1
                continue
            counts['nondead'] += 1
            counts['located'] += loc is not None
            camera_estimated += int(loc is None and p.get('camera_gap_estimate') is not None)
            counts['unknown_life'] += p['life_state'] == 'unknown'
            counts['identity_ambiguous_or_unassigned'] += p['identity_status'] != 'assigned'
            by_source[source or 'missing'] += 1
    return dict(frames=len(bundle['frames']), **counts, position_sources=dict(by_source),
                camera_gap_estimated=camera_estimated, located_including_camera_estimates=counts['located']+camera_estimated)


def _viewer_frames(bundle, roster):
    result = []
    last = {}
    for f in bundle['frames']:
        players = {p['player_uid']: p for p in f['players']}
        cells = []
        for uid in roster:
            p = players[uid]
            xy = p.get('position')
            prior = p.get('camera_gap_estimate') if xy is None else None
            if prior:
                xy = prior['position']
            gap = p.get('break_before', False)
            old = last.get(uid)
            if old:
                gap |= f['video_ms']-old[0] > 300 or old[1] != f['round_uid']
                gap |= bool(p.get('life_segment_id') and old[2] and old[2] != p['life_segment_id'])
            if prior:
                gap = not old or old[3] != prior['interval_start_ms']
            elif old and old[3] is not None:
                gap = True
            movement = p.get('verified_displacement') or {}
            uncertain_transition = p.get('boundary_reason') == 'native_teleport_timing_unconfirmed'
            gap |= bool(movement) or uncertain_transition
            label = movement.get('ability') or movement.get('portal') or movement.get('kind')
            if uncertain_transition:
                label = 'possible_visual_relocation'
            last[uid] = (f['video_ms'], f['round_uid'], p.get('life_segment_id'), prior['interval_start_ms'] if prior else None)
            cells.append([round(v, 3) for v in xy] if xy is not None else [None, None])
            display = prior or p
            recovered_cut = p.get('method') in ('continuous_minimap_cut', 'backward_team_cluster')
            cells[-1].extend([display.get('position_source'), display['identity_status'], p['life_state'],
                              bool(gap or (not prior and not recovered_cut and not appearance.valid(f))), prior['radius_percent'] if prior else (p.get('uncertainty') or {}).get('radius_percent'),
                              display.get('method', 'input_reconstruction'),
                              [roster.index(u) for u in (display.get('identity_candidates', p.get('identity_candidates')) or []) if u in roster],
                              label if label != 'life_return' else None])
            if display.get('method') == 'occluded_peer_prediction':
                cells[-1].append(display['offset_source'])
            elif display.get('motion_model'):
                cells[-1].append(display['motion_model'])
        result.append(cells)
    return result


def write_viewer(path, baseline, routes, source):
    roster = [p['player_uid'] for p in routes['roster']]
    image = map_image(source)
    page_data = dict(roster=routes['roster'], map_name=image.stem.title() if image else routes['map_uid'], round=routes['frames'][0]['round_uid'],
                     pts=[f['video_ms'] for f in routes['frames']], before=_viewer_frames(baseline, roster),
                     after=_viewer_frames(routes, roster), deaths=routes.get('death_events', []),
                     spike_regions=[[i, roster.index(p['player_uid']), p['position_region']]
                                    for i, frame in enumerate(routes['frames']) for p in frame['players']
                                    if p.get('position_region')],
                     arcs=[[h['frame_index'], h['position'], h['candidate_uids']] for h in routes.get('overlap_arcs', [])],
                     mirrors=[[i, t['position'], t['identity_candidates'], t['color'], t['agent']]
                              for i, f in enumerate(routes['frames']) for t in f.get('unbound_tracks', ())],
                     minimap_rect=source.get('registration', {}).get('rect'),
                     video=Path(source['media_path']).resolve().as_uri(),
                     map=('data:image/png;base64,' + base64.b64encode(image.read_bytes()).decode() if image else None))
    payload = json.dumps(page_data, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    template = Path(__file__).with_name('trajectory_route_view.html').read_text(encoding='utf-8')
    path.write_text(template.replace('__DATA__', payload), encoding='utf-8')


def _native_round_number(map_uid, rid, *, stored=False):
    match = re.fullmatch(rf'(?:{re.escape(map_uid)}(?:-r?|:r)|r)([0-9]+)', rid)
    # Stage 0 keyed frames by video ID and map name, even in reconstructions
    # indexed by a RIB map UID. Only interpret these IDs from the selected bundle.
    if not match and stored:
        match = re.fullmatch(r'video-[A-Za-z0-9_-]+-[A-Za-z0-9_]+-r([0-9]+)', rid)
    if not match or int(match[1]) < 1:
        raise ValueError(f'V2 expects a native round UID for {map_uid}: {rid}')
    return int(match[1])


def run(reconstruction, config, output, *, cached=None, cache_sha256=None,
        observation_path=None, transitions_path=None, portrait_rounds=(), round_uid=None, route_prior=None, camera_models=None,
        native_positions=None, center_recheck_models=None, overlap_arcs=None,
        pipeline="v2", models=None, device="cpu", media_digests=None, observer_continuity=True):
    reconstruction, config, output = map(Path, (reconstruction, config, output))
    if output.exists():
        raise FileExistsError(output)
    if bool(cached) != bool(cache_sha256):
        raise ValueError('A reused appearance file requires its SHA-256')
    bundle = read(reconstruction)
    round_ids = list(dict.fromkeys(f['round_uid'] for f in bundle['frames']))
    if pipeline == 'v2' and round_uid is not None and round_uid not in round_ids:
        number = _native_round_number(bundle['map_uid'], round_uid)
        matches = [rid for rid in round_ids if _native_round_number(bundle['map_uid'], rid, stored=True) == number]
        if len(matches) == 1:
            round_uid = matches[0]
    if not round_ids or round_uid is not None and round_uid not in round_ids:
        raise ValueError('Requested native video round is missing')
    source = read(config)['sources'][bundle['map_uid']]
    if pipeline not in ('v2', 'legacy'):
        raise ValueError('Unknown route pipeline')
    if pipeline == 'legacy' and bundle.get('minimap_team_uid') is not None:
        raise ValueError('minimap_team_uid requires V2')
    if pipeline == 'v2':
        if any((cached, observation_path, transitions_path, portrait_rounds, route_prior,
                camera_models, native_positions is not None, center_recheck_models, overlap_arcs)):
            raise ValueError('Legacy route options require --pipeline legacy')
        models = resolve_v2_models(models, config, source)
    prior = None
    if route_prior is not None:
        image = map_image(source)
        if image is None:
            raise ValueError('A route prior requires a hash-registered map overview')
        prior = trajectory_route_prior.RoutePrior(route_prior, image.stem.lower(), bundle['map_uid'])
    media_sha = media_sha256(source['media_path'], media_digests)
    if (source.get('media_sha256', media_sha) != media_sha or
            bundle.get('provenance', {}).get('media_sha256', media_sha) != media_sha):
        raise ValueError('Source video digest mismatch')
    if pipeline == 'legacy':
        baseline_sha, config_sha = sha(reconstruction), sha(config)

    def build(rid, target):
        selected = select_round(bundle,rid) if len(round_ids) > 1 else bundle
        if pipeline == 'v2':
            from .trajectory_video_recovery import run as recover_video
            number = _native_round_number(bundle['map_uid'], rid, stored=True)
            # Older reconstruction schemas lack a media-pinned HUD timeline.
            # Recover their HUD from native pixels using the configured interval.
            hud = None
            if bundle.get('provenance', {}).get('media_sha256'):
                hud = reconstruction
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                if hud and (len(round_ids) > 1 or rid != f"{bundle['map_uid']}-r{number:03d}"):
                    hud = Path(tmp)/'hud.json'
                    times = {f['video_ms'] for f in selected['frames']}
                    canonical = f"{bundle['map_uid']}-r{number:03d}"
                    compact_json(hud, {**selected, 'frames': [{**f, 'round_uid': canonical} for f in selected['frames']],
                                       'route_hud': [{**f, 'round_uid': canonical} for f in bundle.get('route_hud', [])
                                                     if f['video_ms'] in times
                                                     and f.get('round_uid', rid) in (rid, canonical)]})
                return recover_video(source['media_path'], config, bundle['map_uid'], number,
                                     models, target, hud=hud, device=device, media_digests=media_digests,
                                     observer_continuity=observer_continuity)
        minimap_team = source.get('minimap_team_uid')
        layouts = source.get('round_layouts', {})
        if any('minimap_team_uid' in layout for layout in layouts.values()):
            number = _native_round_number(bundle['map_uid'], rid, stored=True)
            minimap_team = layouts.get(str(number), {}).get('minimap_team_uid', minimap_team)
        if minimap_team is not None:
            raise ValueError('minimap_team_uid requires V2')
        return _run_round(selected, source, target, baseline_sha, config_sha, media_sha,
                          len(round_ids) > 1, cached, cache_sha256, observation_path, transitions_path, portrait_rounds, prior, camera_models, native_positions is not False, center_recheck_models, overlap_arcs is not False)

    if round_uid is not None or len(round_ids) == 1:
        return build(round_uid or round_ids[0],output)
    if cached or observation_path or transitions_path or portrait_rounds:
        raise ValueError('Use --round-uid when supplying separate per-round visual evidence')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.map-routes-',dir=output.parent) as tmp:
        stage = Path(tmp)/'map'
        stage.mkdir()
        rows = []
        for i,rid in enumerate(round_ids,1):
            folder = f'round-{i:03d}'
            try:
                receipt = build(rid,stage/folder)
            except AliasReviewRequired as exc:
                # The round lives in temporary map staging. Keep its review evidence
                # beside the requested map even when that staging tree is discarded.
                raise AliasReviewRequired(output, exc.report) from None
            rows.append(dict(round_uid=rid,folder=folder,routes_sha256=receipt['routes_sha256']))
        atomic_json(stage/'rounds.json',rows)
        links = ''.join(f'<li><a href="{r["folder"]}/routes.html">{html.escape(r["round_uid"])}</a></li>' for r in rows)
        (stage/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                                       '<title>比赛路线</title><h1>比赛路线</h1><ul>'+links+'</ul></html>',encoding='utf8')
        stage.rename(output)
    return dict(map_uid=bundle['map_uid'],rounds=rows)


def select_round(bundle, rid):
    return {**bundle, 'frames':[f for f in bundle['frames'] if f['round_uid']==rid],
            'observations':[o for o in bundle.get('observations',[]) if o.get('round_uid')==rid]}


def _run_round(bundle, source, output, baseline_sha, config_sha, media_sha, selected_from_map,
               cached, cache_sha256, observation_path, transitions_path, portrait_rounds, prior=None, camera_models=None,
               native_positions=False, center_recheck_models=None, overlap_arcs=True):
    trajectory_routes._check_bundle(bundle)
    inputs = dict(reconstruction_sha256=baseline_sha, config_sha256=config_sha, media_sha256=media_sha,
                  search_sha256=sha(Path(appearance.__file__)))
    if selected_from_map:
        inputs['round_uid'] = bundle['frames'][0]['round_uid']
    observations = bundle.get('observations', [])
    supplementary = {}
    details = []
    if observation_path:
        doc = read(observation_path)
        if (doc.get('asset_id') != bundle['asset_id'] or doc.get('round_uid') != bundle['frames'][0]['round_uid']
                or doc.get('mode') != 'video_only' or doc.get('registration') != source['registration']):
            raise ValueError('Video detections belong to a different asset, round, mode or registration')
        observations = doc['observations']
        supplementary['observations_sha256'] = sha(observation_path)
        details = doc.get('evidence', [])
    original = bundle
    corrections = []
    if camera_models is not None:
        bundle, corrections = trajectory_route_competing_centers.resolve(
            bundle, source, camera_models, observations=observations)
    original_inputs = inputs.copy()
    if corrections:
        inputs['center_corrections_sha256'] = hashlib.sha256(
            json.dumps(corrections, sort_keys=True, allow_nan=False).encode()).hexdigest()
    evidence = None
    if cached:
        raw = Path(cached).read_bytes()
        if hashlib.sha256(raw).hexdigest() != cache_sha256:
            raise ValueError('Appearance cache digest mismatch')
        evidence = json.loads(raw)
        if evidence.get('inputs') not in (original_inputs, inputs) or evidence.get('derived_portrait_evidence'):
            raise ValueError('Appearance evidence does not match this input, video, config and search code')
        if evidence['inputs'] != inputs:
            evidence = None  # The verified cache used the superseded centers.
    if evidence is None:
        evidence = appearance.search(bundle, source)
        evidence['inputs'] = inputs
    if corrections:
        supplementary['center_corrections'] = corrections
    base_evidence = json.dumps(evidence, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    peers = [read(p) for p in portrait_rounds]
    for peer in peers:
        trajectory_routes._check_bundle(peer)
    if peers:
        supplementary['portrait_round_sha256'] = [sha(p) for p in portrait_rounds]
        evidence = trajectory_route_portrait_bank.extend(bundle, source, evidence, peers)
    evidence, controls = trajectory_route_portrait_controls.filter_evidence(bundle, source, evidence, peers)
    affected = {entry['player_uid'] for entry in controls['rejected']}
    evidence = trajectory_route_fragments.scan(bundle, source, evidence, peers, recheck_uids=affected)
    controls['recovered_matches'] = sum(bool(m.get('gallery_rechecked')) for row in evidence['frames']
                                         for m in row['matches'].values())
    life = trajectory_route_killfeed.scan(bundle, source)
    require_resolved(life, bundle, output)
    portal_readings = {}
    automatic_events = trajectory_route_displacements.find(
        bundle, source, details, evidence, special_banners=life.get('special_banners', ()),
        portrait_manifest=camera_models, portal_readings=portal_readings)
    events = read(transitions_path) if transitions_path else []
    if transitions_path:
        if not isinstance(events,list) or any(e.get('source') != 'reviewed_video' or e.get('human_confirmed') is not True for e in events):
            raise ValueError('Supplied exceptions require review of the named player in the source video')
        supplementary['transitions_sha256'] = sha(transitions_path)
    supplied_ids = {(e['player_uid'], e['video_ms']) for e in events}
    events = events + [e for e in automatic_events if (e['player_uid'], e['video_ms']) not in supplied_ids]
    centers = trajectory_route_roster.read_centers(bundle, source, observations)
    centers['residual_portraits'] = trajectory_route_residual_portraits.search(bundle, source, centers, evidence)
    classifications = {} if native_positions or camera_models is not None else None
    if camera_models is not None:
        sequences = trajectory_route_portrait_sequences.search(bundle, source, centers, evidence, camera_models, classifications)
        centers['portrait_sequences'] = sequences
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.route-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'round'
        stage.mkdir()
        (stage/'appearance-cache.json').write_text(base_evidence, encoding='utf8')
        compact_json(stage / 'appearance.json', {**evidence, 'derived_portrait_evidence': True})
        compact_json(stage / 'portrait-controls.json', controls)
        compact_json(stage / 'team-centers.json', centers)
        compact_json(stage / 'movement-events.json', events)
        surface = trajectory_route_surface.load(source, bundle['frames'])
        flow = trajectory_route_flow.search(bundle, source, surface, events)
        compact_json(stage/'native-flow.json', flow)
        optional_modules = []
        native_seeds = proposed = None
        if native_positions:
            from . import trajectory_route_native_fusion as fusion
            from . import trajectory_route_native_motion as motion
            from . import trajectory_route_native_observations as native

            optional_modules.extend((fusion, motion, native))
            geometry = source.get('registration') or {}
            if source.get('avatar_diameter_px') and geometry.get('rect') and geometry.get('homography'):
                proposed = native.recover(original, source, observations, portrait_manifest=camera_models,
                                          centers=centers, classifications=classifications)
                native_seeds = motion.distinct_centers(bundle, source, proposed)
        routes = trajectory_routes.recover(bundle, evidence, centers=centers, events=events, surface=surface,
                                          flow=flow, native_centers=native_seeds)
        trajectory_route_killfeed.apply(routes, life)
        compact_json(stage/'life-events.json', life)
        partial = trajectory_route_occluded_portrait.scan(bundle, source, evidence, peers, routes)
        trajectory_route_occluded_portrait.apply(routes, partial, surface)
        compact_json(stage/'occluded-portraits.json', partial)
        trajectory_route_motion_curve.apply(routes, surface)
        trajectory_route_overlay.apply(routes, bundle, source, surface)
        if prior is not None:
            routes['historical_route_prior'] = dict(model=prior.provenance, spans=trajectory_route_prior.apply(routes, prior, surface))
            supplementary['historical_route_prior_sha256'] = prior.provenance['sha256']
        trajectory_route_bridge_motion.apply(routes, surface)
        camera_gaps = trajectory_route_camera_gap.apply(routes, bundle, source, evidence, surface, prior=prior, camera_models=camera_models)
        if camera_models is not None:
            supplementary['camera_models_manifest_sha256'] = sha(Path(camera_models))
        if native_positions:
            if proposed is not None:
                report = fusion.place(routes, source, proposed, surface)
            else:
                report = dict(status='native_geometry_unavailable', centers=[], applied={})
            compact_json(stage/'native-observations.json', report)
            supplementary['native_observations_sha256'] = sha(stage/'native-observations.json')
            supplementary['native_position_code_sha256'] = {
                Path(module.__file__).name: sha(Path(module.__file__)) for module in (fusion, motion, native)}
        if center_recheck_models is not None:
            from . import trajectory_route_center_recheck as recheck

            optional_modules.append(recheck)
            report = recheck.refine(routes, source, observations, surface, center_recheck_models)
            compact_json(stage/'center-rechecks.json', report)
            supplementary['center_rechecks_sha256'] = sha(stage/'center-rechecks.json')
            supplementary['center_recheck_model_manifest_sha256'] = sha(Path(center_recheck_models))
            supplementary['center_recheck_code_sha256'] = sha(Path(recheck.__file__))
        deaths = trajectory_route_deaths.apply(routes, source, life, surface)
        trajectory_route_visible_gaps.apply(routes, source, centers, surface)
        trajectory_route_prior_recheck.apply(routes, source, centers, surface)
        trajectory_route_icon_continuity.apply(routes, source, surface)
        trajectory_route_crowd_portraits.apply(routes, source, centers, classifications, camera_models, surface)
        trajectory_route_team_regions.apply(routes, source, centers, surface)
        arcs = trajectory_route_arcs.apply(routes, source, centers, surface) if overlap_arcs else []
        supplementary['overlap_arcs_enabled'] = overlap_arcs
        if arcs:
            routes['overlap_arcs'] = arcs
        from . import trajectory_route_crowded_portals
        crowded_crossings = trajectory_route_crowded_portals.apply(routes, source, centers, portal_readings)
        if crowded_crossings:
            supplementary['crowded_portal_crossings'] = crowded_crossings
        optional_modules.append(trajectory_route_crowded_portals)
        compact_json(stage/'death-events.json', deaths)
        compact_json(stage/'camera-gaps.json', camera_gaps)
        routes['surface'] = dict(enabled=surface is not None, overview_sha256=source['registration'].get('overview_sha256'),
                                 counts=dict(surface.counts) if surface is not None else {})
        route_modules = (
            appearance, trajectory_routes, trajectory_route_arcs, trajectory_route_competing_centers,
            trajectory_route_camera_gap, trajectory_route_camera_gap.portraits, trajectory_route_portrait_sequences,
            trajectory_route_bridge_motion, trajectory_route_prior, trajectory_route_clock_prefix,
            trajectory_route_camera_peers, trajectory_route_overlay, trajectory_route_portrait_controls,
            trajectory_route_team_regions, trajectory_route_crowd_portraits, trajectory_route_residual_portraits, trajectory_route_killfeed, trajectory_route_deaths,
            trajectory_route_deaths.transitions, trajectory_route_motion_curve,
            trajectory_route_peer_motion, trajectory_route_occluded_portrait, trajectory_route_continuity,
            trajectory_route_overlap, trajectory_route_roster, trajectory_route_displacements,
            trajectory_route_portal_gallery, trajectory_route_portrait_bank, trajectory_route_fragments,
            trajectory_route_surface, trajectory_route_flow, trajectory_route_visible_gaps, trajectory_route_prior_recheck, trajectory_route_icon_continuity, *optional_modules,
        )
        route_code = [Path(__file__), *(Path(module.__file__) for module in route_modules)]
        routes['provenance'] = dict(input_reconstruction_sha256=baseline_sha, appearance_file='appearance.json',
                                    appearance_sha256=sha(stage/'appearance.json'), portrait_controls_sha256=sha(stage/'portrait-controls.json'),
                                    camera_gaps_sha256=sha(stage/'camera-gaps.json'),
                                    team_centers_sha256=sha(stage/'team-centers.json'), flow_sha256=sha(stage/'native-flow.json'), supplementary=supplementary,
                                    occluded_portraits_sha256=sha(stage/'occluded-portraits.json'),
                                    life_events_sha256=sha(stage/'life-events.json'), death_events_sha256=sha(stage/'death-events.json'),
                                    movements_sha256=sha(stage/'movement-events.json'),
                                    code_sha256={path.name: sha(path) for path in route_code},
                                    external_positions_read_by_route_stage=False)
        compact_json(stage / 'routes.json', routes)
        write_viewer(stage / 'routes.html', original, routes, source)
        result = dict(round_uid=routes['frames'][0]['round_uid'], inputs=inputs,
                      routes_sha256=sha(stage/'routes.json'), appearance_cache_sha256=sha(stage/'appearance-cache.json'),
                      provenance=routes['provenance'],
                      before=measure(original), after=measure(routes), reference_labels_read=False)
        atomic_json(stage / 'receipt.json', result)
        stage.rename(output)
    return result
