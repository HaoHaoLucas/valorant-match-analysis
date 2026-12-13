"""Regenerate one round's visual observations on its native HUD/life timeline."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import tempfile

from .media_digest import media_sha256
from .agent_identity_bundle_loader import file_sha256
from .agent_team_color import TeamColor
from .player_icon_circle_v2 import POLICY
from .trajectory_compact_identity import CompactIdentity, bind_frame_identity, native_square_crop
from .trajectory_compact_video import apply_team_color, reject_duplicate_uids
from .trajectory_route_appearance import _crops_at, valid
from .trajectory_round_team_mapping import mapped_detail
from .trajectory_stage1_video import _load_detector
from .agent_names import agent_key
from .trajectory_team_color_chain import complete_mapping
from .trajectory_sidebar_colors import sidebar_witnesses
from .trajectory_upstream_assignment import assign_round, player_scores
from .trajectory_visual_trials import transform


def read(path):
    return json.loads(Path(path).read_bytes())


def portrait_checkpoint(models, source):
    """Select the portrait model for the visible roster on an allied broadcast."""
    profile = models.get('allied_portrait')
    team = source.get('minimap_team_uid')
    if profile is not None:
        if not isinstance(profile, dict) or set(profile) != {'agent', 'checkpoint', 'checkpoint_sha256'}:
            raise ValueError('An allied portrait profile requires agent, checkpoint and checkpoint_sha256')
        agent = profile['agent']
        if not isinstance(agent, str) or not agent.strip():
            raise ValueError('An allied portrait profile requires a nonempty agent name')
        agent = agent_key(agent.strip().casefold())
        if team is not None and any(p.get('team_uid') == team
                                    and agent_key((p.get('agent') or '').casefold()) == agent
                                    for p in source['roster']):
            return profile
    return models


def native_timeline(bundle, source, mapping):
    frames = bundle['frames']
    rid = mapping['round_uid']
    roster = bundle['roster']
    uids = {p['player_uid'] for p in roster}
    if not frames or source['roster'] != roster or len(uids) != len(roster):
        raise ValueError('Native frames and matching unique rosters required')
    result = {}
    previous = previous_state = None
    segment = 0
    for frame in frames:
        pts = frame['video_ms']
        if (frame['round_uid'] != rid or not math.isfinite(pts) or round(pts, 3) in result
                or (previous is not None and pts <= previous)):
            raise ValueError('Expected one ordered round matching HUD color mapping')
        if frame.get('validity', {}).get('broadcast_replay'):
            frame['view_valid'] = False
        players = frame['players']
        if {p['player_uid'] for p in players} != uids or len(players) != len(uids):
            raise ValueError('Incomplete or duplicate native roster')
        # Use only native timestamps, validity and life. Old coordinates and their
        # backing observation IDs must never leak into either experiment arm.
        frame['players'] = [{**{k: p[k] for k in ('player_uid', 'life_state', 'life_segment_id', 'life_source', 'life_before_feed', 'life_observed_at_ms', 'killfeed_video_ms') if k in p},
                             'position': None, 'position_source': None, 'identity_status': 'unassigned'}
                            for p in players]
        state = (valid(frame), tuple((p['player_uid'], p['life_segment_id'], p['life_state'] == 'dead')
                                     for p in frame['players']))
        if previous is None or state != previous_state or pts - previous > 180:
            segment += 1
        result[round(pts, 3)] = (frame, segment)
        previous, previous_state = pts, state
    return result


def sample_times(native, fps):
    """First actual frame on/after each grid point; never accumulate rounding drift."""
    origin = next(iter(native.values()))[0]['video_ms']
    index = 0
    for frame, _ in native.values():
        t = frame['video_ms']
        elapsed = (t - origin + .001) * fps / 1000
        if elapsed >= index:
            yield t
            index = math.floor(elapsed) + 1


def detector_options():
    return dict(imgsz=640, conf=POLICY['confidence'], iou=POLICY['iou'], agnostic_nms=True, max_det=300)


def detect_batch(model, crops, device, capture=None):
    detections = []
    options = detector_options()
    if capture is not None:
        options['predictor'] = capture.predictor()
    for result in model.predict(crops, device=device, verbose=False, **options):
        boxes = result.boxes.data.cpu().numpy()
        if capture is not None:
            capture.post_nms.append(boxes.tolist())
        detections.append([(box[:2] * .5 + box[2:4] * .5, float(box[4]))
                           for box in boxes])
    return detections


def _binding_context(obs, frame, mapping):
    teams = mapped_detail(obs, {}, mapping).get('team_bindings', {})
    team_colors = {item['team_uid']: label for label, item in teams.items()}
    living = {p['player_uid'] for p in frame['players'] if p['life_state'] != 'dead'}
    return teams, team_colors, living


def observe(batch, detector, portrait, color, source, mapping, device, policy, direct, *, collect_colors=False, capture=None):
    crops = [item[1] for item in batch]
    images, records = [], []
    options = {} if capture is None else dict(capture=capture)
    for (obs, roi, frame, segment), boxes in zip(batch, detect_batch(detector, crops, device, **options), strict=True):
        teams, team_colors, living = _binding_context(obs, frame, mapping)
        name = frame.get('pov_nameplate') if (source.get('observer_hud') or {}).get('name_rect') else None
        selected = None
        if name and name['player_uid'] in living:
            obs['pov_nameplate'] = name
            from .trajectory_selected_marker import selected_marker
            selected = selected_marker(roi, [point for point, _ in boxes], source['avatar_diameter_px'])
        for index, (center, score) in enumerate(boxes):
            xy = center.tolist()
            did = f"{obs['round_uid']}:{obs['video_ms']:.6f}:{index}"
            det = dict(detection_id=did, center_px=xy, center_plot=transform(xy, source['registration']),
                       detector_score=score)
            if index == selected:
                det['named_pov_evidence'] = dict(name, video_ms=obs['video_ms'])
            obs['detections'].append(det)
            crop, geo = native_square_crop(roi, xy,
                avatar_diameter_px=source['avatar_diameter_px'], margin=source['crop_margin'],
                measurement_id=source['measurement_id'])
            images.append(crop)
            nearest = min((math.dist(center, p) for j, (p, _) in enumerate(boxes) if j != index),
                          default=2 * source['avatar_diameter_px'])
            weight = max(.1, min(1., nearest / source['avatar_diameter_px'])) * max(.01, score)
            records.append((det, obs, teams, team_colors, living, geo, weight, segment))

    def measurements():
        for start in range(0, len(images), 64):
            part = images[start:start + 64]
            yield from zip(records[start:start + 64], portrait.predict_batch(part),
                           color.predict_batch(part), strict=True)

    observations = [obs for obs, *_ in batch]
    result = _bind_measurements(observations, measurements(), source, policy, direct, collect_colors, capture)
    if capture is not None:
        capture.write_batch(observations)
    return result


def _bind_measurements(observations, measurements, source, policy, direct, collect_colors, capture=None):
    evidence, bindings = {}, {}
    for record, pred, col in measurements:
        det, obs, teams, team_colors, living, geo, weight, segment = record
        did = det['detection_id']
        if capture is not None:
            capture.record(det, pred, col, geo, weight)
        scores = player_scores(pred['identity_probabilities'], col['probabilities'],
                               team_colors, source['roster'])
        evidence[did] = dict(scores={u: v for u, v in scores.items() if u in living},
                             weight=weight * (1. if geo['geometry_eligible'] else .25),
                             segment=segment)
        # Keep absolute portrait mass: a five-slot renormalization would turn
        # even a background crop into a high-confidence roster vote.
        probabilities = {agent_key(k): v for k, v in pred['identity_probabilities'].items()}
        det['quality_weight'] = evidence[did]['weight']
        # Raw visual mass and measurement quality enter the V2 objective separately.
        det['visual_identity_scores'] = {
            p['player_uid']: float(probabilities.get(agent_key(p['agent']), 0.)
                * (col['probabilities'][team_colors[p['team_uid']]] if p['team_uid'] in team_colors else 1.))
            for p in source['roster'] if p['player_uid'] in living
            and p['player_uid'] in scores}
        det['identity_scores'] = {uid: value * (1. if geo['geometry_eligible'] else .25)
                                  for uid, value in det['visual_identity_scores'].items()}
        label = col['color']
        if (label in teams and geo['geometry_eligible']
                and col['probabilities'].get(label, 0.) >= 0.90):
            det['visual_team_uid'] = teams[label]['team_uid']
        if collect_colors and not teams and 'named_pov_evidence' not in det:
            det['_color_input'] = dict(portrait=probabilities, colors=col['probabilities'], label=label,
                eligible=geo['geometry_eligible'], isolated=weight >= det['detector_score'] - 1e-6,
                readability=pred.get('readability_probability'))
        pred['geometry_eligible'] = geo['geometry_eligible']
        apply_team_color(pred, dict(col, label=col['color']), obs, teams)
        bindings[did] = bind_frame_identity(pred, source['roster'], policy)
    unique = reject_duplicate_uids(observations, bindings)
    named = {did: b['player_uid'] for did, b in unique.items() if b.get('player_uid')}
    for did, uid in named.items():
        evidence[did]['direct_uid'] = uid
    return evidence, named if direct else {}


def apply_pov_bindings(observations, roster, evidence, bindings):
    from .trajectory_selected_marker import bind_selected_marker

    teams = {p['player_uid']: p['team_uid'] for p in roster}
    for obs in observations:
        selected = [d for d in obs['detections'] if 'named_pov_evidence' in d]
        name = obs.get('pov_nameplate')
        if not name or len(selected) != 1:
            continue
        marker = selected[0]
        uid = name['player_uid']
        bind_selected_marker(obs['detections'], marker, uid, teams[uid])
        for det in obs['detections']:
            did = det['detection_id']
            row = evidence[did]
            if det is marker:
                bindings[did] = row['direct_uid'] = uid
                row['scores'] = {uid: 2.}
            else:
                row['scores'].pop(uid, None)
                if bindings.get(did) == uid:
                    bindings.pop(did)
                if row.get('direct_uid') == uid:
                    row.pop('direct_uid')


def rebind_colors(observations, native, roster, mapping, policy, bindings, evidence=None):
    by_agent = {}
    for p in roster:
        by_agent.setdefault(agent_key(p['agent']), []).append(p['player_uid'])
    for obs in observations:
        if not any('_color_input' in d for d in obs['detections']):
            continue
        teams = mapped_detail(obs, {}, mapping).get('team_bindings', {})
        team_colors = {v['team_uid']: c for c, v in teams.items()}
        frame = native[round(obs['video_ms'], 3)][0]
        living = {p['player_uid'] for p in frame['players'] if p['life_state'] != 'dead'}
        names = {}
        for det in obs['detections']:
            vote = det.pop('_color_input', None)
            if not vote:
                continue
            did = det['detection_id']
            label, probs = vote['label'], vote['portrait']
            color_score = vote['colors'].get(label, 0.)
            if not teams:
                agent, score = max(probs.items(), key=lambda item: item[1])
                uids = by_agent.get(agent, [])
                if (len(uids) > 1 and set(uids) & living and vote['eligible'] and score >= .90
                        and label in ('red', 'teal') and color_score >= .90):
                    det['mirror_candidate'] = dict(agent=agent, color=label, uids=uids)
                continue
            bindings.pop(did, None)
            if evidence is not None:
                updated = player_scores(probs, vote['colors'], team_colors, roster)
                evidence[did]['scores'] = {u: v for u, v in updated.items() if u in living}
                evidence[did].pop('direct_uid', None)
            if max(probs.get('unknown', 0), probs.get('non_player', 0)) >= .5:
                continue
            visual = {p['player_uid']: probs.get(agent_key(p['agent']), 0.) * vote['colors'][team_colors[p['team_uid']]]
                      for p in roster if p['player_uid'] in living and p['team_uid'] in team_colors
                      and agent_key(p['agent']) in probs}
            det['visual_identity_scores'] = visual
            det['identity_scores'] = {u: v * (1. if vote['eligible'] else .25) for u, v in visual.items()}
            pred = dict(identity_probabilities=probs, geometry_eligible=vote['eligible'],
                        readability_probability=vote['readability'])
            if label in teams and color_score >= .90 and vote['eligible']:
                team = teams[label]
                det['visual_team_uid'] = team['team_uid']
                pred.update(team_uid=team['team_uid'], team_binding_independent=True,
                            team_binding_evidence_ids=team['evidence_ids'])
            names[did] = bind_frame_identity(pred, roster, policy)
        if names:
            unique = reject_duplicate_uids([obs], names)
            named = {did: b['player_uid'] for did, b in unique.items() if b.get('player_uid')}
            bindings.update(named)
            if evidence is not None:
                for did, uid in named.items():
                    evidence[did]['direct_uid'] = uid


def run(timeline_path, config_path, mapping_path, models_path, output, *, direct=False, device='cpu',
        evidence_only=False, color_chain=False, feed=None, capture_native=False):
    if direct and evidence_only:
        raise ValueError("Choose either direct control or native soft evidence")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'upstream'
        stage.mkdir()
        inputs = (timeline_path, config_path, mapping_path, models_path)
        if capture_native:
            from .trajectory_native_evidence import NativeEvidenceWriter
            with NativeEvidenceWriter(stage, inputs, detector_options(), color_chain) as capture:
                bundle = _detect_round(*inputs, direct, device, evidence_only, color_chain, feed, capture)
        else:
            bundle = _detect_round(*inputs, direct, device, evidence_only, color_chain, feed, None)
        (stage / 'raw.json').write_bytes(_encoded(bundle))
        if capture_native:
            capture.finish(bundle)
        stage.rename(output)
    return bundle['provenance']['upstream']


def _detect_round(timeline_path, config_path, mapping_path, models_path, direct, device, evidence_only,
                  color_chain, feed, capture):
    bundle, mapping = map(read, (timeline_path, mapping_path))
    source = read(config_path)['sources'][bundle['map_uid']]
    digests = dict(timeline_sha256=file_sha256(timeline_path),
                   config_sha256=file_sha256(config_path), mapping_sha256=file_sha256(mapping_path))
    return _measure_round(bundle, source, mapping, models_path, digests, direct=direct, device=device,
                          evidence_only=evidence_only, color_chain=color_chain, feed=feed, capture=capture)


def _encoded(data):
    return json.dumps(data, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _snapshot(data):
    """Retain JSON key coercion, bytes and isolation of a file-backed handoff."""
    payload = _encoded(data)
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def detect_bundle(timeline, source, mapping, models_path, *, device='cpu', color_chain=False, feed=None):
    """Measure a V2 round without staging the full input and raw timelines on disk."""
    bundle, timeline_hash = _snapshot(timeline)
    config, config_hash = _snapshot(dict(sources={source['map_id']: source}))
    colors, mapping_hash = _snapshot(mapping)
    digests = dict(timeline_sha256=timeline_hash, config_sha256=config_hash, mapping_sha256=mapping_hash)
    raw = _measure_round(bundle, config['sources'][bundle['map_uid']], colors, models_path, digests,
                         direct=False, device=device, evidence_only=True, color_chain=color_chain,
                         feed=feed, capture=None)
    # Downstream stages mutate the raw round. Match the standalone detector's
    # JSON representation even if a model yielded tuples or shared objects.
    return json.loads(_encoded(raw))


def _measure_round(bundle, source, mapping, models_path, digests, *, direct, device, evidence_only,
                   color_chain, feed, capture):
    models = read(models_path)
    video = Path(source['media_path'])
    digest = media_sha256(video)
    if digest != bundle['provenance']['media_sha256']:
        raise ValueError('Source media differs from the native timeline')
    native = native_timeline(bundle, source, mapping)
    model_dir = Path(models_path).parent
    detector_spec = models['detector']
    profile = portrait_checkpoint(models, source)
    portrait_sha = profile['checkpoint_sha256']
    portrait = CompactIdentity(model_dir / profile['checkpoint'], portrait_sha, device)
    if profile is not models:
        target = agent_key(profile['agent'].strip().casefold())
        if target not in portrait.classes or target in portrait.metadata.get('missing_target_agents', ()):
            raise ValueError(f'The allied portrait checkpoint has no trained {target} class')
    if any(agent_key(p.get('agent')) == 'hush' for p in source['roster']):
        if 'hush' not in portrait.classes or 'hush' in portrait.metadata.get('missing_target_agents', ()):
            raise ValueError(
                'The round roster includes Hush, but the pinned portrait checkpoint has no trained Hush class. '
                'Supply a Hush-trained compact checkpoint and its SHA-256 in the model manifest.'
            )
    detector = _load_detector(dict(detector_spec, weights=model_dir / detector_spec['weights']))
    color = TeamColor(model_dir / models['team_color_checkpoint'], models['team_color_checkpoint_sha256'], device)
    rect = source['registration']['rect']
    observations, evidence, bindings = [], {}, {}
    fps = 5 if direct else 15
    def samples():
        for pts, roi in _crops_at(video, rect, set(sample_times(native, fps))):
            frame, segment = native[round(pts, 3)]
            t = frame['video_ms']
            obs = dict(video_ms=t, round_uid=frame['round_uid'], view_valid=valid(frame),
                       cut=frame['validity'].get('cut', False), roi_px=rect,
                       segment_id=segment, detections=[])
            observations.append(obs)
            if obs['view_valid']:
                yield obs, roi, frame, segment
    stream = samples()
    while batch := list(itertools.islice(stream, 8)):
        scores, named = observe(batch, detector, portrait, color, source, mapping, device,
                                models.get('identity_policy'), direct or evidence_only, collect_colors=color_chain,
                                capture=capture)
        evidence.update(scores)
        bindings.update(named)
    if color_chain:
        def sidebar(times):
            return sidebar_witnesses(video, times, source['roster'])
        complete_mapping(mapping, observations, bundle['frames'], source['roster'], feed, sidebar)
    solver = _finish_round(bundle, observations, native, source, mapping, models, bindings, evidence,
                           direct, evidence_only, color_chain)
    # Preserve the original producer under its own name, not as the producer of
    # the replacement observations.
    prior = bundle['provenance']
    provenance = {k: prior[k] for k in ('media_sha256', 'life_sha256', 'external_inputs',
                                         'matched_replay_positions_used') if k in prior}
    provenance['timeline_producer'] = prior
    bundle['provenance'] = provenance
    provenance.update(center_sha256=detector_spec['model_sha256'], agent_sha256=portrait_sha,
                      color_sha256=models['team_color_checkpoint_sha256'])
    provenance['upstream'] = dict(method='single_frame' if direct else ('visual_evidence' if evidence_only else 'roster_pooled_milp'),
        fps=fps, solver=solver, **digests, models_sha256=file_sha256(models_path), old_positions_used=False)
    return bundle


def _finish_round(bundle, observations, native, source, mapping, models, bindings, evidence,
                  direct, evidence_only, color_chain):
    if color_chain:
        rebind_colors(observations, native, source['roster'], mapping, models.get('identity_policy'),
                      bindings, evidence if not direct and not evidence_only else None)
        bundle['hud_mapping'] = mapping
    if (source.get('observer_hud') or {}).get('name_rect'):
        apply_pov_bindings(observations, source['roster'], evidence, bindings)
    solver = None
    if not direct and not evidence_only:
        bindings, solver = assign_round(observations, evidence, source['avatar_diameter_px'], bundle.get('visual_relocations', ()))
    for obs in observations:
        frame, _ = native[round(obs['video_ms'], 3)]
        players = {p['player_uid']: p for p in frame['players']}
        for det in obs['detections']:
            did = det['detection_id']
            player = players.get(bindings.get(did))
            if player is not None and player['life_state'] != 'dead':
                player.update(position=det['center_plot'], position_source='observed',
                              identity_status='assigned', observation_ids=[did],
                              conditional_alive=player['life_state'] == 'unknown')
    bundle['avatar_diameter_px'] = source['avatar_diameter_px']
    bundle['observations'] = observations
    return solver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('timeline', 'config', 'mapping', 'models', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--direct', action='store_true', help='Run the paired 5 fps single-frame control')
    parser.add_argument('--capture-native', action='store_true', help='Save native evidence with raw.json')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    print(json.dumps(run(args.timeline, args.config, args.mapping, args.models, args.output,
                         direct=args.direct, device=args.device, capture_native=args.capture_native)))


if __name__ == '__main__':
    main()
