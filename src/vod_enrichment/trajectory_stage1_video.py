"""Stage 1 native-PTS video inference and conservative evidence helpers."""
from __future__ import annotations

import math


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def reduce_hud_life(reading: dict) -> dict:
    """Reduce reusable FullReader evidence without roster or replay lookups.

    Output preserves raw slot cues and actual frame PTS. A death card alone
    cannot establish death; temporal corroboration and identity remain the
    caller's responsibility. Unverified layouts always abstain.
    """
    pts = reading['video_ms']
    if not _finite(pts) or pts < 0:
        raise ValueError('Invalid HUD presentation timestamp')
    slots = []
    for index, raw in enumerate(reading.get('slots', [])):
        hp = raw.get('health', {}).get('value')
        bar = raw.get('health_bar_evidence', {}).get('active_candidate')
        death = raw.get('death_card') is True
        candidate, reason = 'unknown', 'video_life_evidence_insufficient'
        if reading.get('layout') != 'active':
            reason = 'layout_unverified'
        elif death and (_finite(hp) and hp > 0 or bar is True):
            reason = 'conflicting_life_cues'
        elif _finite(hp) and 0 < hp <= 100 and bar is True:
            candidate, reason = 'alive', 'positive_health_and_bar'
        elif death and (hp is None or hp == 0) and bar is False:
            candidate, reason = 'dead', 'death_card_requires_temporal_corroboration'
        slots.append({'slot_index': index, 'life_state': 'unknown',
                      'life_candidate': candidate, 'reason': reason,
                      'identity_status': 'unassigned', 'player_uid': None,
                      'confidence': None, 'raw': raw})
    return {'video_ms': pts, 'source': 'video_hud', 'slots': slots,
            'layout': reading.get('layout'),
            'killfeed_candidates': reading.get('killfeed', []),
            'limitation': 'Single-frame cues; no identity binding or confirmed life transitions'}


def build_tracklets(observations: list[dict], *, max_gap_ms=250,
                    max_distance_px=12, appearance=None, min_similarity=.5) -> list[dict]:
    """Link only mutually unique gated neighbors in consecutive valid frames.

    Accepts RawObservation dictionaries (centers are native ROI pixels).
    Resets on invalid views, missing detections, round/asset/ROI/registration
    changes and long gaps. The configurable 250 ms default is stricter than
    the planned 500 ms break. Duplicate-center/overlapping gated neighbors are
    ambiguous and start new tracks. Optional normalized internal-texture
    signatures gate continuity; they do not assign identity. No motion
    prediction, gap filling, or life inference is performed.
    """
    if not all(_finite(v) and v > 0 for v in (max_gap_ms, max_distance_px)):
        raise ValueError('Tracklet gates must be finite and positive')
    if not _finite(min_similarity) or not -1 <= min_similarity <= 1:
        raise ValueError('Invalid appearance similarity gate')
    tracks, previous = [], []
    previous_key, previous_pts = None, None
    seen = set()
    for obs in observations:
        pts = obs['video_ms']
        if not _finite(pts) or pts < 0 or previous_pts is not None and pts <= previous_pts:
            raise ValueError('Observations require strictly increasing finite PTS')
        key = (obs.get('asset_id'), obs.get('round_uid'),
               tuple(obs['roi_px']), obs.get('registration_version'))
        if key != previous_key or previous_pts is None or pts - previous_pts > max_gap_ms:
            previous = []
        current = []
        for detection in obs.get('detections', []):
            did, center = detection['detection_id'], detection['center_px']
            if did in seen:
                raise ValueError('Duplicate detection ID')
            seen.add(did)
            if len(center) != 2 or not all(_finite(v) for v in center):
                raise ValueError('Invalid detection center')
            if not (0 <= center[0] <= obs['roi_px'][2] and 0 <= center[1] <= obs['roi_px'][3]):
                raise ValueError('Detection center outside ROI')
            if obs['view_valid']:
                current.append((detection, tuple(center)))
        if not obs['view_valid']:
            previous = []
        def compatible(detection, old):
            if appearance is None:
                return True
            a,b=appearance.get(detection['detection_id']),appearance.get(old[2])
            return (a is not None and b is not None and len(a)==len(b)
                    and all(_finite(v) for v in (*a,*b))
                    and sum(x*y for x,y in zip(a,b))>=min_similarity)
        neighbors = [[i for i, old in enumerate(previous)
                      if math.dist(center, old[1]) <= max_distance_px and compatible(detection,old)]
                     for detection, center in current]
        reverse_counts = [sum(i in candidates for candidates in neighbors)
                          for i in range(len(previous))]
        following = []
        for (detection, center), candidates in zip(current, neighbors):
            if len(candidates) == 1 and reverse_counts[candidates[0]] == 1:
                track = previous[candidates[0]][0]
            else:
                track = {'tracklet_id': f'tracklet:{len(tracks):06d}',
                         'asset_id': obs.get('asset_id'), 'round_uid': obs.get('round_uid'),
                         'player_uid': None, 'identity_status': 'unassigned',
                         'status': 'continuity_candidate', 'confidence': None, 'samples': []}
                tracks.append(track)
            track['samples'].append({'video_ms': pts, 'detection_id': detection['detection_id'],
                                     'center_px': list(center)})
            following.append((track, center, detection['detection_id']))
        previous, previous_key, previous_pts = following, key, pts
    return tracks


def _colour_evidence(image, *, ring=False):
    """Fixed HSV presence gates reused from HUD colours; no probability."""
    import cv2
    import numpy as np
    result = {'label': None, 'red_pixels': 0, 'teal_pixels': 0, 'sample_pixels': 0,
              'confidence': None, 'reason': 'colour_unobserved',
              'policy': {'saturation_min': 100, 'value_min': 100, 'red_hue': [10,170],
                         'teal_hue': [70,110], 'min_pixels': 6, 'min_fraction': .15,
                         'dominance_ratio': 2, 'region': 'outer_annulus' if ring else 'hud_healthbar'}}
    if image is None or image.size == 0:
        return result
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h,s,v = cv2.split(hsv)
    mask = np.ones(h.shape, dtype=bool)
    if ring:
        yy,xx = np.indices(h.shape)
        radius = ((xx-(h.shape[1]-1)/2)/max(.5,h.shape[1]/2))**2 + ((yy-(h.shape[0]-1)/2)/max(.5,h.shape[0]/2))**2
        mask = (radius >= .72**2) & (radius <= 1.05**2)
    visible = mask & (s>100) & (v>100)
    red = int((visible & ((h<=10)|(h>=170))).sum())
    teal = int((visible & (h>=70) & (h<=110)).sum())
    total = int(mask.sum())
    label = 'red' if red >= 6 and red >= total*.15 and red >= 2*max(1,teal) else (
            'teal' if teal >= 6 and teal >= total*.15 and teal >= 2*max(1,red) else None)
    result.update(label=label, red_pixels=red, teal_pixels=teal, sample_pixels=total,
                  reason='dominant_saturated_colour' if label else 'unknown_or_mixed_colour')
    return result


def _hud_colour(slot, frame):
    rect = slot.get('card_rect_px')
    if not rect or len(rect) != 4 or slot.get('health_bar_evidence', {}).get('active_candidate') is not True:
        return _colour_evidence(None)
    x,y,w,h = rect
    if any(not isinstance(v,int) for v in rect) or min(x,y)<0 or w<310 or h<44 or x+w>frame.shape[1] or y+h>frame.shape[0]:
        return _colour_evidence(None)
    card = frame[y:y+h,x:x+w]
    if slot.get('screen_side') == 'right':
        card = card[:,::-1]
    return _colour_evidence(card[37:44,60:310])


def _filter_colour_match(match, entries, colour, *, video_ms, threshold, margin):
    """Filter only known incompatible teams; preserve every raw similarity."""
    result = {**match, 'team_colour': colour, 'team_filter_applied': False}
    if colour.get('label') is None:
        return result
    teams = {}
    player_teams = {}
    team_colours = {}
    for uid, _, evidence in entries:
        team = evidence.get('team_uid')
        if not team:
            continue
        player_teams[uid] = team
        observations = evidence.get('team_colour_observations', [])
        for observation in observations:
            label = observation.get('label')
            if label and observation.get('video_ms', math.inf) <= video_ms+.001:
                teams.setdefault(label,set()).add(team)
                team_colours.setdefault(team,set()).add(label)
    candidates = teams.get(colour['label'],set())
    if len(candidates) != 1:
        return {**result, 'team_filter_reason': 'colour_team_binding_unknown_or_conflicting'}
    team = next(iter(candidates))
    if len(team_colours[team]) != 1:
        return {**result, 'team_filter_reason': 'team_has_conflicting_colours'}
    # Unknown team bindings remain eligible: absence of evidence is not incompatibility.
    scores = [score for score in match.get('scores', [])
              if score['player_uid'] not in player_teams or player_teams[score['player_uid']] == team]
    accepted = bool(scores) and scores[0]['similarity'] >= threshold and (
        len(scores)==1 or scores[0]['similarity']-scores[1]['similarity'] >= margin)
    return {**result, 'player_uid': scores[0]['player_uid'] if accepted else None,
            'reason': 'fixed_video_prototype_match' if accepted else 'identity_ambiguous',
            'compatible_scores': scores, 'team_filter_applied': True, 'compatible_team_uid': team}


class FixedPrototypes:
    """Immutable caller-supplied video crops; similarity is not probability.

    Each entry supplies player_uid, image (BGR ndarray), and video evidence.
    Never updates prototypes from inferred identities or tracklets.
    """
    def __init__(self, entries=(), *, threshold=.85, margin=.10):
        import cv2
        import numpy as np
        self.threshold, self.margin = threshold, margin
        self.entries = []
        for entry in entries:
            if not entry.get('evidence') or entry.get('source') != 'video':
                raise ValueError('Identity prototypes require video evidence')
            image = entry['image'].copy()
            feature = cv2.resize(image, (24, 24)).astype(np.float32).flatten()
            feature -= feature.mean()
            norm = float(np.linalg.norm(feature))
            if norm == 0:
                raise ValueError('Constant identity prototype')
            self.entries.append((entry['player_uid'], feature / norm, entry['evidence']))

    def match(self, image):
        import cv2
        import numpy as np
        if not self.entries or image.size == 0:
            return {'player_uid': None, 'reason': 'identity_prototype_unavailable', 'scores': []}
        f = cv2.resize(image, (24, 24)).astype(np.float32).flatten()
        f -= f.mean()
        norm = float(np.linalg.norm(f))
        scores = sorted([{'player_uid': uid, 'similarity': float(np.dot(f / norm, v)) if norm else 0.,
                          'evidence': evidence} for uid, v, evidence in self.entries],
                        key=lambda v: -v['similarity'])
        accepted = scores[0]['similarity'] >= self.threshold and (len(scores) == 1 or
                    scores[0]['similarity'] - scores[1]['similarity'] >= self.margin)
        return {'player_uid': scores[0]['player_uid'] if accepted else None,
                'reason': 'fixed_video_prototype_match' if accepted else 'identity_ambiguous',
                'scores': scores, 'confidence': None}


def _hud_prototypes(reader, reading, frame, inp, entries, output):
    """Freeze the first usable, name+agent-bound video portrait per player."""
    if not (inp.roster_verified or inp.roster_confirmation is not None):
        return []
    if reading.get('layout') not in ('active', 'preround'):
        return []
    import cv2
    import hashlib
    from pathlib import Path
    import base64
    import numpy as np
    crops = []
    if hasattr(reader, 'cropper'):
        cropper = reader.cropper
        crops = (cropper.crop_player_info_preround(frame) if reading['layout'] == 'preround'
                 else cropper.crop_player_info(frame))
    payloads = {}
    duplicates = set()
    for payload in reading.get('prototype_portraits', []):
        index = payload.get('slot_index')
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            continue
        if index in payloads:
            duplicates.add(index)
        payloads[index] = payload.get('png_base64')
    for index in duplicates:
        payloads.pop(index, None)
    added = []
    seen = {entry['player_uid'] for entry in entries}
    for index, slot in enumerate(reading.get('slots', [])):
        name, agent = slot.get('name', {}).get('value'), slot.get('agent', {}).get('value')
        matches = [p for p in inp.roster if name and p.name and p.name.casefold() == name.casefold()
                   and agent and p.agent and p.agent.casefold() == agent.casefold()]
        if len(matches) != 1:
            continue
        colour = _hud_colour(slot, frame)
        colour_observation = {**colour, 'video_ms': reading['video_ms']}
        if matches[0].player_uid in seen:
            if colour['label']:
                prior = next(entry for entry in entries if entry['player_uid']==matches[0].player_uid)
                observations = prior['evidence'].setdefault('team_colour_observations', [])
                if colour['label'] not in {observation['label'] for observation in observations}:
                    observations.append(colour_observation)
                    prior['evidence']['team_colour'] = colour
            continue
        image = crops[index].get('agent_icon') if index < len(crops) else None
        if image is None and index in payloads:
            try:
                blob = base64.b64decode(payloads[index], validate=True)
                if not blob.startswith(b'\x89PNG\r\n\x1a\n'):
                    continue
                image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            except (ValueError, TypeError, cv2.error):
                continue
        if image is None or image.size == 0 or float(image.std()) < 1:
            continue
        uid = matches[0].player_uid
        # Use hashed filenames: local UIDs need not be safe path components.
        path = Path(output) / 'prototypes' / (hashlib.sha256(uid.encode()).hexdigest()[:20]+'.png')
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            raise OSError('Cannot persist HUD prototype')
        evidence = {'asset_id': inp.asset_id, 'video_ms': reading['video_ms'],
                    'slot_index': index, 'name': slot['name'], 'agent': slot['agent'],
                    'image_path': str(path), 'image_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'method': 'fixed_hud_portrait_name_agent_binding',
                    'team_uid': getattr(matches[0], 'team_uid', None), 'team_colour': colour,
                    'team_colour_observations': [colour_observation] if colour['label'] else []}
        added.append({'player_uid': uid, 'source': 'video', 'image': image.copy(), 'evidence': evidence})
        seen.add(uid)
    return added


def _load_detector(candidate):
    from pathlib import Path
    import hashlib
    path = Path(candidate['weights'])
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != candidate['model_sha256']:
        raise ValueError('Model SHA256 mismatch; fallback forbidden')
    # Ultralytics patches cv2.imread globally; restore the native reader so
    # Valoscribe grayscale digit templates remain 2D, including later rounds.
    import cv2
    native_imread = cv2.imread
    try:
        from ultralytics import YOLO
        return YOLO(str(path))
    finally:
        cv2.imread = native_imread


def _detect(model, crop, device):
    from .player_icon_circle_v2 import POLICY
    rows = []
    for result in model.predict(crop, imgsz=640, conf=POLICY['confidence'],
                                iou=POLICY['iou'], agnostic_nms=True,
                                device=device, max_det=300, verbose=False):
        if result.boxes is not None:
            for box, score in zip(result.boxes.xyxy.detach().cpu().tolist(),
                                  result.boxes.conf.detach().cpu().tolist()):
                w, h = crop.shape[1], crop.shape[0]
                box = [max(0., min(w, box[0])), max(0., min(h, box[1])),
                       max(0., min(w, box[2])), max(0., min(h, box[3]))]
                if box[2] > box[0] and box[3] > box[1]:
                    rows.append({'box': box, 'score': float(score)})
    return rows


def _runtime_environment(model, requested_device):
    import importlib.metadata
    import platform
    import sys
    versions = {'python': platform.python_version()}
    for package in ('av', 'numpy', 'opencv-python', 'opencv-contrib-python',
                    'torch', 'torchvision', 'ultralytics', 'pydantic', 'paddleocr', 'paddlepaddle'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    resolved = getattr(getattr(model, 'predictor', None), 'device', None)
    name = None
    if resolved is not None:
        if getattr(resolved, 'type', None) == 'cuda' and 'torch' in sys.modules:
            name = sys.modules['torch'].cuda.get_device_name(resolved)
        elif str(resolved) == 'cpu':
            name = platform.processor() or 'CPU'
    return {'dependency_versions': versions, 'device': {
        'requested': str(requested_device), 'resolved': str(resolved) if resolved is not None else None,
        'name': name, 'reason': None if resolved is not None else 'model_predictor_not_initialized'}}


def _diagnostic_frame(path, target, start, end, tolerance):
    from . import media
    # 1 microsecond of decode slack preserves frames whose binary float PTS
    # falls just below an exact requested millisecond, including zero tolerance.
    found = media.nearest_frame(path, target, start, end, tolerance + .001)
    if found is None or abs(found[0]-target) > tolerance+.001:
        return None
    return found


def run_round(source: dict, media_path, model_candidate: dict, output, *, round_uid=None,
              registration: dict, hud_reader=None, hud_options=None, prototypes=(),
              diagnostic_pts=(), diagnostic_tolerance_ms=50, device=0, agent_identity=None,
              recognition_policy='legacy', life_options=None):
    """Decode one VideoInput round at 5 fps; persist actual evidence only.

    registration is calibrated minimap config (rect, homography, overview_sha256).
    hud_options contains FullReader's dependency/layout/agents/ocr arguments.
    Main orchestrator must authorize candidate provenance before calling. This
    runner independently pins weights; it never reads replay or trains. Both
    product modes reuse this video-only layer; assisted joins belong upstream.
    Diagnostic requests are decoded separately and never added to tracklets.
    Returns JSON-serializable evidence plus evidence_path.
    """
    from pathlib import Path
    from time import perf_counter
    from collections import Counter
    started = perf_counter()
    from . import media, smoke_layout, store
    from .trajectory_schema import VideoInput, RawObservation
    inp = VideoInput.model_validate(source)
    rounds = [r for r in inp.rounds if round_uid is None or r.round_uid == round_uid]
    if len(rounds) != 1:
        raise ValueError('Select exactly one round_uid')
    rnd = rounds[0]
    start = rnd.video_start_ms if rnd.video_start_ms is not None else rnd.spans[0].video_start_ms
    end = rnd.video_end_ms if rnd.video_end_ms is not None else rnd.spans[-1].video_end_ms
    if not inp.map_name:
        raise ValueError('Video map_name required for registration')
    if not _finite(diagnostic_tolerance_ms) or diagnostic_tolerance_ms < 0:
        raise ValueError('Diagnostic tolerance must be finite and nonnegative')
    targets = list(diagnostic_pts)
    if any(not _finite(t) or not start <= t < end for t in targets):
        raise ValueError('Diagnostic PTS outside round')
    x, y, w, h = registration['rect']
    if any(not isinstance(v, int) for v in (x,y,w,h)) or min(x,y)<0 or min(w,h)<=0:
        raise ValueError('Invalid native ROI')
    reference = smoke_layout.template(inp.map_name, registration)
    reg_version = store.digest(registration)
    prototype_entries = list(prototypes)
    identity = FixedPrototypes(prototype_entries)
    agent_model = None
    if agent_identity:
        from .trajectory_stage1_identity import AgentTemplates, CropClassifier
        if agent_identity['method']=='template':
            agent_model=AgentTemplates(agent_identity['manifest'])
        elif agent_identity['method']=='resnet18':
            agent_model=CropClassifier(agent_identity['candidate'],device=agent_identity.get('device','cpu'))
        else:
            raise ValueError('Unknown independent agent identity method')
    roster_ids = {p.player_uid for p in inp.roster}
    if any(uid not in roster_ids for uid, _, _ in identity.entries):
        raise ValueError('Prototype player absent from source roster')
    model = _load_detector(model_candidate)
    if hud_reader is None:
        from .hud_full_reader import FullReader
        if hud_options is None:
            raise ValueError('FullReader hud_options required')
        options = dict(hud_options)
        executable = options.pop('python_executable', None)
        if executable:
            from .trajectory_stage1_hud_worker import SubprocessFullReader
            hud_reader = SubprocessFullReader(executable, **options)
        else:
            hud_reader = FullReader(**options)
    observations, evidence, registration_checks = [], [], []
    from .hud_full_state import LifeTracker
    if recognition_policy not in ('legacy', 'visual'):
        raise ValueError('Unknown recognition policy')
    from .hud_slot_binding import SlotBindings
    from .team_binding import TeamBindings
    roster_for_binding = [dict(player_uid=p.player_uid, name=p.name, agent=p.agent,
                               team_uid=p.team_uid) for p in inp.roster]
    slot_bindings = SlotBindings(roster_for_binding, allow_exact_name_only=bool(life_options))
    card_life = None
    if life_options:
        from .trajectory_stage1_life import CardLife, offline_rows
        card_life = CardLife(life_options, hud_options['layout'], str(device))
    team_manager = TeamBindings()
    life_tracker = LifeTracker(policy=recognition_policy)
    last_registration = -math.inf
    def observe(pts, frame, prefix):
        nonlocal last_registration, identity, team_manager
        reasons = []
        fits = frame.shape[0] >= y+h and frame.shape[1] >= x+w
        crop = frame[y:y+h, x:x+w]
        layout = smoke_layout.check(crop, reference) if fits else {
            'coordinate_transform_valid': False, 'reason': 'roi_outside_frame'}
        # Check current visibility every frame; record registration audits every 2s.
        if prefix == 'base' and pts-last_registration >= 2000:
            registration_checks.append({'video_ms': pts, **layout})
            last_registration = pts
        span = next((s for s in rnd.spans if s.video_start_ms <= pts < s.video_end_ms), None)
        valid = bool(layout['coordinate_transform_valid']) and span is not None and span.kind == 'live'
        if not layout['coordinate_transform_valid']:
            reasons.append(layout['reason'])
        if span is None or span.kind != 'live':
            reasons.append('unmapped_video_time' if span is None else 'video_'+span.kind)
        if any(v.start_video_ms <= pts and (v.end_video_ms is None or pts < v.end_video_ms)
               for v in [*rnd.invalid_views, *rnd.registration_interruptions]):
            valid = False
            reasons.append('annotated_view_or_registration_interruption')
        try:
            reading = hud_reader.read(frame, pts)
        except (ValueError, RuntimeError, OSError) as exc:
            reading = {'video_ms': pts, 'layout': 'reader_error', 'slots': [], 'killfeed': [],
                       'error': {'type': type(exc).__name__, 'message': str(exc)}}
            reasons.append('hud_reader_error')
        stable_slots = slot_bindings.observe(reading) if recognition_policy == 'visual' else None
        if stable_slots is not None and any(
                item.get('end_ms') == pts and item.get('closed_reason') == 'identity_conflict_or_reorder'
                for item in slot_bindings.intervals):
            team_manager = TeamBindings()
        if prefix == 'base':
            added = _hud_prototypes(hud_reader, reading, frame, inp, prototype_entries, output)
            if added:
                prototype_entries.extend(added)
                identity = FixedPrototypes(prototype_entries)
        team_bindings = {}
        if agent_model is not None and reading.get('layout')=='active':
            for slot in reading.get('slots',[]):
                name=slot.get('name',{}).get('value')
                agent=slot.get('agent',{}).get('value')
                players=[p for p in inp.roster if name and p.name and p.name.casefold()==name.casefold() and p.agent==agent]
                label=_hud_colour(slot,frame).get('label')
                if len(players)==1 and label:
                    team_bindings.setdefault(label,set()).add(players[0].team_uid)
        if stable_slots is not None:
            colour_observations = []
            fresh_named_colors = []
            for slot, binding in zip(reading.get('slots', []), stable_slots):
                colour = _hud_colour(slot, frame).get('label')
                if binding and colour:
                    colour_observations.append(dict(colour=colour, team_uid=binding['team_uid'],
                                                    identity_verified=True, slot_index=binding['slot_index']))
                    name = slot.get('name', {})
                    if (valid and reading.get('layout') == 'active' and binding.get('name')
                            and name.get('observed_at_ms') == pts
                            and (name.get('value') or '').casefold() == binding['name'].casefold()):
                        fresh_named_colors.append(dict(colour_observations[-1], player_uid=binding['player_uid'],
                                                       round_uid=rnd.round_uid, observed_at_ms=pts))
            active_teams = team_manager.observe(pts, colour_observations, layout=reading.get('layout'))
            team_bindings = {colour: {item['team_uid']} for colour, item in active_teams.items()}
        detections, details = [], []
        if fits:
            for i, row in enumerate(_detect(model, crop, device)):
                a,b,c,d = row['box']
                did = f'{prefix}:{inp.asset_id}:{rnd.round_uid}:{pts:.6f}:{i}'
                cx, cy = x+(a+c)/2, y+(b+d)/2
                matrix = registration['homography']
                v = [sum(row[j]*[cx,cy,1][j] for j in range(3)) for row in matrix]
                point = [v[0]/v[2], v[1]/v[2]] if valid and abs(v[2]) > 1e-12 else None
                if point is not None and not all(_finite(t) and 0 <= t <= 100 for t in point):
                    point = None
                if point is None and valid:
                    reasons.append('center_outside_registered_map')
                detections.append({'detection_id': did, 'center_px': [(a+c)/2,(b+d)/2],
                                   'center_plot': point,
                                   'detector_score': row['score'], 'center_conf': None})
                icon_crop = crop[int(b):math.ceil(d),int(a):math.ceil(c)]
                match = identity.match(icon_crop)
                colour = _colour_evidence(icon_crop, ring=True)
                match = _filter_colour_match(match, identity.entries, colour, video_ms=pts,
                                             threshold=identity.threshold, margin=identity.margin)
                if agent_model is not None:
                    from .trajectory_stage1_identity import bind_agent
                    match=bind_agent(agent_model.scores(icon_crop),inp.roster,colour,team_bindings,
                        threshold=agent_identity['threshold'],margin=agent_identity['margin'])
                import cv2
                import numpy as np
                from .trajectory_stage1_identity import texture
                signature=cv2.resize(texture(icon_crop),(8,8))[:,:,0].astype(np.float32).reshape(-1)
                signature-=signature.mean()
                norm=float(np.linalg.norm(signature))
                signature=(signature/norm).tolist() if norm else None
                details.append({'detection_id': did, 'box': row['box'], 'identity': match,
                                'appearance_signature':signature})
            if not detections:
                reasons.append('detector_no_player_icons')
        raw = RawObservation(obs_id=f'{prefix}:{rnd.round_uid}:{pts:.6f}', asset_id=inp.asset_id,
                             round_uid=rnd.round_uid, video_ms=pts, roi_px=(x,y,w,h),
                             view_valid=valid, registration_version=reg_version,
                             detections=detections).model_dump(mode='json')
        life = reduce_hud_life(reading)
        killed = set()
        for event in reading.get('killfeed', []):
            victims = [p for p in inp.roster if p.agent and event.get('victim_agent') and
                       p.agent.casefold() == event['victim_agent'].casefold()]
            if len(victims) == 1 and _finite(event.get('score')) and event['score'] >= .8:
                killed.add(victims[0].player_uid)
        for slot in life['slots']:
            cue = slot['raw']
            name = cue.get('name', {}).get('value')
            agent = cue.get('agent', {}).get('value')
            choices = [p for p in inp.roster if name and p.name and p.name.casefold() == name.casefold()
                       and agent and p.agent == agent]
            if stable_slots is not None:
                binding = stable_slots[slot['slot_index']]
                choices = [p for p in inp.roster if binding and p.player_uid == binding['player_uid']]
                slot['slot_binding'] = binding
            if len(choices) == 1 and reading.get('layout') == 'active':
                player = choices[0]
                slot.update(player_uid=player.player_uid, identity_status='assigned')
                state = life_tracker.observe(player.player_uid, player.agent, pts, cue,
                                             span is not None and span.kind == 'live' and (
                                                 recognition_policy == 'visual' or slot['life_candidate'] != 'unknown'),
                                             kill_evidence=player.player_uid in killed)
                slot.update(life_state=state['value'], temporal_evidence=state)
        if card_life is not None:
            card_life.observe(frame, reading, life['slots'])
        return raw, {'video_ms': pts, 'layout': layout, 'missing_reasons': reasons,
                     'detections': details, 'hud_reading': reading, 'hud_life': life,
                     **({'team_bindings': active_teams, 'fresh_named_colors': fresh_named_colors}
                        if stable_slots is not None else {})}
    setup_seconds = perf_counter()-started
    baseline_started = perf_counter()
    for pts, frame in media.frames(Path(media_path), start, end, fps=5):
        raw, detail = observe(pts, frame, 'base')
        observations.append(raw)
        evidence.append(detail)
    baseline_seconds = perf_counter()-baseline_started
    if card_life is not None:
        offline_rows(evidence)
    diagnostic_started = perf_counter()
    diagnostics = []
    baseline_identity, baseline_life_tracker = identity, life_tracker
    baseline_slot_bindings = slot_bindings
    baseline_team_manager = team_manager
    baseline_card_life = card_life
    for diagnostic_index, target in enumerate(targets):
        # Exact PTS only: the old tolerance remains an API compatibility field.
        found = _diagnostic_frame(Path(media_path), target, start, end, 0)
        if found is None:
            diagnostics.append({'requested_video_ms': target, 'actual_video_ms': None,
                                'missing_reason': 'exact_frame_unavailable', 'assignments': []})
            continue
        pts, frame = found
        saved = {k: getattr(hud_reader, k) for k in ('identity','last_ocr','last_layout')
                 if hasattr(hud_reader, k)}
        if 'identity' in saved:
            hud_reader.identity = {}
            hud_reader.last_ocr = -math.inf
            hud_reader.last_layout = None
        life_tracker = LifeTracker(policy=recognition_policy)
        slot_bindings = SlotBindings(roster_for_binding, allow_exact_name_only=bool(life_options))
        if baseline_card_life is not None:
            # Reuse weights, but never temporal state across diagnostic windows.
            from copy import copy
            card_life = copy(baseline_card_life)
            card_life.trackers, card_life.bindings = {}, {}
        team_manager = TeamBindings()
        window_start, window_end = max(start, target-(1200 if recognition_policy == 'visual' else 400)), min(end, target+400+.001)
        window = {t: im for t, im in media.frames(Path(media_path), window_start, window_end, fps=5)
                  if window_start-.001 <= t < window_end and abs(t-pts) > .001}
        window[pts] = frame
        temporal_evidence = []
        # Remote FullReader resets its OCR cache on non-increasing real PTS.
        # Prime once with the first actual frame; processing it again below
        # starts a fresh reader identity context even for disjoint windows.
        if hasattr(hud_reader, 'python_executable'):
            first_pts = min(window)
            try:
                hud_reader.read(window[first_pts], first_pts)
            except (ValueError, RuntimeError, OSError):
                pass  # observe() below preserves the actual reader error.
        try:
            raw = detail = None
            diagnostic_details = []
            for t, im in sorted(window.items()):
                # Never use portraits first observed after this frame.
                available = [entry for entry in prototype_entries
                             if _finite(entry.get('evidence', {}).get('video_ms')) and
                             entry['evidence']['video_ms'] <= t+.001]
                identity = FixedPrototypes(available)
                current_raw, current_detail = observe(t, im, f'diagnostic{diagnostic_index}')
                diagnostic_details.append(current_detail)
                temporal_evidence.append({'video_ms': t, 'hud_life': current_detail['hud_life'],
                                          'hud_reading': current_detail['hud_reading']})
                if t == pts:
                    raw, detail = current_raw, current_detail
            if card_life is not None:
                offline_rows(diagnostic_details)
        finally:
            identity, life_tracker = baseline_identity, baseline_life_tracker
            slot_bindings = baseline_slot_bindings
            team_manager = baseline_team_manager
            card_life = baseline_card_life
            for key, value in saved.items():
                setattr(hud_reader, key, value)
        counts = Counter(d['identity']['player_uid'] for d in detail['detections']
                         if d['identity']['player_uid'] is not None)
        assignments = []
        for detection in detail['detections']:
            uid = detection['identity']['player_uid']
            accepted = raw['view_valid'] and uid is not None and counts[uid] == 1
            assignments.append({'detection_id': detection['detection_id'],
                                'player_uid': uid if accepted else None,
                                'identity_status': 'assigned' if accepted else 'unassigned',
                                'reason': ('unique_independent_agent_identity' if agent_model else 'unique_fixed_video_prototype') if accepted else
                                          'invalid_view' if not raw['view_valid'] else
                                          'duplicate_identity' if uid is not None else detection['identity']['reason'],
                                'confidence': None})
        diagnostics.append({'requested_video_ms': target, 'actual_video_ms': pts,
                            'delta_ms': pts-target, 'observation': raw, 'evidence': detail,
                            'assignments': assignments, 'temporal_evidence': temporal_evidence,
                            'temporal_window_ms': [window_start, window_end],
                            'prototype_policy': 'video_evidence_at_or_before_each_frame',
                            'exact_frame_required': True})
    diagnostic_seconds = perf_counter()-diagnostic_started
    appearances={d['detection_id']:d.get('appearance_signature') for row in evidence for d in row['detections']}
    tracklets = build_tracklets(observations,appearance=appearances)
    matched = {d['detection_id']: d['identity'] for row in evidence for d in row['detections']}
    for track in tracklets:
        matches = [matched[s['detection_id']] for s in track['samples']]
        uids = {m['player_uid'] for m in matches}
        if len(matches) >= 2 and len(uids) == 1 and None not in uids:
            track.update(player_uid=next(iter(uids)), identity_status='assigned',
                         identity_source='independent_agent_texture' if agent_model else 'fixed_video_prototypes', identity_evidence=matches)
    result = {'version': 'trajectory-stage1-video-1', 'asset_id': inp.asset_id,
              'round_uid': rnd.round_uid, 'mode': 'video_only', 'fps': 5,
              'model_candidate': model_candidate, 'registration': registration,
              'observations': observations, 'evidence': evidence,
              'identity_policy': {'similarity_threshold': identity.threshold, 'similarity_margin': identity.margin,
                                  'prototype_update': 'first_video_bound_portrait_per_player_then_fixed',
                                  'calibrated_identity_probability': None,
                                  'team_colour': 'measured_hud_healthbar_bound_by_video_name_agent_then_detection_ring_hsv',
                                  'appearance_gates_unchanged': True},
              'identity_prototypes': [dict(player_uid=e['player_uid'], source=e['source'],
                                           evidence=e['evidence']) for e in prototype_entries],
              'agent_identity': agent_identity,
              'registration_checks': registration_checks,
              'tracklets': tracklets, 'diagnostics': diagnostics,
              'track_policy':dict(max_gap_ms=250,max_distance_px=12,inner_texture_cosine_min=.5,
                                  linking='mutually_unique_neighbors',position_filling=False),
              'missing_reasons': [] if observations else ['no_decoded_frames'],
              'training_performed': False, 'stage1_complete': False}
    environment = _runtime_environment(model, device)
    result['runtime'] = {**environment, 'seconds': perf_counter()-started,
                         'timing_source': 'time.perf_counter',
                         'timing_scope': 'round_setup_decode_inference_diagnostics_summary_before_json_write',
                         'setup_seconds': setup_seconds, 'baseline_seconds': baseline_seconds,
                         'diagnostic_seconds': diagnostic_seconds,
                         'media_path': str(Path(media_path).resolve()),
                         'hud_reader_class': type(hud_reader).__name__,
                         'hud_dependency': str(hud_options.get('dependency')) if hud_options else None}
    result['summary'] = {
        'decoded_count': len(observations),
        'decoded_count_scope': 'sampled_frames_yielded_by_media.frames_not_all_native_frames',
        'detection_count': sum(len(row['detections']) for row in observations),
        'valid_layout_count': sum(row['view_valid'] for row in observations),
        'layout_reasons': dict(Counter(row['layout'].get('reason', 'unspecified') for row in evidence)),
        'missing_reasons': dict(Counter(reason for row in evidence for reason in set(row['missing_reasons']))),
        'hud_layout_counts': dict(Counter(row['hud_reading']['layout'] for row in evidence)),
        'hud_ocr': {'enabled': bool(hud_reader.text) if hasattr(hud_reader, 'text') else None,
                    'status': ('enabled' if hud_reader.text else 'disabled') if hasattr(hud_reader, 'text')
                              else 'injected_reader_unspecified',
                    'sampled_frame_count': sum(row['hud_reading'].get('ocr_sampled') is True for row in evidence),
                    'error_frame_count': sum(row['hud_reading']['layout'] == 'reader_error' for row in evidence)},
        'registration_recheck_count': len(registration_checks),
        'registration_recheck_valid_count': sum(row['coordinate_transform_valid'] for row in registration_checks),
        'registration_recheck_failure_count': sum(not row['coordinate_transform_valid'] for row in registration_checks),
        'diagnostic_requested_count': len(targets),
        'diagnostic_decoded_count': sum(row['actual_video_ms'] is not None for row in diagnostics),
        'diagnostic_failure_count': sum(row['actual_video_ms'] is None for row in diagnostics),
        'diagnostic_tolerance_ms': 0, 'requested_legacy_diagnostic_tolerance_ms': diagnostic_tolerance_ms, 'diagnostic_float_slack_ms': .001}
    destination = Path(output) / 'video-evidence.json'
    store.atomic_json(destination, result)
    if hasattr(hud_reader, 'close'):
        hud_reader.close()
    return {**result, 'evidence_path': str(destination)}
