"""Conservative Stage 1 evidence adapters; video entry point never loads replay.

Assisted field provenance is available through assisted_provenance(inp, evidence,
source). Diagnostics are separate bundles, never appended to baseline sampling.
"""
from __future__ import annotations

import json
from copy import deepcopy
from collections import Counter
import math
from pathlib import Path

from .trajectory_schema import VideoInput, TrajectoryBundle

CONFIG_ROOT = Path(__file__).resolve().parents[2] / 'exports/vod_enrichment/configs'


def _input(inp, evidence):
    inp = inp if isinstance(inp, VideoInput) else VideoInput.model_validate(inp)
    if evidence['asset_id'] != inp.asset_id:
        raise ValueError('Evidence asset mismatch')
    rnd = next(r for r in inp.rounds if r.round_uid == evidence['round_uid'])
    return inp, rnd


def _independent_uid(inp, evidence, match):
    from .trajectory_stage1_identity import bind_agent
    config=evidence['agent_identity']
    candidates=match.get('agent_candidates',[])
    ranked=sorted(candidates,key=lambda p:p['score'],reverse=True)
    # A zero configured margin must not make an exact tie a unique identity.
    if len(ranked)>1 and ranked[0]['score']-ranked[1]['score']<=1e-8:
        return None
    verified=bind_agent({p['agent']:p['score'] for p in candidates},inp.roster,
        match.get('team_colour',{}),{k:set(v) for k,v in match.get('team_bindings',{}).items()},
        threshold=config['threshold'],margin=config['margin'])
    uid=verified['player_uid']
    return uid if uid==match.get('player_uid') else None


def independent_identity_segments(inp, evidence):
    """Split geometric tracks at abstentions, conflicts and confirmed deaths.

    Keep only consecutive, unique, score-verified runs of at least two actual
    detections. Never propagate identity through an unknown frame or fill gaps.
    """
    identities={}
    for row in evidence.get('evidence',[]):
        dead={s.get('player_uid') for s in row.get('hud_life',{}).get('slots',[]) if s.get('life_state')=='dead'}
        matches=[(d['detection_id'],_independent_uid(inp,evidence,d.get('identity',{}))) for d in row.get('detections',[])]
        counts=Counter(uid for _,uid in matches if uid is not None)
        for did,uid in matches:
            identities[(row['video_ms'],did)]=uid if uid not in dead and counts[uid]==1 else None
    result=[]
    for track in evidence.get('tracklets',[]):
        uid=None;samples=[];previous=None
        def flush():
            if uid is not None and len(samples)>=2:
                result.append(dict(tracklet_id=f"identity-segment:{len(result):06d}",
                    source_tracklet_id=track.get('tracklet_id'),identity_status='assigned',
                    player_uid=uid,samples=list(samples),identity_source='consecutive_independent_agent_evidence'))
        for sample in track['samples']:
            current=identities.get((sample['video_ms'],sample['detection_id']))
            if current is None or current!=uid or previous is None or sample['video_ms']-previous>250:
                flush();samples=[];uid=current
            if current is not None:samples.append(sample)
            previous=sample['video_ms']
        flush()
    return result


def _build(inp, evidence, *, auxiliary=None):
    inp, rnd = _input(inp, evidence)
    mode = 'rib_assisted' if auxiliary is not None else 'video_only'
    ids = {p.player_uid for p in inp.roster}
    assignments = {}
    tracks=(independent_identity_segments(inp,evidence) if evidence.get('agent_identity') and not evidence.get('_diagnostic')
            else evidence.get('tracklets',[]))
    for track in tracks:
        if track.get('identity_status') == 'assigned' and track.get('player_uid') in ids:
            for sample in track['samples']:
                assignments.setdefault((sample['video_ms'], sample['detection_id']), set()).add(track['player_uid'])
    details = {d['video_ms']: d for d in evidence.get('evidence', [])}
    if evidence.get('_diagnostic'):
        policy = evidence.get('identity_policy', {})
        threshold = policy.get('similarity_threshold', .85)
        margin = policy.get('similarity_margin', .10)
        for pts, detail in details.items():
            for row in detail.get('detections', []):
                match = row.get('identity', {})
                uid, scores = match.get('player_uid'), match.get('scores', [])
                if evidence.get('agent_identity'):
                    if uid in ids and _independent_uid(inp,evidence,match)==uid:
                        assignments.setdefault((pts,row['detection_id']),set()).add(uid)
                    continue
                # Recheck fixed prototype scores, including ties/duplicate UIDs.
                ranked = sorted(scores, key=lambda r: r['similarity'], reverse=True)
                if (uid in ids and match.get('reason') == 'fixed_video_prototype_match'
                        and ranked and ranked[0]['player_uid'] == uid
                        and ranked[0].get('evidence') and ranked[0]['similarity'] >= threshold
                        and (len(ranked) == 1 or ranked[0]['similarity']-ranked[1]['similarity'] >= margin)):
                    assignments.setdefault((pts, row['detection_id']), set()).add(uid)
    states, previous, segments = [], {}, dict.fromkeys(ids, 0)
    observations = evidence.get('observations', [])
    keys = [(o['asset_id'], o['video_ms']) for o in observations]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate observation PTS')
    for obs in observations:
        pts = obs['video_ms']
        if obs['asset_id'] != inp.asset_id or obs['round_uid'] != rnd.round_uid:
            raise ValueError('Observation context mismatch')
        start = rnd.video_start_ms if rnd.video_start_ms is not None else rnd.spans[0].video_start_ms
        end = rnd.video_end_ms if rnd.video_end_ms is not None else rnd.spans[-1].video_end_ms
        if not start <= pts < end:
            raise ValueError('Observation outside round')
        if not any(span.kind == 'live' and span.video_start_ms <= pts < span.video_end_ms for span in rnd.spans):
            continue
        detail = details.get(pts, {})
        lives = {}
        life_claims = Counter()
        for slot in detail.get('hud_life', {}).get('slots', []):
            uid = slot.get('player_uid')
            if slot.get('identity_status') == 'assigned' and uid in ids:
                life_claims[uid] += 1
                lives.setdefault(uid, set()).add(slot.get('life_state', 'unknown'))
        life = {uid: next(iter(values)) if len(values) == 1 and life_claims[uid] == 1 else 'unknown'
                for uid, values in lives.items()}
        by_uid = {}
        for det in obs.get('detections', []):
            choices = assignments.get((pts, det['detection_id']), set())
            if len(choices) == 1:
                by_uid.setdefault(next(iter(choices)), []).append(det)
        action = next((s.action_time(pts) for s in rnd.spans if s.video_start_ms <= pts < s.video_end_ms), None)
        if auxiliary is not None:
            action, rib_life, candidates = auxiliary(pts, obs)
            life.update(rib_life)
            # RIB cues never override an established visual assignment.
            for uid, dets in candidates.items():
                if uid not in by_uid and not any(d['detection_id'] == x['detection_id']
                        for ds in by_uid.values() for x in ds for d in dets):
                    by_uid[uid] = dets
        players = []
        for player in inp.roster:
            uid = player.player_uid
            value = life.get(uid, 'unknown')
            if value not in ('alive', 'dead', 'unknown'):
                value = 'unknown'
            if value == 'alive' and previous.get(uid) != 'alive':
                if segments[uid] == 0 or previous.get(uid) == 'dead':
                    segments[uid] += 1
            if value != 'unknown':
                previous[uid] = value
            dets = by_uid.get(uid, [])
            det = dets[0] if len(dets) == 1 else None
            observed = value == 'alive' and obs['view_valid'] and det is not None and det.get('center_plot') is not None
            players.append(dict(player_uid=uid, life_state=value,
                life_segment_id=f'{rnd.round_uid}:{uid}:life{segments[uid]}' if segments[uid] else None,
                identity_status='assigned' if det is not None else 'unassigned',
                obs_status=None if value == 'dead' else 'observed' if observed else 'unknown',
                position=det['center_plot'] if observed else None,
                detection_ids=[det['detection_id']] if (value != 'dead' and det is not None
                    and obs['view_valid'] and det.get('center_plot') is not None) else [],
                unknown_reason=None if observed or value == 'dead' else
                    ('invalid_view' if not obs['view_valid'] else 'insufficient_identity_life_or_detection')))
        states.append(dict(state_id=obs['obs_id']+':'+mode, round_uid=rnd.round_uid,
            video_ms=pts, action_ms=action, mode=mode, view_valid=obs['view_valid'], players=players))
    events, ledger, invalid, resets = _timeline(inp, rnd, evidence, states)
    # Keep the named HUD and charge readings used to verify displacements, without images.
    route_hud = []
    for pts, detail in details.items():
        slots = [{**{k: slot.get(k) for k in ('player_uid', 'slot_index', 'identity_status')},
                  'raw': {k: slot['raw'][k] for k in ('name', 'agent', 'ultimate', 'abilities') if k in slot.get('raw', {})}}
                 for slot in (detail.get('hud_life') or {}).get('slots', [])]
        if slots:
            route_hud.append(dict(round_uid=rnd.round_uid, video_ms=pts, hud_life=dict(slots=slots),
                                  layout=dict(coordinate_transform_valid=(detail.get('layout') or {}).get('coordinate_transform_valid'))))
    return TrajectoryBundle(schema_version='trajectory-2', mode=mode, roster=inp.roster,
        route_hud=route_hud, observations=observations,
        states=states, events=events, ledger=ledger, rounds={rnd.round_uid: dict(round_uid=rnd.round_uid, asset_id=inp.asset_id,
            video_start_ms=rnd.video_start_ms if rnd.video_start_ms is not None else rnd.spans[0].video_start_ms,
            video_end_ms=rnd.video_end_ms if rnd.video_end_ms is not None else rnd.spans[-1].video_end_ms,
            spans=rnd.spans, invalid_views=invalid, registration_interruptions=resets)})


def _timeline(inp, rnd, evidence, states):
    """Machine intervals and bracketed transitions, with supporting native PTS.

    Sampled invalidity is bounded by the next sample or one 200ms sampling
    period. No tail recovery or exact death time is invented. Event IDs encode
    the player because trajectory-2 events have no player field.
    """
    start = rnd.video_start_ms if rnd.video_start_ms is not None else rnd.spans[0].video_start_ms
    end = rnd.video_end_ms if rnd.video_end_ms is not None else rnd.spans[-1].video_end_ms
    observations = evidence.get('observations', [])
    details = {r['video_ms']: r for r in evidence.get('evidence', [])}
    events, ledger, invalid, resets = [], [], [], []

    def support(times):
        return [dict(asset_id=inp.asset_id, video_ms=t, frame_ms=0) for t in sorted(set(times))]

    def event(kind, lo, hi, times, uid=''):
        events.append(dict(event_id=f'{rnd.round_uid}:{kind}:{uid}:{len(events)}',
            kind=kind, video_start_ms=lo, video_end_ms=hi, evidence=support(times)))

    def interval(lo, hi, reason, times):
        if hi > lo:
            ledger.append(dict(start_video_ms=lo, end_video_ms=hi, reason=reason,
                               evidence=support(times)))

    # Excluded clock spans remain visible even if they contain no decoded state.
    for span in rnd.spans:
        if span.kind != 'live':
            interval(span.video_start_ms, span.video_end_ms,
                     {'pause':'pause', 'replay':'replay', 'missing':'missing_video'}[span.kind], [])
        elif span.action_start_ms is None:
            interval(span.video_start_ms, span.video_end_ms, 'unmapped_time', [])
    for left, right in zip([start]+[s.video_end_ms for s in rnd.spans],
                           [s.video_start_ms for s in rnd.spans]+[end]):
        interval(left, right, 'unmapped_time', [])

    for records, output, reason in ((rnd.invalid_views, invalid, 'invalid_view'),
                                  (rnd.registration_interruptions, resets, 'registration_interruption')):
        for rec in records:
            output.append(rec.model_dump())
            interval(rec.start_video_ms, rec.end_video_ms if rec.end_video_ms is not None else end,
                     'invalid_view', [e.video_ms for e in rec.evidence])
            event('registration_reset' if reason == 'registration_interruption' else 'view_invalid_start',
                  rec.start_video_ms, rec.start_video_ms, [e.video_ms for e in rec.evidence] or [rec.start_video_ms])
            if rec.end_video_ms is not None and reason == 'invalid_view':
                event('view_invalid_end', rec.end_video_ms, rec.end_video_ms,
                      [e.video_ms for e in rec.evidence] or [rec.end_video_ms])

    # Baseline decode holes are conservative: never bridge a >250ms gap.
    # Independent single-frame diagnostics do not imply missing baseline video.
    if not evidence.get('_diagnostic'):
        for span in rnd.spans:
            if span.kind != 'live':
                continue
            pts = [o['video_ms'] for o in observations if span.video_start_ms <= o['video_ms'] < span.video_end_ms]
            cursor = span.video_start_ms
            for t in pts:
                if t > cursor:
                    interval(cursor, t, 'missing_video', [t])
                    event('gap_start', cursor, cursor, [t])
                    event('gap_end', t, t, [t])
                cursor = min(span.video_end_ms, t+250)
            if cursor < span.video_end_ms:
                interval(cursor, span.video_end_ms, 'missing_video', pts[-1:])
                if pts:
                    event('gap_start', cursor, cursor, pts[-1:])

    last_obs = None
    for index, obs in enumerate(observations):
        t = obs['video_ms']
        detail = details.get(t, {})
        next_t = observations[index+1]['video_ms'] if index+1 < len(observations) else end
        stop = min(end, next_t, t+200)
        if not obs['view_valid']:
            interval(t, stop, 'invalid_view', [t])
            invalid.append(dict(start_video_ms=t, end_video_ms=stop, reason='invalid_view', evidence=support([t])))
            if last_obs is None or last_obs['view_valid']:
                event('view_invalid_start', last_obs['video_ms'] if last_obs else t, t,
                      [last_obs['video_ms'], t] if last_obs else [t])
        elif last_obs is not None and not last_obs['view_valid']:
            event('view_invalid_end', last_obs['video_ms'], t, [last_obs['video_ms'], t])
        changed = last_obs is not None and obs.get('registration_version') != last_obs.get('registration_version')
        interrupted = 'annotated_view_or_registration_interruption' in detail.get('missing_reasons', [])
        failed = detail.get('layout', {}).get('coordinate_transform_valid') is False
        if changed or interrupted or failed:
            event('registration_reset', last_obs['video_ms'] if changed else t, t,
                  [last_obs['video_ms'], t] if changed else [t])
            resets.append(dict(start_video_ms=t, end_video_ms=stop,
                               reason='registration_interruption', evidence=support([t])))
            interval(t, stop, 'invalid_view', [t])
        last_obs = obs

    known, gaps = {}, {}
    for state in states:
        t = state['video_ms']
        for player in state['players']:
            uid, value = player['player_uid'], player['life_state']
            prev = known.get(uid)
            if value != 'unknown':
                if prev and prev[0] != value:
                    slots = details.get(t, {}).get('hud_life', {}).get('slots', [])
                    times = [x for slot in slots if slot.get('player_uid') == uid
                             for x in slot.get('temporal_evidence', {}).get('support_pts_ms', [])
                             if prev[1] <= x <= t]
                    event('life_state_change', prev[1], t, [prev[1], *times, t], uid)
                known[uid] = (value, t)
            if player['obs_status'] == 'unknown' and uid not in gaps:
                gaps[uid] = t
                event('gap_start', t, t, [t], uid)
            elif player['obs_status'] != 'unknown' and uid in gaps:
                lo = gaps.pop(uid)
                event('gap_end', lo, t, [lo, t], uid)
    return events, ledger, invalid, resets


def video_bundle(inp, evidence):
    """One round of baseline samples, using assigned tracklets and HUD life only."""
    return _build(inp, evidence)


def _assisted(inp, evidence, source):
    # Imports and disk access deliberately confined to the assisted entry point.
    from .replay import context
    from .alignment import segments_from, map_time
    from src.team_analysis.minimap import rib_to_plot
    inp, rnd = _input(inp, evidence)
    mid = source['map_id']
    if Path(mid).name != mid or '/' in mid or '\\' in mid:
        raise ValueError('Invalid map_id')
    path = CONFIG_ROOT / (mid+'.json')
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    alignment = next(r for r in config['rounds'] if r['round_num'] == rnd.round_num)
    spans = segments_from(alignment['segments'])
    ctx = context(mid, rnd.round_num)
    bindings = {}
    for p in inp.roster:
        matches = [q for q in ctx['players'] if p.name and q['name'].casefold() == p.name.casefold()
                   and p.agent and q.get('agent') == p.agent]
        if len(matches) == 1:
            bindings[p.player_uid] = matches[0]['player_id']
    # Duplicate names/agents cannot bind two local players to one replay player.
    bindings = {u: pid for u, pid in bindings.items() if list(bindings.values()).count(pid) == 1}
    provenance = []

    def at(pts, obs):
        mapped = map_time(spans, pts)
        if mapped is None:
            provenance.append(dict(video_ms=pts, action_ms=None, reason='unmapped_alignment'))
            return None, {}, {}
        action, error = mapped
        life, projected = {}, {}
        for uid, pid in bindings.items():
            rows = [r for r in ctx['life_states'] if r['player_id'] == pid and r['action_ms'] <= action]
            if rows:
                life[uid] = 'alive' if max(rows, key=lambda r:r['action_ms'])['alive'] else 'dead'
            nearby = [r for r in ctx['positions'] if r['player_id'] == pid
                      and abs(r['action_ms']-action) <= 1000 and r['action_ms'] <= action < r['valid_until_ms']]
            if nearby and life.get(uid) == 'alive':
                pos = min(nearby, key=lambda r:abs(r['action_ms']-action))
                projected[uid] = rib_to_plot(pos['x'], pos['y'], ctx['geometry']['bounds'], ctx['map_name'])
        candidates = {}
        if obs['view_valid']:
            for d in obs['detections']:
                point = d.get('center_plot')
                choices = [uid for uid, p in projected.items() if point is not None and math.dist(p, point) <= 3.0]
                if len(choices) == 1:
                    candidates.setdefault(choices[0], []).append(d)
        provenance.append(dict(video_ms=pts, action_ms=action, time_error_ms=error,
            map_id=mid, alignment_path=str(path), fields=dict(action_ms='alignment.map_time',
            life_state='rib.life_states', identity='rib.nearest_projected_candidate_radius_3_percent',
            position='video.detection.center_plot'), bindings=bindings.copy(),
            rib_life=life.copy(), identity_candidates={u:[d['detection_id'] for d in ds] for u, ds in candidates.items()}))
        return action, life, candidates
    return at, provenance


def assisted_bundle(inp, evidence, source):
    """Lazy replay enrichment: time/life and gated identity; never RIB positions."""
    auxiliary, _ = _assisted(inp, evidence, source)
    return _build(inp, evidence, auxiliary=auxiliary)


def assisted_provenance(inp, evidence, source):
    """JSON serializable field provenance sidecar for the assisted bundle."""
    auxiliary, provenance = _assisted(inp, evidence, source)
    _build(inp, evidence, auxiliary=auxiliary)
    details = {r['video_ms']: r for r in evidence.get('evidence', [])}
    # Preserve disagreements even when assisted RIB life is selected.
    for row in provenance:
        detail = details.get(row['video_ms'], {})
        rib_life = row.get('rib_life', {})
        row['video_life'] = {s['player_uid']: s.get('life_state','unknown')
            for s in detail.get('hud_life',{}).get('slots',[]) if s.get('player_uid')}
        row['conflicts'] = [dict(field='life_state',player_uid=u,video=v,rib=rib_life[u])
            for u,v in row['video_life'].items() if v!='unknown' and u in rib_life and v!=rib_life[u]]
        visual = {d['detection_id']:d.get('identity',{}).get('player_uid') for d in detail.get('detections',[])}
        row['conflicts'].extend(dict(field='identity',detection_id=did,video=visual[did],rib=u)
            for u,ds in row.get('identity_candidates',{}).items() for did in ds if visual.get(did) not in (None,u))
    return provenance


def _diagnostic_life(row):
    """Promote only membership in a saved, subsequently confirmed video chain.

    Confirmation time is not an event boundary. Exact-frame detections and the
    cached evidence are never modified; this is a deterministic offline view.
    """
    detail = deepcopy(row['evidence'])
    target = row['observation']['video_ms']
    window = sorted(row.get('temporal_evidence', []), key=lambda r: r['video_ms'])
    slots = detail.get('hud_life', {}).get('slots', [])
    promotions = []

    def bound_slots(record, uid):
        return [s for s in record.get('hud_life', {}).get('slots', [])
                if s.get('player_uid') == uid and s.get('identity_status') == 'assigned']

    for slot in slots:
        uid, candidate = slot.get('player_uid'), slot.get('life_candidate')
        if (slot.get('life_state') != 'unknown' or candidate not in ('alive', 'dead')
                or slot.get('identity_status') != 'assigned' or not uid
                or sum(s.get('player_uid') == uid for s in slots) != 1):
            continue
        for later in window:
            confirmed_at = later['video_ms']
            matches = bound_slots(later, uid)
            if confirmed_at <= target or len(matches) != 1:
                continue
            confirmed = matches[0]
            temporal = confirmed.get('temporal_evidence', {})
            support = temporal.get('support_pts_ms', [])
            if (confirmed.get('life_state') != candidate or temporal.get('value') != candidate
                    or temporal.get('source') != 'video_temporal' or target not in support
                    or not support or not all(isinstance(t, (int, float)) and not isinstance(t, bool)
                                               and math.isfinite(t) for t in support)
                    or not min(support) <= target <= max(support) <= confirmed_at):
                continue
            conflict = False
            for frame in window:
                if not min(support) <= frame['video_ms'] <= confirmed_at:
                    continue
                cues = bound_slots(frame, uid)
                if len(cues) > 1:
                    conflict = True
                for cue in cues:
                    if (cue.get('life_candidate') in ('alive','dead') and cue['life_candidate'] != candidate
                            or cue.get('life_state') in ('alive','dead') and cue['life_state'] != candidate
                            or cue.get('reason') == 'conflicting_life_cues'):
                        conflict = True
            if conflict:
                continue
            promotion = dict(player_uid=uid, life_state=candidate,
                target_video_ms=target, confirmation_video_ms=confirmed_at,
                support_pts_ms=list(support), support_interval_ms=[min(support),max(support)],
                source='saved_diagnostic_video_temporal_chain', event_time_claimed=False)
            slot['life_state'] = candidate
            slot['offline_confirmation'] = deepcopy(promotion)
            promotions.append(promotion)
            break
    return detail, promotions


def diagnostics_provenance(inp, evidence):
    """Derived exact-frame life confirmations; continuous diagnostic IDSW unassessed."""
    _input(inp, evidence)
    return [dict(actual_video_ms=row['observation']['video_ms'],
                 life_confirmations=_diagnostic_life(row)[1],
                 continuous_identity_switches=dict(value=None, status='unassessed'))
            for row in evidence.get('diagnostics', []) if row.get('observation') is not None]


def diagnostics_bundle(inp, evidence, source=None):
    """Return one independent bundle per decoded diagnostic (actual exact PTS).

    Accepts row.tracklets or independent diagnostic_tracklets and unambiguous
    fixed-video prototype details. No baseline continuity or life is borrowed.
    """
    bundles = []
    for row in evidence.get('diagnostics', []):
        if row.get('observation') is None:
            continue
        detail, _ = _diagnostic_life(row)
        sample = dict(evidence, observations=[row['observation']],
                      evidence=[detail],
                      tracklets=row.get('tracklets', evidence.get('diagnostic_tracklets', [])),
                      diagnostics=[], _diagnostic=True)
        bundles.append(video_bundle(inp, sample) if source is None else assisted_bundle(inp, sample, source))
    return bundles


def video_provenance(inp, evidence):
    """Raw identity/life support sidecar; independent diagnostics do not score IDSW."""
    _input(inp, evidence)
    return dict(asset_id=evidence['asset_id'], round_uid=evidence['round_uid'],
        identity_continuity_status='unassessed' if evidence.get('_diagnostic') else 'machine_tracklets_only',
        fields=dict(position='video.detection.center_plot', life_state='video.hud_life.temporal_evidence',
                      identity='video.consecutive_independent_agent_segments' if evidence.get('agent_identity') else 'video.assigned_tracklet_or_diagnostic_fixed_prototype'),
        samples=[dict(video_ms=row['video_ms'], detections=row.get('detections', []),
                      hud_life=row.get('hud_life', {})) for row in evidence.get('evidence', [])],
        diagnostic_continuous_id_switches=dict(value=None, status='unassessed',
            reason='Independent diagnostic bundles do not establish cross-point continuity'))
