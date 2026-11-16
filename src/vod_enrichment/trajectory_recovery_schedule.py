"""Deterministic periodic/event reanchor tasks with a fixed ten-player denominator."""
from __future__ import annotations

from collections import defaultdict


def schedule_recovery(bundle, candidates=(), *, period_ms=5000., cooldown_ms=1000.):
    if period_ms <= 0 or cooldown_ms < 0:
        raise ValueError('Invalid recovery schedule')
    roster = sorted({p['player_uid'] for s in bundle.get('states', []) for p in s['players']})
    if len(roster) != 10:
        raise ValueError('Recovery requires fixed ten-player roster')
    owners, life = {}, {}
    for state in bundle.get('states', []):
        assignments = defaultdict(set)
        for player in state['players']:
            for did in player.get('detection_ids', []):
                assignments[did].add(player['player_uid'])
        owners[state['round_uid'], state['video_ms']] = assignments
        life[state['round_uid'], state['video_ms']] = {p['player_uid']: p['life_state'] for p in state['players']}
    observations = defaultdict(list)
    for obs in bundle.get('observations', []):
        if obs.get('view_valid') is True:
            observations[obs['round_uid']].append(obs)
    triggers = defaultdict(list)
    for rid, context in bundle.get('rounds', {}).items():
        start, end = context['video_start_ms'], context['video_end_ms']
        while start < end:
            triggers[rid].append((start, 'periodic'))
            start += period_ms
    previous = {}
    for c in sorted(candidates, key=lambda c: (c.get('track_id', ''), c['video_ms'])):
        tid = (c['round_uid'], c.get('track_id'))
        usable = c.get('usable_for_position', True)
        if not usable and previous.get(tid, True):
            triggers[c['round_uid']].append((c['video_ms'], 'local_gate_failure'))
        previous[tid] = usable
    for event in bundle.get('events', []):
        if event.get('video_ms') is not None and event.get('round_uid'):
            triggers[event['round_uid']].append((event['video_ms'], 'event:'+event.get('type', 'unknown')))
    tasks, group_candidates = [], []
    for rid, tt in triggers.items():
        last = float('-inf')
        obs_rows = sorted(observations[rid], key=lambda o: o['video_ms'])
        for pts, reason in sorted(tt):
            if pts-last < cooldown_ms:
                continue
            obs = next((o for o in obs_rows if pts <= o['video_ms'] <= pts+period_ms), None)
            if obs is None:
                tasks.append(dict(round_uid=rid, trigger_video_ms=pts, trigger=reason,
                                  status='awaiting_valid_detection', population_uids=roster, population_size=10))
                continue
            last = obs['video_ms']
            queries, represented = [], set()
            assignments = owners.get((rid, last), {})
            for d in obs.get('detections', []):
                members = sorted(assignments.get(d['detection_id'], []))
                represented.update(members)
                queries.append(dict(query_id=d['detection_id'], position=d.get('center_plot'),
                                    candidate_uids=members, identity_source='machine_observation', human_confirmed=False))
                if len(members) > 1 and d.get('center_plot') is not None:
                    group_candidates.append(dict(round_uid=rid, video_ms=last, position=d['center_plot'],
                        candidate_id='group:'+d['detection_id'], group_id='group:'+d['detection_id'],
                        member_uids=members, group_evidence_ids=[d['detection_id']],
                        evidence_id=d['detection_id'], track_id='group:'+d['detection_id'],
                        usable_for_position=True, provenance=dict(method='shared_machine_detection',
                        membership_confirmed=False, identity_uncertainty='unresolved_group')))
            tasks.append(dict(round_uid=rid, trigger_video_ms=pts, trigger=reason, anchor_video_ms=last,
                              status='pending_tracking_execution', directions=['forward', 'backward'],
                              queries=queries, population_uids=roster, population_size=10,
                              unrepresented_uids=sorted(set(roster)-represented),
                              life_at_anchor=life.get((rid, last), {}), query_count=len(queries),
                              human_confirmed=False))
    return dict(schema_version='trajectory-recovery-schedule-2', tasks=tasks,
                group_candidates=group_candidates, roster=roster, population_size=10,
                accuracy_accepted=False, execution_performed=False,
                caveat='Detector query count never changes the ten-player scoring denominator')
