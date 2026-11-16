"""Convergence proposals require entry, merged detection, and exit evidence.

Membership remains a hypothesis. Tracker collisions alone never create a group.
"""
from __future__ import annotations

import math
from collections import defaultdict


def export_group_review(proposal_set, media_path, output, *, limit=12, registration=None):
    """Attach actual native crops to a bounded development review packet."""
    import html
    import json
    from pathlib import Path
    import av
    import cv2
    import numpy as np
    from .store import atomic_json
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    selected = sorted(proposal_set['proposals'], key=lambda p: (p['status'] != 'evidenced_group_hypothesis', p['video_ms']))[:limit]
    cards, records = [], []
    with av.open(str(media_path)) as container:
        stream = container.streams.video[0]
        for proposal in selected:
            triptych = []
            positions = [proposal.get('entry_positions', []), [proposal['position']], proposal.get('exit_positions', [])]
            moments = [proposal.get('entry_video_ms'), proposal['video_ms'], proposal.get('exit_video_ms')]
            inverse = np.linalg.inv(np.asarray(registration['homography'], dtype=float)) if registration else None
            for label, moment, points in zip(('entry', 'merge', 'exit'), moments, positions):
                if moment is None:
                    tile = np.zeros((180, 240, 3), dtype=np.uint8)
                    cv2.putText(tile, label+' unavailable', (5, 30), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
                    triptych.append(tile)
                    continue
                container.seek(max(0, int(moment/1000/float(stream.time_base))), stream=stream, backward=True)
                for image in container.decode(stream):
                    image_pts = float(image.pts*stream.time_base)*1000 if image.pts is not None else -1
                    if image_pts < moment-.01:
                        continue
                    if abs(image_pts-moment) > .02:
                        raise ValueError('Missing exact entry/merge/exit native frame')
                    x, y, w, h = map(int, proposal['roi_px'])
                    crop = image.to_ndarray(format='bgr24')[y:y+h, x:x+w].copy()
                    projected = []
                    if inverse is not None:
                        for point in points:
                            p = inverse @ np.asarray([*point, 1.])
                            projected.append((int(round(p[0]/p[2]-x)), int(round(p[1]/p[2]-y))))
                        for j, point in enumerate(projected):
                            cv2.circle(crop, point, 10, (0,255,255), 1)
                            cv2.putText(crop, str(j), point, cv2.FONT_HERSHEY_SIMPLEX, .4, (0,255,255), 1)
                    center = projected[0] if projected else (w//2,h//2)
                    if inverse is not None:
                        p = inverse @ np.asarray([*proposal['position'],1.])
                        center = (int(round(p[0]/p[2]-x)),int(round(p[1]/p[2]-y)))
                    cx, cy = center
                    focus = crop[max(0,cy-45):min(h,cy+45),max(0,cx-60):min(w,cx+60)]
                    tile = cv2.resize(focus, (240,180), interpolation=cv2.INTER_NEAREST)
                    cv2.putText(tile, label+' '+f'{image_pts/1000:.3f}s', (3, 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255,255,255), 1)
                    triptych.append(tile)
                    break
            triple_name = proposal['proposal_id']+'-entry-merge-exit.png'
            cv2.imwrite(str(out/triple_name), np.concatenate(triptych, axis=1))
            pts = proposal['video_ms']
            container.seek(max(0, int(pts/1000/float(stream.time_base))), stream=stream, backward=True)
            for frame in container.decode(stream):
                decoded = float(frame.pts*stream.time_base)*1000 if frame.pts is not None else -1
                if decoded < pts-.01:
                    continue
                if abs(decoded-pts) > .02:
                    raise ValueError('Group review could not find exact native frame')
                x, y, w, h = map(int, proposal['roi_px'])
                crop = frame.to_ndarray(format='bgr24')[y:y+h, x:x+w]
                name = proposal['proposal_id']+'.png'
                cv2.imwrite(str(out/name), crop)
                record = dict(proposal, decoded_video_ms=decoded, crop_file=name,
                              entry_merge_exit_file=triple_name,
                              review_status='pending_research_confirmation', prediction_seen=True)
                records.append(record)
                cards.append('<article><h2>'+html.escape(proposal['proposal_id'])+'</h2><img src="'+triple_name+'"><details><summary>Full native map</summary><img src="'+name+'"></details><pre>'+html.escape(json.dumps(record, ensure_ascii=False, indent=2))+'</pre></article>')
                break
    atomic_json(out/'review-records.json', dict(schema_version='trajectory-group-review-1', records=records,
        population_size=10, labels_imported=False, accuracy_accepted=False))
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Group hypotheses</title><style>body{font:14px system-ui;background:#111827;color:#eee}article{display:inline-block;vertical-align:top;width:46%;margin:1%}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>实际视频重叠候选：研究复核，非真值</h1>'+''.join(cards), encoding='utf-8')
    return dict(review=str(out/'index.html'), records=len(records), accuracy_accepted=False)


def propose_groups(bundle, candidates, *, merge_radius=1., context_ms=500., observation_delta_ms=18.):
    roster = sorted({p['player_uid'] for s in bundle.get('states', []) for p in s['players']})
    if len(roster) != 10:
        raise ValueError('Group proposals require fixed ten-player roster')
    tracks, frames = defaultdict(list), defaultdict(list)
    for i, c in enumerate(candidates):
        row = dict(c, candidate_id=c.get('candidate_id', f'candidate-{i}'))
        tracks[c['round_uid'], c.get('track_id', row['candidate_id'])].append(row)
        frames[c['round_uid'], c['video_ms']].append(row)
    for values in tracks.values():
        values.sort(key=lambda c: c['video_ms'])
    proposals, grouped = [], set()
    observations = [o for o in bundle.get('observations', []) if o.get('view_valid') is True]
    life_at = {(s['round_uid'], s['video_ms']): {p['player_uid']: p.get('life_state', 'unknown') for p in s['players']}
               for s in bundle.get('states', [])}
    for obs in observations:
        rid, pts = obs['round_uid'], obs['video_ms']
        nearby = [(abs(t-pts), t) for r, t in frames if r == rid and abs(t-pts) <= observation_delta_ms]
        if not nearby:
            continue
        native_pts = min(nearby)[1]
        rows = frames[rid, native_pts]
        for i, a in enumerate(rows):
            for b in rows[i+1:]:
                pair = tuple(sorted((a.get('track_id', a['candidate_id']), b.get('track_id', b['candidate_id']))))
                if pair[0] == pair[1] or math.dist(a['position'], b['position']) > merge_radius:
                    continue
                if (rid, pair) in grouped:
                    continue
                center = [(x+y)/2 for x, y in zip(a['position'], b['position'])]
                detections = [d for d in obs.get('detections', []) if d.get('center_plot') is not None
                              and math.dist(d['center_plot'], center) <= merge_radius*2]
                ta, tb = tracks[rid, pair[0]], tracks[rid, pair[1]]
                def separation(before):
                    aa = [c for c in ta if 0 < ((native_pts-c['video_ms']) if before else (c['video_ms']-native_pts)) <= context_ms]
                    bb = {c['video_ms']: c for c in tb}
                    pairs = [(x, bb[x['video_ms']]) for x in aa if x['video_ms'] in bb
                             and math.dist(x['position'], bb[x['video_ms']]['position']) > merge_radius*3]
                    return min(pairs, key=lambda p: abs(p[0]['video_ms']-native_pts)) if pairs else None
                entry, exit_pair = separation(True), separation(False)
                member_sets = [set(c.get('candidate_uids', [])) | ({c['player_uid']} if c.get('player_uid') else set()) for c in (entry or (a, b))]
                members = sorted(set.union(*member_sets) & set(roster))
                reasons = []
                if not entry:
                    reasons.append('missing_separate_entry_tracks')
                if not exit_pair:
                    reasons.append('missing_separate_exit_tracks')
                if len(detections) != 1:
                    reasons.append('merged_visual_detection_not_unique')
                if len(members) < 2 or member_sets[0] & member_sets[1]:
                    reasons.append('membership_unresolved_before_convergence')
                dead_members = [u for u in members if life_at.get((rid, pts), {}).get(u) == 'dead']
                if dead_members:
                    reasons.append('candidate_members_conflict_with_known_death')
                supported = not reasons
                evidence = [a['candidate_id'], b['candidate_id']] + [d['detection_id'] for d in detections]
                proposal = dict(proposal_id=f'group-proposal-{len(proposals):05d}', round_uid=rid,
                    video_ms=native_pts, observation_video_ms=pts, position=center,
                    track_ids=list(pair), member_candidate_uids=members, evidence_ids=evidence,
                    entry_candidate_ids=[c['candidate_id'] for c in entry] if entry else [],
                    exit_candidate_ids=[c['candidate_id'] for c in exit_pair] if exit_pair else [],
                    entry_video_ms=entry[0]['video_ms'] if entry else None,
                    exit_video_ms=exit_pair[0]['video_ms'] if exit_pair else None,
                    entry_positions=[c['position'] for c in entry] if entry else [],
                    exit_positions=[c['position'] for c in exit_pair] if exit_pair else [],
                    status='evidenced_group_hypothesis' if supported else 'insufficient_group_evidence',
                    reasons=reasons, membership_confirmed=False, human_confirmed=False,
                    known_dead_candidate_uids=dead_members,
                    accuracy_accepted=False, roi_px=obs.get('roi_px'))
                if supported:
                    proposal['tracking_candidate'] = dict(round_uid=rid, video_ms=native_pts,
                        position=detections[0]['center_plot'], candidate_id=proposal['proposal_id'],
                        group_id=proposal['proposal_id'], member_uids=members, group_evidence_ids=evidence,
                        evidence_id=detections[0]['detection_id'], track_id=proposal['proposal_id'],
                        usable_for_position=True, provenance=dict(method='entry_merge_exit_group_hypothesis',
                        membership_confirmed=False, identity_uncertainty='unresolved_group'))
                proposals.append(proposal)
                grouped.add((rid, pair))
    return dict(schema_version='trajectory-group-proposals-1', proposals=proposals, roster=roster,
                population_size=10, accuracy_accepted=False,
                sufficient_groups=sum(p['status'] == 'evidenced_group_hypothesis' for p in proposals))
