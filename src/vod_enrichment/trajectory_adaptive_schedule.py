"""Evidence-only supplementary vision scheduling, with no reference-label input.

Rules apply equally to every roster slot. Windows retain exact native PTS and
complete trigger coverage; no top-k or timestamp/player exceptions are allowed.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

from .trajectory_experiment_audit import read, sha256, point


@dataclass(frozen=True)
class Policy:
    context_ms: float = 2000.
    persistent_ms: float = 500.
    merge_gap_ms: float = 250.
    detection_fps: float = 15.
    jump_avatar_allowance: float = 2.
    speed_avatars_per_second: float = 8.

    def __post_init__(self):
        if any(not math.isfinite(x) or x <= 0 for x in asdict(self).values()):
            raise ValueError('Policy parameters must be finite and positive')


def valid(frame):
    v = frame.get('validity') or {}
    return (frame.get('view_valid') is not False and v.get('layout_valid') is not False
            and v.get('registration_valid') is not False and not v.get('cut'))


def sample_native(pts, fps):
    """Choose existing timestamps on a fixed cadence; never synthesize PTS."""
    if not pts:
        return []
    chosen = [pts[0]]
    tick = pts[0] + 1000 / fps
    for t in pts[1:]:
        if t + 1e-6 >= tick:
            chosen.append(t)
            tick += (math.floor((t-tick)/(1000/fps))+1)*(1000/fps)
    return chosen


def immediate_reasons(player):
    u = player.get('uncertainty') or {}
    p = player.get('provenance') or {}
    text = json.dumps([u.get('basis'), p.get('occlusion_anchor', {}).get('status'),
                       p.get('reason'), p.get('method')]).lower()
    reasons = {s for s in ('no_same_segment_anchor', 'forward_backward_disagreement',
                           'constraint_conflict', 'anchor_speed_gate',
                           'beyond_supported_gap_horizon') if s in text}
    if player.get('position') is None and player.get('life_state') != 'dead':
        reasons.add('unresolved_position')
    if player.get('position_source') == 'prior_only' and (
            not p.get('position_evidence_count') or u.get('radius_percent') is None):
        reasons.add('unsupported_prior')
    if p.get('forward_backward_disagreement') or p.get('constraint_conflict'):
        reasons.add('constraint_conflict')
    return reasons


def pixel_transform(registration):
    """Return the inverse full-frame registration, with explicit legacy opt-in."""
    matrix=registration.get('homography')
    if matrix is None:
        if registration.get('legacy_rect_only') is not True:
            raise ValueError('Homography required unless legacy_rect_only is explicit')
        x,y,w,h=registration['rect']
        if not all(math.isfinite(v) for v in (x,y,w,h)) or min(w,h)<=0:
            raise ValueError('Invalid legacy rectangle')
        return lambda p: (x+p[0]*w/100,y+p[1]*h/100)
    from .trajectory_reconstruction_review import _inverse
    inverse=_inverse(matrix)
    def project(p):
        z=sum(inverse[2][i]*v for i,v in enumerate((*p,1)))
        if abs(z)<1e-12:
            raise ValueError('Position projects to infinity under registration')
        xy=tuple(sum(row[i]*v for i,v in enumerate((*p,1)))/z for row in inverse[:2])
        if not all(math.isfinite(v) for v in xy):
            raise ValueError('Nonfinite inverse registration result')
        return xy
    return project


def schedule_bundle(bundle, source, policy=Policy(), *, expand_missing_anchors=False,
                    bridge_initial_unknown=False):
    """Return merged round windows plus per-UID whole-trigger action intervals.

    Expansion is a second stage: when either same-life reliable anchor is absent,
    search to that segment's boundary. Null-life segments remain conditional.
    """
    frames = bundle['frames']
    if not frames:
        return [], Counter()
    pts = [f['video_ms'] for f in frames]
    if any(b <= a for a,b in zip(pts, pts[1:])):
        raise ValueError('Native frames must be strictly ordered')
    # Convert distance to avatar diameters using the same crop geometry as vision.
    diameter = source['avatar_diameter_px']
    project = pixel_transform(source['registration'])
    if not math.isfinite(diameter) or diameter <= 0:
        raise ValueError('Positive avatar/registration geometry required')
    step = (pts[-1]-pts[0])/(len(pts)-1) if len(pts)>1 else 1.
    def exclusive_end(i):
        # A half-open interval ends at the next actual native boundary. Mean
        # frame periods can accidentally include a following life/cut frame.
        return pts[i+1] if i+1<len(pts) else pts[i]+(pts[i]-pts[i-1] if i else 1.)
    by_uid = {p['player_uid']: [] for p in frames[0]['players']}
    for f in frames:
        if {p['player_uid'] for p in f['players']} != set(by_uid):
            raise ValueError('Roster slots must remain fixed')
        for p in f['players']:
            by_uid[p['player_uid']].append(p)
    actions = []; counts = Counter()
    for uid, players in by_uid.items():
        segments = []; start = None; previous = None; seen_named = False
        for i,(f,p) in enumerate(zip(frames,players)):
            eligible = valid(f) and p.get('life_state') != 'dead'
            key = (f['round_uid'],p.get('life_segment_id'))
            # An absent ID carries no evidence of death or a new life. Retain
            # the last explicit ID until a real barrier or different named ID.
            if (bridge_initial_unknown and eligible and start is not None
                    and previous[0] == key[0] and key[1] is None):
                key = (key[0],previous[1])
            initializing = (bridge_initial_unknown and start is not None and not seen_named
                and previous == (f['round_uid'], None) and key[1] is not None)
            if not eligible or (start is not None and key != previous and not initializing):
                if start is not None:
                    segments.append((start,i-1)); start = None
            if not eligible or previous is not None and previous[0] != key[0]:
                seen_named = False
            if eligible and start is None:
                start = i
            if eligible and key[1] is not None:
                seen_named = True
            previous = key
        if start is not None:
            segments.append((start,len(frames)-1))
        for lo,hi in segments:
            flagged = {}; weak = []
            for i in range(lo,hi+1):
                p = players[i]; r = immediate_reasons(p)
                weak_now = (not point(p.get('position')) or p.get('identity_status') != 'assigned'
                            or p.get('position_source') in ('group_shared','prior_only','extrapolated'))
                if weak_now:
                    weak.append(i)
                if i > lo and point(p.get('position')) and point(players[i-1].get('position')):
                    a,b = project(p['position']),project(players[i-1]['position'])
                    distance = math.dist(a,b)/diameter
                    dt = (pts[i]-pts[i-1])/1000
                    if distance > policy.jump_avatar_allowance + policy.speed_avatars_per_second*dt:
                        r.add('unrealistic_source_jump')
                        flagged.setdefault(i-1,set()).add('unrealistic_source_jump')
                if r:
                    flagged.setdefault(i,set()).update(r)
            # Persistence is tested on uninterrupted weak runs, not total counts.
            runs = []
            for i in weak:
                if not runs or i != runs[-1][-1]+1:
                    runs.append([])
                runs[-1].append(i)
            for run in runs:
                if pts[run[-1]]-pts[run[0]]+step >= policy.persistent_ms:
                    for i in run:
                        flagged.setdefault(i,set()).add('persistent_insufficient_reliability')
            reliable = [i for i in range(lo,hi+1) if
                        players[i].get('position_source') == 'observed'
                        and players[i].get('identity_status') == 'assigned'
                        and point(players[i].get('position')) and i not in flagged]
            runs = []
            for i in sorted(flagged):
                if not runs or pts[i]-pts[runs[-1][-1]] > policy.merge_gap_ms+step:
                    runs.append([])
                runs[-1].append(i)
            for run in runs:
                a,b = run[0],run[-1]
                before = next((i for i in reversed(reliable) if i<a),None)
                after = next((i for i in reliable if i>b),None)
                left = max(lo,bisect_left(pts,pts[a]-policy.context_ms))
                right = min(hi,bisect_right(pts,pts[b]+policy.context_ms)-1)
                # In initial stage the context alone is searched. Stage two can
                # cover a whole conditional life segment; it never crosses it.
                if expand_missing_anchors:
                    left = before if before is not None else lo
                    right = after if after is not None else hi
                reasons = sorted(set().union(*(flagged[i] for i in run)))
                counts.update(reasons)
                actions.append(dict(player_uid=uid,round_uid=frames[a]['round_uid'],
                    start_video_ms=pts[a],end_video_ms=exclusive_end(b),
                    context_start_video_ms=pts[left],context_end_video_ms=exclusive_end(right),
                    segment_start_video_ms=pts[lo],segment_end_video_ms=exclusive_end(hi),
                    life_segment_id=players[a].get('life_segment_id'),
                    scope_segment_ids=sorted({players[i]['life_segment_id'] for i in range(lo,hi+1)
                                              if players[i].get('life_segment_id') is not None}),
                    initialization_bridge=any(players[i].get('life_segment_id') is None for i in range(lo,hi+1))
                        and any(players[i].get('life_segment_id') is not None for i in range(lo,hi+1)),
                    conditional_alive=all(players[i].get('life_segment_id') is None for i in range(lo,hi+1)),
                    anchor_before_ms=pts[before] if before is not None else None,
                    anchor_after_ms=pts[after] if after is not None else None,
                    reasons=reasons,triggered_native_cells=len(run)))
    windows = []
    for action in sorted(actions,key=lambda a:(a['round_uid'],a['context_start_video_ms'])):
        # Context can overlap between players. The merged decoding window does
        # not authorize repair outside each UID's life-bounded action range.
        if (windows and windows[-1]['round_uid']==action['round_uid'] and
                action['context_start_video_ms'] <= windows[-1]['end_video_ms']):
            w = windows[-1]; w['end_video_ms']=max(w['end_video_ms'],action['context_end_video_ms'])
            w['action_ranges'].append(action)
        else:
            windows.append(dict(map_uid=bundle['map_uid'],round_uid=action['round_uid'],
                start_video_ms=action['context_start_video_ms'],end_video_ms=action['context_end_video_ms'],
                action_ranges=[action]))
    for w in windows:
        w['target_uids']=w['player_uids']=sorted({a['player_uid'] for a in w['action_ranges']})
        w['reasons']=w['trigger_reasons']=sorted({r for a in w['action_ranges'] for r in a['reasons']})
        w['native_pts']=[f['video_ms'] for f in frames if f['round_uid']==w['round_uid']
                         and w['start_video_ms']<=f['video_ms']<w['end_video_ms'] and valid(f)]
        w['detection_native_pts']=sample_native(w['native_pts'],policy.detection_fps)
    return windows,counts


def build(baseline_root, config_path, output, *, policy=Policy(), expand_missing_anchors=False,
          bridge_initial_unknown=False):
    output=Path(output)
    if output.exists():
        raise ValueError('Use a fresh output path')
    config=read(config_path); inputs={str(Path(config_path).resolve()):sha256(config_path),
                                    str(Path(__file__).resolve()):sha256(__file__)}
    windows=[]; counts=Counter(); rounds=[]
    for path in sorted(Path(baseline_root).rglob('display-reconstruction.json')):
        digest=sha256(path); inputs[str(path.resolve())]=digest
        bundle=read(path)
        ww,cc=schedule_bundle(bundle,config['sources'][bundle['map_uid']],policy,
                              expand_missing_anchors=expand_missing_anchors,
                              bridge_initial_unknown=bridge_initial_unknown)
        for w in ww:
            w.update(baseline=str(path.resolve()),baseline_sha256=digest,
                     window_id='adaptive-'+hashlib.sha256(json.dumps(w,sort_keys=True).encode()).hexdigest()[:16])
        windows.extend(ww); counts.update(cc)
        rounds.append(dict(map_uid=bundle['map_uid'],round_uid=bundle['frames'][0]['round_uid'],
            baseline=str(path.resolve()),baseline_sha256=digest,native_frames=len(bundle['frames']),
            windows=len(ww),scheduled_native_frames=sum(len(w['native_pts']) for w in ww),
            detection_native_frames=sum(len(w['detection_native_pts']) for w in ww)))
    if not rounds:
        raise ValueError('No baselines found')
    result=dict(schema_version='trajectory-adaptive-schedule-1',config=str(Path(config_path).resolve()),
        config_sha256=sha256(config_path),module_sha256=sha256(__file__),inputs_sha256=inputs,policy=asdict(policy),
        policy_sha256=hashlib.sha256(json.dumps(asdict(policy),sort_keys=True).encode()).hexdigest(),
        stage='expanded_anchor_search' if expand_missing_anchors else 'initial_context',
        bridge_initial_unknown=bridge_initial_unknown,
        missing_segment_does_not_clear_known_id=bridge_initial_unknown,
        gold_opened=False,scope='exposed development inputs; no blind claim',
        capped=False,all_triggered_intervals_covered=True,windows=windows,rounds=rounds,
        reason_interval_counts=dict(counts))
    for path,digest in inputs.items():
        if sha256(path)!=digest:
            raise ValueError('Inputs changed while scheduling')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding='utf8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-root',required=True);p.add_argument('--config',required=True)
    p.add_argument('--out',required=True);p.add_argument('--expand-missing-anchors',action='store_true')
    p.add_argument('--stage2-residual',action='store_true')
    a=p.parse_args();result=build(a.baseline_root,a.config,a.out,
        expand_missing_anchors=a.expand_missing_anchors or a.stage2_residual,
        bridge_initial_unknown=a.stage2_residual)
    print(json.dumps(dict(rounds=result['rounds'],reasons=result['reason_interval_counts'],windows=len(result['windows']))))


if __name__=='__main__':
    main()
