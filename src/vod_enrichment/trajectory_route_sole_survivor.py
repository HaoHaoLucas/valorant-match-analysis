"""Follow a single remaining player's visible minimap portrait after nine confirmed eliminations."""
from bisect import bisect_left
import math

from .trajectory_route_appearance import named_root, valid
from .trajectory_routes import SPEED, _estimate


def _single(frame):
    if not valid(frame) or len(frame['players']) != 10:
        return None
    remaining = [p for p in frame['players'] if not (
        p.get('life_state') == 'dead' and p.get('life_source') == 'named_opponent_killfeed')]
    if len(remaining) == 1 and remaining[0].get('life_state') != 'dead':
        return remaining[0]
    return None


def _seed(p):
    return (named_root(p) or p.get('identity_status') == 'assigned' and p.get('position') is not None
            and p.get('position_source') == 'tracked' and p.get('method') == 'reacquired_portrait'
            and any('exemplar' in s for s in p.get('support', [])))


def _mutable(p):
    return (p.get('position_source') in (None, 'prior_only', 'interpolated', 'extrapolated')
            and not (p.get('observation_ids') or p.get('shared_observation_id')
                     or p.get('verified_displacement') or (p.get('provenance') or {}).get('human_confirmed'))
            and p.get('method') not in ('outside_round', 'broadcast_replay'))


def _place(times, states, chain, stop):
    if len(chain) < 5 or sum(bool(r[3]) for r in chain) < 2 or chain[-1][0]-chain[0][0] < 600:
        return 0
    start_t, start_xy, _, _ = chain[0]
    if max(math.dist(start_xy,r[1]) for r in chain) < 1.5:
        return 0
    end_t,end_xy,_,_ = chain[-1]
    i = bisect_left(times,end_t)+1
    # A tracking failure cannot justify snapping back to a distant old prior.
    # Accept a new path only if the existing continuation is reachable or the
    # single-player interval ends within one detector sample of the last fix.
    if i < stop and times[stop-1]-end_t > 250:
        if states[i].get('position') is None or math.dist(states[i]['position'],end_xy) > SPEED*(times[i]-end_t)+.5:
            return 0
        stop=i
    # Keep a trusted or human-confirmed fix on its own route even when a
    # nearby classifier follows a different moving object.
    for a,b in zip(chain,chain[1:]):
        for k in range(bisect_left(times,a[0]),bisect_left(times,b[0])):
            state=states[k]
            if not _mutable(state) and state.get('position') is not None:
                w=(times[k]-a[0])/(b[0]-a[0])
                site=[v+(z-v)*w for v,z in zip(a[1],b[1])]
                if math.dist(site,state['position']) > 1.5:
                    return 0
    changed = 0
    for a,b in zip(chain,chain[1:]):
        t0,xy0,id0,_=a
        t1,xy1,id1,_=b
        for k in range(bisect_left(times,t0),bisect_left(times,t1)):
            state=states[k]
            if not _mutable(state):
                continue
            w=(times[k]-t0)/(t1-t0)
            xy=[v+(z-v)*w for v,z in zip(xy0,xy1)]
            support=[dict(video_ms=t0,detection_id=id0,source='sole_survivor_portrait')]
            if w:
                support.append(dict(video_ms=t1,detection_id=id1,source='sole_survivor_portrait'))
            _estimate(state,xy,'interpolated' if w else 'tracked','sole_survivor_portrait',1.5,support,assigned=True)
            changed+=1
    for k in range(bisect_left(times,end_t),stop):
        if not _mutable(states[k]):
            continue
        delay=times[k]-end_t
        _estimate(states[k],end_xy,'extrapolated' if delay else 'tracked','sole_survivor_portrait',
                  1.5+SPEED*delay,[dict(video_ms=end_t,detection_id=chain[-1][2],
                                       source='sole_survivor_portrait')],assigned=True)
        changed+=1
    return changed


def apply(routes, bundle, evidence, surface):
    frames=routes['frames']
    states=[_single(f) for f in frames]
    if not any(states):
        return []
    times=[f['video_ms'] for f in frames]
    teams={p['player_uid']:p['team_uid'] for p in routes['roster']}
    colors=(evidence or {}).get('team_colors') or {}
    centers={r['video_ms']:r['detections'] for r in (evidence or {}).get('frames',[])}
    scores={o['video_ms']:{d['detection_id']:d.get('detector_score',0) for d in o['detections']}
            for o in bundle['observations'] if o.get('view_valid') and not o.get('cut') and o['video_ms'] in centers}
    changes=[]
    i=0
    while i<len(states):
        if states[i] is None:
            i+=1
            continue
        uid=states[i]['player_uid']
        stop=i+1
        while (stop<len(states) and states[stop] and states[stop]['player_uid']==uid
               and frames[stop].get('round_uid')==frames[i].get('round_uid')
               and times[stop]-times[stop-1]<=100):
            stop+=1
        chain=[]
        seed=None
        for k in range(i,stop):
            t=times[k]
            st=states[k]
            if _seed(st):
                seed=(t,st['position'])
                if chain and math.dist(seed[1],chain[-1][1]) > .7+SPEED*(t-chain[-1][0]):
                    chain=[]
            if t not in scores:
                continue
            root=(chain[-1][0],chain[-1][1]) if chain else seed
            if not root or t-root[0]>350:
                chain=[]
                continue
            reach=.75+SPEED*(t-root[0])
            candidates=[p for p in centers[t] if p.get('id') and p.get('position')
                        and math.dist(p['position'],root[1])<=reach]
            if len(candidates)!=1:
                chain=[]
                continue
            det=candidates[0]
            team=colors.get(det.get('color'))
            if (scores[t].get(det['id'],0)<.65 or (team and team!=teams[uid])
                    or surface and surface.distance_at(det['position'])>1):
                chain=[]
                continue
            if not chain and (not seed or t-seed[0]>350):
                continue
            chain.append((t,det['position'],det['id'],team))
        if chain:
            count=_place(times,states,chain,stop)
            if count:
                changes.append(dict(player_uid=uid,start_ms=chain[0][0],end_ms=chain[-1][0],frames=count))
        i=stop
    return changes
