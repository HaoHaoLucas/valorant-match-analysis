"""Recover missing round-local portraits from another round of the same video."""
from collections import Counter, defaultdict
from pathlib import Path
import math

import numpy as np

from .agent_identity_data import model_agent_label
from . import trajectory_route_appearance as visual
from .trajectory_stage1_video import _colour_evidence


def _samples(bundle, source):
    reg = source['registration']
    diameter = float(source['avatar_diameter_px'])
    radius = round(diameter / 2)
    seeds = visual.seed_centers(bundle['frames'], reg, diameter)
    samples = defaultdict(list)
    colors = defaultdict(Counter)
    for t, roi in visual._crops_at(source['media_path'], reg['rect'], seeds):
        for uid, cx, cy, evidence in seeds[t]:
            patch = visual._patch(roi, cx, cy, radius)
            if patch is None:
                continue
            hue = _colour_evidence(patch, ring=True)['label']
            if hue in ('red', 'teal'):
                colors[uid][hue] += 1
            samples[uid].append((patch.copy(), evidence, hue))
    return samples, colors


def _palette(roster, colors):
    teams = defaultdict(set)
    for p in roster:
        counts = colors[p['player_uid']]
        if counts:
            hue, n = counts.most_common(1)[0]
            if n >= 2 and n >= .8 * sum(counts.values()):
                teams[p['team_uid'], hue].add(p['player_uid'])
    palette = {team: hue for (team, hue), members in teams.items() if len(members) >= 2}
    if len([x for x in teams.values() if len(x) >= 2]) != 2 or len(set(palette.values())) != 2:
        return {}
    return palette


def extend(bundle, source, evidence, peers):
    """Admit only missing UIDs with compatible video, lineup and measured palette."""
    if not peers:
        return evidence
    roster = {p['player_uid']: (p['name'], model_agent_label(p['agent']), p['team_uid']) for p in bundle['roster']}
    absent = set(roster) - {e['uid'] for e in evidence['exemplars']}
    for peer in peers:
        peer_roster = {p['player_uid']: (p['name'], model_agent_label(p['agent']), p['team_uid']) for p in peer['roster']}
        if (peer['asset_id'] != bundle['asset_id'] or peer['map_uid'] != bundle['map_uid']
                or peer['mode'] != bundle['mode'] or peer_roster != roster
                or peer['frames'][0]['round_uid'] == bundle['frames'][0]['round_uid']
                or not (peer['frames'][-1]['video_ms'] < bundle['frames'][0]['video_ms']
                        or peer['frames'][0]['video_ms'] > bundle['frames'][-1]['video_ms'])):
            raise ValueError('Portrait donor must be a distinct round of the same video, map and roster')
    if not absent:
        return evidence
    samples, colors = _samples(bundle, source)
    palette = _palette(bundle['roster'], colors)
    if not palette:
        return evidence
    donor_rounds = {}
    for peer in peers:
        donor, colors = _samples(peer, source)
        if _palette(peer['roster'], colors) != palette:
            continue
        for uid in sorted(absent):
            for patch, root, hue in donor[uid]:
                if hue == palette.get(roster[uid][2]):
                    samples[uid].append((patch, root, hue))
                    donor_rounds[root] = peer['frames'][0]['round_uid']
    if not donor_rounds:
        return evidence
    radius = round(source['avatar_diameter_px']/2)
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    disk = xx*xx + yy*yy <= radius*radius
    bank = visual._portraits({u: [(p, root) for p, root, _ in items]
                              for u, items in samples.items() if items}, disk, radius)
    if not any(e.uid in absent and any(root in donor_rounds for root in e.roots) for e in bank):
        return evidence
    features = np.stack([e.feature for e in bank])
    times = {f['video_ms']: f for f in evidence['frames']}
    if not times:
        for frame in bundle['frames']:
            t = frame['video_ms']
            if visual.valid(frame) and (not times or t-next(reversed(times)) >= 1000/12-.001):
                times[t] = dict(video_ms=t, matches={})
    offset = len(evidence['exemplars'])
    frames = []
    for t, roi in visual._crops_at(Path(source['media_path']), source['registration']['rect'], times):
        base = times[t]['matches']
        matches = visual.match_frame(roi, bank, features, disk, radius, source['registration'])
        extra = {u: dict(m, exemplar=m['exemplar']+offset) for u, m in matches.items()
                 if u in absent and any(root in donor_rounds for root in bank[m['exemplar']].roots)
                 and all(math.dist(m['center_px'], old['center_px']) > radius for old in base.values())}
        frames.append(dict(video_ms=t, matches={**base, **extra}))
    exemplars = [dict(uid=e.uid, seed_observation=e.roots[0], support=list(e.roots),
                      donor_rounds=sorted({donor_rounds[root] for root in e.roots if root in donor_rounds}))
                 for e in bank]
    return {**evidence, 'exemplars': [*evidence['exemplars'], *exemplars], 'frames': frames}
