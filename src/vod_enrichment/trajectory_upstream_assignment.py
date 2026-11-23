"""Assign anonymous motion fragments to roster slots using pooled visual evidence."""
from collections import defaultdict
import math
from itertools import groupby

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.special import logsumexp

from .agent_names import agent_key
from .trajectory_stage1_video import build_tracklets


def player_scores(portrait, colors, team_colors, roster):
    """Log evidence relative to uniform guessing. Keep off-roster/background mass."""
    probs = {agent_key(k): v for k, v in portrait.items()}
    if max(probs.get('non_player', 0.), probs.get('unknown', 0.)) >= .5:
        return {}
    teams = defaultdict(list)
    for player in roster:
        teams[player['team_uid']].append(player)
    scores = {}
    for team, players in teams.items():
        agents = [agent_key(p['agent']) for p in players]
        mass = sum(probs.get(agent, 0.) for agent in agents)
        if mass <= 0:
            continue
        # Temperature 2.5 stops a single saturated crop dominating its track.
        logits = np.log(np.maximum([probs.get(a, 0.) for a in agents], 1e-12)) / 2.5
        conditional = logits - logsumexp(logits)
        color = team_colors.get(team)
        team_term = math.log(max(1e-6, colors[color])) if color else 0.
        for player, agent, appearance in zip(players, agents, conditional):
            mirrored = any(agent == agent_key(p['agent']) and p['team_uid'] != team for p in roster)
            if agent not in probs or (mirrored and not color):
                continue
            scores[player['player_uid']] = (float(appearance) + math.log(len(players))
                                            + team_term + math.log(max(mass, 1e-8)))
    return scores


def pooled_fragments(observations, evidence, diameter):
    """Pool within short, unambiguous geometry fragments; keep the option to abstain."""
    fragments = []
    # A native cut, death or respawn may fall entirely between two detector ticks.
    usable = (dict(obs, detections=[d for d in obs['detections']
                                   if evidence[d['detection_id']]['scores']]) for obs in observations)
    tracks = (track for _, group in groupby(usable, key=lambda o: o['segment_id'])
              for track in build_tracklets(group, max_distance_px=diameter * .55, max_gap_ms=180.))
    for track in tracks:
        samples = track['samples']
        rows = [evidence[s['detection_id']] for s in samples]
        uids = set.intersection(*(set(r['scores']) for r in rows))
        # Gate average evidence per sampled frame, including its absolute reliability.
        # The MILP consumes its additive total, which is invariant under splitting.
        scores = {uid: sum(r['weight'] * r['scores'][uid] for r in rows) / len(rows)
                  for uid in uids}
        ordered = sorted(scores.values(), reverse=True)
        if not ordered or ordered[0] < .25:
            continue
        # Tied mirror slots or indistinguishable portraits are not named observations.
        if len(ordered) > 1 and ordered[0] - ordered[1] < .18:
            continue
        if len(samples) == 1 and (not rows[0].get('direct_uid') or ordered[0] < 1.1 or (
                len(ordered) > 1 and ordered[0] - ordered[1] < .7)):
            continue
        # A competing overlapping track can consume the best UID. Never force a
        # distant runner-up into that slot simply to fill the roster.
        candidates = {uid: value * len(rows) for uid, value in scores.items()
                      if value > .25 and value >= ordered[0] - .55}
        fragments.append(dict(samples=samples, candidates=candidates,
                              segment=rows[0]['segment']))
    return fragments


def assign_round(observations, evidence, diameter, relocations=()):
    """Binary fragment ownership, interval exclusion and short-gap motion links."""
    fragments = pooled_fragments(observations, evidence, diameter)
    represented = {s['detection_id']: f['candidates'] for f in fragments for s in f['samples']}
    shared_variables = defaultdict(list)
    for obs in observations:
        for detection in obs['detections']:
            did = detection['detection_id']
            row = evidence[did]
            uid = row.get('direct_uid')
            if not uid or uid not in row['scores'] or uid in represented.get(did, {}):
                continue
            # A rejected or conflicting track does not erase the original visual
            # measurement. It competes for the same detection and roster slot.
            fragments.append(dict(samples=[dict(detection, video_ms=obs['video_ms'])],
                                  candidates={uid: 1.}, segment=row['segment']))
            if did in represented:
                shared_variables[did] = []
    fragments.sort(key=lambda f: f['samples'][0]['video_ms'])
    costs, constraints = [], []
    by_uid = defaultdict(list)
    for fragment in fragments:
        variables = []
        for uid, score in sorted(fragment['candidates'].items()):
            variable = len(costs)
            costs.append(-score)
            variables.append(variable)
            by_uid[uid].append((fragment, variable))
        constraints.append((variables, [1.] * len(variables), 1.))
        for sample in fragment['samples']:
            did = sample['detection_id']
            if did in shared_variables:
                shared_variables[did].extend(variables)
    for variables in shared_variables.values():
        constraints.append((variables, [1.] * len(variables), 1.))

    if not costs:
        return {}, dict(fragments=0, named=0, optimal=True)
    centers = {d['detection_id']: d.get('center_plot') for o in observations for d in o['detections']}
    for uid, entries in by_uid.items():
        active, recent = [], []
        for fragment, var in entries:
            first = fragment['samples'][0]
            t = first['video_ms']
            active = [(end, v) for end, v in active if end >= t]
            active.append((fragment['samples'][-1]['video_ms'], var))
            if len(active) > 1:
                constraints.append(([v for _, v in active], [1.] * len(active), 1.))
            recent = [(last, v, segment) for last, v, segment in recent
                      if t - last['video_ms'] <= 400.]
            links = []
            for last, other, segment in recent:
                gap = t - last['video_ms']
                if gap <= 0 or segment != fragment['segment']:
                    continue
                d = math.dist(last['center_px'], first['center_px']) / diameter
                start_xy, end_xy = centers[last['detection_id']], centers[first['detection_id']]
                impossible = (math.dist(start_xy, end_xy) > 2. + .018 * gap
                              if start_xy is not None and end_xy is not None
                              else d > .6 + .006 * gap)
                if impossible:
                    if not any(e.get('verified') is True and e.get('player_uid') == uid and e.get('evidence_id')
                               and e.get('round_uid') == observations[0]['round_uid']
                               and last['video_ms'] < e['video_ms'] <= t for e in relocations):
                        constraints.append(([var, other], [1., 1.], 1.))
                    continue
                if d < .75:
                    links.append((d + gap / 400., other))
            # Weak continuity reward, capped at one predecessor per assignment.
            if links:
                edge_vars = []
                for distance, other in sorted(links)[:3]:
                    edge = len(costs)
                    costs.append(-.15 / (1. + distance))
                    edge_vars.append(edge)
                    constraints.extend([([edge, var], [1., -1.], 0.),
                                        ([edge, other], [1., -1.], 0.)])
                constraints.append((edge_vars, [1.] * len(edge_vars), 1.))
            recent.append((fragment['samples'][-1], var, fragment['segment']))

    row_ids, cols, vals, upper = [], [], [], []
    for row, (variables, coefficients, limit) in enumerate(constraints):
        cols.extend(variables)
        vals.extend(coefficients)
        row_ids.extend([row] * len(variables))
        upper.append(limit)
    matrix = coo_matrix((vals, (row_ids, cols)), shape=(len(upper), len(costs))).tocsc()
    solution = milp(costs, integrality=np.ones(len(costs)), bounds=Bounds(0, 1),
                    constraints=LinearConstraint(matrix, -np.inf, upper))
    if not solution.success:
        raise RuntimeError(f'Upstream identity optimization failed: {solution.message}')
    bindings = {}
    for uid, entries in by_uid.items():
        for fragment, var in entries:
            if solution.x[var] > .5:
                bindings.update((s['detection_id'], uid) for s in fragment['samples'])
    return bindings, dict(fragments=len(fragments), named=len(bindings), optimal=True)
