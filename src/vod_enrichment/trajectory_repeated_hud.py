"""Corroborate mirrored portraits with fresh named HUD reads after a short interruption."""
from collections import defaultdict


def repeated_mapping(segment, details, roster, previous, claims, min_slots):
    if (not previous or previous['status'] != 'resolved'
            or segment[0]['video_ms'] - previous['end_ms'] > 600):
        return {}
    expected = {c: item['team_uid'] for c, item in previous['mapping'].items()}
    if expected.keys() != {'red', 'teal'} or any(claims[c] - {u} for c, u in expected.items()):
        return {}
    teams = {p['player_uid']: p['team_uid'] for p in roster if p.get('player_uid')}
    support = defaultdict(list)
    slot_owners = {}
    player_slots = {}
    for obs in segment:
        t, rid = obs['video_ms'], obs['round_uid']
        current = {'red': {}, 'teal': {}}
        for row in details.get(t, {}).get('fresh_named_colors', ()):
            if (row.get('observed_at_ms') != t or row.get('identity_verified') is not True
                    or row.get('round_uid') != rid):
                continue
            uid, slot, color = row.get('player_uid'), row.get('slot_index'), row.get('colour')
            if (color not in expected or type(slot) is not int or not 0 <= slot < 10
                    or teams.get(uid) != expected[color] or row.get('team_uid') != expected[color]
                    or slot_owners.setdefault(slot, uid) != uid or player_slots.setdefault(uid, slot) != slot):
                return {}
            current[color][slot] = dict(row, video_ms=t, evidence_id=f'hud:{rid}:{t}:{slot}')
        for color, other in [('red', 'teal'), ('teal', 'red')]:
            if len(current[color]) != 1 or len(current[other]) < min_slots:
                continue
            witness, = current[color].values()
            samples = support[color, witness['player_uid']]
            if not samples or t - samples[-1][0]['video_ms'] >= 1000:
                samples.append((witness, list(current[other].values())))
    for (color, _), samples in support.items():
        if len(samples) < 3:
            continue
        other = 'teal' if color == 'red' else 'red'
        evidence = {color: [s[0] for s in samples[:3]], other: samples[0][1]}
        return {c: dict(team_uid=expected[c], start_ms=rows[0]['video_ms'], evidence=rows,
                        method='repeated_named_opposing_hud', previous_segment_id=previous['segment_id'],
                        evidence_ids=[r['evidence_id'] for r in rows]) for c, rows in evidence.items()}
    return {}
