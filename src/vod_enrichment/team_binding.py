"""Interval mapping of visible colour to stable teams; scores are not probabilities."""
import math


def _slot_count(readings):
    return len({o['slot_index'] for o in readings if type(o.get('slot_index')) is int})


class TeamBindings:
    def __init__(self, recheck_ms=2000):
        if not math.isfinite(recheck_ms) or recheck_ms <= 0:
            raise ValueError('Positive recheck duration required')
        self.recheck_ms = recheck_ms
        self.last_check = None
        self.layout = None
        self.active = {}
        self.intervals = []

    def observe(self, pts, observations, *, layout, force=False):
        """Observations must come from already verified named HUD team regions.

        Missing observations do not fabricate a new mapping. Explicit conflicting
        claims revoke mappings immediately, including between periodic checks.
        """
        if not isinstance(pts, (int, float)) or isinstance(pts, bool) or not math.isfinite(pts) or pts < 0:
            raise ValueError('Invalid team-binding PTS')
        if self.last_check is not None and pts < self.last_check:
            raise ValueError('Team-binding PTS cannot rewind')
        if layout != self.layout:
            for item in self.active.values():
                item.update(end_ms=pts, closed_reason='layout_changed')
            self.active.clear()
            self.layout = layout
            force = True
        claims = {}
        for obs in observations:
            if obs.get('identity_verified') is True and obs.get('colour') and obs.get('team_uid'):
                claims.setdefault(obs['colour'], set()).add(obs['team_uid'])
        combined = {c: {v['team_uid']} for c,v in self.active.items()}
        for colour, teams in claims.items():
            combined.setdefault(colour, set()).update(teams)
        bad = {c for c,teams in combined.items() if len(teams) != 1}
        for c, teams in combined.items():
            if any(c != other and teams & more for other, more in combined.items()):
                bad.add(c)
        for colour in bad:
            if colour in self.active:
                self.active.pop(colour).update(end_ms=pts, closed_reason='colour_team_conflict')
        recheck = force or self.last_check is None or pts-self.last_check >= self.recheck_ms
        if recheck:
            self.last_check = pts
        for colour, teams in claims.items():
            previous = self.active.get(colour)
            if colour in bad or (not previous and not recheck):
                continue
            team = next(iter(teams))
            evidence = [dict(o) for o in observations if o.get('identity_verified') is True
                        and o.get('colour') == colour and o.get('team_uid') == team]
            if previous:
                if _slot_count(evidence) <= _slot_count(previous['evidence']):
                    continue
                previous.update(end_ms=pts, closed_reason='stronger_named_hud')
            item = dict(schema_version='team-binding-1', colour=colour, team_uid=team,
                        start_ms=pts, end_ms=None, evidence=evidence)
            self.active[colour] = item
            self.intervals.append(item)
        return {colour: dict(item) for colour,item in self.active.items()}
