"""Stable, interval-based HUD identities from exact verified name/agent cues."""
from copy import deepcopy
import math


class SlotBindings:
    def __init__(self, roster, *, allow_exact_name_only=False):
        self.roster = list(roster)
        self.active = {}
        self.intervals = []
        self.layout = None
        self.last_pts = None
        self.allow_exact_name_only = allow_exact_name_only
        self.pending_names = {}

    def close(self, pts, reason):
        for item in self.active.values():
            item.update(end_ms=pts, closed_reason=reason)
        self.active.clear()
        self.pending_names.clear()

    def observe(self, reading):
        pts, layout = reading['video_ms'], reading.get('layout')
        if not isinstance(pts, (int, float)) or isinstance(pts, bool) or not math.isfinite(pts) or pts < 0:
            raise ValueError('Invalid binding PTS')
        if self.last_pts is not None and pts <= self.last_pts:
            raise ValueError('Binding PTS must increase')
        self.last_pts = pts
        if layout != self.layout:
            self.close(pts, 'layout_changed')
            self.layout = layout
        slots = reading.get('slots', [])
        if layout not in ('active', 'preround'):
            return [None for _ in slots]
        proposals, conflict = {}, False
        for index, raw in enumerate(slots):
            name, agent = raw.get('name', {}).get('value'), raw.get('agent', {}).get('value')
            named = [p for p in self.roster if name and p.get('name') and
                     name.casefold() == p['name'].casefold() and
                     (not raw.get('team_uid') or p.get('team_uid') == raw['team_uid'])]
            choices = [p for p in named if agent == p.get('agent')]
            name_only = False
            # Exact, globally unique names may initialize identity after two fresh
            # high-quality OCR readings. Missing agent is not an agent contradiction.
            if self.allow_exact_name_only and not agent and len(named) == 1:
                score = raw.get('name', {}).get('score')
                observed = raw.get('name', {}).get('observed_at_ms', pts)
                if isinstance(score, (int,float)) and not isinstance(score,bool) and math.isfinite(score) and score >= .98 and observed == pts:
                    pending = self.pending_names.get(index)
                    uid = named[0]['player_uid']
                    if not pending or pending['uid'] != uid or pts-pending['last'] > 1500:
                        pending = dict(uid=uid, first=pts, last=pts, count=1)
                    elif pts > pending['last']:
                        pending.update(last=pts, count=pending['count']+1)
                    self.pending_names[index] = pending
                    if pending['count'] >= 2 and pts-pending['first'] >= 400:
                        choices, name_only = named, True
            elif name:
                self.pending_names.pop(index,None)
            existing = self.active.get(index)
            if len(choices) == 1:
                proposals[index] = dict(choices[0], binding_basis='repeated_exact_name' if name_only else 'exact_name_and_agent')
                if existing and existing['player_uid'] != choices[0]['player_uid']:
                    conflict = True
            elif existing and ((name and name.casefold() != existing['name'].casefold()) or
                               (agent and agent != existing['agent'])):
                conflict = True
        proposed_ids = [p['player_uid'] for p in proposals.values()]
        if len(set(proposed_ids)) != len(proposed_ids):
            conflict = True
        # A visible new claim may collide with a cached identity at another slot.
        for index, player in proposals.items():
            if any(other != index and item['player_uid'] == player['player_uid']
                   for other, item in self.active.items()):
                conflict = True
        if conflict:
            self.close(pts, 'identity_conflict_or_reorder')
            return [None for _ in slots]
        for index, player in proposals.items():
            if index not in self.active:
                item = dict(player, slot_index=index, start_ms=pts, end_ms=None,
                            schema_version='hud-slot-binding-1', source='video_hud',
                            evidence=deepcopy(slots[index]))
                self.active[index] = item
                self.intervals.append(item)
        return [deepcopy(self.active.get(i)) for i in range(len(slots))]
