"""Use pinned time/round managers without promoting display time to game time."""
from __future__ import annotations


class Managers:
    def __init__(self, round_num, roster, attacker_team):
        from valoscribe.orchestration.timer_manager import TimerManager
        from valoscribe.orchestration.round_manager import RoundManager
        from valoscribe.orchestration.phase_detector import Phase
        self.Phase = Phase
        self.timer = TimerManager()
        # Upstream expects starting sides. Actual sides remain sourced from RIB;
        # this inversion merely initializes its halftime/overtime convention.
        swap = 13 <= round_num <= 24 or round_num >= 25 and round_num % 2 == 0
        side_a = 'attack' if attacker_team == 'A' else 'defense'
        initial_a = ('defense' if side_a == 'attack' else 'attack') if swap else side_a
        self.round = RoundManager({'teams': [{'name': 'A', 'starting_side': initial_a},
                                              {'name': 'B', 'starting_side': 'defense' if initial_a == 'attack' else 'attack'}]})
        self.round.current_round = round_num-1
        self.started = False
        self.ended = False
        self.teams_by_screen = None

    def observe(self, row, state, bindings):
        pts = row['video_ms']/1000
        phase = state['phase']
        score = row['header'].get('scores', {}).get('value')
        sides = []
        for side in ('left', 'right'):
            teams = {b['player']['rib_team'] for raw, b in zip(row['slots'], bindings)
                     if raw['screen_side'] == side and b['player']}
            sides.append(next(iter(teams)) if len(teams) == 1 else None)
        if all(sides) and len(set(sides)) == 2:
            self.teams_by_screen = sides
        scores = ({'team1' if team == 'A' else 'team2': value for team, value in zip(self.teams_by_screen, score)}
                  if self.teams_by_screen and score else None)
        if phase == 'live' and not self.started:
            self.round.start_new_round(pts)
            self.started = True
            if scores:
                self.round.current_score = scores
        if phase == 'live' and state['spike'] and self.timer.spike_planted_at is None:
            self.timer.on_spike_planted(pts)
        if phase == 'post_round' and self.started and not self.ended and scores:
            before = self.round.current_score
            changes = [scores[k]-before[k] for k in before]
            if sorted(changes) == [0, 1]:
                self.round.infer_round_end(scores, pts)
                self.timer.on_round_ended(pts)
                self.ended = True
        mapped = {'live': self.Phase.ACTIVE_ROUND, 'post_round': self.Phase.POST_ROUND,
                  'preround': self.Phase.PREROUND}.get(phase, self.Phase.NON_GAME)
        timers = self.timer.get_timers(pts, mapped, state['clock']) if phase in ('live', 'post_round') else {
            'game_timer': None, 'spike_timer': None, 'post_round_timer': None}
        return {'manager': 'valoscribe_pinned', 'display_timers_seconds': timers,
                'timer_semantics': 'elapsed_since_first_visible_observation_not_exact_game_event',
                'sides': self.round.get_current_sides() if self.started else None,
                'side_source': 'rib_round_side', 'round_history': [dict(r) for r in self.round.round_history]}
