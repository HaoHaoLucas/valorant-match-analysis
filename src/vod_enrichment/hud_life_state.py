"""PTS-based, abstaining life state machine; no RIB or roster access."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LifePolicy:
    min_points: int = 3
    min_span_ms: float = 400
    cold_dead_ms: float = 1000
    max_gap_ms: float = 450

    def __post_init__(self):
        if self.min_points < 3 or any(not math.isfinite(v) or v <= 0 for v in
                (self.min_span_ms, self.cold_dead_ms, self.max_gap_ms)):
            raise ValueError('Invalid life confirmation policy')
        if self.cold_dead_ms < self.min_span_ms:
            raise ValueError('Cold start support cannot be shorter than normal support')


class VisualLifeTracker:
    """Visual candidates must be accepted by a separately frozen calibration.

    card_visual = {state, accepted, calibration_id}; scores alone never accept.
    special_state_unresolved is a per-observation flag, never an agent ban.
    """
    def __init__(self, policy=None, *, allow_rule_proxy=False):
        self.policy = policy or LifePolicy()
        self.allow_rule_proxy = allow_rule_proxy
        self.players = {}

    def observe(self, uid, agent, pts, raw, live, kill_evidence=False, identity_ok=True):
        if isinstance(pts, bool) or not isinstance(pts, (int, float)) or not math.isfinite(pts) or pts < 0:
            raise ValueError('Finite nonnegative source PTS required')
        if not uid:
            return dict(value='unknown', internal_state='uninitialized', reason='identity_unresolved', confidence=None)
        p = self.players.setdefault(uid, dict(last_pts=None, chain=None, known=None,
            segment=0, last_clear=None, change=None, confirmed_at=None))
        def unknown(reason, state='transition', reset=True):
            if reset:
                p['chain'] = None
            return dict(value='unknown', internal_state=state, reason=reason,
                source='video_temporal', confidence=None,
                life_segment_id=f'{uid}:life:{p["segment"]}' if p['segment'] else None,
                change_interval_ms=None, confirmed_at_ms=None)
        # Repeated PTS cannot add support; earlier PTS cannot rewind history.
        if p['last_pts'] is not None and pts <= p['last_pts']:
            return unknown('duplicate_or_out_of_order_pts', reset=False)
        p['last_pts'] = pts
        if not live or not identity_ok:
            return unknown('identity_or_layout_unavailable')
        if raw.get('special_state_unresolved') is True:
            return unknown('special_state_unresolved')
        visual = raw.get('card_visual', {})
        accepted = visual.get('accepted') is True and bool(visual.get('calibration_id'))
        card = visual.get('state') if accepted else None
        hp = raw.get('health', {}).get('value')
        hp_positive = (not isinstance(hp, bool) and isinstance(hp, (int, float))
                       and math.isfinite(hp) and 0 < hp <= 100)
        bar = raw.get('health_bar_evidence', {}).get('active_candidate')
        proxy = (self.allow_rule_proxy and card is None and raw.get('death_card') is True
                 and hp in (None, 0) and bar is False)
        if proxy:
            card = 'dead_visible'
        if card == 'dead_visible' and (hp_positive or bar is True):
            return unknown('alive_dead_evidence_conflict', 'conflict')
        if card == 'alive_visible' or hp_positive and bar is True:
            value = 'alive'
        elif card == 'dead_visible':
            value = 'dead'
        else:
            return unknown('visual_evidence_insufficient')
        chain = p['chain']
        if chain is None or chain['value'] != value or pts-chain['pts'][-1] > self.policy.max_gap_ms:
            chain = dict(value=value, pts=[], first=pts)
            p['chain'] = chain
        chain['pts'].append(pts)
        # Bound memory without changing the true candidate onset.
        chain['pts'] = [t for t in chain['pts'] if pts-t <= max(1500, self.policy.cold_dead_ms)]
        needed = self.policy.cold_dead_ms if value == 'dead' and p['known'] is None else self.policy.min_span_ms
        if len(chain['pts']) < self.policy.min_points or pts-chain['first'] < needed-1e-5:
            return unknown('waiting_for_temporal_support', reset=False)
        transition = None
        if value != p['known']:
            previous = p['known']
            if previous is None or value == 'alive':
                p['segment'] += 1
            p['change'] = [p['last_clear'], chain['first']] if previous is not None else None
            p['confirmed_at'] = pts
            if previous == 'dead' and value == 'alive':
                transition = 'return_to_alive_unclassified'
            p['known'] = value
        p['last_clear'] = pts
        return dict(value=value, internal_state=value, source='video_temporal',
            reason='uncalibrated_death_proxy_rule_candidate' if proxy else (
                'calibrated_card_and_temporal_support' if accepted else 'positive_health_and_bar'),
            experimental_rule_proxy=bool(proxy),
            confidence=None, support_pts_ms=list(chain['pts']),
            candidate_start_ms=chain['first'], confirmed_at_ms=p['confirmed_at'],
            change_interval_ms=p['change'], life_segment_id=f'{uid}:life:{p["segment"]}',
            transition=transition, kill_corroborated=bool(kill_evidence))
