"""Pure temporal rules: observable phases, life evidence and killfeed episodes."""
from __future__ import annotations

from collections import defaultdict
from bisect import bisect_right
from copy import deepcopy
import statistics

from .alignment import Segment, segments_from


def phases(rows, round_number):
    """Gate a candidate live stream with observed scoreboard and clock continuity.

    A same-layout replay that cannot be distinguished remains a documented
    limitation; jumps and round mismatches never create timing anchors.
    """
    previous = None
    active_seen = False
    score_streak = 0
    result = []
    clock_origin = None
    frozen_since = None
    for row in rows:
        t = row['video_ms']
        h = row['header']
        clock = h.get('clock', {}).get('value')
        number = h.get('round_candidate')
        planted = h.get('spike', {}).get('value') is True
        score_streak = score_streak+1 if number == round_number else 0
        reason = None
        if row['layout'] == 'preround' and number == round_number:
            phase = 'preround'
            clock_origin = None
        elif row['layout'] != 'active':
            phase, reason = 'missing', 'hud_layout_unverified'
        elif active_seen and number == round_number+1:
            phase = 'post_round'
        elif number != round_number:
            phase, reason = 'replay_or_unknown', 'score_round_mismatch'
        elif clock is None and not planted:
            phase, reason = 'unknown', 'clock_and_spike_unreadable'
        elif score_streak < 3:
            phase, reason = 'unknown', 'score_not_yet_stable'
        else:
            phase = 'live'
            if clock is not None and not planted:
                origin = t+clock*1000
                if clock_origin is None:
                    clock_origin = origin
                elif abs(origin-clock_origin) > 2200:
                    phase, reason = 'replay_or_unknown', 'clock_discontinuity'
                if (previous and previous['phase'] == 'pause' and previous['clock'] is not None and
                        0 < previous['clock']-clock <= 1 and t-previous['video_ms'] <= 500):
                    # A resumed tick starts a fresh fit interval, never a line
                    # through the wall-clock duration of the pause.
                    clock_origin = origin
                    phase, reason = 'live', None
                if previous and previous.get('clock') == clock and t-previous['video_ms'] <= 500:
                    frozen_since = frozen_since if frozen_since is not None else previous['video_ms']
                    if t-frozen_since > 2200:
                        phase, reason = 'pause', 'timer_stopped'
                        for prior in reversed(result):
                            if prior['video_ms'] < frozen_since:
                                break
                            if prior['phase'] in ('live', 'replay_or_unknown'):
                                prior.update(phase='pause', reason='timer_stopped')
                else:
                    frozen_since = None
            if phase == 'live':
                active_seen = True
        result.append({'video_ms': t, 'phase': phase, 'reason': reason, 'clock': clock,
                       'round_candidate': number, 'spike': planted})
        previous = result[-1]
    return result


def phase_intervals(states, end_ms, start_ms=None):
    spans = []
    def append(start, end, phase, reason):
        if end <= start:
            return
        if spans and spans[-1]['phase'] == phase and spans[-1]['reason'] == reason and abs(spans[-1]['end_ms']-start) < .01:
            spans[-1]['end_ms'] = end
            spans[-1]['duration_ms'] = end-spans[-1]['start_ms']
        else:
            spans.append({'start_ms': start, 'end_ms': end, 'duration_ms': end-start, 'phase': phase, 'reason': reason})
    if start_ms is not None and (not states or states[0]['video_ms'] > start_ms):
        append(start_ms, min(end_ms, states[0]['video_ms']) if states else end_ms, 'missing', 'no_decoded_frames')
    for i, state in enumerate(states):
        end = min(end_ms, states[i+1]['video_ms'] if i+1 < len(states) else end_ms)
        visible_end = min(end, state['video_ms']+200) if end-state['video_ms'] > 450 else end
        append(state['video_ms'], visible_end, state['phase'], state['reason'])
        append(visible_end, end, 'missing', 'no_decoded_frames')
    return spans


def fit_clock(rows, spans, nominal_segments, duration_seconds=100):
    """Fit each uninterrupted live interval independently, never through a cut."""
    results, segments = [], []
    nominal = segments_from(nominal_segments)
    for span in spans:
        if span['phase'] != 'live':
            continue
        a, b = span['start_ms'], span['end_ms']
        fallback = []
        for s in nominal:
            lo, hi = max(a, s.video_start_ms), min(b, s.video_end_ms)
            if lo >= hi or s.kind != 'live':
                continue
            scale = (s.action_end_ms-s.action_start_ms)/(s.video_end_ms-s.video_start_ms)
            fallback.append(vars(Segment(lo, hi, s.action_start_ms+(lo-s.video_start_ms)*scale,
                                         s.action_start_ms+(hi-s.video_start_ms)*scale, s.error_ms,
                                         clock_fit_error_ms=s.clock_fit_error_ms,
                                         latency_uncertainty_ms=s.latency_uncertainty_ms,
                                         alignment_source=s.alignment_source)))
        result = _fit_clock_interval([r for r in rows if a <= r['video_ms'] < b], [span], fallback, duration_seconds)
        proposed = result['segments']
        if segments and proposed and segments[-1]['action_end_ms'] > proposed[0]['action_start_ms']:
            # A backwards local clock is replay/ambiguous, not a second live copy.
            result.update(status='unmapped_clock_overlap', reason='action_range_overlaps_prior_live_interval', segments=[])
        results.append({**result, 'video_start_ms': a, 'video_end_ms': b})
        segments.extend(result['segments'])
    segments_from(segments)
    fits = [r['clock_fit_error_ms'] for r in results if r.get('clock_fit_error_ms') is not None]
    return {'status': 'video_clock_candidate' if any(r['status'] == 'video_clock_candidate' for r in results) else 'coarse_index_only',
            'segments': segments, 'interval_fits': results, 'clock_fit_error_ms': max(fits) if fits else None,
            'latency_uncertainty_ms': None, 'independent_event_accuracy': None,
            'reason': 'Each live interval fitted separately; excluded intervals are unmapped'}


def _fit_clock_interval(rows, spans, nominal_segments, duration_seconds=100):
    """Estimate video clock offset; retain coarse RIB/HUD uncertainty.

    Integer display convention is not independently established. Each tick
    contributes a one-second interval, not an invented exact game timestamp.
    Odd/even stable ticks separate the fit and validation observations.
    """
    def live(t):
        return any(s['phase'] == 'live' and s['start_ms'] <= t < s['end_ms'] for s in spans)
    clean = [r for r in rows if live(r['video_ms']) and r['header'].get('clock', {}).get('value') is not None]
    ticks = []
    for a, b, c, d in zip(clean, clean[1:], clean[2:], clean[3:]):
        before, after = a['header']['clock']['value'], b['header']['clock']['value']
        if (before-after == 1 and float(after).is_integer() and 10 <= after < duration_seconds and
                c['header']['clock']['value'] == after == d['header']['clock']['value'] and
                d['video_ms']-a['video_ms'] <= 500):
            low = a['video_ms']-(duration_seconds-after)*1000
            high = b['video_ms']-(duration_seconds-before)*1000
            ticks.append({'video_interval_ms': [a['video_ms'], b['video_ms']], 'before': before, 'after': after,
                          'anchor_interval_ms': [low, high], 'confidence': None})
    fit, check = ticks[::2], ticks[1::2]
    if len(fit) < 2 or len(check) < 2:
        return {'status': 'coarse_index_only', 'segments': nominal_segments, 'ticks': ticks,
                'reason': 'insufficient_stable_ticks', 'clock_fit_error_ms': None,
                'latency_uncertainty_ms': None, 'independent_event_accuracy': None}
    centers = [(t['anchor_interval_ms'][0]+t['anchor_interval_ms'][1])/2 for t in fit]
    offset = statistics.median(centers)
    residuals = [abs((t['anchor_interval_ms'][0]+t['anchor_interval_ms'][1])/2-offset) for t in check]
    half_width = max((t['anchor_interval_ms'][1]-t['anchor_interval_ms'][0])/2 for t in ticks)
    fit_error = max(max(abs(v-offset) for v in centers), max(residuals)) + half_width
    if fit_error > 1500:
        return {'status': 'coarse_index_only', 'segments': nominal_segments, 'ticks': ticks,
                'reason': 'inconsistent_clock_ticks', 'clock_fit_error_ms': fit_error,
                'validation_residuals_ms': residuals, 'latency_uncertainty_ms': None,
                'independent_event_accuracy': None}
    error = max(1500., fit_error+1000.)
    segments = []
    for s in spans:
        if s['phase'] != 'live':
            continue
        seg = Segment(s['start_ms'], s['end_ms'], s['start_ms']-offset, s['end_ms']-offset, error,
                      clock_fit_error_ms=fit_error, latency_uncertainty_ms=None,
                      alignment_source='video_clock_candidate')
        segments.append(vars(seg))
    return {'status': 'video_clock_candidate', 'segments': segments, 'ticks': ticks,
            'clock_fit_error_ms': fit_error, 'latency_uncertainty_ms': None,
            'configured_latency_allowance_ms': 1000., 'nominal_video_action_zero_ms': offset,
            'validation_residuals_ms': residuals, 'fit_tick_count': len(fit), 'check_tick_count': len(check),
            'display_rounding_verified': False, 'independent_event_accuracy': None,
            'reason': 'tick fit and separate tick checks only; RIB event latency remains unverified'}


class LifeTracker:
    def __init__(self, policy='legacy'):
        if policy not in ('legacy', 'visual', 'rule_candidate'):
            raise ValueError('Unknown life policy')
        from .hud_life_state import VisualLifeTracker
        self.visual = VisualLifeTracker(allow_rule_proxy=policy == 'rule_candidate') if policy != 'legacy' else None
        self.chains = {}
        self.last_known = {}
        self.life_segments = defaultdict(int)

    def observe(self, uid, agent, pts, raw, live, kill_evidence=False, identity_ok=True):
        if self.visual is not None:
            return self.visual.observe(uid, agent, pts, raw, live, kill_evidence, identity_ok)
        if not uid:
            return {'value': 'unknown', 'reason': 'identity_unresolved', 'source': None}
        hp = raw.get('health', {}).get('value')
        positive = hp is not None and hp > 0 and raw.get('health_bar_evidence', {}).get('active_candidate') is True
        dead_card = (raw.get('death_card') is True and hp in (None, 0) and
                     raw.get('health_bar_evidence', {}).get('active_candidate') is False)
        value = 'alive' if positive else 'dead' if dead_card else None
        if not live or not identity_ok or value is None:
            self.chains.pop(uid, None)
            return {'value': 'unknown', 'reason': 'video_life_evidence_insufficient', 'source': 'video'}
        chain = self.chains.get(uid)
        if not chain or chain['value'] != value or not 0 < pts-chain['pts'][-1] <= 450:
            chain = {'value': value, 'pts': []}
            self.chains[uid] = chain
        chain['pts'].append(pts)
        chain['pts'] = [t for t in chain['pts'] if pts-t <= 1500]
        if len(chain['pts']) < 3 or pts-chain['pts'][0] < 400.-1e-5:
            return {'value': 'unknown', 'reason': 'waiting_for_temporal_support', 'source': 'video'}
        last = self.last_known.get(uid)
        if value == 'dead':
            continuous_death = last == 'alive' and pts-chain['pts'][0] >= 999
            if agent == 'phoenix':
                return {'value': 'unknown', 'reason': 'phoenix_special_state_unresolved', 'source': 'video'}
            if not kill_evidence and not continuous_death and last != 'dead':
                return {'value': 'unknown', 'reason': 'death_card_without_event_or_transition', 'source': 'video'}
        transition = None
        if value == 'alive' and last in (None, 'dead'):
            self.life_segments[uid] += 1
            if last == 'dead':
                transition = 'return_to_alive_unclassified'
        self.last_known[uid] = value
        return {'value': value, 'source': 'video_temporal', 'reason': 'positive_health_and_bar' if value == 'alive' else 'death_card_corroborated',
                'support_pts_ms': list(chain['pts']), 'confidence': None,
                'life_segment_id': f'{uid}:life:{self.life_segments[uid]}', 'transition': transition}


class KillTracker:
    def __init__(self):
        self.open = {}
        self.events = []
        self.previous_pts = None

    def observe(self, pts, detections, roster, attacker_team, live):
        if not live:
            self.open.clear()
            self.previous_pts = None
            return []
        groups = defaultdict(list)
        for d in detections:
            groups[d['entry_index']].append(d)
        present, fresh = set(), []
        for index, candidates in sorted(groups.items()):
            ranked = sorted(candidates, key=lambda d: d['score'], reverse=True)
            best = ranked[0]
            signature = lambda d: (d['killer_agent'], d['killer_side'], d['victim_agent'], d['victim_side'])
            competing = [d for d in ranked[1:] if signature(d) != signature(best)]
            if competing and best['score']-competing[0]['score'] < .05:
                continue
            pair = []
            for role in ('killer', 'victim'):
                side = best[role+'_side']
                choices = [p for p in roster if p['agent'] == best[role+'_agent'] and
                           (('attack' if p['rib_team'] == attacker_team else 'defense') == side)]
                pair.append(choices[0]['player_uid'] if len(choices) == 1 else None)
            key = (*signature(best), *pair)
            if key in present:
                continue
            present.add(key)
            event = self.open.get(key)
            if event is None or pts-event['last_seen_ms'] > 1200:
                event = {'event_uid': f'video-kill:{len(self.events)}:{pts:.3f}', 'type': 'kill_candidate',
                         'killer_uid': pair[0], 'victim_uid': pair[1], 'raw': deepcopy(best),
                         'first_seen_ms': pts, 'last_seen_ms': pts, 'observations': 1,
                         'display_onset_interval_ms': [self.previous_pts if self.previous_pts is not None and 0 < pts-self.previous_pts <= 450 else None, pts],
                         'event_time_ms': None, 'source': 'video', 'confidence': None,
                         'identity_status': 'bound' if all(pair) and pair[0] != pair[1] else 'ambiguous'}
                self.events.append(event)
                self.open[key] = event
                fresh.append(event)
            else:
                event['observations'] += pts > event['last_seen_ms']
                event['last_seen_ms'] = pts
        for key in list(self.open):
            if key not in present and pts-self.open[key]['last_seen_ms'] > 1200:
                del self.open[key]
        self.previous_pts = pts
        return fresh


def select_life(rib, video, correction=None):
    if correction:
        return {'value': correction['value'], 'source': 'user_reviewed_video', 'correction_id': correction['id'], 'reason': correction['reason']}
    if video['value'] in ('alive', 'dead'):
        return deepcopy(video)
    result = deepcopy(rib)
    if result['value'] in ('alive', 'dead') and not result.get('reason'):
        result['reason'] = 'rib_consistent_over_alignment_window'
    return result


class RibResources:
    """Query state-change fields over the full uncertainty interval, not nearest t."""
    FIELDS = {'health': 'health', 'armor': 'armor', 'credits': 'money', 'ability_charges': 'abilities'}

    def __init__(self, rnd):
        self.rows = {}
        for pid, states in rnd.get('playerStates', {}).items():
            for field, original in self.FIELDS.items():
                samples = sorted(((s['t']-rnd['freezetimeEndT'], s[original]) for s in states if original in s), key=lambda x: x[0])
                self.rows[pid, field] = ([t for t, _ in samples], [v for _, v in samples])

    def at(self, pid, window):
        result = {}
        for field in self.FIELDS:
            times, values = self.rows.get((pid, field), ([], []))
            value, reason = None, 'unmapped_video_time'
            if window:
                start, end = bisect_right(times, window['start_ms'])-1, bisect_right(times, window['end_ms'])
                reason = 'missing_rib_field'
                if start >= 0:
                    value = values[start]
                    if any(v != value for v in values[start+1:end]):
                        value, reason = None, 'resource_transition_in_alignment_window'
                    else:
                        reason = None if value is not None else reason
            result[field] = {'value': deepcopy(value), 'source': 'rib', 'reason': reason, 'time_window': window}
        return result
