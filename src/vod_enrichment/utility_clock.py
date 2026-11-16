"""Versioned native-clock proposals and explicit exclusions without false precision."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path

from .alignment import Segment, segments_from
from .store import digest

VERSION = 'utility-clock-3'


def propose(config, rnd, root):
    path = root/'sources'/f"{config['map_id']}-native-clock.json"
    candidate = json.loads(path.read_text(encoding='utf-8')).get(str(rnd['round_num']), {}) if path.exists() else {}
    old = segments_from(rnd['segments'])
    nominal_shift = 0.0
    fit_error = None
    latency_uncertainty = 1500.0
    source = 'coarse_index'
    if (candidate.get('status') == 'candidate' and len(candidate.get('edges', [])) >= 2
            and candidate.get('tick_fit_spread_ms', 9999) <= 40
            and abs(candidate.get('shift_ms', 9999)) <= 2000):
        nominal_shift = float(candidate['anchor_video_ms'])-rnd['anchor_video_ms']
        # A stable in-video clock edge gives a useful mapping fit. It does not
        # remove the unknown delay between a RIB event and a broadcast HUD
        # animation, which is reported separately below.
        fit_error = max(float(candidate.get('tick_fit_spread_ms', 0)) / 2,
                        float(candidate.get('native_frame_ms', 16.7)) / 2,
                        20.0)
        latency_uncertainty = max(1000.0, float(candidate.get('latency_uncertainty_ms', 1000.0)))
        source = 'native_clock_candidate'
    total_error = max(1500.0, (fit_error or 0.0) + latency_uncertainty)
    new = [asdict(Segment(s.video_start_ms, s.video_end_ms, s.action_start_ms-nominal_shift,
                         s.action_end_ms-nominal_shift,
                         max(s.error_ms, total_error, (fit_error or s.clock_fit_error_ms or 0)+latency_uncertainty), s.kind,
                         clock_fit_error_ms=fit_error if fit_error is not None else s.clock_fit_error_ms,
                         latency_uncertainty_ms=latency_uncertainty,
                         alignment_source=source)) for s in old]
    # A human/independently verified calibration can override clock-only fits.
    # This is a separate sidecar so automatic config regeneration cannot erase it.
    verified = root/'alignment'/config['map_id']/f"r{rnd['round_num']:03d}.json"
    verified_record = json.loads(verified.read_text(encoding='utf-8')) if verified.exists() else None
    accepted = bool(verified_record and verified_record.get('status') == 'reviewed'
                    and len(verified_record.get('independent_anchors', [])) >= 2
                    and verified_record.get('source_asset_id') == config['video']['asset_id'])
    if accepted:
        # Kill HUD alone is not an independent low-latency anchor.
        anchors = verified_record['independent_anchors']
        accepted = all(a.get('kind') != 'kill_hud' and a.get('evidence') and a.get('error_ms') is not None for a in anchors)
    if accepted:
        new = [asdict(s) for s in segments_from(verified_record['segments'])]
        live = [s for s in new if s['kind'] == 'live']
        if not live:
            raise ValueError('Reviewed alignment requires a live segment')
        if min(s['error_ms'] for s in live) < max(a['error_ms'] for a in anchors):
            raise ValueError('Alignment error cannot be smaller than independent anchor error')
        source = 'independent_review'
        fit_error = min((s['clock_fit_error_ms'] for s in live if s.get('clock_fit_error_ms') is not None), default=None)
        # Omitted metadata is unknown, including reviewed legacy mappings.
        latency_values = [s.get('latency_uncertainty_ms') for s in live]
        latency_uncertainty = max(latency_values) if all(v is not None for v in latency_values) else None
    record = {'version': VERSION, 'segments': new,
              'status': 'independently_checked' if accepted else 'native_clock_candidate' if nominal_shift else 'coarse_index_only',
              'native_clock_fit': candidate, 'nominal_shift_ms': nominal_shift,
              'hud_latency_removed_ms': 0, 'raw_rib_times_modified': False,
              'clock_fit_error_ms': fit_error, 'latency_uncertainty_ms': latency_uncertainty,
              'alignment_source': source,
              'reason': 'Independent anchors checked' if accepted else
                        'Native clock fit is a nominal mapping only; RIB/broadcast latency remains within coarse uncertainty',
              'review_required': not accepted}
    record['alignment_version'] = digest(record)
    return record


def exclude_unreadable(record, samples, *, max_gap_ms=450):
    """Split on observed unreadable footage; do not bridge an inserted replay.

    Header mismatch is an exclusion, not evidence for a new timing offset. Live
    observations still carry the unresolved same-layout-replay limitation.
    """
    result = copy.deepcopy(record)
    spans = []
    for row in samples:
        if row.get('live') is not True:
            continue
        t = row['video_ms'];sid = row['source_segment']
        if spans and spans[-1][2] == sid and t-spans[-1][1] <= max_gap_ms:
            spans[-1][1] = t
        else:
            spans.append([t, t, sid])
    segments = []
    originals = segments_from(record['segments'])
    for a, b, sid in spans:
        s = originals[sid]
        b = min(b+200, s.video_end_ms)
        if b <= a:
            continue
        scale = (s.action_end_ms-s.action_start_ms)/(s.video_end_ms-s.video_start_ms)
        segments.append(asdict(Segment(a, b, s.action_start_ms+(a-s.video_start_ms)*scale,
                                       s.action_start_ms+(b-s.video_start_ms)*scale, s.error_ms,
                                       s.kind, s.clock_fit_error_ms,
                                       s.latency_uncertainty_ms, s.alignment_source)))
    result['segments'] = segments
    result['excluded_frames'] = sum(s.get('live') is not True for s in samples)
    result['replay_exclusion'] = 'Round/header discontinuities excluded; same-layout replay requires clock/independent review'
    result['alignment_version'] = digest(result)
    return result
