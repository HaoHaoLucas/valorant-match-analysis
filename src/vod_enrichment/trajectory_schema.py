"""Versioned trajectory contracts. No replay imports or implicit telemetry lookup."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from .alignment import Segment
from .schema import Evidence, Finite, Point, StrictModel

UID = Annotated[str, Field(min_length=1, max_length=180)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
ENDPOINT_TOLERANCE_MS = 1e-6


def beyond_tolerance(delta):
    """True when a gap or overlap is larger than the 1e-6 ms endpoint allowance."""
    return delta > ENDPOINT_TOLERANCE_MS + 1e-9
TIME_KINDS = ('live', 'pause', 'replay', 'missing')
INTERRUPTING_KINDS = ('pause', 'replay', 'missing')
FORMAL_SCHEMAS = frozenset({'trajectory-input-3', 'trajectory-2', 'trajectory-stage0-5'})


def formal_verdict_allowed(schema_version: str) -> bool:
    """Legacy inputs stay readable but only current formal schemas can receive a verdict."""
    return schema_version in FORMAL_SCHEMAS


class ClockSpan(StrictModel):
    video_start_ms: Finite = Field(ge=0)
    video_end_ms: Finite = Field(gt=0)
    kind: Literal['live', 'pause', 'replay', 'missing']
    action_start_ms: Finite | None = None
    action_end_ms: Finite | None = None
    error_ms: Finite | None = Field(default=None, ge=0)
    clock_fit_error_ms: Finite | None = Field(default=None, ge=0)
    latency_uncertainty_ms: Finite | None = Field(default=None, ge=0)
    source: Literal['manual_video', 'automatic_video', 'rib_assisted']

    @model_validator(mode='after')
    def coherent(self):
        if self.video_end_ms <= self.video_start_ms:
            raise ValueError('Clock span must have positive duration')
        if (self.action_start_ms is None) != (self.action_end_ms is None):
            raise ValueError('Action endpoints must both be known or unknown')
        if self.action_start_ms is not None and self.action_end_ms <= self.action_start_ms:
            raise ValueError('Action time must move forwards')
        components = [v for v in (self.clock_fit_error_ms, self.latency_uncertainty_ms) if v is not None]
        if self.error_ms is not None and sum(components) > self.error_ms + 1e-6:
            raise ValueError('Known error components exceed total error')
        return self

    def action_time(self, video_ms: float) -> float | None:
        if self.kind != 'live' or self.action_start_ms is None or not self.video_start_ms <= video_ms < self.video_end_ms:
            return None
        if self.error_ms is not None:
            values = self.model_dump(exclude={'source'})
            return Segment(**values).action_time(video_ms)
        ratio = (video_ms - self.video_start_ms) / (self.video_end_ms - self.video_start_ms)
        return self.action_start_ms + ratio * (self.action_end_ms - self.action_start_ms)


class IntervalRecord(StrictModel):
    """Layout invalidity or registration loss. These overlay video time; they do not fill it."""
    start_video_ms: Finite = Field(ge=0)
    end_video_ms: Finite | None = Field(default=None, ge=0)
    end_unknown: bool = False
    reason: Literal['invalid_view', 'registration_interruption']
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode='after')
    def coherent(self):
        if self.end_video_ms is None:
            if not self.end_unknown:
                raise ValueError('Open-ended interval must keep end_unknown')
        elif self.end_unknown:
            raise ValueError('Closed interval cannot be end-unknown')
        elif self.end_video_ms <= self.start_video_ms:
            raise ValueError('Interval must be positive')
        return self


class LocalPlayer(StrictModel):
    player_uid: UID
    team_uid: UID
    name: str | None = None
    agent: str | None = None


class RosterPrefill(StrictModel):
    """Labels copied for a human glance. Not verification, and not a life or position record."""
    source: Literal['vlr']
    status: Literal['awaiting_video_glance', 'video_glance_recorded']
    vlr_url: str = Field(min_length=1)
    snapshot_sha256: str | None = None
    map_name: str | None = None
    teams: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    note: str = Field(min_length=1)


class RosterConfirmation(StrictModel):
    """A human conversation statement, kept separate from video-frame evidence."""
    source: Literal['user_message_in_current_conversation']
    reviewer_type: Literal['human']
    statement: str = Field(min_length=1)
    recorded_on_local_date: str = Field(pattern=r'^\d{4}-\d{2}-\d{2}$')
    timezone: str = Field(min_length=1)
    applies_to: list[UID] = Field(min_length=1)
    source_review_path: str = Field(min_length=1)
    source_review_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    confirmation_path: str = Field(min_length=1)
    confirmation_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    status: Literal['human_roster_confirmation_received']
    video_frame_evidence_added: Literal[False]
    note: str = Field(min_length=1)


class LifeChange(StrictModel):
    video_ms: Finite = Field(ge=0)
    player_uid: UID
    life_state: Literal['alive', 'dead', 'unknown']
    life_segment_id: UID | None = None
    evidence: list[Evidence] = Field(min_length=1)


class VideoRound(StrictModel):
    round_uid: UID
    round_num: int = Field(ge=1)
    video_start_ms: Finite | None = None
    video_end_ms: Finite | None = None
    spans: list[ClockSpan] = Field(min_length=1)
    life_changes: list[LifeChange] = Field(default_factory=list)
    ledger: list['LedgerSpan'] = Field(default_factory=list)
    invalid_views: list[IntervalRecord] = Field(default_factory=list)
    registration_interruptions: list[IntervalRecord] = Field(default_factory=list)
    note: str | None = None
    verified: bool = False
    reviewer: str | None = None
    reviewer_type: Literal['human', 'assistant_visual_review'] | None = None
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode='after')
    def coherent(self):
        if any(beyond_tolerance(a.video_start_ms - b.video_start_ms) or beyond_tolerance(a.video_end_ms - b.video_start_ms)
               for a, b in zip(self.spans, self.spans[1:])):
            raise ValueError('Clock spans overlap or are unsorted')
        live = [s for s in self.spans if s.kind == 'live' and s.action_start_ms is not None]
        if any(a.action_end_ms > b.action_start_ms for a, b in zip(live, live[1:])):
            raise ValueError('Mapped live action spans overlap')
        if self.video_start_ms is not None and self.video_end_ms is not None and self.video_end_ms <= self.video_start_ms:
            raise ValueError('Round window must be positive')
        if self.verified and (not self.reviewer or self.reviewer_type != 'human' or not self.evidence):
            raise ValueError('Verified round needs human video evidence')
        window_start = self.video_start_ms if self.video_start_ms is not None else self.spans[0].video_start_ms
        window_end = self.video_end_ms if self.video_end_ms is not None else self.spans[-1].video_end_ms
        last, known_life = {}, {}
        for change in self.life_changes:
            if not any(s.video_start_ms <= change.video_ms < s.video_end_ms for s in self.spans):
                raise ValueError('Life evidence outside round')
            previous = last.get(change.player_uid)
            if previous and change.video_ms <= previous.video_ms:
                raise ValueError('Life changes must be strictly ordered per player')
            if change.life_state == 'alive' and not change.life_segment_id:
                raise ValueError('Alive state needs life segment')
            known = known_life.get(change.player_uid)
            if known and known[0] == 'dead' and change.life_state == 'alive' and change.life_segment_id == known[1]:
                raise ValueError('Resurrection must start a new life segment')
            last[change.player_uid] = change
            if change.life_state != 'unknown':
                known_life[change.player_uid] = (change.life_state, change.life_segment_id or (known[1] if known else None))
        for rec in self.invalid_views:
            if rec.reason != 'invalid_view':
                raise ValueError('Invalid-view record has the wrong reason')
        for rec in self.registration_interruptions:
            if rec.reason != 'registration_interruption':
                raise ValueError('Registration record has the wrong reason')
        for interval in [*self.ledger, *self.invalid_views, *self.registration_interruptions]:
            if beyond_tolerance(window_start - interval.start_video_ms) or (
                    interval.end_video_ms is not None and beyond_tolerance(interval.end_video_ms - window_end)):
                raise ValueError('Ledger interval outside round')
        return self


class VideoInput(StrictModel):
    schema_version: Literal['trajectory-input-1', 'trajectory-input-2', 'trajectory-input-3'] = 'trajectory-input-1'
    mode: Literal['video_only'] = 'video_only'
    input_profile: Literal['manual_video', 'automatic_video'] = 'manual_video'
    asset_id: UID
    map_uid: UID
    map_name: str | None = None
    roster: list[LocalPlayer] = Field(default_factory=list)
    roster_verified: bool = False
    roster_evidence: list[Evidence] = Field(default_factory=list)
    roster_reviewer: str | None = None
    roster_prefill: RosterPrefill | None = None
    roster_confirmation: RosterConfirmation | None = None
    rounds: list[VideoRound] = Field(min_length=1)

    @model_validator(mode='after')
    def isolated(self):
        ids = [p.player_uid for p in self.roster]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate local player')
        if len({r.round_uid for r in self.rounds}) != len(self.rounds):
            raise ValueError('Duplicate round UID')
        ranges = [(r.spans[0].video_start_ms, r.spans[-1].video_end_ms) for r in self.rounds]
        if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
            raise ValueError('Round video ranges overlap or reverse')
        if self.roster_prefill is not None:
            if 'VLR' not in self.roster_prefill.note:
                raise ValueError('Roster prefill provenance must name VLR')
            if self.roster_verified and self.roster_prefill.status != 'video_glance_recorded':
                raise ValueError('VLR prefill does not count as roster verification')
            if self.roster_prefill.status == 'video_glance_recorded' and not self.roster_verified:
                raise ValueError('Recorded video glance requires the human roster check')
        if self.roster_verified:
            counts = [sum(p.team_uid == t for p in self.roster) for t in {p.team_uid for p in self.roster}]
            if sorted(counts) != [5, 5] or not self.roster_reviewer or not self.roster_evidence or not self.map_name or any(not p.name or not p.agent for p in self.roster):
                raise ValueError('Verified roster needs ten named players, two teams and video evidence')
        if self.roster_confirmation is not None:
            if self.schema_version != 'trajectory-input-3':
                raise ValueError('Conversation roster confirmation requires trajectory-input-3')
            if self.roster_verified or self.roster_evidence or self.roster_reviewer:
                raise ValueError('Conversation confirmation must preserve original frame-evidence flags')
            counts = [sum(p.team_uid == t for p in self.roster) for t in {p.team_uid for p in self.roster}]
            if sorted(counts) != [5, 5] or not self.map_name or any(not p.name or not p.agent for p in self.roster):
                raise ValueError('Confirmed conversation roster needs ten named players and two teams')
        for rnd in self.rounds:
            if any(s.source == 'rib_assisted' for s in rnd.spans):
                raise ValueError('video_only cannot use RIB clock')
            if any(c.player_uid not in ids for c in rnd.life_changes):
                raise ValueError('Life change has unknown player')
            evidence = rnd.evidence + [e for c in rnd.life_changes for e in c.evidence] + [e for span in rnd.ledger for e in span.evidence]
            if any(e.asset_id != self.asset_id for e in evidence):
                raise ValueError('Evidence belongs to another asset')
        if any(e.asset_id != self.asset_id for e in self.roster_evidence):
            raise ValueError('Roster evidence belongs to another asset')
        if self.schema_version in ('trajectory-input-2', 'trajectory-input-3'):
            for rnd in self.rounds:
                if rnd.video_start_ms is None or rnd.video_end_ms is None:
                    raise ValueError('Versioned input round needs an explicit video window')
                if rnd.video_end_ms <= rnd.video_start_ms:
                    raise ValueError('Round window must be positive')
        return self

    def require_ready(self):
        if not (self.roster_verified or self.roster_confirmation is not None) or not all(r.verified for r in self.rounds):
            raise ValueError('Video input still awaits human verification')
        for rnd in self.rounds:
            assert_time_ready(rnd)
        return self


class Detection(StrictModel):
    detection_id: UID
    center_px: tuple[Finite, Finite]
    center_plot: Point | None = None
    detector_score: Finite | None = None
    center_conf: Probability | None = None
    calibration_version: str | None = None

    @model_validator(mode='after')
    def calibrated(self):
        if self.center_conf is not None and not self.calibration_version:
            raise ValueError('Probability needs calibration provenance')
        return self


class RawObservation(StrictModel):
    schema_version: Literal['trajectory-observation-1'] = 'trajectory-observation-1'
    obs_id: UID
    asset_id: UID
    round_uid: UID
    video_ms: Finite = Field(ge=0)
    roi_px: tuple[int, int, int, int]
    view_valid: bool
    registration_version: str | None = None
    detections: list[Detection] = Field(default_factory=list)

    @model_validator(mode='after')
    def coherent(self):
        x, y, w, h = self.roi_px
        if min(x, y) < 0 or min(w, h) <= 0:
            raise ValueError('Invalid native ROI')
        if len({d.detection_id for d in self.detections}) != len(self.detections):
            raise ValueError('Duplicate detection ID')
        for d in self.detections:
            if not (0 <= d.center_px[0] <= w and 0 <= d.center_px[1] <= h):
                raise ValueError('Center outside native ROI')
            if d.center_plot is not None and (not self.view_valid or not self.registration_version):
                raise ValueError('Map coordinates need valid registration')
        return self


class PlayerState(StrictModel):
    player_uid: UID
    life_state: Literal['alive', 'dead', 'unknown']
    life_segment_id: UID | None = None
    identity_status: Literal['assigned', 'ambiguous', 'unassigned']
    obs_status: Literal['observed', 'predicted', 'unknown'] | None
    position: Point | None = None
    unknown_reason: str | None = None
    detection_ids: list[str] = Field(default_factory=list)
    anchor_state_ids: list[str] = Field(default_factory=list)
    rule_version: str | None = None
    identity_conf: Probability | None = None
    calibration_version: str | None = None

    @model_validator(mode='after')
    def coherent(self):
        if self.identity_conf is not None and not self.calibration_version:
            raise ValueError('Uncalibrated identity probability')
        if self.life_state == 'dead':
            if self.obs_status is not None or self.position is not None or self.detection_ids or self.anchor_state_ids:
                raise ValueError('Dead player cannot carry positional observations')
        elif self.obs_status is None:
            raise ValueError('Non-dead player needs observation status')
        if self.obs_status in ('observed', 'predicted'):
            if self.position is None or self.identity_status != 'assigned' or self.life_state != 'alive' or not self.life_segment_id:
                raise ValueError('Position needs assigned, alive identity and life segment')
            if self.unknown_reason is not None:
                raise ValueError('Known position cannot carry unknown reason')
        if self.obs_status == 'observed' and not self.detection_ids:
            raise ValueError('Observed position needs detections')
        if self.obs_status == 'predicted' and (not self.anchor_state_ids or not self.rule_version):
            raise ValueError('Predicted position needs real anchors and rule')
        if self.obs_status == 'unknown' and (self.position is not None or not self.unknown_reason):
            raise ValueError('Unknown position must be empty with reason')
        return self


class StateFrame(StrictModel):
    state_id: UID
    round_uid: UID
    video_ms: Finite = Field(ge=0)
    action_ms: Finite | None = None
    mode: Literal['video_only', 'rib_assisted']
    view_valid: bool
    players: list[PlayerState] = Field(min_length=10, max_length=10)

    @model_validator(mode='after')
    def coherent(self):
        if len({p.player_uid for p in self.players}) != 10:
            raise ValueError('Ten unique stable players required')
        if not self.view_valid and any(p.position is not None for p in self.players):
            raise ValueError('Invalid layout cannot publish positions')
        return self


class LedgerSpan(StrictModel):
    start_video_ms: Finite = Field(ge=0)
    end_video_ms: Finite | None = Field(default=None, ge=0)
    reason: Literal['pause', 'replay', 'missing_video', 'invalid_view', 'unmapped_time']
    action_duration_ms: Finite | None = Field(default=None, ge=0)
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode='after')
    def coherent(self):
        if self.end_video_ms is not None and self.end_video_ms <= self.start_video_ms:
            raise ValueError('Ledger interval must be positive')
        return self


class TrajectoryEvent(StrictModel):
    event_id: UID
    kind: Literal['gap_start', 'gap_end', 'identity_switch_suspect', 'view_invalid_start', 'view_invalid_end', 'registration_reset', 'life_state_change']
    video_start_ms: Finite = Field(ge=0)
    video_end_ms: Finite = Field(ge=0)
    evidence: list[Evidence] = Field(min_length=1)

    @model_validator(mode='after')
    def coherent(self):
        if self.video_end_ms < self.video_start_ms:
            raise ValueError('Reversed event boundary window')
        return self


class RoundContext(StrictModel):
    """Prediction context for one round of one video. Another asset's PTS is not part of this record."""
    round_uid: UID
    asset_id: UID
    video_start_ms: Finite = Field(ge=0)
    video_end_ms: Finite = Field(gt=0)
    spans: list[ClockSpan] = Field(min_length=1)
    invalid_views: list[IntervalRecord] = Field(default_factory=list)
    registration_interruptions: list[IntervalRecord] = Field(default_factory=list)

    @model_validator(mode='after')
    def coherent(self):
        if self.video_end_ms <= self.video_start_ms:
            raise ValueError('Round window must be positive')
        for rec in self.invalid_views:
            if rec.reason != 'invalid_view':
                raise ValueError('Invalid-view record has the wrong reason')
        for rec in self.registration_interruptions:
            if rec.reason != 'registration_interruption':
                raise ValueError('Registration record has the wrong reason')
        return self


class TrajectoryBundle(StrictModel):
    schema_version: Literal['trajectory-1', 'trajectory-2'] = 'trajectory-1'
    mode: Literal['video_only', 'rib_assisted']
    roster: list[LocalPlayer] = Field(default_factory=list)
    route_hud: list[dict] = Field(default_factory=list)
    observations: list[RawObservation] = Field(default_factory=list)
    states: list[StateFrame] = Field(default_factory=list)
    events: list[TrajectoryEvent] = Field(default_factory=list)
    ledger: list[LedgerSpan] = Field(default_factory=list)
    rounds: dict[str, RoundContext] = Field(default_factory=dict)

    @model_validator(mode='after')
    def coherent(self):
        obs_keys = [(o.asset_id, o.video_ms) for o in self.observations]
        if len(obs_keys) != len(set(obs_keys)) or len({o.obs_id for o in self.observations}) != len(self.observations):
            raise ValueError('Duplicate observation ID or PTS')
        detections, last_observed = {}, {}
        for obs in self.observations:
            if obs.video_ms <= last_observed.get(obs.asset_id, -1):
                raise ValueError('Observation PTS must be strictly increasing per asset')
            last_observed[obs.asset_id] = obs.video_ms
            for d in obs.detections:
                if d.detection_id in detections:
                    raise ValueError('Duplicate global detection ID')
                detections[d.detection_id] = obs
        states = {s.state_id: s for s in self.states}
        if len(states) != len(self.states):
            raise ValueError('Duplicate state ID')
        for key, ctx in self.rounds.items():
            if key != ctx.round_uid:
                raise ValueError('Round context index must match round_uid')
        last_time, roster, lives = {}, {}, {}
        for state in self.states:
            if state.mode != self.mode or state.video_ms <= last_time.get(state.round_uid, -1):
                raise ValueError('Mode mismatch or duplicate/reversed state PTS')
            last_time[state.round_uid] = state.video_ms
            ids = {p.player_uid for p in state.players}
            if state.round_uid in roster and roster[state.round_uid] != ids:
                raise ValueError('Stable roster changed inside round')
            roster[state.round_uid] = ids
            used_detections = set()
            for p in state.players:
                key = (state.round_uid, p.player_uid)
                prev = lives.get(key)
                if prev and prev[0] == 'dead' and p.life_state == 'alive' and prev[1] == p.life_segment_id:
                    raise ValueError('Resurrection reused life segment')
                # Unknown frames do not erase the last known life boundary.
                if p.life_state != 'unknown':
                    lives[key] = (p.life_state, p.life_segment_id if p.life_segment_id else (prev[1] if prev else None))
                for did in p.detection_ids:
                    obs = detections.get(did)
                    if obs is None or obs.round_uid != state.round_uid or obs.video_ms != state.video_ms:
                        raise ValueError('Detection evidence is absent or belongs to another time/round')
                    if did in used_detections:
                        raise ValueError('One detection cannot be assigned to two players')
                    used_detections.add(did)
                    if not obs.view_valid or next(d for d in obs.detections if d.detection_id == did).center_plot is None:
                        raise ValueError('Observed player requires registered map detection')
                if self.schema_version == 'trajectory-2' and p.obs_status == 'predicted':
                    ctx = self.rounds.get(state.round_uid)
                    if ctx is None or not ctx.asset_id or not ctx.spans:
                        raise ValueError('Missing round context')
                for anchor_id in p.anchor_state_ids:
                    anchor = states.get(anchor_id)
                    target = next((x for x in anchor.players if x.player_uid == p.player_uid), None) if anchor else None
                    if not anchor or anchor.round_uid != state.round_uid or not target or target.obs_status != 'observed' or target.life_segment_id != p.life_segment_id:
                        raise ValueError('Anchor must be a real observation in the same life segment')
                    if self.schema_version == 'trajectory-2' and p.obs_status == 'predicted':
                        ctx = self.rounds[state.round_uid]
                        if prediction_crosses_interruption(ctx, anchor.video_ms, state.video_ms):
                            raise ValueError('Prediction crosses pause, replay, missing video, invalid view, or registration interruption')
                        for did in target.detection_ids:
                            obs = detections.get(did)
                            if obs is None or obs.asset_id != ctx.asset_id or obs.round_uid != ctx.round_uid:
                                raise ValueError('Anchor must be a real observation from the same video')
        return self


VideoRound.model_rebuild()
VideoInput.model_rebuild()


def _window(rnd):
    start, end = rnd.video_start_ms, rnd.video_end_ms
    if start is None or end is None:
        start = rnd.spans[0].video_start_ms
        end = rnd.spans[-1].video_end_ms
    return float(start), float(end)


def merged_duration(pieces):
    if not pieces:
        return 0.0
    ordered = sorted(pieces)
    merged = [list(ordered[0])]
    for lo, hi in ordered[1:]:
        if lo <= merged[-1][1] + ENDPOINT_TOLERANCE_MS:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return sum(hi - lo for lo, hi in merged)


def _overlay_union(records, start, end):
    pieces = []
    end_unknown = False
    for rec in records:
        rec_end = rec.end_video_ms
        unknown = bool(getattr(rec, 'end_unknown', False) or rec_end is None)
        if rec_end is None:
            rec_end = end
            unknown = True
        if unknown:
            end_unknown = True
        lo, hi = max(rec.start_video_ms, start), min(rec_end, end)
        if hi > lo:
            pieces.append((lo, hi))
    return merged_duration(pieces), end_unknown


def classify_round_time(rnd):
    """Strict half-open partition of one round window.

    Notes do not change the denominator. Layout invalidity and registration
    interruptions are a separate union and are not added to video time.
    An unknown action clock is reported on its own and is not unclassified video.
    """
    start, end = _window(rnd)
    spans = list(rnd.spans)
    errors = []
    if not end > start:
        errors.append('round window must be positive')
    for left, right in zip(spans, spans[1:]):
        if beyond_tolerance(left.video_start_ms - right.video_start_ms):
            errors.append('unsorted')
        elif beyond_tolerance(left.video_end_ms - right.video_start_ms):
            errors.append('overlap')
    if spans and beyond_tolerance(start - spans[0].video_start_ms):
        errors.append('span outside round window')
    if spans and beyond_tolerance(spans[-1].video_end_ms - end):
        errors.append('span outside round window')
    unclassified = 0.0
    if not spans:
        unclassified = max(0.0, end - start)
        errors.append('hole')
    else:
        if beyond_tolerance(spans[0].video_start_ms - start):
            unclassified += spans[0].video_start_ms - start
            errors.append('shortened start')
        for left, right in zip(spans, spans[1:]):
            gap = right.video_start_ms - left.video_end_ms
            if beyond_tolerance(gap):
                unclassified += gap
                errors.append('hole')
        if beyond_tolerance(end - spans[-1].video_end_ms):
            unclassified += end - spans[-1].video_end_ms
            errors.append('shortened end')
    by_kind = {kind: 0.0 for kind in TIME_KINDS}
    unmapped = 0.0
    for span in spans:
        lo, hi = max(span.video_start_ms, start), min(span.video_end_ms, end)
        if hi <= lo:
            continue
        by_kind[span.kind] = by_kind.get(span.kind, 0.0) + (hi - lo)
        if span.kind == 'live' and span.action_start_ms is None:
            unmapped += hi - lo
    invalid_records = list(getattr(rnd, 'invalid_views', []) or [])
    registration_records = list(getattr(rnd, 'registration_interruptions', []) or [])
    for interval in getattr(rnd, 'ledger', []) or []:
        if interval.reason == 'invalid_view':
            invalid_records.append(interval)
        elif interval.reason == 'registration_interruption':
            registration_records.append(interval)
    invalid_ms, invalid_unknown = _overlay_union(invalid_records, start, end)
    registration_ms, registration_unknown = _overlay_union(registration_records, start, end)
    if not beyond_tolerance(unclassified):
        unclassified = 0.0
    return {'video_start_ms': start, 'video_end_ms': end, 'round_video_ms': end - start,
            'video_ms_by_kind': by_kind, 'unclassified_ms': unclassified,
            'layout_invalid_union_ms': invalid_ms, 'layout_invalid_end_unknown': invalid_unknown,
            'registration_interruption_union_ms': registration_ms,
            'registration_end_unknown': registration_unknown, 'unmapped_action_ms': unmapped,
            'errors': errors, 'ready': unclassified == 0.0 and not errors}


def assert_time_ready(rnd):
    status = classify_round_time(rnd)
    if not status['ready']:
        detail = ', '.join(status['errors']) or 'unclassified time'
        raise ValueError(f'Round time partition incomplete: {detail}; unclassified_ms={status["unclassified_ms"]}')
    return status


def open_interval_hits(lo, hi, start, end):
    """True when open (lo, hi) intersects half-open [start, end)."""
    if not hi > lo + ENDPOINT_TOLERANCE_MS:
        return False
    return start < hi - ENDPOINT_TOLERANCE_MS and end > lo + ENDPOINT_TOLERANCE_MS


def prediction_crosses_interruption(context, anchor_ms, target_ms):
    """Past and future anchors use the same open interval. Unknown action time is not an interruption."""
    lo, hi = (anchor_ms, target_ms) if anchor_ms <= target_ms else (target_ms, anchor_ms)
    for span in context.spans:
        if span.kind in INTERRUPTING_KINDS and open_interval_hits(lo, hi, span.video_start_ms, span.video_end_ms):
            return span.kind
    for rec in [*context.invalid_views, *context.registration_interruptions]:
        rec_end = context.video_end_ms if rec.end_video_ms is None else rec.end_video_ms
        if open_interval_hits(lo, hi, rec.start_video_ms, rec_end):
            return rec.reason
    return None


def migrate_video_input(value: VideoInput) -> dict:
    """Copy an archived input forward. Holes stay incomplete; no missing span is invented."""
    data = value.model_dump()
    data['schema_version'] = 'trajectory-input-3'
    for rnd in data['rounds']:
        rnd['video_start_ms'] = rnd['spans'][0]['video_start_ms'] if rnd.get('video_start_ms') is None else rnd['video_start_ms']
        rnd['video_end_ms'] = rnd['spans'][-1]['video_end_ms'] if rnd.get('video_end_ms') is None else rnd['video_end_ms']
        rnd.setdefault('invalid_views', [])
        rnd.setdefault('registration_interruptions', [])
    draft = VideoInput.model_validate(data)
    for rnd, raw in zip(draft.rounds, data['rounds']):
        if not classify_round_time(rnd)['ready']:
            raw['verified'] = False
    return data


def load_video_input(path, *, require_ready=True):
    """The pure-video entry point only reads this explicit, provenance-checked input."""
    value = VideoInput.model_validate_json(path.read_text(encoding='utf-8'))
    return value.require_ready() if require_ready else value
