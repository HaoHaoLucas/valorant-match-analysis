"""Reconstruction sidecars; deliberately separate from the observation contract.

Positions are plot_percent. video_ms is a source presentation timestamp, never
an action clock. A hypothesis can survive an invalid view without becoming an
observation, and unknown life can carry a conditional-alive position.
"""
from __future__ import annotations

import math
from typing import Any, Annotated, Literal

from pydantic import Field, model_validator

from .schema import Finite, Point, StrictModel

UID = Annotated[str, Field(min_length=1, max_length=240)]
PositionSource = Literal['observed', 'tracked', 'interpolated', 'extrapolated', 'group_shared', 'prior_only']


class ReconstructionPlayer(StrictModel):
    player_uid: UID
    team_uid: UID | None = None
    name: str | None = None
    agent: str | None = None


class UncertaintyRegion(StrictModel):
    """A union of polygons; disconnected plausible locations stay disconnected.

    radius_percent is a display radius, not a calibrated probability. Confidence
    is optional and needs explicit calibration provenance.
    """
    regions: list[list[Point]] = Field(default_factory=list)
    radius_percent: Finite | None = Field(default=None, ge=0, le=100)
    basis: str | None = None
    confidence: Finite | None = Field(default=None, ge=0, le=1)
    calibration_id: UID | None = None

    @model_validator(mode='after')
    def coherent(self):
        if any(len(poly) < 3 for poly in self.regions):
            raise ValueError('Uncertainty polygons require at least three vertices')
        if not self.regions and self.radius_percent is None:
            raise ValueError('Uncertainty needs regions or a radius')
        if self.confidence is not None and not self.calibration_id:
            raise ValueError('Confidence needs calibration_id')
        return self


class LastKnownPosition(StrictModel):
    video_ms: Finite = Field(ge=0)
    position: Point
    position_source: PositionSource | None = None
    life_segment_id: UID | None = None
    observation_ids: list[UID] = Field(default_factory=list)


class ReconstructedPlayerState(StrictModel):
    player_uid: UID
    life_state: Literal['alive', 'dead', 'unknown'] = 'unknown'
    life_segment_id: UID | None = None
    identity_status: Literal['assigned', 'ambiguous', 'unassigned'] = 'assigned'
    identity_candidates: list[UID] = Field(default_factory=list)
    position: Point | None = None
    position_source: PositionSource | None = None
    conditional_alive: bool = False
    observation_ids: list[UID] = Field(default_factory=list)
    shared_observation_id: UID | None = None
    group_id: UID | None = None
    group_evidence_ids: list[UID] = Field(default_factory=list)
    last_known: LastKnownPosition | None = None
    uncertainty: UncertaintyRegion | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    revision: int = Field(default=1, ge=1)

    @model_validator(mode='after')
    def coherent(self):
        if (self.position is None) != (self.position_source is None):
            raise ValueError('Position and position_source must both be present or absent')
        if self.life_state == 'dead' and (self.position is not None or self.conditional_alive):
            raise ValueError('Dead player has no current position; use last_known')
        if self.conditional_alive and (self.life_state != 'unknown' or self.position is None):
            raise ValueError('Conditional alive requires unknown life and a position')
        if self.life_state == 'unknown' and self.position is not None and not self.conditional_alive:
            raise ValueError('Unknown-life position must be conditional alive')
        if self.position_source == 'observed' and not self.observation_ids:
            raise ValueError('Observed position needs observation_ids')
        if self.position_source == 'group_shared' and not (self.group_id and (self.shared_observation_id or self.group_evidence_ids)):
            raise ValueError('Shared position needs group_id and shared_observation_id or group evidence')
        if self.position_source not in (None, 'observed') and self.uncertainty is None:
            raise ValueError('Estimated position needs explicit uncertainty')
        return self


class ReconstructionFrame(StrictModel):
    frame_id: UID
    round_uid: UID
    video_ms: Finite = Field(ge=0)
    action_ms: Finite | None = None
    view_valid: bool | None = True
    validity: dict[str, Any] = Field(default_factory=dict)
    players: list[ReconstructedPlayerState] = Field(min_length=10, max_length=10)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode='after')
    def coherent(self):
        if len({p.player_uid for p in self.players}) != 10:
            raise ValueError('Frame requires ten unique stable player UIDs')
        if not self.view_valid and any(p.position_source == 'observed' for p in self.players):
            raise ValueError('Invalid view cannot create observed positions')
        for p in self.players:
            if p.last_known and p.last_known.video_ms > self.video_ms:
                raise ValueError('last_known cannot come from the future')
        return self


class ReconstructionGroup(StrictModel):
    """A sustained hypothesis; candidate membership never asserts identity."""
    group_id: UID
    round_uid: UID
    start_video_ms: Finite = Field(ge=0)
    end_video_ms: Finite = Field(ge=0)
    member_uids: list[UID] = Field(default_factory=list)
    candidate_member_uids: list[UID] = Field(default_factory=list)
    evidence_ids: list[UID] = Field(min_length=1)
    membership_hypotheses: list[list[UID]] = Field(default_factory=list)
    position: Point | None = None
    uncertainty: UncertaintyRegion | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode='after')
    def coherent(self):
        if self.end_video_ms < self.start_video_ms:
            raise ValueError('Group interval must be temporally ordered')
        definite, candidates = set(self.member_uids), set(self.candidate_member_uids)
        if not (definite or candidates):
            raise ValueError('Group requires definite or candidate members')
        if len(definite) != len(self.member_uids) or len(candidates) != len(self.candidate_member_uids):
            raise ValueError('Duplicate group member')
        if any(not h or len(set(h)) != len(h) for h in self.membership_hypotheses):
            raise ValueError('Membership hypotheses require nonempty unique member sets')
        if definite & candidates:
            raise ValueError('Candidate group members must be distinct from definite members')
        if self.position is not None and self.uncertainty is None:
            raise ValueError('Group estimate needs explicit uncertainty')
        return self


class ReconstructionRevision(StrictModel):
    revision_id: UID
    player_uid: UID
    frame_id: UID
    before_source: PositionSource | None = None
    after_source: PositionSource | None = None
    reason: str = Field(min_length=1)
    evidence_ids: list[UID] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)


class ReconstructionBundle(StrictModel):
    schema_version: Literal['trajectory-reconstruction-1', 'trajectory-reconstruction-2', 'trajectory-reconstruction-3'] = 'trajectory-reconstruction-1'
    mode: Literal['video_only', 'rib_assisted'] = 'video_only'
    run_id: UID
    map_uid: UID
    asset_id: UID
    coordinate_space: Literal['plot_percent'] = 'plot_percent'
    roster: list[ReconstructionPlayer] = Field(min_length=10, max_length=10)
    frames: list[ReconstructionFrame] = Field(default_factory=list)
    observations: list[dict[str, Any]] = Field(default_factory=list)
    route_hud: list[dict[str, Any]] = Field(default_factory=list)
    groups: list[ReconstructionGroup] = Field(default_factory=list)
    revisions: list[ReconstructionRevision] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    revision: int = Field(default=1, ge=1)

    @model_validator(mode='after')
    def coherent(self):
        roster = {p.player_uid for p in self.roster}
        if len(roster) != 10:
            raise ValueError('Roster requires ten unique stable player UIDs')
        if len({f.frame_id for f in self.frames}) != len(self.frames):
            raise ValueError('Duplicate frame_id')
        v3 = self.schema_version == 'trajectory-reconstruction-3'
        if not v3 and (self.groups or self.revisions):
            raise ValueError('Groups and revisions require reconstruction v3')
        evidence = set()
        for observation in self.observations:
            if v3 and observation.get('evidence_id'):
                pts = observation.get('video_ms')
                if not (isinstance(observation.get('source'), str) and observation['source'].strip()
                        and isinstance(observation.get('round_uid'), str) and observation['round_uid']
                        and isinstance(pts, (int, float)) and not isinstance(pts, bool)
                        and math.isfinite(pts) and pts >= 0):
                    raise ValueError('Explicit evidence needs source, round_uid and finite video_ms')
            for key in ('obs_id', 'observation_id', 'evidence_id'):
                if observation.get(key):
                    evidence.add(observation[key])
            evidence.update(d['detection_id'] for d in observation.get('detections', []) if d.get('detection_id'))
        groups = {g.group_id: g for g in self.groups}
        if len(groups) != len(self.groups):
            raise ValueError('Duplicate group_id')
        round_bounds = {}
        for frame in self.frames:
            lo, hi = round_bounds.get(frame.round_uid, (frame.video_ms, frame.video_ms))
            round_bounds[frame.round_uid] = min(lo, frame.video_ms), max(hi, frame.video_ms)
        for group in self.groups:
            bounds = round_bounds.get(group.round_uid)
            if bounds is None or not bounds[0] <= group.start_video_ms <= group.end_video_ms <= bounds[1]:
                raise ValueError('Group interval must stay within published frames for its round')
            if not (set(group.member_uids) | set(group.candidate_member_uids) | {uid for h in group.membership_hypotheses for uid in h}) <= roster:
                raise ValueError('Group members must belong to stable roster')
            if any(not set(h) <= set(group.member_uids) | set(group.candidate_member_uids) for h in group.membership_hypotheses):
                raise ValueError('Membership hypotheses must use declared definite or candidate members')
            if not set(group.evidence_ids) <= evidence:
                raise ValueError('Group evidence must reference real observations or detections')
        frame_ids = {f.frame_id for f in self.frames}
        if len({r.revision_id for r in self.revisions}) != len(self.revisions):
            raise ValueError('Duplicate revision_id')
        for revision in self.revisions:
            if revision.player_uid not in roster or revision.frame_id not in frame_ids:
                raise ValueError('Revision must reference a roster player and published frame')
            if not set(revision.evidence_ids) <= evidence:
                raise ValueError('Revision evidence must reference real observations or detections')
        last = -1.0
        for frame in self.frames:
            if frame.video_ms <= last:
                raise ValueError('Frames must have strictly increasing source video PTS')
            last = frame.video_ms
            if {p.player_uid for p in frame.players} != roster:
                raise ValueError('Frame players must match stable roster')
            for player in frame.players:
                if not v3 and player.position_source == 'group_shared' and not player.shared_observation_id:
                    raise ValueError('Legacy shared position needs shared_observation_id')
                if not v3 and player.group_evidence_ids:
                    raise ValueError('Group evidence references require reconstruction v3')
                if v3 and (player.group_evidence_ids or player.position_source == 'group_shared'):
                    group = groups.get(player.group_id)
                    if group is None:
                        raise ValueError('Shared position must reference an existing group')
                    if frame.round_uid != group.round_uid or not group.start_video_ms <= frame.video_ms <= group.end_video_ms:
                        raise ValueError('Group reference must match round and temporal interval')
                    if player.player_uid not in group.member_uids and player.player_uid not in group.candidate_member_uids:
                        raise ValueError('Group reference requires definite or candidate membership')
                    if not set(player.group_evidence_ids) <= set(group.evidence_ids):
                        raise ValueError('Player group evidence must reference real group evidence')
                    if player.shared_observation_id and player.shared_observation_id not in evidence:
                        raise ValueError('Shared observation must reference real observations or detections')
                    if not player.shared_observation_id and not player.group_evidence_ids:
                        raise ValueError('Shared position requires real group evidence')
        return self


def validate_reconstruction(value: dict | ReconstructionBundle) -> dict:
    """Validate and return a JSON-compatible dictionary for CLI/solver consumers."""
    return ReconstructionBundle.model_validate(value).model_dump(mode='json')


def validate_complete_reconstruction(value: dict | ReconstructionBundle) -> dict:
    """Delivery gate: all non-dead player slots have explicit positions.

    This is a completeness gate only, never an accuracy/acceptance verdict.
    """
    data = validate_reconstruction(value)
    if not data['frames']:
        raise ValueError('Complete reconstruction needs published frames')
    for frame in data['frames']:
        for p in frame['players']:
            if p['life_state'] != 'dead' and p['position'] is None:
                raise ValueError('Incomplete non-dead player position')
    return data
