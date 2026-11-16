"""Reconstruction sidecars; deliberately separate from the observation contract.

Positions are plot_percent. video_ms is a source presentation timestamp, never
an action clock. A hypothesis can survive an invalid view without becoming an
observation, and unknown life can carry a conditional-alive position.
"""
from __future__ import annotations

from typing import Any, Annotated, Literal

from pydantic import Field, model_validator

from .schema import Finite, Point, StrictModel

UID = Annotated[str, Field(min_length=1, max_length=240)]
PositionSource = Literal['observed', 'tracked', 'interpolated', 'group_shared', 'prior_only']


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
        if self.position_source == 'group_shared' and not (self.group_id and self.shared_observation_id):
            raise ValueError('Shared position needs group_id and shared_observation_id')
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


class ReconstructionBundle(StrictModel):
    schema_version: Literal['trajectory-reconstruction-1', 'trajectory-reconstruction-2'] = 'trajectory-reconstruction-1'
    mode: Literal['video_only', 'rib_assisted'] = 'video_only'
    run_id: UID
    map_uid: UID
    asset_id: UID
    coordinate_space: Literal['plot_percent'] = 'plot_percent'
    roster: list[ReconstructionPlayer] = Field(min_length=10, max_length=10)
    frames: list[ReconstructionFrame] = Field(default_factory=list)
    observations: list[dict[str, Any]] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    revision: int = Field(default=1, ge=1)

    @model_validator(mode='after')
    def coherent(self):
        roster = {p.player_uid for p in self.roster}
        if len(roster) != 10:
            raise ValueError('Roster requires ten unique stable player UIDs')
        if len({f.frame_id for f in self.frames}) != len(self.frames):
            raise ValueError('Duplicate frame_id')
        last = -1.0
        for frame in self.frames:
            if frame.video_ms <= last:
                raise ValueError('Frames must have strictly increasing source video PTS')
            last = frame.video_ms
            if {p.player_uid for p in frame.players} != roster:
                raise ValueError('Frame players must match stable roster')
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
