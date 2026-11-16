from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Finite = Annotated[float, Field(allow_inf_nan=False)]
Point = tuple[Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)], Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Evidence(StrictModel):
    asset_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,100}$")
    video_ms: Finite = Field(ge=0)
    frame_ms: Finite = Field(ge=0)
    crop: tuple[int, int, int, int] | None = None


class Quality(StrictModel):
    status: Literal["candidate", "confirmed", "unknown"] = "candidate"
    method: Literal["observed", "inferred", "manual"] = "observed"
    score: Finite = Field(ge=0, le=1, default=0)
    time_error_ms: Finite | None = Field(default=None, ge=0)
    spatial_error_percent: Finite | None = Field(default=None, ge=0)
    reason: str | None = None

    @model_validator(mode="after")
    def confirmed_bounds(self):
        if self.status == "confirmed":
            if self.method == "inferred" or self.time_error_ms is None or self.time_error_ms > 100:
                raise ValueError("Research confirmation requires observed/manual evidence and total time error <= 100 ms")
        return self


class Interval(StrictModel):
    start_ms: Finite
    end_ms: Finite

    @model_validator(mode="after")
    def ordered(self):
        if self.end_ms <= self.start_ms:
            raise ValueError("Interval must have positive duration")
        return self


class SourceActivitySpan(StrictModel):
    """Reviewed interior activity, explicitly not lifecycle start/end events."""
    video_start_ms: Finite = Field(ge=0)
    video_end_ms: Finite = Field(ge=0)
    action_start_ms: Finite
    action_end_ms: Finite
    alignment_error_ms: Finite = Field(ge=0)
    evidence: list[Evidence] = Field(min_length=2)
    reviewer: str = Field(min_length=1)
    reviewer_type: Literal["human", "assistant_visual_review"]
    reference_id: str = Field(min_length=1)
    note: str = Field(min_length=1)
    quality: Quality

    @model_validator(mode="after")
    def ordered_source(self):
        if self.video_end_ms <= self.video_start_ms or self.action_end_ms <= self.action_start_ms:
            raise ValueError("Source activity span must have positive duration")
        if len({e.asset_id for e in self.evidence}) != 1:
            raise ValueError("Source activity span must use one asset")
        if not all(any(e.frame_ms > 0 and abs(e.video_ms - t) <= e.frame_ms for e in self.evidence)
                   for t in (self.video_start_ms, self.video_end_ms)):
            raise ValueError("Source activity span needs native endpoint evidence")
        return self


class Ultimate(StrictModel):
    id: str = Field(min_length=1, max_length=150)
    player_id: str
    start_ms: Finite
    end_ms: Finite
    points: int | None = Field(default=None, ge=0, le=30, strict=True)
    required: int | None = Field(default=None, ge=1, le=30, strict=True)
    ready: bool | None = None
    active: bool | None = None
    use_window: Interval | None = None
    evidence: list[Evidence] = Field(min_length=1)
    quality: Quality

    @model_validator(mode="after")
    def coherent(self):
        if self.end_ms <= self.start_ms:
            raise ValueError("Ultimate observation must have positive duration")
        if self.points is not None and self.required is not None:
            if self.points > self.required:
                raise ValueError("Points exceed required")
            if self.ready is not None and self.ready != (self.points == self.required):
                raise ValueError("Ready state contradicts points")
        if self.quality.status == "confirmed" and all(v is None for v in (self.points, self.ready, self.active)):
            raise ValueError("Unknown state cannot be confirmed")
        return self


class Geometry(StrictModel):
    kind: Literal["circle", "polygon", "polyline"]
    center: Point | None = None
    radius: Finite | None = Field(default=None, gt=0, le=100)
    points: list[Point] = Field(default_factory=list, max_length=500)

    @model_validator(mode="after")
    def valid_shape(self):
        if self.kind == "circle":
            if self.center is None or self.radius is None or self.points:
                raise ValueError("Circle needs center/radius and no vertices")
        elif len(self.points) < (3 if self.kind == "polygon" else 2) or self.center is not None or self.radius is not None:
            raise ValueError("Polygon/polyline needs vertices and no circle fields")
        return self


class GeometryFrame(StrictModel):
    action_ms: Finite
    valid_until_ms: Finite
    geometry: Geometry
    evidence: Evidence
    quality: Quality

    @model_validator(mode="after")
    def valid_frame(self):
        if self.valid_until_ms <= self.action_ms:
            raise ValueError("Geometry needs an explicit positive validity interval")
        if self.quality.status == "confirmed":
            error = self.quality.spatial_error_percent
            if error is None or error > 0.5:
                raise ValueError("Confirmed geometry requires spatial error <= 0.5 percent")
        return self


class AttributionCandidate(StrictModel):
    cast_id: str
    player_id: str
    ability_id: str
    reason: str
    retained: bool = True
    rejection_reason: str | None = None
    time_delta_window: "BoundaryWindow | None" = None
    evidence: list[Evidence] = Field(default_factory=list)


class BoundaryWindow(StrictModel):
    """A censored boundary is deliberately not converted into a precise instant."""
    earliest_ms: Finite | None = None
    latest_ms: Finite | None = None

    @model_validator(mode="after")
    def ordered(self):
        if self.earliest_ms is not None and self.latest_ms is not None and self.latest_ms < self.earliest_ms:
            raise ValueError("Boundary bounds must be ordered")
        return self


class RibPoint(StrictModel):
    """Raw rib.gg planar coordinates; unlike Geometry, these are not plot pixels."""
    x: Finite
    y: Finite


class RibDirection(StrictModel):
    dx: Finite
    dy: Finite
    snapshot_id: str | None = None
    snapshot_dt_ms: Finite | None = None

    @model_validator(mode="after")
    def non_zero(self):
        if abs(self.dx) + abs(self.dy) <= 1e-9:
            raise ValueError("Direction must have a non-zero vector")
        return self


class VisualSpatialDirection(StrictModel):
    """A direction measured in the plot plane, with an observed origin."""
    dx: Finite
    dy: Finite

    @model_validator(mode="after")
    def non_zero(self):
        if abs(self.dx) + abs(self.dy) <= 1e-9:
            raise ValueError("Visual direction must have a non-zero vector")
        return self


class VisualSpatialSample(StrictModel):
    video_ms: Finite = Field(ge=0)
    action_ms: Finite | None = None
    alignment_error_ms: Finite | None = Field(default=None, ge=0)
    observation_error_ms: Finite | None = Field(default=None, ge=0)
    point: Point

    @model_validator(mode="after")
    def mapped_error(self):
        if self.action_ms is None and self.alignment_error_ms is not None:
            raise ValueError("Unmapped visual PTS cannot claim an action alignment error")
        return self


class VisualSpatialAssociation(StrictModel):
    status: Literal["unknown", "ambiguous", "inferred", "reviewed"] = "unknown"
    candidate_cast_ids: list[str] = Field(default_factory=list, max_length=500)
    reason: str = Field(min_length=1)


class AbilityVisualSpatial(StrictModel):
    """Video-supported spatial observation, separate from a RIB facing cue.

    Native video PTS remains attached even when the action clock cannot be
    mapped.  Association is independent of geometry: seeing a moving dot does
    not by itself identify the ability or player that produced it.
    """
    id: str = Field(min_length=1, max_length=180)
    kind: Literal["point", "path", "direction"]
    coordinate_space: Literal["plot_percent"] = "plot_percent"
    map_asset_version: str = Field(min_length=1)
    samples: list[VisualSpatialSample] = Field(min_length=1, max_length=2000)
    direction: VisualSpatialDirection | None = None
    alignment_version: str | None = None
    evidence: list[Evidence] = Field(min_length=1)
    quality: Quality
    association: VisualSpatialAssociation

    @model_validator(mode="after")
    def valid_spatial_observation(self):
        if self.kind == "point":
            valid = self.direction is None
        elif self.kind == "path":
            valid = len(self.samples) >= 2 and self.direction is None
        else:
            valid = self.direction is not None
        if not valid:
            raise ValueError("Visual spatial kind requires its matching geometry only")
        if any(b.video_ms < a.video_ms for a, b in zip(self.samples, self.samples[1:])):
            raise ValueError("Visual spatial samples must follow source PTS order")
        if self.quality.status == "confirmed":
            if not self.alignment_version or any(s.action_ms is None or s.alignment_error_ms is None
                                                  or s.observation_error_ms is None for s in self.samples):
                raise ValueError("Confirmed visual spatial results require mapped time and both error components")
            if any(self.quality.time_error_ms < s.alignment_error_ms + s.observation_error_ms for s in self.samples):
                raise ValueError("Total visual time error must include alignment and observation errors")
            if self.quality.spatial_error_percent is None or self.quality.spatial_error_percent > 0.5:
                raise ValueError("Confirmed visual spatial results require spatial error <= 0.5 percent")
            if self.association.status != "reviewed":
                raise ValueError("Confirmed ability spatial results require reviewed association")
        return self


class SmokeAppearance(StrictModel):
    """Observed minimap transition, not a world-view obstruction boundary."""
    semantics: Literal['minimap_body_appearance_proxy'] = 'minimap_body_appearance_proxy'
    video_window_ms: BoundaryWindow
    action_window_ms: BoundaryWindow
    evidence: list[Evidence] = Field(min_length=2)


class SmokePositionCandidate(AbilityVisualSpatial):
    """A source position can exist before its owner or cast is known."""
    kind: Literal["point"] = "point"
    compatible_ability_ids: list[str] = Field(default_factory=lambda: ["dark-cover"])
    position_basis: Literal["terminal_marker", "smoke_body", "unclassified"] = "unclassified"
    landing_status: Literal["body_supported", "marker_inferred", "needs_review"] = "needs_review"
    center_basis: str | None = None
    center_native: tuple[Annotated[float, Field(ge=0, allow_inf_nan=False)], Annotated[float, Field(ge=0, allow_inf_nan=False)]] | None = None
    detection_confidence: Finite | None = Field(default=None, ge=0, le=1)
    association_confidence: Finite | None = Field(default=None, ge=0, le=1)
    center_dispersion_native_px: Finite | None = Field(default=None, ge=0)
    cast_link_status: Literal['supported', 'needs_semantic_review', 'unresolved'] | None = None
    supporting_path_ids: list[str] = Field(default_factory=list)
    first_observation: Literal["appearance_candidate", "left_censored"] = "left_censored"
    legacy_ids: list[str] = Field(default_factory=list)
    appearance: SmokeAppearance | None = None


class AbilityObservation(StrictModel):
    """One all-ability release aligned to RIB time and, when available, VOD PTS.

    `cast_pos_rib` is the caster position from the RIB ability event.  It is
    deliberately kept in rib coordinates and is never silently treated as a
    visual landing/impact point.
    `direction_rib` and `trajectory_rib` are inferred from the nearest RIB
    snapshot facing vector and carry their own provenance/quality.
    """
    id: str = Field(min_length=1, max_length=180)
    cast_id: str
    player_id: str
    agent: str | None = None
    ability_id: str
    family: Literal["point", "projectile", "directional", "movement", "self", "trap", "ultimate", "unknown"] = "unknown"
    cast_action_ms: Finite
    cast_video_ms: Finite | None = Field(default=None, ge=0)
    cast_video_window_ms: BoundaryWindow | None = None
    alignment_error_ms: Finite | None = Field(default=None, ge=0)
    cast_pos_rib: RibPoint | None = None
    direction_rib: RibDirection | None = None
    trajectory_rib: list[RibPoint] = Field(default_factory=list, max_length=8)
    visual_spatial: list[AbilityVisualSpatial] = Field(default_factory=list, max_length=2000)
    position_candidate_ids: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    quality: Quality
    provenance: Literal["rib_cast", "visual", "manual"] = "rib_cast"
    visual_status: Literal["unobserved", "candidate", "observed", "reviewed"] = "unobserved"
    event_role: Literal["cast_source", "movement_sample", "repeat_observation", "unknown"] = "cast_source"
    repeat_group_id: str | None = None
    canonical_cast_id: str | None = None
    source_event_ids: list[str] = Field(default_factory=list, max_length=100)
    alignment_version: str | None = None
    reason: str

    @model_validator(mode="after")
    def has_spatial_result(self):
        if self.cast_pos_rib is None and self.direction_rib is None and len(self.trajectory_rib) < 2 and not self.visual_spatial:
            raise ValueError("Ability observation needs a cast point, direction or trajectory")
        if self.trajectory_rib and len(self.trajectory_rib) < 2:
            raise ValueError("Trajectory needs at least two points")
        if len({item.id for item in self.visual_spatial}) != len(self.visual_spatial):
            raise ValueError("Duplicate visual spatial observation IDs")
        return self


class LifecycleEvent(StrictModel):
    id: str = Field(min_length=1, max_length=150)
    kind: Literal["marker", "first_seen", "expanded", "deployed", "activation_start", "activation_end", "occluded", "last_seen"]
    window: BoundaryWindow
    video_window_ms: BoundaryWindow | None = None
    alignment_error_ms: Finite | None = Field(default=None, ge=0)
    observation_error_ms: Finite | None = Field(default=None, ge=0)
    evidence: list[Evidence] = Field(min_length=1)
    quality: Quality


class Attribution(StrictModel):
    status: Literal['unknown', 'ambiguous', 'inferred', 'reviewed'] = 'unknown'
    method: Literal['rule', 'manual'] = 'rule'
    group_id: str
    candidates: list[AttributionCandidate] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    reason: str
    features: dict = Field(default_factory=dict)

    @model_validator(mode='after')
    def reviewed_evidence(self):
        if self.status == 'reviewed' and (self.method != 'manual' or not self.evidence):
            raise ValueError('Reviewed attribution requires manual provenance and video evidence')
        return self


class Utility(StrictModel):
    id: str = Field(min_length=1, max_length=150)
    ability_id: str | None = None
    player_id: str | None = None
    category: Literal["smoke", "wall"]
    cast_id: str | None = None
    deployed_ms: Finite | None = None
    observed_intervals: list[Interval] = Field(default_factory=list)
    activation_state: Literal["unknown", "preview", "deployed", "active"] = "unknown"
    # Visual certainty is independent from attribution and lifecycle quality.
    # A geometry track can be observed while its owner or obstruction state is
    # still unresolved.
    visual_status: Literal["candidate", "observed", "reviewed", "unknown"] = "candidate"
    active_intervals: list[Interval] = Field(default_factory=list)
    geometry_frames: list[GeometryFrame] = Field(default_factory=list)
    evidence: list[Evidence] = Field(min_length=1)
    quality: Quality
    attribution: Attribution | None = None
    lifecycle_events: list[LifecycleEvent] = Field(default_factory=list)
    possible_active_intervals: list[Interval] = Field(default_factory=list)
    lifecycle_quality: Quality | None = None
    source_active_spans: list[SourceActivitySpan] = Field(default_factory=list)
    alignment_version: str | None = None
    component_ids: list[str] = Field(default_factory=list)
    legacy_ids: list[str] = Field(default_factory=list)
    compatible_ability_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def ordered(self):
        if self.attribution:
            if self.attribution.status in {'inferred', 'reviewed'} and (self.player_id is None or not self.geometry_frames):
                raise ValueError('Resolved visual attribution needs a player and visual geometry')
            if self.attribution.status in {'unknown', 'ambiguous'} and any(v is not None for v in (self.player_id, self.ability_id, self.cast_id)):
                raise ValueError('Unresolved attribution cannot assign an owner, ability or cast')
        intervals = sorted(self.active_intervals, key=lambda i: i.start_ms)
        if any(b.start_ms < a.end_ms for a, b in zip(intervals, intervals[1:])):
            raise ValueError("Active intervals cannot overlap")
        possible = sorted(self.possible_active_intervals, key=lambda i: i.start_ms)
        if any(b.start_ms < a.end_ms for a, b in zip(possible, possible[1:])):
            raise ValueError("Possible active intervals cannot overlap")
        if len({event.id for event in self.lifecycle_events}) != len(self.lifecycle_events):
            raise ValueError("Duplicate lifecycle event ids")
        frames = sorted(self.geometry_frames, key=lambda f: f.action_ms)
        if any(b.action_ms < a.valid_until_ms for a, b in zip(frames, frames[1:])):
            raise ValueError("Geometry validity intervals cannot overlap")
        if self.quality.status == "confirmed":
            if not intervals or not frames or self.player_id is None or self.ability_id is None:
                raise ValueError("Confirmed utility needs identity, geometry and active intervals")
            if any(f.quality.status != "confirmed" for f in frames):
                raise ValueError("Confirmed utility cannot contain unconfirmed geometry")
            if self.lifecycle_quality is not None and self.lifecycle_quality.status != "confirmed":
                raise ValueError("Confirmed utility cannot contain unconfirmed lifecycle")
        return self


class RoundData(StrictModel):
    schema_version: Literal[1] = 1
    map_id: str = Field(pattern=r"^[0-9]+-m[0-9]+$")
    round_num: int = Field(ge=1)
    coordinate_space: Literal["plot_percent"] = "plot_percent"
    coordinate_version: str = "rib-overview-v1"
    generation: str
    source: dict = Field(default_factory=dict)
    alignment: list[dict] = Field(default_factory=list)
    ultimate_timeline: list[Ultimate] = Field(default_factory=list)
    utility_instances: list[Utility] = Field(default_factory=list)
    ability_observations: list[AbilityObservation] = Field(default_factory=list)
    smoke_position_candidates: list[SmokePositionCandidate] = Field(default_factory=list)
    smoke_positions: list[SmokePositionCandidate] = Field(default_factory=list)
    coverage: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def unique_ids(self):
        for records in (self.ultimate_timeline, self.utility_instances, self.smoke_position_candidates, self.smoke_positions):
            if len({r.id for r in records}) != len(records):
                raise ValueError("Duplicate observation ids")
        by_player: dict[str, list[Ultimate]] = {}
        for record in self.ultimate_timeline:
            by_player.setdefault(record.player_id, []).append(record)
        for rows in by_player.values():
            rows.sort(key=lambda r: r.start_ms)
            if any(b.start_ms < a.end_ms for a, b in zip(rows, rows[1:])):
                raise ValueError("Ultimate validity intervals cannot overlap for one player")
        return self


class Correction(StrictModel):
    expected_revision: int = Field(ge=0)
    generation: str
    operation: Literal["upsert", "delete", "revert", "review_alignment"]
    collection: Literal["ultimate_timeline", "utility_instances", "ability_observations", "smoke_position_candidates", "smoke_positions"] | None = None
    record_id: str | None = None
    record: dict | None = None
    revert_revision: int | None = Field(default=None, ge=1)
    note: str = Field(min_length=1, max_length=2000)
    attribution_group_id: str | None = None
    alignment: list[dict] | None = None
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def action_fields(self):
        if self.operation == 'review_alignment':
            from .alignment import segments_from
            if not self.alignment or not self.evidence or self.collection is not None or self.record is not None:
                raise ValueError('Alignment review needs segments and source evidence, with no observation record')
            segments_from(self.alignment)
            return self
        if self.alignment is not None:
            raise ValueError('Alignment segments require an alignment review operation')
        if self.attribution_group_id is not None and (self.operation != 'upsert' or self.collection != 'utility_instances'):
            raise ValueError('Group ownership edits require a utility upsert')
        if self.operation == "revert":
            if self.revert_revision is None:
                raise ValueError("Revert needs a revision")
        elif self.collection is None or not self.record_id:
            raise ValueError("Correction needs a collection and record id")
        if self.operation == "upsert":
            cls = {"ultimate_timeline": Ultimate, "utility_instances": Utility,
                   "ability_observations": AbilityObservation, "smoke_position_candidates": SmokePositionCandidate,
                   "smoke_positions": SmokePositionCandidate}[self.collection]
            parsed = cls.model_validate(self.record)
            if parsed.id != self.record_id or parsed.quality.method != "manual":
                raise ValueError("Correction must match record id and use manual provenance")
            self.record = parsed.model_dump(mode="json")
            if self.attribution_group_id is not None and (not parsed.attribution or parsed.attribution.method != 'manual'):
                raise ValueError('Group ownership edits require manual attribution')
        return self


class ReferenceAnnotation(StrictModel):
    outcome: Literal["identified", "unknown"]
    player_id: str | None = None
    ability_id: str | None = None
    cast_id: str | None = None
    geometry_frames: list[GeometryFrame] = Field(default_factory=list)
    lifecycle_events: list[LifecycleEvent] = Field(default_factory=list)
    evidence: list[Evidence] = Field(min_length=1)
    note: str = Field(min_length=1, max_length=4000)
    reviewer: str = Field(min_length=1, max_length=200)
    reviewer_type: Literal["human", "assistant_visual_review"]
    elapsed_ms: Finite = Field(ge=0)

    @model_validator(mode="after")
    def known_owner(self):
        if self.outcome == "identified" and (self.player_id is None or self.ability_id is None):
            raise ValueError("Identified reference needs player and ability")
        if self.outcome == "unknown" and any(v is not None for v in (self.player_id, self.ability_id, self.cast_id)):
            raise ValueError("Unknown reference cannot assign ownership")
        return self


class ReferenceSubmission(StrictModel):
    operation: Literal["submit_reference"]
    reference_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,150}$")
    source_digest: str
    expected_revision: int = Field(ge=0)
    record: ReferenceAnnotation


class ReferenceAssignment(StrictModel):
    operation: Literal['assign_reference_source']
    reference_id: str = Field(pattern=r'^[a-zA-Z0-9_-]{1,150}$')
    source_task_id: str = Field(pattern=r'^[a-zA-Z0-9_-]{1,150}$')
    category: Literal['smoke', 'wall']
    expected_revision: int = Field(ge=0)
    manifest_digest: str = Field(min_length=1)
