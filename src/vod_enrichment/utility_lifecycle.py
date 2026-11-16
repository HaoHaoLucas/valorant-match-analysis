"""Compile explicit obstruction evidence into reviewable lifecycle corrections.

This module deliberately does not turn minimap appearance, a duration prior or
an RIB cast into an activation interval.  The CLI prepares an existing API
correction body. Explicit --apply appends that review to the correction journal;
it never rewrites scan artifacts or existing review history.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .alignment import segments_from
from .schema import Correction, Evidence, Finite, StrictModel, Utility
from .store import ROOT, append_correction, atomic_json, digest, load

VERSION = "obstruction-boundary-review-5"


class BoundaryReview(StrictModel):
    id: str = Field(min_length=1, max_length=100)
    kind: Literal["activation_start", "activation_end"]
    before: Evidence
    after: Evidence
    before_obstruction: bool
    after_obstruction: bool
    method: Literal["manual", "calibrated"] = "manual"
    reference_id: str = Field(min_length=1)
    note: str = Field(min_length=1)

    @model_validator(mode="after")
    def actual_transition(self):
        expected = (False, True) if self.kind == "activation_start" else (True, False)
        if (self.before_obstruction, self.after_obstruction) != expected:
            raise ValueError("An activation boundary needs opposite actual obstruction states")
        if self.before.asset_id != self.after.asset_id or self.after.video_ms <= self.before.video_ms:
            raise ValueError("Boundary evidence must be ordered native frames from one asset")
        if min(self.before.frame_ms, self.after.frame_ms) <= 0:
            raise ValueError("Boundary evidence requires the native frame duration")
        return self


class ObstructionSpan(StrictModel):
    video_start_ms: Finite = Field(ge=0)
    video_end_ms: Finite = Field(ge=0)
    state: Literal["obstructing", "clear", "unreadable"]
    continuous: bool
    evidence: list[Evidence] = Field(min_length=1)
    method: Literal["manual", "calibrated"] = "manual"
    reference_id: str = Field(min_length=1)
    note: str = Field(min_length=1)

    @model_validator(mode="after")
    def readable_span(self):
        if self.video_end_ms <= self.video_start_ms:
            raise ValueError("Obstruction observation must have positive duration")
        if self.state != "unreadable" and not self.continuous:
            raise ValueError("Clear/obstructing spans require continuous readable source footage")
        if len({e.asset_id for e in self.evidence}) != 1:
            raise ValueError("A continuous span must use one source asset")
        if min(e.frame_ms for e in self.evidence) <= 0:
            raise ValueError("Span evidence requires native frame duration")
        # Evidence must identify the claimed endpoint itself, rather than an
        # arbitrary earlier/later frame that happens to surround the interval.
        if not all(any(abs(e.video_ms - endpoint) <= e.frame_ms + 1e-6 for e in self.evidence)
                   for endpoint in (self.video_start_ms, self.video_end_ms)):
            raise ValueError("Span evidence must include both observed endpoints")
        return self


class LifecycleCalibration(StrictModel):
    version: str = Field(min_length=1)
    appearance_version: str = Field(min_length=1)
    ability_id: str = Field(min_length=1)
    source_asset_ids: list[str] = Field(min_length=1)
    status: Literal["validated", "unvalidated"]
    semantics: Literal["actual_obstruction"]
    error_ms: Finite = Field(ge=0)
    reference_ids: list[str] = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)


class SpatialReference(StrictModel):
    reference_id: str = Field(min_length=1)
    status: Literal["matched", "ambiguous", "mismatch"]
    evidence: list[Evidence] = Field(min_length=1)
    note: str = Field(min_length=1)


class SpatialBinding(StrictModel):
    target_digest: str = Field(min_length=1)
    references: list[SpatialReference] = Field(default_factory=list)


class LifecycleReview(StrictModel):
    schema_version: Literal[1] = 1
    map_id: str
    round_num: int = Field(ge=1)
    record_id: str = Field(min_length=1)
    alignment_version: str = Field(min_length=1)
    source_asset_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,100}$")
    reviewer: str = Field(min_length=1)
    reviewer_type: Literal["human", "assistant_visual_review"]
    boundaries: list[BoundaryReview] = Field(default_factory=list)
    observed_spans: list[ObstructionSpan] = Field(default_factory=list)
    calibration: LifecycleCalibration | None = None
    spatial_binding: SpatialBinding | None = None
    note: str = Field(min_length=1)


def spatial_target_digest(utility: dict) -> str:
    """Pin the reviewed footprint and identity, independent of lifecycle edits."""
    value = Utility.model_validate(utility).model_dump(mode="json")
    return digest({key: value[key] for key in ("id", "player_id", "ability_id", "cast_id", "geometry_frames")})


def review_token(review: LifecycleReview) -> str:
    value = review.model_dump(mode="json")
    # Preserve legacy idempotency keys, including withdrawn review packets.
    if value.get("spatial_binding") is None:
        value.pop("spatial_binding", None)
    return "lifecycle-review:" + digest(value)


def validate_spatial_binding(utility: dict, review: LifecycleReview) -> None:
    binding = review.spatial_binding
    if binding is None:
        raise ValueError("New lifecycle publication requires same-instance spatial binding for every reference")
    if binding.target_digest != spatial_target_digest(utility):
        raise ValueError("Spatial binding targets stale geometry or identity; review the source again")
    by_id = {ref.reference_id: ref for ref in binding.references}
    if len(by_id) != len(binding.references):
        raise ValueError("Duplicate spatial reference IDs")
    for record in [*review.boundaries, *review.observed_spans]:
        ref = by_id.get(record.reference_id)
        if ref is None or ref.status != "matched":
            raise ValueError("Unresolved or mismatched source footprint cannot establish instance activity")
        start, end = ((record.before.video_ms, record.after.video_ms) if isinstance(record, BoundaryReview)
                      else (record.video_start_ms, record.video_end_ms))
        if any(e.asset_id != review.source_asset_id or e.frame_ms <= 0 or not start <= e.video_ms <= end
               for e in ref.evidence):
            raise ValueError("Spatial evidence must belong to the same source and reviewed video interval")


def _merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def _subtract(intervals, excluded):
    result = list(intervals)
    for left, right in excluded:
        next_result = []
        for start, end in result:
            if end <= left or start >= right:
                next_result.append([start, end])
            else:
                if start < left:
                    next_result.append([start, left])
                if end > right:
                    next_result.append([right, end])
        result = next_result
    return result


def _live_parts(segments, start, end):
    """Split a readable source span at clock seams without crossing cutaways.

    Each endpoint must map to live footage. Adjacent live calibration segments
    may have different slopes/errors, but both clocks must meet at their seam.
    An inserted replay, pause, source gap or discontinuous action clock cannot
    be used as continuous obstruction evidence.
    """
    matching = [s for s in segments if s.video_start_ms <= end and s.video_end_ms > start]
    if (not matching or matching[0].video_start_ms > start or matching[-1].video_end_ms <= end
            or any(s.kind != "live" for s in matching)):
        raise ValueError("Boundary/span crosses unaligned, paused, replayed, or missing footage")
    for left, right in zip(matching, matching[1:]):
        if (abs(left.video_end_ms - right.video_start_ms) > 1e-6
                or abs(left.action_end_ms - right.action_start_ms) > 1e-6):
            raise ValueError("Boundary/span crosses discontinuous live alignment clocks")
    return [(s, max(start, s.video_start_ms), min(end, s.video_end_ms)) for s in matching]


def _mapped_span(parts, frame_ms, extra_error=0):
    mapped = []
    for segment, start, end in parts:
        scale = (segment.action_end_ms - segment.action_start_ms) / (segment.video_end_ms - segment.video_start_ms)
        left = segment.action_start_ms + (start - segment.video_start_ms) * scale
        right = segment.action_start_ms + (end - segment.video_start_ms) * scale
        mapped.append((left, right, segment.error_ms, frame_ms * scale / 2))
    # The piecewise continuous mapping has no observation gap at a fit seam.
    # Use the worst error across the complete readable span, shrinking only
    # its real observed endpoints, never each artificial calibration boundary.
    alignment_error = max(row[2] for row in mapped)
    frame_error = max(row[3] for row in mapped)
    return mapped[0][0], mapped[-1][1], alignment_error, frame_error + extra_error


def compile_lifecycle(utility: dict, alignment: list[dict], review: LifecycleReview | dict) -> dict:
    review = review if isinstance(review, LifecycleReview) else LifecycleReview.model_validate(review)
    original = Utility.model_validate(utility).model_dump(mode="json")
    if review.spatial_binding is not None:
        validate_spatial_binding(original, review)
    if review.record_id != original["id"] or review.alignment_version != digest(alignment):
        raise ValueError("Lifecycle review targets a different record or stale alignment")
    if {e["asset_id"] for e in original["evidence"]} != {review.source_asset_id}:
        raise ValueError("Lifecycle review targets a different source asset from the utility evidence")
    if len({b.id for b in review.boundaries}) != len(review.boundaries):
        raise ValueError("Duplicate boundary review IDs")
    segments = segments_from(alignment)
    calibration = review.calibration
    calibrated = any(r.method == "calibrated" for r in [*review.boundaries, *review.observed_spans])
    if calibrated and (calibration is None or calibration.status != "validated"
                       or calibration.ability_id != original.get("ability_id")
                       or review.source_asset_id not in calibration.source_asset_ids):
        raise ValueError("Calibrated obstruction needs a validated ability/source-specific rule")
    if calibration is not None and ({e.asset_id for e in calibration.evidence} - set(calibration.source_asset_ids)
                                    or review.source_asset_id not in {e.asset_id for e in calibration.evidence}):
        raise ValueError("Calibration evidence does not support the reviewed source asset")
    for record in [*review.boundaries, *review.observed_spans]:
        evidence = [record.before, record.after] if isinstance(record, BoundaryReview) else record.evidence
        if any(e.asset_id != review.source_asset_id for e in evidence):
            raise ValueError("Review evidence points at a different source asset")
        if record.method == "calibrated" and record.reference_id not in calibration.reference_ids:
            raise ValueError("Calibrated evidence has no supporting calibration reference")

    events, pairs, pending = [], [], None
    diagnostics = {"boundary_count": len(review.boundaries), "unpaired_boundaries": [],
                   "missing_continuous_observation": 0, "rejected_pairs": [],
                   "research_precision": "NOT_INDEPENDENTLY_VALIDATED"}
    for boundary in sorted(review.boundaries, key=lambda b: b.before.video_ms):
        parts = _live_parts(segments, boundary.before.video_ms, boundary.after.video_ms)
        extra = calibration.error_ms if boundary.method == "calibrated" else 0
        before, after, alignment_error, frame_error = _mapped_span(
            parts, max(boundary.before.frame_ms, boundary.after.frame_ms), extra)
        observation_error = (after - before) / 2 + frame_error
        total_error = alignment_error + observation_error
        window = {"earliest_ms": before - alignment_error - frame_error,
                  "latest_ms": after + alignment_error + frame_error}
        quality = {"status": "candidate", "method": "manual" if boundary.method == "manual" else "observed",
                   "score": 0, "time_error_ms": total_error,
                   "reason": f"{VERSION}: explicit obstruction transition; {boundary.reference_id}; {boundary.note}"}
        event = {"id": "obstruction-" + digest([review.record_id, boundary.id])[:24], "kind": boundary.kind,
                 "window": window, "video_window_ms": {"earliest_ms": boundary.before.video_ms,
                                                         "latest_ms": boundary.after.video_ms},
                 "alignment_error_ms": alignment_error, "observation_error_ms": observation_error,
                 "evidence": [boundary.before.model_dump(mode="json"), boundary.after.model_dump(mode="json")],
                 "quality": quality}
        events.append(event)
        if boundary.kind == "activation_start":
            if pending is not None:
                raise ValueError("Two opening boundaries lack an intervening observed closure")
            pending = event
        elif pending is None:
            diagnostics["unpaired_boundaries"].append(event["id"])
        else:
            pairs.append((pending, event))
            pending = None
    if pending is not None:
        diagnostics["unpaired_boundaries"].append(pending["id"])

    observed, excluded, clear = [], [], []
    span_errors = []
    source_spans = []
    for span in review.observed_spans:
        parts = _live_parts(segments, span.video_start_ms, span.video_end_ms)
        first, last, alignment_error, frame_error = _mapped_span(parts, max(e.frame_ms for e in span.evidence),
            calibration.error_ms if span.method == "calibrated" else 0)
        endpoint_offset = max(min(abs(e.video_ms - endpoint) for e in span.evidence)
                              for endpoint in (span.video_start_ms, span.video_end_ms))
        max_scale = max((s.action_end_ms - s.action_start_ms) / (s.video_end_ms - s.video_start_ms)
                        for s, _, _ in parts)
        error = alignment_error + frame_error + endpoint_offset * max_scale
        if span.state == "obstructing":
            observed.append((first + error, last - error, first, last))
            span_errors.append(error)
            source_spans.append({"video_start_ms": span.video_start_ms, "video_end_ms": span.video_end_ms,
                "action_start_ms": first, "action_end_ms": last, "alignment_error_ms": alignment_error,
                "evidence": [e.model_dump(mode="json") for e in span.evidence],
                "reviewer": review.reviewer, "reviewer_type": review.reviewer_type,
                "reference_id": span.reference_id, "note": span.note,
                "quality": {"status": "candidate", "method": "manual" if span.method == "manual" else "observed",
                            "time_error_ms": error, "reason": "Reviewed interior activity, not lifecycle boundaries"}})
        else:
            excluded.append((first - error, last + error))
            if span.state == "clear":
                clear.append((first, last))

    definite, possible = [], []
    # A readable interior span proves local activity even when the broadcast
    # missed either lifecycle boundary. It must not invent an opening/closure.
    # Contradictory clear footage invalidates the claimed continuous span.
    rejected_spans = []
    for a, b, c, d in observed:
        if any(left < d and right > c for left, right in clear):
            rejected_spans.append([c, d])
            continue
        if any(c < end["window"]["latest_ms"] and d > start["window"]["earliest_ms"]
               for start, end in pairs):
            # Paired boundaries below further constrain their associated span.
            continue
        definite.append((a, b))
        possible.append((c, d))
    for start, end in pairs:
        lo, hi = start["window"]["latest_ms"], end["window"]["earliest_ms"]
        outer_lo, outer_hi = start["window"]["earliest_ms"], end["window"]["latest_ms"]
        if any(a < hi and b > lo for a, b in clear):
            diagnostics["rejected_pairs"].append({"start_id": start["id"], "end_id": end["id"],
                                                   "reason": "Clear footage contradicts uninterrupted activation; add actual toggle boundaries"})
            continue
        matching = [(a, b, c, d) for a, b, c, d in observed if c < outer_hi and d > outer_lo]
        if not matching:
            diagnostics["missing_continuous_observation"] += 1
        for a, b, c, d in matching:
            definite.append((max(lo, a), min(hi, b)))
            # Unobserved gaps remain gaps even in the possible layer.
            possible.append((max(outer_lo, c), min(outer_hi, d)))
    active = _merge(_subtract(_merge(definite), excluded))
    possible = _merge(_subtract(_merge(possible), excluded))
    result = copy.deepcopy(original)
    result["source_active_spans"] = [s for s in source_spans
        if not any(a < s["video_end_ms"] and b > s["video_start_ms"]
            for a, b in [(span.video_start_ms, span.video_end_ms) for span in review.observed_spans
                         if span.state != "obstructing"])]
    result["active_intervals"] = [{"start_ms": a, "end_ms": b} for a, b in active]
    result["possible_active_intervals"] = [{"start_ms": a, "end_ms": b} for a, b in possible]
    result["activation_state"] = "active" if active else "unknown"
    existing_events = [event for event in original.get("lifecycle_events", [])
                       if event["kind"] not in {"activation_start", "activation_end"}]
    result["lifecycle_events"] = existing_events + events
    # Continuous span endpoints may determine the displayed interval even when
    # they differ from activation boundaries. Keep those source references in
    # the actual correction payload, not only in a disposable review packet.
    evidence = [*result["evidence"], *(e.model_dump(mode="json") for span in review.observed_spans for e in span.evidence)]
    result["evidence"] = list({digest(e): e for e in evidence}.values())
    result["alignment_version"] = digest(alignment)
    maximum_error = max([e["quality"]["time_error_ms"] for e in events] + span_errors, default=None)
    result["lifecycle_quality"] = {"status": "candidate" if active or possible or result["source_active_spans"] or events else "unknown", "method": "manual",
                                   "score": 0, "time_error_ms": maximum_error,
                                   "reason": f"{VERSION}: explicit source boundary review; independent accuracy not established"}
    result["quality"] = {**result["quality"], "status": "candidate", "method": "manual"}
    Utility.model_validate(result)
    diagnostics.update(active_intervals=len(active), possible_intervals=len(possible),
                       reviewed_obstructing_spans=len(observed), rejected_spans=rejected_spans,
                       paired_lifecycle_boundaries=len(pairs) - len(diagnostics["rejected_pairs"]),
                       max_time_error_ms=maximum_error,
                       within_research_time_bound=maximum_error is not None and maximum_error <= 100,
                       disposition="review_patch_available" if active else "possible_only_review_patch_available"
                       if possible else "boundary_only_review_patch_available" if events
                       else "insufficient_obstruction_evidence")
    return {"version": VERSION, "map_id": review.map_id, "round_num": review.round_num, "record_id": review.record_id,
            "fingerprint": digest({"version": VERSION, "source": original,
              "alignment": alignment, "review": review.model_dump(mode="json")}),
            "record": result, "diagnostics": diagnostics,
            "diff": {key: {"before": original.get(key), "after": result.get(key)} for key in
                     ("active_intervals", "possible_active_intervals", "source_active_spans", "lifecycle_events", "lifecycle_quality")}}


def audit_references(root: Path = ROOT) -> dict:
    journals, references = [], []
    for path in sorted((root / "maps").glob("*/r*/corrections.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        journals.append({"path": str(path), "rows": len(rows),
                         "active_records": sum(bool((r.get("record") or {}).get("active_intervals")) for r in rows),
                         "activation_boundaries": sum(sum(e.get("kind") in {"activation_start", "activation_end"}
                            for e in (r.get("record") or {}).get("lifecycle_events", [])) for r in rows)})
    for path in sorted((root / "validation").glob("*reference*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        references.append({"path": str(path), "rows": len(rows),
                           "active_records": sum(bool(row.get("active_intervals")) for row in rows)})
    return {"version": VERSION, "journal_files": len(journals), "journals": journals,
            "reference_rows": sum(r["rows"] for r in references), "reference_files": references,
            "supported_activation_boundaries": sum(r["activation_boundaries"] for r in journals),
            "existing_references_with_active_intervals": sum(r["active_records"] for r in references),
            "reference_row_semantics": "File rows include historical backups and repeated states; not unique independent labels",
            "note": "Appearance-only records do not establish actual obstruction; this audit does not create annotations"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", dest="map_id")
    parser.add_argument("--round", dest="round_num", type=int)
    parser.add_argument("--record-id")
    parser.add_argument("--reviews", type=Path, help="Explicit actual-obstruction reviews")
    parser.add_argument("--template", action="store_true", help="Write an empty review packet without predicted boundaries")
    parser.add_argument("--audit", action="store_true", help="Audit existing reference support without applying corrections")
    parser.add_argument("--apply", action="store_true", help="Append the supplied explicit review through the correction journal")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.audit:
        result = audit_references(args.root)
    else:
        if not args.map_id or args.round_num is None or not args.record_id:
            parser.error("--map, --round, and --record-id are required")
        data, changes = load(args.map_id, args.round_num, args.root)
        if data is None:
            raise ValueError("No processed round artifact")
        utility = next((u for u in data["utility_instances"] if u["id"] == args.record_id), None)
        if utility is None:
            raise ValueError("Utility instance is absent from the effective round")
        config = json.loads((args.root / "configs" / f"{args.map_id}.json").read_text(encoding="utf-8"))
        if args.template:
            result = {"schema_version": 1, "map_id": args.map_id, "round_num": args.round_num,
                      "record_id": args.record_id, "alignment_version": digest(data["alignment"]),
                      "source_asset_id": config["video"]["asset_id"], "reviewer": "", "reviewer_type": "human",
                      "boundaries": [], "observed_spans": [], "calibration": None,
                      "spatial_binding": {"target_digest": spatial_target_digest(utility), "references": []},
                      "note": "Fill actual obstruction boundaries from native before/after frames; appearance alone is insufficient"}
        else:
            if args.reviews is None:
                parser.error("--reviews or --template is required")
            review = LifecycleReview.model_validate(json.loads(args.reviews.read_text(encoding="utf-8")))
            if (review.map_id, review.round_num, review.source_asset_id) != (args.map_id, args.round_num, config["video"]["asset_id"]):
                raise ValueError("Review map/round/video differs from the requested round")
            result = compile_lifecycle(utility, data["alignment"], review)
            result["correction"] = None
            token = review_token(review)
            if (result["record"]["active_intervals"] or result["record"]["possible_active_intervals"]
                    or result["record"]["source_active_spans"] or review.boundaries):
                correction = Correction(expected_revision=len(changes), generation=data["generation"], operation="upsert",
                                        collection="utility_instances", record_id=args.record_id, record=result["record"],
                                        note=f"{token}; {VERSION}; reviewer {review.reviewer}; {review.note}"[:2000])
                result["correction"] = correction.model_dump(mode="json")
            result["submit_to"] = f"/api/maps/{args.map_id}/rounds/{args.round_num}/enrichment/corrections"
            result["published"] = False
            if args.apply and result["correction"]:
                # A rerun must not duplicate a review or silently undo a user's
                # later edit/revert. Revised annotations need a new packet.
                existing = next((c for c in changes if token in c.get("note", "")), None)
                if existing:
                    result["already_recorded_revision"] = existing["revision"]
                else:
                    validate_spatial_binding(utility, review)
                    _, history = append_correction(args.map_id, args.round_num, correction, args.root)
                    result["published"] = True
                    result["revision"] = len(history)
    atomic_json(args.output, result)
    print(json.dumps({"output": str(args.output), "published": result.get("published", False),
                      "diagnostics": result.get("diagnostics"),
                      "supported_activation_boundaries": result.get("supported_activation_boundaries")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
