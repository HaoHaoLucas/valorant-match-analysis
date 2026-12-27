"""Compare clock policies on identical reference samples from a frozen route."""

from dataclasses import asdict

from experiments.trajectory_attribution.validation import (
    reference_samples,
    score_samples,
)
from src.vod_enrichment.trajectory_clock import (
    ClockPolicy,
    FrameIndex,
    RoundClock,
    fit_clock,
)
from src.vod_enrichment.trajectory_precision_clock import (
    SnapshotClock,
    snapshot_boundaries,
    snapshot_timing,
)
from src.vod_enrichment.trajectory_snapshot_phase import portrait_timing
from src.vod_enrichment.trajectory_portrait_witnesses import witness_timing
from src.vod_enrichment.trajectory_portrait_calibration import calibrate_portraits
from src.vod_enrichment.trajectory_latency import portrait_gaps

from .sensitivity import by_snapshot, matched_counts


def _snapshot_corrections(
    replay, rnd, frames, feed, fit, *, phase_latency_ms, gaps, witness_capture, calibrate
):
    """Share the same phase estimator across original and native-onset clocks."""
    sync = fit.sync()
    timing = snapshot_timing(
        rnd["roundNum"], rnd["events"], sync, latency_ms=phase_latency_ms
    )
    result = dict(timing=asdict(timing))
    before, after = 0, timing.shift_ms
    if calibrate and witness_capture is None:
        raise ValueError("Expected a witness capture for calibration")
    if witness_capture is not None:
        raw, banners = witness_capture
        if (
            gaps is not None
            or banners["events"] != feed
            or not frames
            or banners["round_uid"] != frames[0]["round_uid"]
        ):
            raise ValueError("Unmatched witness input")
        gaps = portrait_gaps(raw, banners)
    if gaps is not None:
        correction = portrait_timing(replay, rnd, fit, timing, gaps)
        result["portrait_timing"] = asdict(correction)
        before, after = timing.shift_ms, correction.shift_ms
        if witness_capture is not None:
            witness = witness_timing(replay, rnd, fit, timing, correction, raw, gaps)
            result["witness_timing"] = asdict(witness)
            before, after = correction.shift_ms, witness.shift_ms
            if calibrate:
                calibrated = calibrate_portraits(
                    replay, rnd, raw, banners, fit, gaps, correction, witness
                )
                result["calibrated_timing"] = asdict(calibrated)
                before, after = witness.shift_ms, calibrated.shift_ms
    return result, before, after


def compare_snapshot_timing(
    replay,
    rnd,
    frames,
    feed,
    policy,
    *,
    gaps=None,
    witness_capture=None,
    calibrate=False,
):
    """Freeze timing before loading coordinates, then compare native frames."""
    fit = fit_clock(rnd["events"], feed, policy)
    sync = fit.sync()
    result, before, after = _snapshot_corrections(
        replay,
        rnd,
        frames,
        feed,
        fit,
        phase_latency_ms=policy.latency_ms,
        gaps=gaps,
        witness_capture=witness_capture,
        calibrate=calibrate,
    )
    if not sync:
        return result
    index = FrameIndex(frames)
    base = RoundClock.from_sync(sync, first=0)
    edges = snapshot_boundaries(index) if before or after else ()
    original = SnapshotClock(base, before, edges) if before else base
    trial = SnapshotClock(base, after, edges)
    samples = list(reference_samples(replay, rnd))
    prior = by_snapshot(score_samples(samples, index, original))
    updated = (
        by_snapshot(score_samples(samples, index, trial)) if before != after else prior
    )
    rows = dict(prior=prior, updated=updated)
    result["wide"] = matched_counts(rows, "prior")
    result["strict"] = matched_counts(
        {
            arm: {k: r for k, r in group.items() if k[1] >= sync["first"]}
            for arm, group in rows.items()
        },
        "prior",
    )
    return result


def compare_clocks(replay, rnd, frames, feed, policies, *, baseline):
    """Fit using deaths only, report coverage separately from paired accuracy."""
    if (
        baseline not in policies
        or len(policies) < 2
        or len(set(map(str, policies))) != len(policies)
    ):
        raise ValueError("Expected a baseline and at least one alternative")
    fits = {
        name: fit_clock(rnd["events"], feed, policy)
        for name, policy in policies.items()
    }
    index = FrameIndex(frames)
    samples = list(reference_samples(replay, rnd))
    coverage = {}
    rows = {}
    for name, fit in fits.items():
        clock = fit.clock
        group = by_snapshot(score_samples(samples, index, clock)) if clock else {}
        rows[name] = group
        coverage[name] = dict(
            sync=fit.sync(),
            audit=fit.audit(),
            eligible=len(group),
            available=sum(r["available"] for r in group.values()),
            accurate=sum(r["accurate"] for r in group.values()),
            severe=sum(r["severe"] for r in group.values()),
        )
    return dict(coverage=coverage, common=matched_counts(rows, baseline))


def compare_delays(replay, rnd, frames, feed, delays_ms, *, mode="legacy"):
    """All arms share the same event fit, independently of the tested delays."""
    delays = list(delays_ms)
    if 0 not in delays or len(delays) != len(set(delays)):
        raise ValueError("Expected distinct delays including zero")
    return compare_clocks(
        replay, rnd, frames, feed, {n: ClockPolicy(mode, n) for n in delays}, baseline=0
    )
