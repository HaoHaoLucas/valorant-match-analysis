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

from .sensitivity import by_snapshot, matched_counts


def compare_snapshot_timing(replay, rnd, frames, feed, policy):
    """Freeze timing before loading coordinates, then compare native frames."""
    sync = fit_clock(rnd["events"], feed, policy).sync()
    timing = snapshot_timing(
        rnd["roundNum"], rnd["events"], sync, latency_ms=policy.latency_ms
    )
    result = dict(timing=asdict(timing))
    if not sync:
        return result
    index = FrameIndex(frames)
    base = RoundClock.from_sync(sync, first=0)
    edges = snapshot_boundaries(index) if timing.shift_ms else ()
    trial = SnapshotClock(base, timing.shift_ms, edges)
    samples = list(reference_samples(replay, rnd))
    prior = by_snapshot(score_samples(samples, index, base))
    updated = by_snapshot(score_samples(samples, index, trial)) if edges else prior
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
