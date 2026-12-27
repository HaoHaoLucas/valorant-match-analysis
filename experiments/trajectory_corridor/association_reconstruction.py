"""Measure assignment choices under the unmodified V2 reconstruction policy.

For full-observer experiments only. A long interpolation or nearest-location
prior is an estimate, even when it reduces the unlocated time. Return those
separately, with the measured endpoints that support them.
"""

from collections import defaultdict

from src.vod_enrichment import trajectory_v2 as v2


def reconstruct(association, measured, *, surface=None):
    """Fill from exclusive measurements, preserving native frame indices.

    Accept the measurement map of Association.solve, never its estimates. The
    association retains the original eligibility and continuous-life epochs.
    Only geometry is transferred. No identity is certified by interpolation.
    """
    if not isinstance(measured, dict) or not measured.keys() <= set(association.roster):
        raise ValueError("Unexpected player in the assignment")
    samples = {s.did: s for t in association.tracks for s in t.samples}
    times = association.times
    busy = set()
    estimates = {}
    for slot, uid in enumerate(association.roster):
        points = {}
        supports = {}
        epochs = association.epochs[uid]
        by_epoch = defaultdict(list)
        rows = measured.get(uid, {})
        if not isinstance(rows, dict):
            raise ValueError("Expected assignments indexed by native frame")
        for i, m in rows.items():
            if type(i) is not int or not 0 <= i < len(times) or not isinstance(m, dict):
                raise ValueError("Invalid measurement index")
            did = m.get("detection_id")
            sample = samples.get(did) if isinstance(did, str) else None
            if (sample is None or did in busy or i != sample.index or epochs[i] is None
                    or times[i] != m.get("video_ms")
                    or not association.samples[did][1][slot]
                    or m.get("position") != list(sample.xy)):
                raise ValueError("Unsupported or duplicate native measurement")
            busy.add(did)
            supports[did] = i
            by_epoch[epochs[i]].append(i)
            points[i] = dict(
                position=list(sample.xy), observation_ids=[did],
                identity_status="ambiguous", identity_candidates=[],
            )
        output = {}
        caches = defaultdict(dict)
        for indices in by_epoch.values():
            indices.sort()
        for i, epoch in enumerate(epochs):
            if epoch is None or i in points or epoch not in by_epoch:
                continue
            indices = by_epoch[epoch]
            state = v2.dense_state(i, times, caches[epoch], indices, points, epoch, surface)
            if state["position"] is None:
                continue
            output[i] = dict(
                position=list(state["position"]), video_ms=times[i],
                position_source=state["position_source"], method=state["method"],
                source_indices=[supports[d] for d in state["support_ids"]],
            )
        estimates[uid] = output
    return estimates
