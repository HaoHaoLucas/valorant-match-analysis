"""Score a fixed set of replay snapshots over multiple video clock offsets."""

from collections import Counter

from src.vod_enrichment.trajectory_clock import shifted as shift_sync
from experiments.trajectory_attribution.validation import compare


def sweep(replay, rnd, frames, sync, shifts):
    """Diagnostic only. No chosen clock is passed to trajectory reconstruction."""
    if not shifts or len(set(shifts)) != len(shifts) or 0 not in shifts:
        raise ValueError("Expected distinct time shifts including zero")
    if not sync:
        return {}
    data = {}
    for dt in shifts:
        config = shift_sync(sync, dt)
        data[dt] = by_snapshot(compare(replay, rnd, frames, config))
    return matched_counts(data, 0)


def by_snapshot(rows):
    """Join arms by original snapshot, since video PTS varies with the clock."""
    group = {}
    for row in rows:
        key = row["pid"], row["rib_ms"]
        if key in group:
            raise ValueError("Duplicate reference snapshot")
        group[key] = row
    return group


def matched_counts(data, baseline):
    """Compare keyed sample maps with a shared reference and report exclusions."""
    if baseline not in data:
        raise ValueError("Missing baseline")
    common = set.intersection(*(set(rows) for rows in data.values()))
    answer = {}
    for dt, rows in data.items():
        counts = Counter(
            eligible=len(common), considered=len(rows), rounds=int(bool(common))
        )
        for key in sorted(common):
            base = data[baseline][key]
            trial = rows[key]
            for field in ("available", "accurate", "severe"):
                counts[field] += trial[field]
                counts["gain_" + field] += int(trial[field] > base[field])
                counts["loss_" + field] += int(trial[field] < base[field])
            if trial["available"] and base["available"]:
                counts["paired"] += 1
                counts["before_error"] += base["err"]
                counts["after_error"] += trial["err"]
        answer[str(dt)] = dict(counts)
    return answer
