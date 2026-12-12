"""Score a fixed set of replay snapshots over multiple video clock offsets."""

from collections import Counter

from experiments.trajectory_attribution.validation import compare


def sweep(replay, rnd, frames, sync, shifts):
    """Diagnostic only. No chosen clock is passed to trajectory reconstruction."""
    if not shifts or len(set(shifts)) != len(shifts) or 0 not in shifts:
        raise ValueError("Expected distinct time shifts including zero")
    if not sync:
        return {}
    data = {}
    for dt in shifts:
        rows = {}
        config = dict(sync, offset=sync["offset"] + dt)
        for row in compare(replay, rnd, frames, config):
            key = row["pid"], row["rib_ms"]
            if key in rows:
                raise ValueError("Duplicate reference snapshot")
            rows[key] = row
        data[dt] = rows
    common = set.intersection(*(set(rows) for rows in data.values()))
    answer = {}
    for dt, rows in data.items():
        counts = Counter(
            eligible=len(common), considered=len(rows), rounds=int(bool(common))
        )
        for key in sorted(common):
            base = data[0][key]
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
