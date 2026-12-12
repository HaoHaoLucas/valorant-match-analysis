"""Offline replay experiment for fixed map symbols repeatedly mistaken for players."""

from collections import defaultdict
from math import dist, floor, isfinite
from statistics import median

from .alignment import valid_minimap_frame

# Distances use the registered 0..100 minimap, never broadcast pixels.
_RADIUS = 1.65


def _visible(frame):
    return valid_minimap_frame(frame) and not frame.get("cut")


def _point(xy):
    return xy and len(xy) == 2 and all(isfinite(v) and 0 <= v <= 100 for v in xy)


def _sites(ticks):
    """Seed dense half-unit cells, then measure persistence across cell edges."""
    buckets = defaultdict(list)
    for tick in ticks:
        if not _visible(tick):
            continue
        for det in tick["detections"]:
            xy = det.get("center_plot")
            scores = det.get("visual_identity_scores")
            if not scores or not _point(xy) or "detector_score" not in det:
                continue
            peak = max(scores.values())
            confidence = det["detector_score"]
            if 0 <= peak <= 1 and 0 <= confidence <= 1:
                cell = tuple(floor(v * 2) for v in xy)
                buckets[cell].append((tick["video_ms"], xy, peak, confidence))

    result = []
    for (x, y), items in sorted(buckets.items(), key=lambda pair: -len(pair[1])):
        if len(items) < 40:
            break
        center = [median(row[i] for _, row, _, _ in items) for i in (0, 1)]
        if any(dist(center, r["center"]) < 1.4 for r in result):
            continue
        hits = [
            hit
            for a in range(x - 2, x + 3)
            for b in range(y - 2, y + 3)
            for hit in buckets.get((a, b), ())
            if dist(hit[1], center) < 0.7
        ]
        times = {hit[0] for hit in hits}
        if (
            len(times) < 95
            or max(times) - min(times) < 25000
            or len({t // 1000 for t in times}) < 17
        ):
            continue
        votes = [hit[2] for hit in hits]
        if median(votes) > 0.25 or sum(v >= 0.8 for v in votes) > 0.28 * len(votes):
            continue
        if median(hit[3] for hit in hits) > 0.8:
            continue
        result.append(dict(center=center, ticks=len(times), median_score=median(votes)))
    return result


def _jumps(frames):
    """Only compare measured endpoints in the same continuous live view and life."""
    jumps = defaultdict(list)
    previous = {}
    for frame in frames:
        if not _visible(frame):
            previous.clear()
            continue
        t = frame["video_ms"]
        for player in frame["players"]:
            uid = player["player_uid"]
            if (
                player["life_state"] == "dead"
                or player.get("verified_displacement")
                or player.get("verified_life_return")
            ):
                previous.pop(uid, None)
                continue
            life = player.get("life_segment_id")
            if uid in previous and previous[uid][2] != life:
                previous.pop(uid)
            xy = player.get("position")
            if not player.get("observation_ids") or not _point(xy):
                continue
            if uid in previous:
                before, origin, _ = previous[uid]
                if 0 < t - before < 3500 and dist(origin, xy) > 15:
                    jumps[uid].append((origin, xy))
            previous[uid] = t, xy, life
    return jumps


def recurrent_sites(raw, route):
    """Find round-local marks using the frozen route, without reference coordinates."""
    if any(
        raw[key] != route[key] for key in ("map_uid", "asset_id", "coordinate_space")
    ):
        raise ValueError("Mismatched route and observation source")
    if raw["coordinate_space"] != "plot_percent":
        raise ValueError("Expected registered minimap coordinates")
    rid = raw["frames"][0]["round_uid"]
    if {p["player_uid"] for p in route["roster"]} != {
        p["player_uid"] for p in raw["roster"]
    }:
        raise ValueError("Mismatched round roster")
    digest = raw["provenance"].get("media_sha256")
    if not digest or route["provenance"]["upstream"].get("media_sha256") != digest:
        raise ValueError("Mismatched broadcast")
    for rows in (raw["frames"], raw["observations"], route["frames"]):
        if any(f.get("round_uid", rid) != rid for f in rows):
            raise ValueError("Mismatched round")
    marks = _sites(raw["observations"])
    if not marks:
        return []
    selected = []
    for uid, moves in _jumps(route["frames"]).items():
        visits = []
        for mark in marks:
            arrivals = sum(dist(b, mark["center"]) < 1.6 for _, b in moves)
            departures = sum(dist(a, mark["center"]) < 1.6 for a, _ in moves)
            if arrivals and departures:
                visits.append(
                    dict(mark, arrivals=arrivals, departures=departures, uid=uid)
                )
        # One excursion alone cannot qualify a player. Other marks for a
        # qualifying player must still have their own jump in both directions.
        if any(min(v["arrivals"], v["departures"]) >= 2 for v in visits):
            selected.extend(visits)
    return selected


class StaticMarks:
    """Mask votes on an isolated replay copy before solving and during lookback.

    A displaced identity can otherwise latch onto another qualifying player's
    mark in the same round. Keep every other player's votes intact.
    """

    def __init__(self, raw, route):
        self.sites = recurrent_sites(raw, route)
        self.players = {mark["uid"] for mark in self.sites}
        self.rejected = 0
        self.masked = 0
        if self.sites:
            self._mask_votes(raw["observations"])

    def _mask_votes(self, ticks):
        """Keep boxes and rival identities available even where a player crosses a mark."""
        for tick in ticks:
            if not _visible(tick):
                continue
            for det in tick["detections"]:
                if det.get("named_pov_evidence") or det.get("shared_uids"):
                    continue
                xy = det.get("center_plot")
                if not _point(xy):
                    continue
                if not self._near(xy):
                    continue
                for uid in self.players:
                    changed = False
                    for key in ("identity_scores", "visual_identity_scores"):
                        if det.get(key, {}).get(uid, 0) > 0:
                            det[key][uid] = 0.0
                            changed = True
                    self.masked += int(changed)

    def _near(self, xy):
        return any(dist(xy, m["center"]) < _RADIUS for m in self.sites)

    def reject_portrait(self, uid, xy):
        if uid in self.players and self._near(xy):
            self.rejected += 1
            return True
        return False

    def report(self):
        return dict(
            sites=self.sites, rejected_portraits=self.rejected, masked_votes=self.masked
        )
