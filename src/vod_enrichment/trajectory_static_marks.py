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


def _checked_sites(raw, route):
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
    return _sites(raw["observations"])


def recurrent_sites(raw, route):
    """Find round-local marks using the frozen route, without reference coordinates."""
    return _recurrent(_checked_sites(raw, route), route)


def _recurrent(marks, route):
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


def _independent(det):
    return any(
        det.get(k) for k in ("named_pov_evidence", "shared_uids", "native_arc_evidence")
    )


def _strong(det, uid, team):
    votes = det.get("visual_identity_scores", {})
    rival = max((v for k, v in votes.items() if k != uid), default=0)
    return (
        det.get("visual_team_uid") == team
        and det.get("detector_score", 0) >= 0.75
        and votes.get(uid, 0) >= 0.8
        and votes[uid] - rival >= 0.25
    )


def _crossings(ticks, center, uid, team):
    """An isolated high vote on a mark cannot validate itself as a crossing."""
    from .trajectory_v2 import SPEED

    saved = set()
    nearby, outside = [], []
    for tick in ticks:
        if not _visible(tick):
            nearby, outside = [], []
            continue
        t = tick["video_ms"]
        nearby = [entry for entry in nearby if t - entry[0] <= 400]
        outside = [entry for entry in outside if t - entry[0] <= 400]
        for d in tick["detections"]:
            xy = d.get("center_plot")
            if not _point(xy) or not _strong(d, uid, team):
                continue
            inside = dist(xy, center) < _RADIUS
            for stamp, pos, oid in outside if inside else nearby:
                if stamp < t and dist(xy, pos) <= 1 + SPEED * (t - stamp):
                    saved.add(d["detection_id"] if inside else oid)
            (nearby if inside else outside).append((t, xy, d["detection_id"]))
    return saved


def _contradicted_seed(raw, route, uid, mark):
    """A second mark needs independent evidence at the seed itself.

    During an overlap, the frozen route can already be wrong elsewhere. Check
    the named carrier in a short continuous interval around each scheduled
    seed, without using the badge as a player position.
    """
    from .trajectory_team_paths import valid_point

    samples = raw.get("spike_carrier_samples", {})
    if not samples or len(mark["seed_ids"]) < 3:
        return False
    for stamp in mark["seed_times_ms"]:
        window = [f for f in route["frames"] if abs(f["video_ms"] - stamp) <= 300]
        times = {f["video_ms"] for f in window}
        if stamp not in times or not all(_visible(f) for f in window):
            continue
        states = [p for f in window for p in f["players"] if p["player_uid"] == uid]
        if (
            len(states) != len(window)
            or len({p.get("life_segment_id") for p in states}) != 1
            or any(
                p.get("life_state") != "alive"
                or p.get("verified_life_return")
                or p.get("verified_displacement")
                or p.get("identity_conflict")
                for p in states
            )
        ):
            continue
        far, seen = set(), set()
        for t, sample in samples.items():
            t = float(t)
            if not sample or t not in times:
                continue
            if (
                sample.get("method") != "named_hud_and_minimap_spike"
                or sample.get("video_ms") != t
                or sample.get("player_uid") != uid
                or sample.get("hud_badge_score", 0) < 0.63
                or not valid_point(sample.get("center"))
                or not 0 < sample.get("radius_percent", 0) <= 8
                or not sample.get("evidence_ids")
                or seen.intersection(sample["evidence_ids"])
                or dist(mark["center"], sample["center"])
                <= 2 * sample["radius_percent"]
            ):
                break
            seen.update(sample["evidence_ids"])
            far.add(t)
        else:
            if (
                len(far) >= 4
                and min(far) < stamp < max(far)
                and max(far) - min(far) >= 250
                and min(abs(t - stamp) for t in far) <= 75
            ):
                return True
    return False


def template_sites(raw, route, source):
    """Retain the repeated-jump rule. Resolve single visits using template seeds."""
    from .trajectory_route_appearance import seed_centers

    all_marks = _checked_sites(raw, route)
    if not all_marks or raw.get("minimap_team_uid") or route.get("minimap_team_uid"):
        return []
    repeated = _recurrent(all_marks, route)
    if repeated:
        return repeated
    marks = [m for m in all_marks if m["median_score"] < 0.1]
    if not marks:
        return []
    teams = {p["player_uid"]: p.get("team_uid") for p in raw["roster"]}
    jumps = _jumps(route["frames"])
    if not jumps or not all(teams.values()):
        return []
    if source.get("media_sha256") not in (None, raw["provenance"]["media_sha256"]):
        raise ValueError("Mismatched template source")
    samples = seed_centers(
        raw["frames"], source["registration"], source["avatar_diameter_px"]
    )
    seeds = {
        (t, oid): uid for t, entries in samples.items() for uid, _, _, oid in entries
    }
    visits = defaultdict(list)
    for mark in marks:
        center = mark["center"]
        hits = []
        roots = defaultdict(dict)
        for tick in raw["observations"]:
            if not _visible(tick):
                continue
            t = tick["video_ms"]
            for d in tick["detections"]:
                if (
                    not _point(d.get("center_plot"))
                    or dist(center, d["center_plot"]) >= 0.7
                ):
                    continue
                hits.append(d.get("visual_team_uid"))
                oid = d["detection_id"]
                uid = seeds.get((t, oid))
                if uid in jumps and not _independent(d):
                    roots[uid][oid] = t
        for uid, ids in roots.items():
            if hits.count(teams[uid]) > 0.2 * len(hits):
                continue
            saved = _crossings(raw["observations"], center, uid, teams[uid])
            ids = {k: t for k, t in ids.items() if k not in saved}
            if not ids:
                continue
            moves = jumps[uid]
            visits[uid].append(
                dict(
                    mark,
                    uid=uid,
                    seed_ids=sorted(ids),
                    seed_times_ms=sorted(ids.values()),
                    protected_crossings=sorted(saved),
                    arrivals=sum(dist(b, center) < 1.6 for _, b in moves),
                    departures=sum(dist(a, center) < 1.6 for a, _ in moves),
                    same_team_fraction=hits.count(teams[uid]) / len(hits),
                )
            )
    result = []
    for sites in visits.values():
        # A jump at one symbol cannot incriminate a separate stationary site.
        jumped = [m for m in sites if m["arrivals"] or m["departures"]]
        times = {t for mark in jumped for t in mark["seed_times_ms"]}
        if len(times) >= 3:
            result.extend(jumped)
            for site in sites:
                if (
                    not site["arrivals"]
                    and not site["departures"]
                    and _contradicted_seed(raw, route, site["uid"], site)
                ):
                    result.append(dict(site, carrier_contradiction=True))
    return result


class StaticMarks:
    """Mask votes on an isolated replay copy before solving and during lookback.

    A displaced identity can otherwise latch onto another qualifying player's
    mark in the same round. Keep every other player's votes intact.
    """

    def __init__(self, raw, route, *, template_source=None):
        self.sites = (
            template_sites(raw, route, template_source)
            if template_source is not None
            else recurrent_sites(raw, route)
        )
        self.protected = {
            (m["uid"], oid)
            for m in self.sites
            for oid in m.get("protected_crossings", ())
        }
        self.excluded_seeds = {oid for m in self.sites for oid in m.get("seed_ids", ())}
        self.templates = bool(self.excluded_seeds)
        self.players = {mark["uid"] for mark in self.sites}
        self.rejected = 0
        self.masked = 0
        self.suppressed = defaultdict(set)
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
                    if self.templates and (
                        not self._near(xy, uid)
                        or _independent(det)
                        or (uid, det["detection_id"]) in self.protected
                    ):
                        continue
                    self.suppressed[det["detection_id"]].add(uid)
                    changed = False
                    for key in ("identity_scores", "visual_identity_scores"):
                        if det.get(key, {}).get(uid, 0) > 0:
                            det[key][uid] = 0.0
                            changed = True
                    self.masked += int(changed)

    def protect_native(self, ticks):
        """Preserve raw scores for rejection checks, deny suppressed positive support."""
        for tick in ticks:
            for det in tick["detections"]:
                blocked = self.suppressed.get(det["detection_id"])
                if blocked:
                    det["suppressed_uids"] = sorted(
                        blocked.union(det.get("suppressed_uids", ()))
                    )

    def _near(self, xy, uid=None):
        return any(
            (not self.templates or uid is None or uid == m["uid"])
            and dist(xy, m["center"]) < _RADIUS
            for m in self.sites
        )

    def reject_portrait(self, uid, xy):
        if uid in self.players and self._near(xy, uid):
            self.rejected += 1
            return True
        return False

    def report(self):
        return dict(
            sites=self.sites, rejected_portraits=self.rejected, masked_votes=self.masked
        )
