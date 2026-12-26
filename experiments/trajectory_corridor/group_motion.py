"""Position-only estimates for overlapping portraits on an observer minimap.

A visible teammate can bound the group, but its detection belongs to that
teammate. Keep the original owners and report all estimates as ambiguous.
"""

from collections import defaultdict
from functools import cached_property
from itertools import combinations, groupby, pairwise
from math import dist

import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point

from .companion_prior import _reserved
from .coverage_contact import _empty
from .mirrored_brackets import _continuous, _observed
from .physical_paths import _bad
from .portal_return import _owned
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .surface_companion import _identity_vote
from .weak_observation import _grid


def _score(value):
    return type(value) in (int, float) and 0 <= value <= 1


def _point(xy):
    return valid_point(xy) and not any(isinstance(x, bool) for x in xy)


def _ordinary(d):
    if not d or any(
        d.get(k) for k in ("casualty_evidence", "mirror_candidate", "shared_uids")
    ):
        return False
    scores = d.get("visual_identity_scores")
    return (
        d.get("detection_id")
        and _point(d.get("center_plot"))
        and _score(d.get("detector_score"))
        and d["detector_score"] >= 0.4
        and isinstance(scores, dict)
        and all(map(_score, scores.values()))
    )


class _Scene:
    def __init__(self, raw, route, source, previous, surface):
        roster, self.rows, self.t, ticks, _ = _grid(raw, route, source)
        self.raw = raw
        self.frames = route["frames"]
        self.surface = surface
        self.teams = {u: p.get("team_uid") for u, p in roster.items()}
        self.native = [
            {p["player_uid"]: p for p in f["players"]} for f in raw["frames"]
        ]
        self.rect = source["registration"]["rect"]
        self.diameter = 100 * source["avatar_diameter_px"] / self.rect[2]
        self.ticks = {q["video_ms"]: q for q in ticks}
        self.ev = portrait_evidence(raw)
        # Only (player, native PTS) membership matters. Keep the same keys
        # when reserving an entire guide team later in this pass.
        self.reserved = set(_reserved(previous))
        self.review_ids = {
            oid
            for key in ("accepted", "conflicts")
            for w in previous.get(key, ())
            for oid in w.get("evidence_ids", ())
        }

    @cached_property
    def claimed(self):
        return self.review_ids | {
            oid
            for frames in (self.raw["frames"], self.frames)
            for f in frames
            for p in f["players"]
            for field in ("observation_ids", "support_ids", "identity_support_ids")
            for oid in p.get(field, ())
        }

    def safe(self, actors, a, b, *, targets=(), output=None):
        """Check every original frame, including any non-output evidence."""
        if (
            self.ev.blocked(self.t[a], self.t[b])
            or actors.intersection(relocated_players(self.raw, self.t[a], self.t[b]))
            or not _continuous(self.frames, self.rows, actors, a, b)
            or not native_window(self.raw, self.rows, actors, a, b)
        ):
            return False
        segments = set()
        for i in range(a, b + 1):
            t = self.t[i]
            tick = self.ticks.get(t)
            if not valid_minimap_frame(self.frames[i]) or not valid_minimap_frame(
                self.raw["frames"][i]
            ):
                return False
            if tick:
                segments.add(tick.get("segment_id"))
                if (
                    len(segments) > 1
                    or tick.get("roi_px") != self.rect
                    or any(
                        self.ev.detection(t, d["detection_id"]) is not d
                        for d in tick["detections"]
                    )
                ):
                    return False
                if (
                    output
                    and output[0] <= i <= output[1]
                    and any(
                        d.get("named_pov_evidence", {}).get("player_uid") in targets
                        for d in tick["detections"]
                    )
                ):
                    return False
            for u in actors:
                p, q = self.rows[i][u], self.native[i][u]
                if (u, t) in self.reserved or p.get("life_segment_id") != q.get(
                    "life_segment_id"
                ):
                    return False
                if any(
                    protected_player(z)
                    or z.get("boundary_reason")
                    or z.get("identity_conflict")
                    or z.get("rejected_observation_ids")
                    for z in (p, q)
                ):
                    return False
                # V2 places a break on every empty output. Never relax the
                # corresponding check in the original tracker.
                if i > a and (
                    q.get("break_before") or (p.get("break_before") and not _empty(p))
                ):
                    return False
        return True

    def exclusive(self, i, u):
        """An individual anchor must be an assigned, exclusively held portrait."""
        p = self.rows[i][u]
        if p.get("identity_status") != "assigned" or p.get("position_source") not in (
            "observed",
            "tracked",
        ):
            return
        if not _point(p.get("position")) or len(p.get("observation_ids", ())) != 1:
            return
        if not _ordinary(self.ev.detection(self.t[i], p["observation_ids"][0])):
            return
        d = _owned(self.rows[i], self.t[i], u, self.ev)
        if not d:
            return
        oid = d["detection_id"]
        if oid in self.review_ids or any(
            oid in z.get("observation_ids", ())
            for v, z in self.native[i].items()
            if v != u
        ):
            return
        if any(other != oid for other in self.native[i][u].get("observation_ids", ())):
            return
        return d

    def confirm(self, i, u, step):
        """Support a partially covered anchor from the visible side of the same track."""
        if self.t[i] not in self.ticks:
            return
        for j in range(i, len(self.t) if step > 0 else -1, step):
            if abs(self.t[j] - self.t[i]) > 500:
                break
            if self.t[j] not in self.ticks:
                continue
            d = self.exclusive(j, u)
            if not d or dist(
                self.rows[j][u]["position"], self.rows[i][u]["position"]
            ) > 1 + 0.008 * abs(self.t[j] - self.t[i]):
                break
            if _identity_vote(d, u) >= 0.5 and d["detector_score"] >= 0.5:
                if self.safe({u}, min(i, j), max(i, j)):
                    return self.t[j]
                break

    def estimate(self, u, reason, start, trail, **details):
        times = self.t[start : start + len(trail)]
        radius = self.diameter
        for i, xy in enumerate(trail, start):
            p = self.rows[i][u]
            if p.get("position") is not None:
                prior = (p.get("uncertainty") or {}).get(
                    "radius_percent"
                ) or self.diameter
                radius = max(radius, prior + dist(p["position"], xy))
        return dict(
            player_uid=u,
            start_ms=times[0],
            end_ms=times[-1],
            reason=reason,
            position_source="group_estimate",
            identity_status="ambiguous",
            individual_identity_confirmed=False,
            uncertainty=dict(radius_percent=radius),
            points=[
                dict(video_ms=t, position=list(xy))
                for t, xy in zip(times, trail, strict=True)
            ],
            **details,
        )


def _shared(s, i, u, h):
    """Only a copy of one teammate's center may be revised."""
    t = s.t[i]
    p = s.rows[i][u]
    guide = s.rows[i][h]
    ids = p.get("observation_ids", ())
    if (
        len(ids) != 1
        or guide.get("method") != "v2_track_assignment"
        or guide.get("position_source") not in ("observed", "tracked")
        or guide.get("observation_ids") != ids
        or not _point(guide.get("position"))
        or dist(p["position"], guide["position"]) > 0.2
    ):
        return
    oid = ids[0]
    if (
        oid in s.review_ids
        or any(
            oid in z.get("observation_ids", ())
            for v, z in s.rows[i].items()
            if v not in (u, h)
        )
        or any(
            oid in z.get("observation_ids", ())
            for v, z in s.native[i].items()
            if v != h
        )
        or any(other != oid for other in s.native[i][h].get("observation_ids", ()))
    ):
        return
    d = s.ev.detection(t, oid)
    if (
        _ordinary(d)
        and d.get("visual_team_uid") == s.teams[h]
        and s.ev.allows(t, oid, h)
        and s.ev.allows(t, oid, u)
        and dist(d["center_plot"], guide["position"]) <= 1
    ):
        return d


def _transition(s, u, span):
    lo, hi = span[0], span[-1]
    if len(span) < 3:
        return
    for i in span:
        p = s.rows[i][u]
        if (
            p.get("position_source") not in ("group_shared", "interpolated")
            or p.get("identity_status") != "ambiguous"
            or not _point(p.get("position"))
            or p.get("position_candidates")
            or not _empty(s.native[i].get(u, {}))
        ):
            return
    peers = set(s.rows[lo][u].get("identity_candidates", ())) - {u}
    if len(peers) != 1:
        return
    h = peers.pop()
    if s.teams.get(h) != s.teams[u] or any(
        set(s.rows[i][u].get("identity_candidates", ())) != {u, h} for i in span
    ):
        return
    tips = [
        i for i in (lo - 1, hi + 1) if 0 <= i < len(s.t) and _observed(s.rows[i][u])
    ]
    if not tips:
        return
    a = min(lo, *tips)
    b = max(hi, *tips)
    if not 150 <= s.t[b] - s.t[a] <= 3500 or not s.safe(
        {u, h}, a, b, targets={u}, output=(a + 1, b - 1)
    ):
        return
    witnesses = [s.confirm(i, u, -1 if i < lo else 1) for i in tips]
    if None in witnesses:
        return
    anchors = {s.rows[i][u]["observation_ids"][0] for i in tips}
    hits = []
    strong = []
    for i in span:
        p = s.rows[i][u]
        t = s.t[i]
        if p["position_source"] == "interpolated":
            if p.get("observation_ids") or t in s.ticks or i in (a, b):
                return
            continue
        support = set(p.get("support_ids", ()))
        if not support or not support.issubset(anchors):
            return
        d = _shared(s, i, u, h)
        if not d:
            return
        hits.append(i)
        if _identity_vote(d, h) >= 0.5 and d["detector_score"] >= 0.5:
            strong.append(t)
    if len(hits) < 2 or 2 * len(strong) < len(hits):
        return
    # Every interpolated copy must cite the same adjacent detections.
    for left, right in pairwise(sorted(tips + hits)):
        pair = {s.rows[i][u]["observation_ids"][0] for i in (left, right)}
        if any(
            set(s.rows[i][u].get("support_ids", ())) != pair
            for i in range(left + 1, right)
        ):
            return
    # Keep both endpoints fixed. Only replace an infeasible borrowed path.
    times = s.t[a : b + 1]
    old = np.asarray([row[u]["position"] for row in s.rows[a : b + 1]])
    f = (np.asarray(times) - times[0]) / (times[-1] - times[0])
    trial = old[0] + f[:, None] * (old[-1] - old[0])
    peak = np.linalg.norm(trial - old, axis=1).max()
    if (
        not 0.1 * s.diameter <= peak <= s.diameter
        or not _bad(s.surface, times, old)
        or _bad(s.surface, times, trial)
    ):
        return
    # Contradictory portrait evidence vetoes an estimate. It never becomes
    # a new owner or an additional positional anchor.
    for i in hits:
        for d in s.ticks[s.t[i]]["detections"]:
            if (
                _ordinary(d)
                and d.get("visual_team_uid") == s.teams[u]
                and _identity_vote(d, u) >= 0.5
                and d["detector_score"] >= 0.5
                and s.ev.allows(s.t[i], d["detection_id"], u)
                and dist(d["center_plot"], trial[i - a]) > 0.66 * s.diameter
            ):
                return
    return s.estimate(
        u,
        "group_transition",
        a + 1,
        trial[1:-1].tolist(),
        guide_uids=[h],
        anchor_ms=[s.t[i] for i in tips],
        witness_ms=witnesses,
        group_ticks=len(hits),
        guide_votes=len(strong),
    )


def _consistent(s, i, visible):
    """Ignore an entire evidence tick if the tracker disputed a guide's center."""
    for u in visible:
        claims = s.native[i][u].get("observation_ids", ())
        if not claims:
            continue
        if claims != s.rows[i][u].get("observation_ids"):
            return False
        for oid in claims:
            if (
                oid in s.review_ids
                or not s.ev.allows(s.t[i], oid, u)
                or any(
                    oid in p.get("observation_ids", ())
                    for v, p in s.native[i].items()
                    if v != u
                )
            ):
                return False
    return True


def _cluster(s, indices, visible):
    """Find a unique compact pair, separated from the third visible player."""
    choices = []
    for h, j in combinations(sorted(visible), 2):
        (remote,) = visible - {h, j}
        left, right, other = [
            np.asarray([s.rows[i][u]["position"] for i in indices])
            for u in (h, j, remote)
        ]
        mid = (left + right) / 2
        close = np.quantile(np.linalg.norm(left - right, axis=1), 0.95)
        far = np.quantile(np.linalg.norm(mid - other, axis=1), 0.10)
        radius = np.quantile(np.linalg.norm(mid - np.median(mid, axis=0), axis=1), 0.95)
        if (
            close <= 1.5 * s.diameter
            and far >= 1.25 * max(close, s.diameter)
            and radius <= s.diameter
        ):
            choices.append((remote, mid))
    if len(choices) == 1:
        return choices[0]


def _isolated(s, team, actors, a, b):
    """A shot without individual anchors can only support a shared location."""
    if len(actors) != 5 or s.t[b] - s.t[a] < 4000:
        return []
    rows = s.rows[a : b + 1]
    hidden = {u for u in actors if all(row[u].get("position") is None for row in rows)}
    visible = actors - hidden
    if len(hidden) != 2 or any(
        not _point(row[u].get("position")) for row in rows for u in visible
    ):
        return []
    # End the component at an unresolved candidate or a break in a guide.
    # The shot itself must have no earlier review or verified displacement.
    if actors.intersection(relocated_players(s.raw, s.t[a], s.t[b])) or any(
        (u, s.t[i]) in s.reserved
        or protected_player(s.rows[i][u])
        or protected_player(s.native[i].get(u, {}))
        for i in range(a, b + 1)
        for u in actors
    ):
        return []

    def clear(i):
        return all(
            _empty(row.get(u, {})) for row in (s.rows[i], s.native[i]) for u in hidden
        ) and (i == a or not any(s.rows[i][u].get("break_before") for u in visible))

    pieces = [
        list(group) for eligible, group in groupby(range(a, b + 1), clear) if eligible
    ]
    long = [part for part in pieces if s.t[part[-1]] - s.t[part[0]] >= 4000]
    if len(long) != 1:
        return []
    a, b = long[0][0], long[0][-1]
    if not s.safe(actors, a, b, targets=hidden, output=(a, b)):
        return []
    ticks = [
        i for i in range(a, b + 1) if s.t[i] in s.ticks and _consistent(s, i, visible)
    ]
    if len(ticks) < 6:
        return []
    group = _cluster(s, ticks, visible)
    if not group:
        return []
    remote, mid = group
    pair = visible - {remote}
    seen = defaultdict(set)
    stamps = []
    centers = []
    witnesses = []
    near = outside = 0
    for i, center in zip(ticks, mid, strict=True):
        t = s.t[i]
        other = s.rows[i][remote]["position"]
        local = []
        extra = False
        competitor = False
        for d in s.ticks[t]["detections"]:
            if not _ordinary(d) or d.get("visual_team_uid") != team:
                continue
            xy = d["center_plot"]
            oid = d["detection_id"]
            if any(_identity_vote(d, u) > 0.15 for u in hidden):
                return []
            if s.ev.detection(t, oid) is None:
                return []
            for v in visible:
                if _identity_vote(d, v) >= 0.55 and d is s.exclusive(i, v):
                    seen[v].add(t)
            if dist(xy, center) <= min(s.diameter, dist(xy, other)):
                if not any(s.ev.allows(t, oid, v) for v in pair):
                    continue
                local.append(xy)
                if (
                    oid not in s.claimed
                    and not d.get("named_pov_evidence")
                    and not d.get("pov_uids")
                    and all(
                        dist(xy, s.rows[i][v]["position"]) >= 0.25 * s.diameter
                        for v in pair
                    )
                    and any(
                        _identity_vote(d, v) > 0.2 and s.ev.allows(t, oid, v)
                        for v in pair
                    )
                ):
                    extra = True
            elif oid not in s.claimed and d["detector_score"] >= 0.65:
                competitor = True
        stamps.append(t)
        near += bool(local)
        outside += competitor
        if extra:
            witnesses.append(t)
        centers.append((center + np.median(local, axis=0)) / 2 if local else center)
    n = len(stamps)
    times = s.t[a : b + 1]
    if (
        any(len(seen[v]) < 3 for v in visible)
        or near < 0.8 * n
        or outside > 0.1 * n
        or max(np.diff([times[0], *stamps, times[-1]])) > 250
        or len(witnesses) < max(6, 0.2 * n)
        or witnesses[-1] - witnesses[0] < (times[-1] - times[0]) / 2
    ):
        return []
    path = np.column_stack(
        [np.interp(times, stamps, axis) for axis in np.asarray(centers).T]
    )
    for width in (250, 500, 1000):
        trial = gaussian_filter1d(
            path, width / np.median(np.diff(times)), axis=0, mode="nearest"
        ).tolist()
        if all(map(valid_point, trial)) and not _bad(s.surface, times, trial):
            return [
                s.estimate(
                    u,
                    "isolated_group",
                    a,
                    trial,
                    group_members=sorted(hidden),
                    guide_uids=sorted(pair),
                    witness_ms=witnesses,
                    group_ticks=n,
                    guide_votes=near,
                )
                for u in sorted(hidden)
            ]
    return []


def proposals(raw, route, source, *, previous):
    """Suggest ambiguous positions only, without editing either input timeline."""
    rect = (source.get("registration") or {}).get("rect")
    diameter = source.get("avatar_diameter_px")
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
        or not isinstance(rect, list)
        or len(rect) != 4
        or not all(type(x) is int for x in rect)
        or rect[2] != rect[3]
        or rect[2] <= 0
        or type(diameter) not in (int, float)
        or raw.get("avatar_diameter_px") != diameter
        or not 0.035 <= diameter / rect[2] <= 0.05
    ):
        return []
    surface = load(source, route["frames"])
    if surface is None:
        return []
    s = _Scene(raw, route, source, previous, surface)
    result = []
    teams = defaultdict(set)
    for u, team in s.teams.items():
        if team:
            teams[team].add(u)
    for valid, indices in groupby(
        range(len(s.frames)), lambda i: valid_minimap_frame(s.frames[i])
    ):
        if valid:
            span = list(indices)
            if span[0] > 0 and span[-1] + 1 < len(s.frames):
                for team, actors in teams.items():
                    groups = _isolated(s, team, actors, span[0], span[-1])
                    if groups:
                        # No concurrent revision may move the supporting team.
                        s.reserved.update(
                            (u, p["video_ms"])
                            for u in actors
                            for p in groups[0]["points"]
                        )
                        result.extend(groups)
    for u, team in s.teams.items():
        if not team:
            continue
        for method, indices in groupby(
            range(len(s.rows)), lambda i: s.rows[i][u].get("method")
        ):
            if method == "v2_visible_team_group":
                candidate = _transition(s, u, list(indices))
                if candidate:
                    result.append(candidate)
    return result
