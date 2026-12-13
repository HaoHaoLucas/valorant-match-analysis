"""Optional post-solver life confirmations from named compact HUD cards.

These readings never participate in detection, identity assignment, team binding,
revival recognition or position interpolation.
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import pairwise
from math import inf, isfinite

from .alignment import valid_minimap_frame


def _eligible(raw, routes, source, feed):
    p = raw.get("provenance", {})
    producer = p.get("timeline_producer", {})
    if not raw.get("frames") or not isinstance(producer, dict):
        return False
    roster = raw["roster"]
    return (
        raw.get("mode") == "video_only"
        and raw.get("minimap_team_uid") is None
        and routes.get("minimap_team_uid") is None
        and source.get("minimap_team_uid") is None
        and source.get("hud_card_profile")
        == producer.get("hud_card_profile")
        == "name_over_hp"
        and producer.get("life_source") == "named_health_bar"
        and producer.get("matched_replay_positions_used") is False
        and p.get("matched_replay_positions_used") is False
        and p.get("media_sha256")
        and p["media_sha256"]
        == producer.get("media_sha256")
        == source.get("media_sha256", p["media_sha256"])
        and raw["map_uid"] == routes["map_uid"] == source.get("map_id")
        and raw["asset_id"] == routes["asset_id"] == feed.get("asset_id")
        and len(roster) == 10
        and roster == routes["roster"] == source.get("roster")
        and len({p["player_uid"] for p in roster}) == len(roster)
        and feed.get("status") == "scanned"
        and isinstance(feed.get("events"), list)
        and not feed.get("unresolved_aliases")
        and feed.get("round_uid") == raw["frames"][0]["round_uid"]
    )


def _cutoffs(raw, routes, feed, deaths):
    """Use the first possible casualty, including special banners and early readings."""
    first = defaultdict(lambda: inf)
    for event in [*feed["events"], *feed.get("special_banners", ()), *deaths]:
        uid = event["player_uid"]
        values = [
            event.get(k) for k in ("video_ms", "dead_from_ms", "killfeed_first_ms")
        ]
        values.extend(
            r["video_ms"]
            for r in event.get("readings", ())
            if r.get("player_uid") == uid
        )
        markers = [v for v in values if v is not None]
        if not markers or not all(isfinite(v) for v in markers):
            raise ValueError("Missing or invalid compact HUD death time")
        first[uid] = min(first[uid], min(markers))
    for record in (raw, routes):
        for f in record["frames"]:
            for p in f["players"]:
                if p["life_state"] == "dead" or p.get("verified_life_return"):
                    uid = p["player_uid"]
                    first[uid] = min(first[uid], f["video_ms"])
    return first


def _named(raw, times):
    slots = set()
    for row in raw.get("route_hud", ()):
        t = row["video_ms"]
        if t not in times or row.get("round_uid") != raw["frames"][0]["round_uid"]:
            continue
        for p in row["hud_life"]["slots"]:
            if (
                p.get("identity_status") == "assigned"
                and p.get("raw", {}).get("name", {}).get("source")
                == "slot_name_template"
            ):
                slots.add((t, p["player_uid"], p["slot_index"]))
    return slots


def _group(raw, times, first):
    """Index unambiguous readings and require a second named sample nearby."""
    named = _named(raw, times)
    ids = [p["player_uid"] for p in raw["roster"]]
    ticks = sorted(
        {r["video_ms"] for r in raw.get("route_hud", ()) if r["video_ms"] in times}
    )
    candidates, witnesses = {}, defaultdict(set)
    readings = raw["compact_life_readings"]
    counts = Counter((r["video_ms"], r["player_uid"]) for r in readings)
    for r in readings:
        uid, t, slot = r["player_uid"], r["video_ms"], r["slot_index"]
        if (
            (t, uid, slot) not in named
            or r.get("round_uid") != raw["frames"][0]["round_uid"]
            or counts[t, uid] != 1
            or not 0 <= slot < len(ids)
            or uid != ids[slot]
            or not 0.55 <= r.get("strict_red_fraction", 0) <= 1
        ):
            continue
        f = raw["frames"][times[t]]
        p = f["players"][slot]
        if not valid_minimap_frame(f) or p["life_state"] != "unknown":
            continue
        j = bisect_right(ticks, t)
        until = min(t + 200, ticks[j] if j < len(ticks) else inf)
        if until > first[uid] - 1000:
            continue
        candidates[t, slot] = until
        witnesses[slot].add(t)
    for stamp, uid, slot in named:
        if not 0 <= slot < len(ids) or ids[slot] != uid:
            continue
        f = raw["frames"][times[stamp]]
        p = f["players"][slot]
        if (
            valid_minimap_frame(f)
            and p["life_state"] == "alive"
            and p.get("life_observed_at_ms") == stamp
            and stamp < first[uid] - 1000
        ):
            witnesses[slot].add(stamp)
    return candidates, witnesses


def _unknown_unprotected(p):
    return (
        p["life_state"] == "unknown"
        and p.get("life_segment_id") is None
        and not p.get("provenance", {}).get("human_confirmed")
        and not any(
            p.get(k)
            for k in (
                "verified_life_return",
                "verified_displacement",
                "identity_conflict",
            )
        )
    )


def apply_readings(raw, routes, source, feed, death_events):
    """Apply to an already solved grid. Reject a mismatched grid before any edits."""
    report = dict(
        readings=len(raw["compact_life_readings"]),
        confirmed_readings=0,
        updated_player_frames=0,
        max_hold_ms=200,
        death_margin_ms=1000,
    )
    if not _eligible(raw, routes, source, feed):
        return dict(report, status="unsupported")
    frames = raw["frames"]
    times = [f["video_ms"] for f in frames]
    uids = [p["player_uid"] for p in raw["roster"]]
    rid = frames[0]["round_uid"]
    if (
        len(frames) != len(routes["frames"])
        or not all(isfinite(t) for t in times)
        or any(a >= b for a, b in pairwise(times))
        or any(
            a["video_ms"] != b["video_ms"]
            or a["round_uid"] != rid
            or b["round_uid"] != rid
            or any([p["player_uid"] for p in f["players"]] != uids for f in (a, b))
            for a, b in zip(frames, routes["frames"])
        )
    ):
        raise ValueError("Compact life readings require the original presentation grid")
    index = {t: i for i, t in enumerate(times)}
    first = _cutoffs(raw, routes, feed, death_events)
    candidates, witnesses = _group(raw, index, first)
    valid = [
        valid_minimap_frame(a) and valid_minimap_frame(b)
        for a, b in zip(frames, routes["frames"])
    ]

    def connected(a, b):
        lo, hi = sorted((index[a], index[b]))
        return all(valid[lo : hi + 1]) and all(
            times[i] - times[i - 1] <= 120 for i in range(lo + 1, hi + 1)
        )

    for (t, slot), until in candidates.items():
        if not any(0 < abs(s - t) <= 250 and connected(t, s) for s in witnesses[slot]):
            continue
        changed = 0
        for i in range(index[t], len(frames)):
            if (
                times[i] >= until
                or not valid[i]
                or (i > index[t] and times[i] - times[i - 1] > 120)
            ):
                break
            state = routes["frames"][i]["players"][slot]
            if not _unknown_unprotected(
                frames[i]["players"][slot]
            ) or not _unknown_unprotected(state):
                break
            if state.get("position_source") == "prior_only":
                continue
            state.update(
                life_state="alive",
                life_observed_at_ms=t,
                life_source="named_compact_red_bar",
            )
            state.pop("conditional_alive", None)
            changed += 1
        report["updated_player_frames"] += changed
        report["confirmed_readings"] += int(bool(changed))
    return dict(report, status="evaluated")
