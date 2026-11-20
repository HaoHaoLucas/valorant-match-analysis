"""Paired trajectory diagnostics at identical native frame and player keys."""

from collections import Counter
from math import dist, isfinite

from .trajectory_route_benchmark import metrics


def display(state):
    return (
        state
        if state.get("position") is not None
        else state.get("camera_gap_estimate") or state
    )


def source_validity(frame):
    flags = frame.get("validity") or {}
    if (
        "overlay_continuity_index" in frame
        and flags.get("source_picture_cut") is True
        and flags.get("cut") is False
        and frame.get("view_valid") is True
    ):
        flags = dict(flags, cut=True)
        del flags["source_picture_cut"]
        return False, flags
    return frame.get("view_valid"), flags


def compare(before, after, references):
    if (
        before["roster"] != after["roster"]
        or before["coordinate_space"] != after["coordinate_space"]
        or before.get("asset_id") != after.get("asset_id")
        or before["map_uid"] != after["map_uid"]
        or before["mode"] != after["mode"]
    ):
        raise ValueError("Incompatible route inputs")
    expected = {p["player_uid"] for p in before["roster"]}
    if len(expected) != len(before["roster"]):
        raise ValueError("Duplicate roster player")
    refs = {}
    for row in references:
        key = row["round_uid"], row["video_ms"], row["player_uid"]
        cohort = refs.setdefault(key, {})
        kind = row["kind"]
        if kind in cohort or row["player_uid"] not in expected:
            raise ValueError("Duplicate or unknown reference")
        target = row["position"]
        if (
            not isinstance(target, (list, tuple))
            or len(target) != 2
            or any(
                type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 100
                for v in target
            )
        ):
            raise ValueError("Expected finite plot-percent reference coordinates")
        cohort[kind] = row
    scored = []
    counts = Counter()
    sources = Counter()
    missing = [{}, {}]
    longest = [0, 0]
    segments = {}
    previous = None
    seen_rounds = set()
    for a, b in zip(before["frames"], after["frames"], strict=True):
        key = a["round_uid"], a["video_ms"]
        if (
            key != (b["round_uid"], b["video_ms"])
            or a["frame_id"] != b["frame_id"]
            or a.get("action_ms") != b.get("action_ms")
            or source_validity(a) != source_validity(b)
        ):
            raise ValueError("Native frame or validity changed")
        counts["display_validity_changed"] += (
            a.get("view_valid"),
            a.get("validity"),
        ) != (b.get("view_valid"), b.get("validity"))
        if previous is None or previous[0] != key[0]:
            if key[0] in seen_rounds:
                raise ValueError("Discontinuous round")
            seen_rounds.add(key[0])
            missing = [{}, {}]
            segments.clear()
        elif key[1] <= previous[1]:
            raise ValueError("Native timestamps must increase")
        previous = key
        old = {p["player_uid"]: p for p in a["players"]}
        new = {p["player_uid"]: p for p in b["players"]}
        if (
            old.keys() != new.keys()
            or old.keys() != expected
            or len(a["players"]) != len(old)
            or len(b["players"]) != len(new)
        ):
            raise ValueError("Player grid changed")
        complete = [True, True]
        live = 0
        for uid, p in old.items():
            q = new[uid]
            if (p["life_state"], p.get("life_segment_id")) != (
                q["life_state"],
                q.get("life_segment_id"),
            ):
                raise ValueError("Frozen life eligibility changed")
            segment = p.get("life_segment_id")
            if segments.get(uid) != segment:
                for lookup in missing:
                    lookup.pop(uid, None)
            segments[uid] = segment
            x, y = display(p), display(q)
            xy = x.get("position"), y.get("position")
            counts["player_frames"] += 1
            counts["state_changed"] += p != q
            counts["coordinates_changed"] += xy[0] != xy[1]
            counts["identity_status_changed"] += x.get("identity_status") != y.get(
                "identity_status"
            )
            counts["candidate_set_changed"] += set(
                x.get("identity_candidates") or []
            ) != set(y.get("identity_candidates") or [])
            counts["uncertainty_changed"] += x.get("uncertainty") != y.get(
                "uncertainty"
            ) or x.get("radius_percent") != y.get("radius_percent")
            counts["support_changed"] += (
                p.get("observation_ids"),
                p.get("support"),
            ) != (q.get("observation_ids"), q.get("support"))
            if x.get("position_source") != y.get("position_source"):
                sources[
                    f"{x.get('position_source')} -> {y.get('position_source')}"
                ] += 1
            if p["life_state"] != "dead":
                live += 1
                counts["eligible"] += 1
                counts["lost"] += xy[0] is not None and xy[1] is None
                counts["gained"] += xy[0] is None and xy[1] is not None
                measured = [
                    point is not None
                    and state.get("position_source") in ("observed", "tracked")
                    for point, state in zip(xy, (x, y))
                ]
                counts["lost_measurements"] += measured[0] and not measured[1]
                counts["gained_measurements"] += measured[1] and not measured[0]
                for j, point in enumerate(xy):
                    complete[j] &= point is not None
                    counts[("before_located", "after_located")[j]] += point is not None
                    if point is None:
                        start = missing[j].setdefault(uid, key[1])
                        longest[j] = max(longest[j], key[1] - start)
                    else:
                        missing[j].pop(uid, None)
            else:
                for lookup in missing:
                    lookup.pop(uid, None)
            for ref in refs.pop((*key, uid), {}).values():
                if p["life_state"] == "dead":
                    raise ValueError("Position reference belongs to a dead player")
                scored.append(
                    dict(
                        round_uid=key[0],
                        video_ms=key[1],
                        player_uid=uid,
                        kind=ref["kind"],
                        target=ref["position"],
                        before_position=xy[0],
                        after_position=xy[1],
                        before=dist(xy[0], ref["position"])
                        if xy[0] is not None
                        else None,
                        after=dist(xy[1], ref["position"])
                        if xy[1] is not None
                        else None,
                        before_source=x.get("position_source"),
                        after_source=y.get("position_source"),
                        before_identity=x.get("identity_status"),
                        after_identity=y.get("identity_status"),
                    )
                )
        if live:
            counts["eligible_frames"] += 1
            counts["all_before"] += complete[0]
            counts["all_after"] += complete[1]
    if refs:
        raise ValueError(f"{len(refs)} references outside the native timeline")
    summary = {}
    for kind in sorted({r["kind"] for r in scored}):
        rows = [r for r in scored if r["kind"] == kind]
        shared = [r for r in rows if r["before"] is not None and r["after"] is not None]
        summary[kind] = dict(
            before=metrics([r["before"] for r in rows]),
            after=metrics([r["after"] for r in rows]),
            paired={k: metrics([r[k] for r in shared]) for k in ("before", "after")},
        )
    return dict(
        counts=counts,
        source_transitions=sources,
        longest_missing_ms=longest,
        reference_metrics=summary,
        cells=scored,
    )


def main(argv=None):
    import argparse
    from pathlib import Path

    from .store import atomic_json
    from .trajectory_reconstruction import read, sha

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "references", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--allow-reconstruction-change",
        action="store_true",
        help="Compare deliberately different upstream reconstruction inputs",
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    inputs = []
    bundles = []
    for folder in (args.before, args.after):
        receipt = read(folder / "receipt.json")
        path = folder / "routes.json"
        if sha(path) != receipt["routes_sha256"]:
            raise ValueError("Route digest does not match export receipt")
        inputs.append(receipt)
        bundles.append(read(path))
    fields = ["config_sha256", "media_sha256", "search_sha256"]
    if not args.allow_reconstruction_change:
        fields.append("reconstruction_sha256")
    for field in fields:
        if inputs[0]["inputs"][field] != inputs[1]["inputs"][field]:
            raise ValueError(f"Changed comparison input: {field}")
    result = compare(*bundles, read(args.references))
    result["reconstruction_sha256"] = [
        r["inputs"]["reconstruction_sha256"] for r in inputs
    ]
    result["receipts"] = [
        sha(folder / "receipt.json") for folder in (args.before, args.after)
    ]
    result["references_sha256"] = sha(args.references)
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()
