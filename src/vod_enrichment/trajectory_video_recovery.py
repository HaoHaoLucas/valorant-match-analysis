"""Decode one registered broadcast round and export ten V2 routes and a replay."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import json
from pathlib import Path
import tempfile

import cv2
from .media_digest import media_sha256
from .alignment import segments_from
from .trajectory_pipeline import Options, audit_log, freeze
from .trajectory_decisions import Decisions
from .trajectory_observer_paths import (
    BASELINE_REQUIRED, CROWD_STAGES, EXPERIMENTS, NATIVE_PATHS, OBSERVER_CONTINUITY, OPENING_STAGES, PORTRAIT_STAGES, RELINK_STAGES, propose_paths,
)
from .trajectory_v2_continuity import reconcile
from . import media, smoke_layout
from . import trajectory_route_deaths as casualties
from . import trajectory_route_killfeed as killfeed
from .trajectory_alias_review import require_resolved
from . import trajectory_route_displacements as displacement
from .trajectory_upstream import detect_bundle, read, run as detect
from .trajectory_reconstruction import map_image, sha
from .trajectory_mirror_candidates import mirror_candidates
from .trajectory_route_export import resolve_v2_models, write_viewer
from .trajectory_route_appearance import nonlive_frame, valid
from .trajectory_route_surface import load
from .trajectory_video_hud import RoundHUD
from .trajectory_replay_intervals import scan as scan_replay
from .trajectory_replay_title import ReplayTitle
from .trajectory_v2 import (
    add_assignment_options, minimap_detection_filter, minimap_players, recover, withhold_outside_minimap,
    withhold_expired_observer_priors, withhold_unsupported_priors,
)
from .trajectory_v2_evidence import death_observations, supplement
from .trajectory_occlusion import predict_occluded_positions
from .trajectory_v2_vacated import withhold_vacated_priors
from .trajectory_v2_bracket_portraits import withhold_unsupported_brackets
from .trajectory_v2_life import guard_unknown_positions
from .trajectory_teleport import select_portal_switches
from .trajectory_v2_omen import (
    collect_teleport_gaps,
    existing_portal_evidence,
    resolve_teleport_gaps,
)
from .trajectory_v2_relocations import portrait_relocations
from . import trajectory_spike_carrier
from .hud_candidates import card_rect
from .trajectory_v2_team_groups import apply_team_groups, repair_isolated_brackets


def dump(path, data):
    # Reduce small writes on USB drives and shared filesystems without
    # constructing a second full route in memory.
    with path.open("w", encoding="utf-8", buffering=1024 * 1024) as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)


def video_hud_provenance(hud):
    if not isinstance(hud, dict) or hud.get("mode") not in ("video_only", "rib_assisted"):
        return False
    provenance = hud.get("provenance")
    if not isinstance(provenance, dict):
        return False
    allowed_inputs = {"round_interval", "map_roster_and_agents", "video_HUD_order"}
    visual_sources = ("named_health_bar", "supplied_hud", "unchanged_frozen_video_HUD")
    # The upstream detector retains the original life provenance under timeline_producer.
    producer = provenance
    while True:
        inputs = producer.get("external_inputs", [])
        if (producer.get("matched_replay_positions_used", False) is not False
                or ("life_source" in producer and producer["life_source"] not in visual_sources)
                or not isinstance(inputs, list)
                or any(not isinstance(item, str) or item not in allowed_inputs for item in inputs)):
            return False
        if "timeline_producer" not in producer:
            break
        producer = producer["timeline_producer"]
        if not isinstance(producer, dict):
            return False
    if hud["mode"] == "video_only":
        return True
    # Historical broadcast fixtures used an assisted roster, but measured life
    # from HUD cards. Require their explicit visual lineage before using life.
    return (provenance.get("matched_replay_positions_used") is False
            and bool(provenance.get("life_sha256"))
            and set(provenance.get("external_inputs", [])) == allowed_inputs)


def timeline(source, number, digest, hud=None, hud_options=None):
    if hud is not None and not video_hud_provenance(hud):
        raise ValueError("Production V2 requires video-only HUD evidence")
    video = Path(source["media_path"])
    mid = source["map_id"]
    rid = f"{mid}-r{number:03d}"
    start, end = source["intervals"][str(number)]
    image = map_image(source)
    if image is None:
        raise ValueError("Registered minimap artwork hash is required")
    reference = smoke_layout.template(
        image.stem, source["registration"], image.parents[3]
    )
    roster = source["roster"]
    uids = {p["player_uid"] for p in roster}
    if len(roster) != 10 or len(uids) != 10:
        raise ValueError("Expected ten distinct roster slots")
    frozen = {}
    if hud is not None:
        if (
            hud["provenance"]["media_sha256"] != digest
            or hud["map_uid"] != mid
            or hud["roster"] != roster
        ):
            raise ValueError("HUD evidence belongs to different media or roster")
        frozen = {round(f["video_ms"], 3): f for f in hud["frames"]}
        if len(frozen) != len(hud["frames"]):
            raise ValueError("Duplicate HUD timestamps")
    x, y, w, h = source["registration"]["rect"]
    if min(x, y) < 0 or min(w, h) <= 0:
        raise ValueError("Invalid native minimap crop")
    observer = None
    bar_votes = []
    if source.get("observer_hud") is not None:
        from .trajectory_observer_hud import ObserverHUD, confirm_names, resolve_team_bars
        observer = ObserverHUD(source["observer_hud"], roster, (hud_options or {}).get("team_bar_templates"))
    result = []
    prev = None
    prev_visible = False
    reader = RoundHUD(source, hud_options or {})
    spike_samples = {}
    last_spike_sample = None
    # The standard spike badge crop does not exist on name-over-HP cards.
    compact = source.get("hud_card_profile") == "name_over_hp"
    card_rects = (
        [card_rect(reader.layout, i) for i in range(len(roster))]
        if (hud_options or {}).get("read_spike_carrier") and reader.templates and not compact else []
    )
    live = source.get("live_spans_ms", {}).get(str(number), [[start, end]])
    replay = source.get("broadcast_replay_intervals_ms", {}).get(str(number), [])
    clock_rows = source.get("clock_segments", {}).get(str(number))
    clock_spans = segments_from(clock_rows) if clock_rows is not None else None
    starts = [s.video_start_ms for s in clock_spans or ()]
    title = ReplayTitle(source.get("replay_wordmarks", ())) if (hud_options or {}).get("read_replay_title") else None
    size = source["registration"].get("native_size")

    def registered_view(full):
        roi = full[y : y + h, x : x + w]
        fits = (x >= 0 and y >= 0 and roi.shape[:2] == (h, w)
                and (size is None or list(full.shape[:2][::-1]) == size))
        visible = fits and bool(smoke_layout.check(roi, reference)["coordinate_transform_valid"])
        return roi, fits, visible

    observed_replays = (scan_replay(video, start, end, title, lambda image: registered_view(image)[2])
                        if title is not None else [])
    excluded_replays = [*replay, *observed_replays]
    excluded_replays.extend(
        (s.video_start_ms, s.video_end_ms) for s in clock_spans or () if s.kind == "replay"
    )
    for t, full in media.frames(video, start, end + 0.001, fps=None):
        if result and t <= result[-1]["video_ms"]:
            raise ValueError("Non-monotonic native video")
        roi, fits, visible = registered_view(full)
        tiny = cv2.resize(roi, (32, 32), interpolation=cv2.INTER_AREA) if fits else None
        cut = prev is not None and tiny is not None and smoke_layout.is_cut(
            prev, tiny, registered_pair=visible and prev_visible)
        clock_kind = None
        if clock_spans is not None:
            index = bisect_right(starts, t) - 1
            clock_kind = (clock_spans[index].kind if index >= 0 and t < clock_spans[index].video_end_ms
                          else "missing")
        flags = dict(
            cut=cut,
            layout_valid=visible,
            registration_valid=visible,
            broadcast_replay=any(a <= t < b for a, b in excluded_replays)
            or not any(a - 0.001 <= t <= b + 0.001 for a, b in live)
            or clock_kind == "replay" or (title is not None and title.visible(full)),
        )
        if clock_kind is not None:
            flags["clock_span_kind"] = clock_kind
            visible &= clock_kind == "live"
        states = {u: dict(life_state="unknown", life_segment_id=None) for u in uids}
        if hud is not None:
            f = frozen.pop(round(t, 3), None)
            if f is None or f["round_uid"] != rid:
                raise ValueError("HUD timeline does not match native round timestamps")
            if (
                len(f["players"]) != 10
                or {p["player_uid"] for p in f["players"]} != uids
            ):
                raise ValueError("Incomplete HUD roster")
            flags["broadcast_replay"] |= bool(
                f.get("validity", {}).get("broadcast_replay")
            )
            flags["cut"] |= bool(f.get("validity", {}).get("cut"))
            visible &= bool(f["view_valid"])
            states = {
                p["player_uid"]: {
                    k: p.get(k)
                    for k in ("life_state", "life_segment_id", "life_observed_at_ms")
                }
                for p in f["players"]
            }
        prev, prev_visible = tiny, visible and not flags["broadcast_replay"]
        reader.observe(
            rid, t, full, visible and not flags["cut"], broadcast_replay=flags["broadcast_replay"]
        )
        if hud is None:
            states.update(reader.life)
        else:
            for uid, state in states.items():
                reading = reader.life.get(uid, {})
                if state["life_observed_at_ms"] == f["video_ms"]:
                    state["life_observed_at_ms"] = t
                if (
                    state["life_state"] == "alive"
                    and reading.get("life_state") == "alive"
                    and reading.get("life_observed_at_ms") == t
                ):
                    state["life_observed_at_ms"] = t
        result.append(
            dict(
                video_ms=t,
                round_uid=rid,
                frame_id=f"{rid}:{t:.6f}",
                view_valid=visible
                and not flags["cut"]
                and not flags["broadcast_replay"],
                validity=flags,
                players=[
                    dict(player_uid=p["player_uid"], **states[p["player_uid"]])
                    for p in roster
                ],
            )
        )
        if not result[-1]["view_valid"]:
            last_spike_sample = None
        elif card_rects and (last_spike_sample is None or t - last_spike_sample >= 99.999):
            last_spike_sample = t
            spike_samples[t] = trajectory_spike_carrier.observe(
                full, roi, roster, reader.templates, card_rects, source, rid, t
            )
        if observer and result[-1]["view_valid"]:
            uid, votes = observer.read(full, t)
            if uid:
                result[-1]["_pov_name"] = uid
            bar_votes.extend(votes)
    if (
        frozen
        or not result
        or result[0]["video_ms"] - start > 350
        or end - result[-1]["video_ms"] > 350
    ):
        raise ValueError("Video does not cover the configured round or HUD endpoints")
    mapping = reader.mapping()
    if observer:
        confirm_names(result)
        resolve_team_bars(mapping, bar_votes, roster)
    return dict(
        asset_id=digest[:24],
        map_uid=mid,
        mode="video_only",
        coordinate_space="plot_percent",
        roster=roster,
        frames=result,
        broadcast_replay_intervals_ms=sorted(excluded_replays),
        route_hud=hud.get("route_hud", []) if hud else reader.slots,
        **({"compact_life_readings": reader.compact_life_readings}
           if hud is None and compact and (hud_options or {}).get("collect_compact_life") is True else {}),
        return_cards=reader.return_cards if (hud_options or {}).get("observe_returns") else {},
        spike_carrier_samples=spike_samples,
        hud_mapping=mapping,
        provenance=dict(
            media_sha256=digest,
            matched_replay_positions_used=False,
            life_source="supplied_hud" if hud else "named_health_bar",
            **({"hud_card_profile": "name_over_hp"} if compact else {}),
        ),
    )


def constrain_life(bundle, evidence):
    """A confirmed death persists until fresh positive HUD evidence shows a return."""
    # Supplied named HUD timelines can have positive dead readings even when
    # the kill banner is obscured. Carry a sustained reading into unknown HUD
    # frames until the HUD or a new life segment supplies contrary evidence.
    for slot, member in enumerate(bundle["roster"]):
        start = last = life = None
        confirmed = False
        for frame in bundle["frames"]:
            state = frame["players"][slot]
            if state["player_uid"] != member["player_uid"]:
                state = next(p for p in frame["players"] if p["player_uid"] == member["player_uid"])
            t = frame["video_ms"]
            segment = state.get("life_segment_id")
            if state["life_state"] == "alive" or (segment and life and segment != life):
                confirmed = False
            if segment:
                life = segment
            if state["life_state"] == "dead" and valid(frame):
                if start is None or t - last > 350:
                    start = t
                last = t
                confirmed |= t - start >= 600
            else:
                start = None
            if confirmed and state["life_state"] == "unknown":
                state.update(life_state="dead", life_segment_id=None, life_source="sustained_named_hud_death",
                             position=None, position_source=None, observation_ids=[], identity_status="assigned",
                             conditional_alive=False, break_before=True)
    killfeed.apply(bundle, evidence, fresh_return=True)


def sage_returns(bundle, feed):
    """Confirm a named living -> gray -> living HUD sequence across a named death."""
    cards = bundle.pop("return_cards", {})
    events = []
    for slot, member in enumerate(bundle["roster"]):
        uid = member["player_uid"]
        if uid not in cards or not killfeed.has_sage_teammate(bundle["roster"], member):
            continue
        victim_events = (e for e in feed["events"] if e["player_uid"] == uid)
        kills = [e["video_ms"] for e in killfeed.distinct_victim_kills(victim_events)]
        for death, stop in zip(kills, [*kills[1:], float("inf")]):
            samples = cards[uid]
            if not any(death-3000 <= t < death and v == "living_bar" for t, v in samples.items()):
                continue
            gray = []
            living = []
            confirmed_gray = False
            for frame in bundle["frames"]:
                t = frame["video_ms"]
                if not death <= t < stop:
                    continue
                flags = frame.get("validity", {})
                if not valid(frame):
                    # Skip a registration dropout. The next positive observation
                    # must still be within the normal 350 ms evidence gap.
                    if (not flags.get("cut") and not nonlive_frame(frame)
                            and flags.get("registration_valid") is False):
                        continue
                    if nonlive_frame(frame) or flags.get("cut"):
                        confirmed_gray = False
                    living.clear()
                    gray.clear()
                    continue
                if t not in samples:
                    continue
                cue = samples[t]
                for run, expected in ((gray, "gray_portrait"), (living, "living_bar")):
                    if cue != expected or (run and t-run[-1] > 350):
                        run.clear()
                    if cue == expected:
                        run.append(t)
                if gray and gray[-1]-gray[0] >= 600:
                    confirmed_gray = True
                if confirmed_gray and living and living[0]-death >= 2000 and living[-1]-living[0] >= 600:
                    start = living[0]
                    events.append(dict(kind="life_return", verified=True, player_uid=uid,
                                       asset_id=bundle["asset_id"], round_uid=frame["round_uid"],
                                       video_ms=start, evidence_id=f"life-return:{uid}:{start:.6f}",
                                       killfeed_ms=death, hud_witness_ms=living.copy(),
                                       source="named_kill_then_restored_card"))
                    break
            else:
                continue
            # Supply fresh positive readings to the existing latch. The next
            # named kill starts its own interval even when its banner persists.
            last_witness = float("-inf")
            for frame in bundle["frames"]:
                t = frame["video_ms"]
                if not start <= t < stop:
                    continue
                state = frame["players"][slot]
                if state["player_uid"] != uid:
                    state = next(p for p in frame["players"] if p["player_uid"] == uid)
                if not valid(frame):
                    last_witness = float("-inf")
                    continue
                if t in samples:
                    last_witness = t if samples[t] == "living_bar" else float("-inf")
                if t == start:
                    state["verified_return_from_kill_ms"] = death
                if t-last_witness <= 350:
                    state.update(life_state="alive", life_observed_at_ms=last_witness)
                if state["life_state"] != "dead" and not state.get("life_segment_id"):
                    state["life_segment_id"] = events[-1]["evidence_id"]
    return events


def clove_returns(bundle, feed):
    """A named kill and sustained fresh living HUD readings bound a new life."""
    events = []
    frames = bundle["frames"]
    times = [f["video_ms"] for f in frames]
    for member in bundle["roster"]:
        if member["agent"].lower() != "clove":
            continue
        uid = member["player_uid"]
        states = [next(p for p in f["players"] if p["player_uid"] == uid) for f in frames]
        kills = [e["video_ms"] for e in killfeed.distinct_victim_kills(
            e for e in feed["events"] if e["player_uid"] == uid
        )]
        for lo, hi in zip(kills, [*kills[1:], float("inf")]):
            start, stop = (bisect_left(times, t - .001) for t in (lo, hi))
            if start >= stop:
                continue
            indices = killfeed.fresh_return_witnesses(frames, states, start, stop, kill_ms=lo)
            if not indices:
                continue
            witnesses = [times[i] for i in indices]
            events.append(
                dict(
                    kind="life_return",
                    verified=True,
                    player_uid=uid,
                    asset_id=bundle["asset_id"],
                    round_uid=frames[start]["round_uid"],
                    video_ms=witnesses[0],
                    evidence_id=f"life-return:{uid}:{witnesses[0]:.6f}",
                    killfeed_ms=lo,
                    hud_witness_ms=witnesses,
                    source="named_kill_then_living_hud",
                )
            )
    return events


def collect_life_returns(bundle, feed, *, deaths, movements):
    """Use one native return onset per victim and distinct kill."""
    if deaths:
        restored = sage_returns(bundle, feed)
    else:
        bundle.pop("return_cards", None)
        restored = []
    if not movements:
        return restored
    # Keep the complete native card witness list on collisions, never the
    # one-frame marker that the HP reader sees after the restoration.
    cards = {(e["player_uid"], e["killfeed_ms"]): e for e in restored}
    events = [cards.pop((e["player_uid"], e["killfeed_ms"]), e)
              for e in clove_returns(bundle, feed)]
    return events + list(cards.values())


def _portal_exit_points(routes, evidence_ids):
    return {
        (p["player_uid"], frame["video_ms"]): (p["position"], p["observation_ids"])
        for frame in routes["frames"]
        for p in frame["players"]
        if p.get("method") == "v2_native_portal_exit"
        and evidence_ids.intersection(p.get("observation_ids", ()))
    }


def _resolve_deferred_portals(raw, routes, position_stats, direct, source, solve, finish_positions):
    """Publish optional direct readings only when they preserve the strong gate pass."""
    strong = position_stats[0]
    with_strong = dict(raw, visual_relocations=raw["visual_relocations"] + strong)
    gaps = collect_teleport_gaps(routes, with_strong, source, portals_only=True)
    accepted, gap_ids = select_portal_switches(
        direct, [plan[3] for plan in gaps], existing_portal_evidence(routes, with_strong),
        [frame["video_ms"] for frame in routes["frames"]],
    )
    if not accepted:
        return routes, position_stats, [], gap_ids

    # The strong reader must run again before its evidence is placed into the
    # raw events. Solver-level displacement marks would suppress its exit trace.
    tentative = dict(raw, visual_relocations=raw["visual_relocations"] + accepted)
    solved = solve(tentative)
    solved_stats = finish_positions(tentative, solved)
    if strong:
        regenerated = {e["evidence_id"]: e for e in solved_stats[0]}
        strong_ids = {e["evidence_id"] for e in strong}
        if (
            any(regenerated.get(e["evidence_id"]) != e for e in strong)
            or _portal_exit_points(routes, strong_ids) != _portal_exit_points(solved, strong_ids)
        ):
            return routes, position_stats, [], gap_ids
    return solved, solved_stats, accepted, gap_ids

def recover_positions(raw, *, source, scope, colors, feed, returns, bundle, options, pins=None, audit=None,
                      experiments=(), baseline=None):
    """Run all post-detector stages on an isolated, mutable copy of a round."""
    if set(experiments) - EXPERIMENTS:
        raise ValueError("Unknown trajectory experiment")
    if set(experiments).intersection(CROWD_STAGES) and not set(OPENING_STAGES) <= set(experiments):
        raise ValueError("Crowd recovery requires all opening stages")
    if set(experiments).intersection(OPENING_STAGES) and not set(RELINK_STAGES) <= set(experiments):
        raise ValueError("Opening recovery requires all relinking stages")
    if set(experiments).intersection(RELINK_STAGES) and not set(PORTRAIT_STAGES) <= set(experiments):
        raise ValueError("Relinking requires all portrait stages")
    if set(experiments).intersection(PORTRAIT_STAGES) and "anchor-recovery" not in experiments:
        raise ValueError("Portrait recovery requires anchor-recovery")
    if "anchor-recovery" in experiments and "hidden-teammate" not in experiments:
        raise ValueError("Anchor recovery requires hidden-teammate")
    if "hidden-teammate" in experiments and "overlap-chain" not in experiments:
        raise ValueError("Hidden teammate recovery requires overlap-chain")
    if "overlap-chain" in experiments and "overlap-recovery" not in experiments:
        raise ValueError("Overlap chain requires overlap-recovery")
    if "overlap-recovery" in experiments and "reacquisition" not in experiments:
        raise ValueError("Overlap recovery requires reacquisition")
    if "reacquisition" in experiments and "sustained" not in experiments:
        raise ValueError("Reacquisition requires sustained recovery")
    if "sustained" in experiments and "continuity" not in experiments:
        raise ValueError("Sustained recovery requires continuity")
    native_observations = None
    if "continuity" in experiments:
        if scope is not None:
            raise ValueError("Continuity requires the full observer minimap")
        if baseline is None:
            raise ValueError("Continuity requires the frozen baseline route")
        from .trajectory_focus_evidence import verify_focus

        from .trajectory_surface_evidence import exclude_surface_anchors

        focus = verify_focus(raw, baseline, source)
        surface = load(source, raw["frames"])
        surface_exclusions = exclude_surface_anchors(raw, baseline, source, surface=surface)
    if NATIVE_PATHS.intersection(experiments) or "continuity" in experiments:
        from copy import deepcopy
        # Portrait lookback can overwrite votes and add synthetic boxes.
        native_observations = deepcopy(raw["observations"])
    marks = None
    if {"static-marks", "template-marks"} <= set(experiments):
        raise ValueError("Choose one static mark policy")
    if {"static-marks", "template-marks"}.intersection(experiments):
        from .trajectory_static_marks import StaticMarks
        if baseline is None:
            raise ValueError("Static marks require the frozen baseline route")
        marks = StaticMarks(raw, baseline, template_source=source if "template-marks" in experiments else None)
    decoys = []
    if "decoy-votes" in experiments:
        from .trajectory_decoys import review_decoys, suppress_decoys, withhold_conflicting_locations
        if baseline is None:
            raise ValueError("Decoy votes require a frozen baseline route")
        decoys = review_decoys(raw, baseline, source)
        if native_observations is None and any(d.get("reappearance") for d in decoys):
            from copy import deepcopy
            native_observations = deepcopy(raw["observations"])
    pins = dict(pins or {})
    threads = pins.pop("killfeed_decode_threads", 1)
    deaths, hud_only_deaths = options.deaths, options.hud_only_deaths
    movements, team_groups = options.movements, options.team_groups
    team_color_chain, lookback = options.team_color_chain, options.lookback
    overlap_arcs, bridge_dropouts = options.overlap_arcs, options.bridge_dropouts
    scoring, speed_window = options.scoring, options.speed_window
    if scope is not None:
        raw["minimap_team_uid"] = source["minimap_team_uid"]
        rejected_ids = set()
        admits = minimap_detection_filter(raw, scope)
        for observation in raw["observations"]:
            kept = []
            for d in observation["detections"]:
                if admits(d):
                    kept.append(d)
                else:
                    rejected_ids.add(d["detection_id"])
                    # An unbound native box can make a motion link ambiguous.
                    observation.setdefault("excluded_native_centers", []).append({
                        "detection_id": d["detection_id"], "center_px": d.get("center_px")
                    })
            observation["detections"] = kept
        withhold_outside_minimap(raw["frames"], scope, rejected_ids)
    if team_color_chain:
        colors = raw["hud_mapping"]
    events = (
        displacement.find(
            raw,
            source,
            raw["route_hud"],
            special_banners=feed.get("special_banners", []),
        )
        if movements
        else []
    )
    if scope is not None:
        events = [e for e in events if e["player_uid"] in scope]
    raw["visual_relocations"] = events + returns
    if "continuity" not in experiments:
        surface = load(source, raw["frames"])

    temporal_history = []
    weak_history = []

    def solve(input_raw):
        result = recover(input_raw, surface, bridge_dropouts=bridge_dropouts,
                         scoring=scoring, speed_window=speed_window, audit=audit,
                         temporal_votes="temporal" in experiments,
                         weak_tracks="weak-tracks" in experiments)
        if "weak-tracks" in experiments:
            weak_history.append(result["solver"]["rejected_weak_tracks"])
        if "temporal" in experiments:
            temporal_history.append(result["solver"]["temporal_votes"])
        if audit:
            audit.snapshot("solver", result)
        return result

    routes = solve(raw)
    # Frame-local assignments can place a victim on a different portrait.
    # Use the independently solved track before introducing casualty anchors.
    death_events = (
        casualties.measure(routes, source, feed, surface, observations=raw["observations"])
        if deaths else []
    )
    disputed = withhold_conflicting_locations(death_events, decoys) if decoys else 0
    anchors = death_observations(raw, death_events, source["avatar_diameter_px"])
    if decoys:
        suppress_decoys(raw["observations"], decoys)
        if native_observations is not None:
            suppress_decoys(native_observations, decoys)
    if anchors or decoys:
        routes = solve(raw)
    counts = {}
    if lookback or overlap_arcs:
        counts = supplement(
            raw,
            routes,
            source,
            surface,
            lookback=lookback,
            overlap_arcs=overlap_arcs,
            mapping=colors,
            reject_portrait=marks.reject_portrait if marks and marks.sites else None,
            excluded_seeds=(marks.excluded_seeds if marks else set())
                            | {did for item in decoys for did in item["suppressed_ids"]},
        )
        if any(
            counts[k]
            for k in ("lookback_added", "lookback_confirmed", "arcs_added")
        ):
            if decoys:
                suppress_decoys(raw["observations"], decoys)
            routes = solve(raw)
    direct = (
        portrait_relocations(
            raw, source, raw["visual_relocations"], defer_portals=True, routes=routes
        )
        if movements else []
    )
    if scope is not None:
        direct = [e for e in direct if e["player_uid"] in scope]
    switches = [event for event in direct if not event.get("portal")]
    deferred_portals = [event for event in direct if event.get("portal")]
    if switches:
        raw["visual_relocations"].extend(switches)
        routes = solve(raw)

    def finish_positions(input_raw, routes):
        decisions = Decisions(routes, audit)
        group_points = decisions.apply("groups", apply_team_groups, input_raw, routes, source) if team_groups else 0
        withheld = decisions.apply("life", guard_unknown_positions, routes) if deaths or hud_only_deaths else 0
        unbound_points = decisions.apply("mirror", mirror_candidates, input_raw, routes) if team_color_chain and scope is None else 0
        decisions.apply("scope", withhold_outside_minimap, routes["frames"], scope)
        portals = decisions.apply("reconcile", reconcile, routes, source, surface, movements=movements)
        if scope is not None:
            portals = [e for e in portals if e["player_uid"] in scope]
        bracket_points = decisions.apply("isolated_brackets", repair_isolated_brackets, input_raw, routes, source) if team_groups else 0
        decisions.apply("scope", withhold_outside_minimap, routes["frames"], scope)
        return portals, group_points, withheld, unbound_points, bracket_points

    position_stats = finish_positions(raw, routes)
    allowed_portal_ids = None
    if deferred_portals:
        routes, position_stats, accepted, allowed_portal_ids = _resolve_deferred_portals(
            raw, routes, position_stats, deferred_portals, source, solve, finish_positions,
        )
        if audit:
            audit.snapshot("portals_accepted" if accepted else "portals_rejected", routes)
        switches.extend(accepted)
        raw["visual_relocations"].extend(accepted)
    portal_events, group_points, withheld, unbound_points, bracket_points = position_stats
    raw["visual_relocations"].extend(portal_events)
    gap_switches = (
        resolve_teleport_gaps(routes, raw, source, allowed_portal_ids=allowed_portal_ids)
        if movements else []
    )
    if scope is not None:
        gap_switches = [e for e in gap_switches if e["player_uid"] in scope]
        Decisions(routes, audit).apply("scope", withhold_outside_minimap, routes["frames"], scope)
    if audit:
        audit.snapshot("teleports", routes)
    confirmed = [e for e in gap_switches if e["verified"]]
    possible = [e for e in gap_switches if not e["verified"]]
    raw["visual_relocations"].extend(confirmed)
    raw["possible_visual_relocations"] = possible
    decisions = Decisions(routes, audit)
    unsupported_brackets = decisions.apply("unsupported_brackets", withhold_unsupported_brackets, routes, source, raw)
    unsupported_priors = decisions.apply("unsupported_priors", withhold_unsupported_priors, routes)
    vacated_priors = decisions.apply("vacated_priors", withhold_vacated_priors, routes, raw, source)
    spike_regions = decisions.apply("carrier_regions", trajectory_spike_carrier.apply_regions, routes, bundle["spike_carrier_samples"], scope)
    occluded_points = decisions.apply("occluded", predict_occluded_positions, routes, raw, source, surface)
    expired_priors = decisions.apply("expiry", withhold_expired_observer_priors, routes, raw)
    receipt = dict(
        pipeline="v2",
        expired_observer_prior_points_withheld=expired_priors,
        occluded_peer_prediction_points=occluded_points,
        unsupported_prior_points_withheld=unsupported_priors,
        vacated_prior_points_withheld=vacated_priors,
        minimap_team_uid=raw.get("minimap_team_uid"),
        broadcast_replay_frames=sum(f["validity"].get("broadcast_replay", False) for f in raw["frames"]),
        registration={key: source["registration"].get(key)
                      for key in ("overview_sha256", "method", "status", "landmark_p95_px")},
        clock_span_frames=dict(Counter(f["validity"]["clock_span_kind"] for f in raw["frames"]
                                       if "clock_span_kind" in f["validity"])),
        reacquired_portals=len(portal_events),
        unknown_positions_withheld=withheld,
        portrait_switches=len(switches),
        local_portrait_switches=sum(e["source"] == "local_native_portrait_switch" for e in switches),
        omen_portrait_boundaries=sum(e["source"] == "native_omen_portrait_boundary" for e in confirmed),
        teleport_portrait_boundaries=len(confirmed),
        possible_visual_relocations=len(possible),
        team_color_chain=team_color_chain,
        team_color_chain_version=1 if team_color_chain else None,
        unbound_track_points=unbound_points,
        team_groups=team_groups,
        visible_team_group_points=group_points,
        repaired_bracket_points=bracket_points,
        unsupported_bracket_points_withheld=unsupported_brackets,
        spike_carrier_regions=spike_regions,
        round_uid=raw["frames"][0]["round_uid"],
        **pins,
        native_frames=len(routes["frames"]),
        visible_frames=sum(f["view_valid"] for f in raw["frames"]),
        death_constraints=deaths,
        hud_only_death_constraints=hud_only_deaths,
        movements=movements,
        killfeed_status=feed["status"],
        killfeed_decode_threads=threads,
        killfeed_events=len(feed["events"]),
        named_pov_observations=sum("named_pov_evidence" in d for o in raw["observations"] for d in o["detections"]),
        death_locations=sum(e["position"] is not None for e in death_events),
        death_portrait_observations=anchors,
        verified_relocations=len(events) + len(switches) + len(portal_events) + len(confirmed),
        confirmed_life_returns=len(returns),
        lookback=lookback,
        overlap_arcs=overlap_arcs,
        bridge_dropouts=bridge_dropouts,
        scoring=scoring,
        speed_window_ms=speed_window,
        **counts,
    )
    if experiments:
        providers = {}
        if marks and marks.sites and native_observations is not None:
            marks.protect_native(native_observations)
        native = dict(raw, observations=native_observations)
        if native_observations is not None:
            providers.update(propose_paths(native, routes, surface=surface, experiments=experiments, source=source))
        if "decoy-votes" in experiments:
            if any(d.get("reappearance") for d in decoys):
                from .trajectory_survivor_paths import propose_survivors
                providers["survivor-paths"] = propose_survivors(
                    native, routes, source, surface=surface, reviews=decoys
                )
            receipt["decoy_reviews"] = decoys
            receipt["disputed_death_locations"] = disputed
        if "overlap" in experiments:
            from .trajectory_local_overlap import resolve_local_overlaps
            providers["overlap"] = resolve_local_overlaps(raw, routes, surface=surface)
        if "regions" in experiments:
            from .trajectory_gap_regions import propose_gap_regions
            providers["regions"] = propose_gap_regions(raw, routes, surface=surface)
        receipt["experiments"] = sorted(set(experiments))
        if marks:
            receipt["static_marks"] = marks.report()
        if weak_history:
            receipt["weak_track_history"] = weak_history
        if temporal_history:
            receipt["temporal_solve_history"] = temporal_history
        receipt["alternative_decisions"] = decisions.alternatives(
            providers, native=native, source=source, surface=surface
        )
        if "continuity" in experiments:
            from .trajectory_branch_paths import refine

            receipt["continuity"] = decisions.apply(
                "continuity", refine, native, routes, source, surface=surface
            )
            receipt["continuity"]["focus"] = focus
            receipt["continuity"]["outside_surface"] = surface_exclusions
            if audit:
                audit.emit("continuity", **receipt["continuity"])
            if "sustained" in experiments:
                from .trajectory_sustained import repair

                receipt["sustained"] = decisions.apply(
                    "sustained", repair, native, routes, source, surface=surface
                )
                if audit:
                    audit.emit("sustained", **receipt["sustained"])
            if "reacquisition" in experiments:
                from .trajectory_reacquisition import repair as reacquire

                receipt["reacquisition"] = decisions.apply(
                    "reacquisition", reacquire, native, routes, source, surface=surface
                )
                if audit:
                    audit.emit("reacquisition", **receipt["reacquisition"])
            if "overlap-recovery" in experiments:
                from .trajectory_overlap_recovery import repair as recover_overlap

                receipt["overlap_recovery"] = decisions.apply(
                    "overlap_recovery", recover_overlap, native, routes, source, surface=surface
                )
                if audit:
                    audit.emit("overlap_recovery", **receipt["overlap_recovery"])
            if "overlap-chain" in experiments:
                from .trajectory_overlap_chain import repair as recover_chain

                receipt["overlap_chain"] = decisions.apply(
                    "overlap_chain", recover_chain, native, routes, source, surface=surface
                )
                if audit:
                    audit.emit("overlap_chain", **receipt["overlap_chain"])
            if "hidden-teammate" in experiments:
                from .trajectory_hidden_teammate import repair as recover_hidden

                receipt["hidden_teammate"] = decisions.apply(
                    "hidden_teammate", recover_hidden, native, routes, source, surface=surface
                )
                if audit:
                    audit.emit("hidden_teammate", **receipt["hidden_teammate"])
            if "anchor-recovery" in experiments:
                from .trajectory_anchor_recovery import repair as recover_anchors

                receipt["anchor_recovery"] = decisions.apply(
                    "anchor_recovery", recover_anchors, native, routes, source, surface=surface
                )
                if audit:
                    audit.emit("anchor_recovery", **receipt["anchor_recovery"])
            if set(experiments).intersection(PORTRAIT_STAGES):
                from .trajectory_yoru_tracks import repair as yoru_tracks
                from .trajectory_candidate_paths import repair as candidate_paths
                from .trajectory_companion_gaps import repair as companion_gaps

                from .trajectory_static_recovery import repair as static_recovery
                from .trajectory_disputed_chain import repair as disputed_chain
                from .trajectory_crowd_relink import repair as crowd_relink
                from .trajectory_long_bridge import repair as long_bridge

                from .trajectory_opening_group import repair as opening_group
                from .trajectory_opening_reconnect import repair as opening_reconnect
                from .trajectory_opening_approach import repair as opening_approach

                from .trajectory_track_mirror import repair as track_mirror
                from .trajectory_track_mixed import repair as track_mixed
                from .trajectory_track_bracket import repair as track_bracket
                from .trajectory_track_departure import repair as track_departure
                from .trajectory_track_overlap import repair as track_overlap
                from .trajectory_track_outage import repair as track_outage
                from .trajectory_track_spawn import repair as track_spawn
                from .trajectory_track_return import repair as track_return
                from .trajectory_track_shift import repair as track_shift
                from .trajectory_track_group import repair as track_group
                from .trajectory_track_cover import repair as track_cover

                # Correct disputed assignments first. Gap recovery rechecks
                # ownership against the resulting route before filling holes.
                for stage, repair in (
                    ("yoru-tracks", yoru_tracks),
                    ("candidate-paths", candidate_paths),
                    ("companion-gaps", companion_gaps),
                    ("static-recovery", static_recovery),
                    ("disputed-chain", disputed_chain),
                    ("crowd-relink", crowd_relink),
                    ("long-bridge", long_bridge),
                    ("opening-group", opening_group),
                    ("opening-reconnect", opening_reconnect),
                    ("opening-approach", opening_approach),
                    ("track-mirror", track_mirror),
                    ("track-mixed", track_mixed),
                    ("track-bracket", track_bracket),
                    ("track-departure", track_departure),
                    ("track-overlap", track_overlap),
                    ("track-outage", track_outage),
                    ("track-spawn", track_spawn),
                    ("track-return", track_return),
                    ("track-shift", track_shift),
                    ("track-group", track_group),
                    ("track-cover", track_cover),
                ):
                    if stage not in experiments:
                        continue
                    field = stage.replace("-", "_")
                    receipt[field] = decisions.apply(
                        field, repair, native, routes, source, surface=surface
                    )
                    if audit:
                        audit.emit(field, **receipt[field])
    if "compact_life_readings" in raw and scope is None:
        from .trajectory_compact_life import apply_readings

        receipt["compact_life"] = apply_readings(raw, routes, source, feed, death_events)
        if audit:
            audit.snapshot("compact_life", routes)
            audit.emit("compact_life", **receipt["compact_life"])
    return routes, death_events, receipt


def recover_with_reference(raw, *, experiments, audit, baseline=None, **context):
    """Solve the original V2 reference in memory when it isn't already frozen."""
    if baseline is None and BASELINE_REQUIRED.intersection(experiments):
        from copy import deepcopy

        # Both solves mutate observations. Only the published pass contributes
        # to the decision trace and receives optional post-solve HUD readings.
        original = deepcopy(raw)
        original.pop("compact_life_readings", None)
        baseline, events, receipt = recover_positions(original, **deepcopy(context))
        baseline["death_events"] = events
        baseline["provenance"]["video_recovery"] = receipt
        del original
    return recover_positions(raw, experiments=experiments, baseline=baseline, audit=audit, **context)


def _write_round(stage, raw, routes, source, feed, death_events, receipt, evidence_digest=None):
    raw["killfeed_evidence"] = feed
    routes["death_events"] = death_events
    routes["provenance"]["video_recovery"] = receipt
    dump(stage / "raw.json", raw)
    dump(stage / "routes.json", routes)
    receipt["routes_sha256"] = sha(stage / "routes.json")
    if evidence_digest:
        receipt["evidence_sha256"] = evidence_digest
    if (stage / "decisions.jsonl.gz").exists():
        receipt["decisions_sha256"] = sha(stage / "decisions.jsonl.gz")
    dump(stage / "receipt.json", receipt)
    write_viewer(stage / "routes.html", raw, routes, source)


def run(
    video,
    config,
    map_id,
    number,
    models,
    output,
    *,
    mapping=None,
    hud=None,
    pipeline="v2",
    media_digests=None,
    lookback=True,
    overlap_arcs=False,
    deaths=None,
    movements=True,
    bridge_dropouts=False,
    team_groups=True,
    team_color_chain=True,
    killfeed_decode_threads=1,
    scoring="weighted_sum",
    speed_window=2000,
    device="cpu",
    capture_evidence=False,
    compact_life=False,
    observer_continuity=True,
):
    if capture_evidence and pipeline != "v2":
        raise ValueError("Evidence capture requires V2")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    source = read(config)["sources"][map_id].copy()
    override = source.get("round_layouts", {}).get(str(number), {})
    allowed = {"registration", "name_templates", "avatar_diameter_px", "crop_margin",
               "hud_layout", "hud_card_profile", "killfeed_layout", "minimap_team_uid",
               "replay_wordmarks", "observer_hud"}
    if set(override) - allowed:
        raise ValueError("Unknown round layout field")
    source.update(override)
    hud_only_deaths = pipeline == "v2" and deaths is None and source.get("killfeed_layout", {}) is None
    if deaths is None:
        deaths = source.get("killfeed_layout", {}) is not None
    video = Path(video).resolve()
    if pipeline == "legacy" and source.get("minimap_team_uid") is not None:
        raise ValueError("minimap_team_uid requires V2")
    if pipeline == "legacy" and hud:
        from .trajectory_route_export import run as export
        if Path(source["media_path"]).resolve() != video:
            raise ValueError("Legacy reconstruction requires a matching source video")
        return export(hud, config, output, round_uid=f"{map_id}-r{number:03d}",
                      pipeline="legacy", media_digests=media_digests)
    if pipeline not in ("v2", "legacy"):
        raise ValueError("Unknown route pipeline")
    if pipeline == "v2":
        models = resolve_v2_models(models, config, source)
    if not models:
        raise ValueError("Native detection requires a broadcast model manifest (--models)")
    digest = media_sha256(video, media_digests)
    if source.get("media_sha256", digest) != digest or source["map_id"] != map_id:
        raise ValueError("Video/config mismatch")
    source["media_path"] = str(video)
    model_manifest = read(models)
    hud_options = dict(model_manifest.get("hud_options", {}))
    hud_options.pop("collect_compact_life", None)
    if compact_life and pipeline == "v2" and hud is None and deaths:
        hud_options["collect_compact_life"] = True
    if source.get("observer_hud") and "team_bars" in source["observer_hud"]:
        hud_options["team_bar_templates"] = {
            key: {**entry, "path": (Path(models).parent / entry["path"]).resolve()}
            for key, entry in model_manifest.get("team_bar_templates", {}).items()
        }
    for field in ("layout", "dependency"):
        if field in hud_options:
            hud_options[field] = str(
                (Path(models).parent / hud_options[field]).resolve()
            )
    if source.get("hud_layout"):
        hud_options["layout"] = str((Path(config).parent / source["hud_layout"]).resolve())
    hud_options["read_replay_title"] = pipeline == "v2"
    hud_options["read_spike_carrier"] = pipeline == "v2"
    hud_options["observe_returns"] = pipeline == "v2" and deaths
    hud_bundle = read(hud) if hud else None
    bundle = timeline(
        source,
        number,
        digest,
        hud_bundle,
        hud_options,
    )
    if source.get("minimap_team_uid") is not None:
        bundle["minimap_team_uid"] = source["minimap_team_uid"]
    scope = minimap_players(bundle)
    rid = bundle["frames"][0]["round_uid"]
    colors = (
        read(mapping)
        if mapping
        else source.get("team_mappings", {}).get(str(number), bundle["hud_mapping"])
    )
    if colors["round_uid"] != rid:
        raise ValueError("Color mapping belongs to another round")
    if killfeed_decode_threads < 0:
        raise ValueError("killfeed_decode_threads must be nonnegative")

    def scan_feed():
        if killfeed_decode_threads:
            scanned = killfeed.scan(bundle, source, decode_threads=killfeed_decode_threads)
        else:
            scanned = killfeed.scan(bundle, source)
        require_resolved(scanned, bundle, output)
        return scanned

    if pipeline == "legacy":
        deaths = movements = team_color_chain = False
    feed = (
        scan_feed()
        if deaths or movements
        else dict(status="disabled", events=[])
    )
    def color_feed():
        nonlocal feed
        feed = scan_feed()
        return feed

    if deaths and feed["status"] != "scanned":
        raise RuntimeError(f"--deaths requires killfeed OCR (status={feed['status']})")
    returns = collect_life_returns(bundle, feed, deaths=deaths, movements=movements)
    if deaths or hud_only_deaths:
        constrain_life(bundle, feed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp)
        stage = root / "result"
        detector_feed = feed if deaths or movements else color_feed
        if pipeline == "v2" and not capture_evidence:
            stage.mkdir()
            raw = detect_bundle(bundle, source, colors, models, device=device,
                                color_chain=team_color_chain, feed=detector_feed)
        else:
            # Evidence exports retain the exact detector inputs in the native
            # archive. The legacy exporter also consumes file-backed inputs.
            for name, obj in [
                ("input", bundle),
                ("mapping", colors),
                ("source", dict(sources={map_id: source})),
            ]:
                dump(root / (name + ".json"), obj)
            detect(
                root / "input.json",
                root / "source.json",
                root / "mapping.json",
                models,
                stage,
                device=device,
                direct=pipeline == "legacy",
                evidence_only=pipeline == "v2",
                color_chain=team_color_chain,
                feed=detector_feed,
                **({"capture_native": True} if capture_evidence else {}),
            )
            if pipeline == "legacy":
                from .trajectory_route_export import run as export
                return export(stage / "raw.json", root / "source.json", output, pipeline="legacy",
                              media_digests=media_digests)
            raw = read(stage / "raw.json")
        options = Options(deaths, hud_only_deaths, movements, team_groups, team_color_chain,
                          lookback, overlap_arcs, speed_window, scoring, bridge_dropouts)
        pins = dict(media_sha256=digest, models_sha256=sha(models), config_sha256=sha(config),
                    hud_sha256=sha(hud) if hud else None, mapping_sha256=sha(mapping) if mapping else None,
                    killfeed_decode_threads=killfeed_decode_threads)
        experiments = OBSERVER_CONTINUITY if observer_continuity and scope is None else ()
        if experiments:
            # Match evidence replay even if the config omitted the media digest.
            source = dict(source, media_sha256=digest)
        evidence_digest = None
        if capture_evidence:
            evidence_digest = freeze(stage, raw, options, source, colors, feed, returns, pins,
                                     observer_experiments=experiments)
        with audit_log(stage, raw, capture_evidence) as audit:
            routes, death_events, receipt = recover_with_reference(
                raw, source=source, scope=scope, colors=colors, feed=feed, returns=returns,
                bundle={"spike_carrier_samples": bundle["spike_carrier_samples"]},
                options=options, pins=pins, audit=audit, experiments=experiments,
            )
        _write_round(stage, raw, routes, source, feed, death_events, receipt, evidence_digest)
        stage.rename(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("video", "config", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--capture-evidence", action="store_true")
    parser.add_argument("--compact-life", action="store_true",
                        help="Confirm unknown life after V2 position recovery on supported compact HUDs")
    parser.add_argument("--pipeline", choices=("v2", "legacy"), default="v2")
    parser.add_argument("--observer-continuity", action=argparse.BooleanOptionalAction, default=True,
                        help="Use continuity on full observer V2 rounds (disable for original V2)")
    parser.add_argument("--media-digests", type=Path)
    parser.add_argument("--map-id", required=True)
    parser.add_argument("--round", dest="number", type=int, required=True)
    for k in ("mapping", "hud"):
        parser.add_argument("--" + k, type=Path)
    parser.add_argument("--deaths", action=argparse.BooleanOptionalAction, default=None,
                        help="Require killfeed death evidence (default follows the round layout)")
    for k in ("lookback", "overlap-arcs", "movements", "bridge-dropouts", "team-groups"):
        parser.add_argument("--" + k, action=argparse.BooleanOptionalAction,
                            default=k in ("lookback","movements","team-groups"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--killfeed-decode-threads", type=int, default=1,
                        help="FFmpeg threads per killfeed decoder (0: automatic, 1: serial)")
    parser.add_argument("--no-team-color-chain", action="store_false", dest="team_color_chain")
    add_assignment_options(parser)
    args = parser.parse_args()
    if args.media_digests:
        args.media_digests = read(args.media_digests)
    cv2.setNumThreads(2)
    print(json.dumps(run(**vars(args))))


if __name__ == "__main__":
    main()
