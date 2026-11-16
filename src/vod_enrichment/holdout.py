"""Acquire and prepare a held-out map without running smoke/wall recognition.

The manifest contains source-only round tasks and empty annotation slots, never
model proposals. Candidate counts from RIB support sampling, not ground truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median

from .alignment import Segment
from .replay import REPO, SMOKES, WALLS, load_replay
from .store import ROOT, asset_path, atomic_json

VERSION = "holdout-source-only-v1"
MAP_ID = "272-m1"
VODS_ID = "1715"
SOURCE_URL = "https://youtu.be/d1JL8lgodl0"


def acquire_holdout(root: Path = ROOT) -> dict:
    """Resumable chunked native video download; never replace an existing asset."""
    from yt_dlp import YoutubeDL
    from .media import probe, register_asset
    media = root / "media"
    media.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(media).free < 10 * 1024**3:
        raise OSError("Less than 10 GiB free before native holdout acquisition")
    options = {"format": "bv[height>=1080][fps>=30]", "noplaylist": True,
               "outtmpl": str(media / "%(id)s.%(ext)s"), "continuedl": True,
               "retries": 8, "socket_timeout": 60, "http_chunk_size": 8 * 1024**2,
               "max_filesize": 40 * 1024**3, "quiet": True, "noprogress": True,
               "js_runtimes": {"node": {}}}
    with YoutubeDL(options) as downloader:
        info = downloader.extract_info(SOURCE_URL, download=True)
        path = Path(downloader.prepare_filename(info))
    metadata = probe(path)
    if metadata["width"] < 1920 or metadata["height"] < 1080 or metadata["fps"] < 30:
        raise ValueError("Downloaded source fails holdout native quality requirements")
    asset_id = register_asset(path, source_url=SOURCE_URL, root=root)
    result = {"asset_id": asset_id, "source_url": SOURCE_URL, "title": info.get("title"),
              "upload_date": info.get("upload_date"), "video_id": info["id"], **metadata,
              "format_id": info.get("format_id"), "size_bytes": path.stat().st_size}
    atomic_json(root / "sources" / f"video-{info['id']}.json", result)
    return result


def select_rounds(rounds: list[dict], count: int = 20) -> list[int]:
    """Predeclare early/late halves, swap and overtime, independent of predictions."""
    numbers = sorted(int(r["roundNum"]) for r in rounds)
    if count < 1 or len(numbers) < count:
        raise ValueError("Not enough completed rounds for the fixed sample")
    selected = {n for n in (numbers[0], 2, 11, 12, 13, 14, 24, 25, numbers[-1]) if n in numbers}
    # Fill the largest uncovered gaps, balancing halves/overtime on equal gaps.
    strata = {n: 0 if n <= 12 else 1 if n <= 24 else 2 for n in numbers}
    totals = Counter(strata.values())
    while len(selected) < count:
        remaining = set(numbers) - selected
        used = Counter(strata[n] for n in selected)
        selected.add(max(remaining, key=lambda n: (min(abs(n - s) for s in selected),
                                                 -used[strata[n]] / totals[strata[n]], -n)))
    if len(selected) > count:
        raise ValueError("Sample count too small to preserve required strata")
    return sorted(selected)


def verify_source(row: dict, replay: dict, remote: dict, video: dict, published_ids: set[str]) -> dict:
    if str(row["series_id"]) in {"270", "274"}:
        raise ValueError("Holdout must be a previously unused series")
    if row["map_id"] not in published_ids:
        raise ValueError("Holdout map is not in the published map catalog")
    if len(replay["rounds"]) < 20:
        raise ValueError("Holdout needs at least 20 completed rounds")
    if video["width"] < 1920 or video["height"] < 1080 or video["fps"] < 30:
        raise ValueError("Holdout source is below native 1080p/30 fps")
    if remote.get("region") != "americas":
        raise ValueError("Different broadcast region")
    from .discovery import normalize_team
    if {normalize_team(t) for t in row["teams"]} != {
        normalize_team(remote[k]["name"]) for k in ("teamA", "teamB")
    }:
        raise ValueError("Source and RIB teams do not match")
    if remote["maps"][int(row["map_number"]) - 1].lower() != replay["map"].lower():
        raise ValueError("Source and RIB map order do not match")
    from datetime import date
    date_delta = abs((date.fromisoformat(str(row["start_date"])[:10]) - date.fromisoformat(remote["date"])).days)
    if date_delta > 1:
        raise ValueError("Source and RIB dates do not match within UTC/local-day tolerance")
    counts = Counter(e["ability"] for r in replay["rounds"] for e in r["events"]
                     if e["type"] == "ability" and e.get("ability") in SMOKES | WALLS)
    if not (set(counts) & SMOKES and set(counts) & WALLS):
        raise ValueError("No smoke and wall cast cues in map")
    return {"source_date": remote["date"], "rib_date": row["start_date"], "date_delta_days": date_delta,
            "rib_map_score": dict(Counter(r["winner"] for r in replay["rounds"])),
            "rib_cast_counts_not_visual_truth": dict(counts), "published": True}


def prepare_headers(root: Path, remote: dict, video: dict) -> dict:
    """Read source round numbers and clocks; no utility pixels are classified."""
    from .header import HeaderReader
    from .media import frames
    path = asset_path(video["asset_id"], root)
    target = root / "sources" / f"{MAP_ID}-header-alignment.json"
    existing = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    readings = existing.get("readings", [])
    sampled = {round(v["requested_video_ms"]) for v in readings if "requested_video_ms" in v}
    reader = None
    # Three clock readings per site entry catch incorrect indices and scoreboard replays.
    times = sorted({stamp["start_time"] * 1000 + offset
                    for stamp in remote["timestamps"][0] for offset in (2000, 4000, 8000)})
    for ms in times:
        if round(ms) in sampled:
            continue
        if reader is None:
            reader = HeaderReader()
        pts, frame = next(frames(path, ms, ms + 1000, None))
        readings.append({"requested_video_ms": ms, "video_ms": pts, **reader.read(frame)})
        atomic_json(target, {"map_id": MAP_ID, "readings": readings, "anchors": {}, "status": "preparing"})
    grouped: dict[int, list[float]] = {}
    for reading in readings:
        number, clock = reading.get("round_num"), reading.get("clock_seconds")
        if number and clock and 70 <= clock < 100:
            grouped.setdefault(number, []).append(reading["video_ms"] - (100 - clock) * 1000)
    anchors = {str(n): {"video_ms": median(values), "clock_anchor_spread_ms": max(values) - min(values),
                        "error_ms": max(1500, (max(values) - min(values)) / 2 + 1000),
                        "status": "candidate", "observations": len(values)} for n, values in grouped.items()}
    result = {"map_id": MAP_ID, "anchors": anchors, "readings": readings,
              "reason": "Native source scoreboard OCR only; no independent subsecond alignment verification"}
    atomic_json(target, result)
    return result


def build_manifest(config: dict, replay: dict, match_check: dict) -> dict:
    chosen = select_rounds(replay["rounds"])
    rounds = {r["round_num"]: r for r in config["rounds"]}
    tasks = []
    for number in chosen:
        rnd = rounds[number]
        tasks.append({"id": f"holdout-{config['map_id']}-r{number:02d}", "map_id": config["map_id"],
                      "round_num": number, "mode": "blind", "status": "pending",
                      "asset_id": config["video"]["asset_id"],
                      "video_start_ms": rnd["segments"][0]["video_start_ms"],
                      "video_end_ms": rnd["segments"][-1]["video_end_ms"],
                      "instructions": "Enumerate every readable smoke/wall instance from original video. Keep unknown IDs. Predictions stay hidden until reference submission."})
    slots = [{"id": f"holdout-{config['map_id']}-{category}-{i:03d}", "category": category,
              "status": "unassigned", "round_task_id": None, "reference": None}
             for category, count in (("smoke", 30), ("wall", 10)) for i in range(1, count + 1)]
    core = {"version": VERSION, "map_id": config["map_id"], "series_id": str(config["video"]["series_id"]),
            "vods_id": VODS_ID, "source": config["video"], "matching": match_check,
            "selected_rounds": chosen, "round_tasks": tasks, "detail_reference_slots": slots,
            "sampling_basis": "RIB round numbers; early/late halves, side swap, overtime. No visual model predictions.",
            "detail_quotas": {"smoke": 30, "wall": 10},
            "annotation_protocol": {"enumerate_all_readable_instances": True, "record_false_negative_candidates": True,
                                    "unknowns_keep_original_id": True, "predictions_hidden_until_submission": True,
                                    "initial_slots_are_not_reference_instances": True},
            "status": "source_ready_reference_pending", "final_detection_permitted": False,
            "algorithm_freeze_sha256": None, "reference_submission_count": 0}
    core["sample_sha256"] = hashlib.sha256(json.dumps({"map_id": core["map_id"], "round_tasks": tasks,
            "detail_reference_slots": slots}, sort_keys=True).encode()).hexdigest()
    return core


def prepare(root: Path = ROOT, *, player_ids: list[str], published_ids: set[str]):
    """Explicit IDs must be read from native HUD and joined to the RIB roster."""
    import cv2
    import numpy as np
    from .calibration import calibrate_overview, calibrate_slots
    from .media import frames
    from .rings import name_visible
    remote = json.loads((root / "sources/holdout-discovery/1715.json").read_text(encoding="utf-8"))[0]
    video = json.loads((root / "sources/video-d1JL8lgodl0.json").read_text(encoding="utf-8"))
    video.update(series_id="272", status="downloaded")
    row, replay = load_replay(MAP_ID)
    match_check = verify_source(row, replay, remote, video, published_ids)
    if set(player_ids) != set(replay["roster"]) or len(player_ids) != 10:
        raise ValueError("HUD player bindings do not match the actual ten-player roster")
    headers = prepare_headers(root, remote, video)
    anchors = headers["anchors"]
    if set(map(int, anchors)) != {r["roundNum"] for r in replay["rounds"]}:
        raise ValueError("Missing verified round anchors: " + str(sorted({r["roundNum"] for r in replay["rounds"]} - set(map(int, anchors)))))
    path = asset_path(video["asset_id"], root)
    # Round-opening player statistics briefly cover the standard HUD. The source
    # frame at +8 s has the normal ten name cards, verified before utility work.
    pts, frame = next(frames(path, anchors["1"]["video_ms"] + 8000, anchors["1"]["video_ms"] + 10000, None))
    research = root / "research/holdout"
    research.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(research / f"{MAP_ID}-calibration.png"), frame)
    slots = calibrate_slots(frame, player_ids)
    half_pts, half = next(frames(path, anchors["13"]["video_ms"] + 3000, anchors["13"]["video_ms"] + 5000, None))
    checks = [name_visible(half, s["name_template"]) for s in slots]
    cv2.imwrite(str(research / f"{MAP_ID}-second-half.png"), half)
    if not all(checks):
        raise ValueError("Second-half HUD slot order has not been verified")
    overview = calibrate_overview(frame, REPO / "web/public/minimaps" / f"{replay['map']}.png")
    rounds = []
    for i, rnd in enumerate(replay["rounds"]):
        number = rnd["roundNum"]
        anchor = anchors[str(number)]["video_ms"]
        end = float(rnd["durationMs"] - rnd["freezetimeEndT"])
        limit = anchors[str(number + 1)]["video_ms"] - 5000 if i + 1 < len(replay["rounds"]) else remote["timestamps"][1][0]["start_time"] * 1000 - 5000
        start, finish = max(0, anchor - min(30000, rnd["freezetimeEndT"])), min(anchor + end + 3000, limit)
        header_pts, header_frame = next(frames(path, anchor + 2000, anchor + 4000, None))
        header = header_frame[10:26, 910:1010]
        mask = (header.min(axis=2) > 100) & ((header.max(axis=2).astype(int) - header.min(axis=2)) < 55)
        rounds.append({"round_num": number, "anchor_video_ms": anchor, "raw_freezetime_end_t": rnd["freezetimeEndT"],
                       "action_end_ms": end, "segments": [asdict(Segment(start, finish, start - anchor, finish - anchor, anchors[str(number)]["error_ms"]))],
                       "alignment_status": "coarse_index_only", "alignment_reason": headers["reason"],
                       "header_template": {"white_pixels": np.flatnonzero(mask).tolist(), "video_ms": header_pts}})
    config = {"map_id": MAP_ID, "role": "holdout", "vods_id": VODS_ID, "video": video,
              "slots": slots, "minimap": overview, "calibration_video_ms": pts,
              "second_half_video_ms": half_pts, "second_half_name_checks": checks,
              "slot_binding_method": "Native source HUD names visually read and joined to stable RIB roster",
              "rounds": rounds, "native_width": video["width"], "native_height": video["height"],
              "version": "americas-rings-1", "utility_detection_gate": "require_frozen_algorithm"}
    atomic_json(root / "configs" / f"{MAP_ID}.json", config)
    manifest = build_manifest(config, replay, match_check)
    target = root / "validation/holdout-manifest.json"
    if target.exists():
        existing = json.loads(target.read_text(encoding="utf-8"))
        if existing["sample_sha256"] != manifest["sample_sha256"]:
            raise ValueError("Fixed holdout sample would change; preserve existing manifest")
        # Never overwrite submitted reference work during source preparation.
        return existing
    atomic_json(target, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquire", action="store_true")
    parser.add_argument("--player-ids", nargs=10)
    parser.add_argument("--published-ids", type=Path, help="JSON list read from published map metadata")
    args = parser.parse_args()
    if args.acquire:
        print(json.dumps(acquire_holdout()), flush=True)
        return
    if not args.player_ids or not args.published_ids:
        parser.error("Preparation requires --player-ids and --published-ids")
    result = prepare(player_ids=args.player_ids, published_ids=set(json.loads(args.published_ids.read_text(encoding="utf-8"))))
    print(json.dumps({k: result[k] for k in ("map_id", "selected_rounds", "sample_sha256", "status")}), flush=True)


if __name__ == "__main__":
    main()
