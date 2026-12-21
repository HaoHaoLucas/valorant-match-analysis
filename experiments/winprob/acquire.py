"""Inventory and download a disjoint RIB event in a normal browser context.

No raw score, winner, prediction or metric is included in progress output. Run
with the VOD environment (Playwright) and PYTHONPATH=src. This command never
writes into the canonical replay tree or the model artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from bisect import bisect_right
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from src.lightgbm.features import (
    build_player_timelines,
    force_dead_from_kills,
    snapshots_by_player,
)
from src.lightgbm.harvest import validate_replay_payload
from src.lightgbm.index import RoundIndex
from src.lightgbm.labels import is_usable_round
from src.lightgbm.map_geometry import geometry_for
from src.lightgbm.normalize import normalize_round_clock
from src.lightgbm.players import active_by_side
from src.lightgbm.protocol import LAST_EVALUATED_DAY
from src.lightgbm.sample import sample_times
from src.lightgbm.state import state_at_or_before

FETCH = """async url => {
    const r = await fetch(url, {signal: AbortSignal.timeout(45000)});
    return {status:r.status, retry:r.headers.get("retry-after"),
            body:r.ok && r.headers.get("content-type")?.includes("json") ? await r.text() : null};
}"""


def navigate(page, url):
    from playwright.sync_api import Error

    for attempt in range(3):
        try:
            return page.goto(url, wait_until="domcontentloaded", timeout=45000)
        except Error:
            if attempt == 2:
                raise
            time.sleep(15 * (attempt + 1))


def get(page, url, interval):
    from playwright.sync_api import Error

    for attempt in range(3):
        time.sleep(interval)
        try:
            result = page.evaluate(FETCH, url)
        except Error:
            result = {"status": 0}
        status = result["status"]
        if status == 200 and result.get("body"):
            return status, result["body"]
        if status not in (0, 429, 500, 502, 503, 504):
            return status, None
        if attempt < 2:
            delay = result.get("retry") or "0"
            delay = max(int(delay) if delay.isdigit() else 0, 60 * (2**attempt))
            print(f"HTTP {status}, retry in {delay}s", flush=True)
            time.sleep(delay)
    return status, None


def eligible(matches, prior):
    known = {str(entry["series_id"]) for entry in prior}
    cutoff = max([LAST_EVALUATED_DAY, *(date.fromisoformat(entry["start_date"][:10]) for entry in prior)])
    result = {}
    for item in matches:
        sid = str(item["id"])
        if item["status"] != "completed" or sid in known or date.fromisoformat(item["dayId"][:10]) <= cutoff:
            continue
        if not sid.isdecimal() or sid != str(int(sid)) or sid in result:
            raise ValueError("invalid or repeated series ID")
        # Use only the number of played maps for completeness checks.
        count = int(item["scoreA"]) + int(item["scoreB"])
        if not 1 <= count <= 5:
            raise ValueError("invalid completed series length")
        result[sid] = (item, count)
    return result


def save(path, text):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_bytes(text.encode("utf-8"))
    temp.replace(path)


def replay_profile(payload):
    """Measure availability without exposing labels or computing model outcomes."""
    replay = payload.get("replayData", {})
    rounds = replay.get("rounds") or []
    events = Counter(e.get("type") for rr in rounds for e in rr.get("events", []))
    states = [
        st
        for rr in rounds
        for seq in rr.get("playerStates", {}).values()
        for st in seq
        if isinstance(st, dict)
    ]
    return {
        "source": replay.get("source", "unspecified"),
        "rounds": len(rounds),
        "with_freeze": sum(rr.get("freezetimeEndT") is not None for rr in rounds),
        "usable": sum(is_usable_round(rr) for rr in rounds),
        "ten_states": sum(len(rr.get("playerStates", {})) == 10 for rr in rounds),
        "snapshots": events["snapshot"],
        "ability": events["ability"],
        "damage": events["damage"],
        "states": len(states),
        "states_with_loadout": sum("loadoutValue" in st for st in states),
    }


def independent_snapshots(payload):
    """Raw inventory count only. Eligibility requires a position actually visible on the grid."""
    total = 0
    for rnd in payload["replayData"]["rounds"]:
        events = rnd.get("events", [])
        times = {e.get("t") for e in events if e.get("type") != "snapshot"}
        total += sum(e.get("type") == "snapshot" and e.get("t") not in times for e in events)
    return total


def _observed_on_grid(raw, replay):
    """An independent observation must actually supply a living player's preterminal position."""
    rnd = normalize_round_clock(raw, replay)
    freeze = float(rnd["freezetimeEndT"])
    if not math.isfinite(freeze) or freeze < 0:
        return False
    events = rnd["events"]
    grid = [s["t"] for s in sample_times(rnd, replay) if s["train_weight"] > 0 and s["t"] >= freeze]
    if not grid:
        return False
    marked = {float(e["t"]) for e in events if e.get("type") != "snapshot"}
    geom = geometry_for(replay["map"], replay["bounds"])
    index = RoundIndex(events, replay, freeze, rnd["attackerTeam"])
    timelines = build_player_timelines(rnd, replay)
    for pid, snaps in snapshots_by_player(events).items():
        if not timelines.get(pid):
            continue
        times = [float(s["t"]) for s in snaps]
        for tick in grid:
            # Match pos_at's last-observation rule, including newer event-only replacements.
            j = bisect_right(times, tick + 1e-6) - 1
            if j < 0 or times[j] < freeze or times[j] in marked:
                continue
            pos = snaps[j].get("pos")
            if not isinstance(pos, dict):
                continue
            xy = (pos.get("x"), pos.get("y"))
            if not all(type(v) in (int, float) and math.isfinite(v) for v in xy):
                continue
            if not all(0 <= v <= 1 for v in geom.norm_pair(xy)):
                continue
            for t in (times[j], tick):
                state = state_at_or_before(timelines[pid], t)
                state["_timeline"] = timelines[pid]
                if not force_dead_from_kills(state, pid, index, t)["alive"]:
                    break
            else:
                return True
    return False


def compatible(row, payload):
    if not validate_replay_payload(row, payload).valid:
        return False
    replay = payload["replayData"]
    teams = active_by_side(replay)
    active = set(teams["A"] + teams["B"])
    rounds = [r for r in replay["rounds"] if is_usable_round(r)]
    if any(len(side) != 5 for side in teams.values()) or not rounds:
        return False
    for rnd in rounds:
        states = rnd.get("playerStates") or {}
        if not isinstance(states, dict) or not active.issubset(
            str(pid) for pid, seq in states.items() if seq
        ):
            return False
    try:
        return any(_observed_on_grid(rnd, replay) for rnd in rounds)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def browser_maps(context, sid, count, interval, directory):
    """Use the site's Replay tab. Public map IDs need not be '<series>-mN'."""
    from playwright.sync_api import Error

    paths = [directory / f"{sid}-m{number}.json" for number in range(1, count + 1)]
    if all(p.is_file() and p.with_suffix(".url").is_file() for p in paths):
        return
    page = context.new_page()
    responses = []
    endpoint = f"https://rib.gg/api/matches/{sid}/replay-data"
    page.on("response", lambda r: responses.append(r) if r.url.split("?")[0] == endpoint else None)
    try:
        time.sleep(interval)
        response = navigate(page, f"https://rib.gg/matches/{sid}?map={sid}-m1&mstab=Replay")
        if response.status in (403, 429):
            raise RuntimeError(f"browser inventory paused after HTTP {response.status}")
        buttons = page.locator('button[title^="Map "]')
        buttons.first.wait_for(state="attached", timeout=15000)
        # Select the numbered tab, never a winner label or score.
        for _ in range(60):
            if responses:
                break
            page.wait_for_timeout(250)
        if not responses:
            raise ValueError("no replay request on match page")
        seen = set()
        for number, path in enumerate(paths, 1):
            tab = page.locator(f'button[title^="Map {number}:"]')
            if tab.count() != 1:
                raise ValueError(f"missing map {number} tab")
            if path.is_file() and path.with_suffix(".url").is_file():
                continue
            if tab.get_attribute("aria-pressed") == "true":
                active = responses[-1]
            else:
                time.sleep(interval)
                with page.expect_response(lambda r: r.url.split("?")[0] == endpoint, timeout=25000) as info:
                    tab.click(timeout=10000)
                active = info.value
            if active.status in (403, 429):
                raise RuntimeError(f"replay inventory paused after HTTP {active.status}")
            if not active.ok:
                raise ValueError(f"map {number} HTTP {active.status}")
            parsed = urlparse(active.url)
            native = parse_qs(parsed.query).get("mapId", [""])[0]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", native) or native in seen:
                raise ValueError("unexpected replay ID")
            seen.add(native)
            raw = active.body().decode("utf-8")
            if not json.loads(raw).get("replayData"):
                raise ValueError("no replay payload")
            save(path, raw)
            save(path.with_suffix(".url"), active.url)
    except Error as exc:
        raise ValueError(f"browser replay error: {str(exc).splitlines()[0][:100]}") from exc
    finally:
        page.close()


def event_spec(event_id, registry, metadata=None):
    """Allow a new, explicitly identified VCT event without changing frozen scoring code."""
    if metadata is None:
        for eid, name, slug in registry:
            if eid == event_id:
                return name, slug, "Valorant Champions Tour 2026"
        raise ValueError("supply VCT event metadata with --event-json")
    if (
        metadata.get("event_id") != event_id
        or metadata.get("tier") != "VCT"
        or not re.fullmatch(r"Valorant Champions Tour 20[0-9]{2}", metadata.get("circuit", ""))
        or not metadata.get("event_name", "").strip()
        or not re.fullmatch(r"[a-z0-9-]+", metadata.get("slug", ""))
    ):
        raise ValueError("missing or invalid VCT event metadata")
    return metadata["event_name"], metadata["slug"], metadata["circuit"]


def acquire(run, artifact, channel, event_id, interval, event_json=None):
    from playwright.sync_api import sync_playwright

    from refresh_vct_2026 import EVENTS, catalog_row

    if interval < 2:
        raise ValueError("use at least a two-second gap between replay requests")
    metadata = json.loads(event_json.read_text(encoding="utf-8")) if event_json else None
    name, slug, circuit = event_spec(event_id, EVENTS, metadata)
    event = {"event_id": event_id, "event_name": name}
    root = run / "blind" / f"event-{event_id}"
    split = json.loads((artifact / "split_manifest.json").read_text(encoding="utf-8"))
    if (run / "blind" / "cohort.json").exists():
        raise FileExistsError("blind cohort already sealed")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "inventory.json").exists():
        raise FileExistsError("inventory already sealed")
    with sync_playwright() as service:
        browser = service.chromium.launch(headless=True, channel=channel)
        try:
            context = browser.new_context()
            page = context.new_page()
            navigate(page, f"https://rib.gg/events/{event_id}/{slug}")
            status, text = get(page, f"https://rib.gg/api/events/{event_id}/matches", interval)
            if not text:
                raise RuntimeError(f"event metadata unavailable: HTTP {status}")
            matches = eligible(json.loads(text)["matches"], split["series"])
            print(f"event={event_id} eligible={len(matches)}", flush=True)
            accepted, hashes, issues, observed = [], {}, [], []
            for i, (sid, (match, count)) in enumerate(sorted(matches.items()), start=1):
                series = []
                try:
                    browser_maps(context, sid, count, interval, root / sid)
                except ValueError as exc:
                    if "browser replay error" in str(exc):
                        raise
                    issues.append({"series_id": sid, "reason": str(exc)})
                    print(f"series retrieval issue {i}: {exc}", flush=True)
                    continue
                for number in range(1, count + 1):
                    mid = f"{sid}-m{number}"
                    path = root / sid / f"{mid}.json"
                    raw = path.read_text(encoding="utf-8")
                    api = path.with_suffix(".url").read_text(encoding="utf-8")
                    payload = json.loads(raw)
                    replay = payload.get("replayData") or {}
                    row = catalog_row(event, match, number, replay)
                    native = parse_qs(urlparse(api).query)["mapId"][0]
                    row.update(
                        rel_path=path.relative_to(root).as_posix(),
                        series_maps=count,
                        circuit=circuit,
                        api_url=api,
                        native_map_id=native,
                        source_url=f"https://rib.gg/matches/{sid}?map={native}&mstab=Replay",
                    )
                    profile = replay_profile(payload)
                    hashes[mid] = hashlib.sha256(path.read_bytes()).hexdigest()
                    observed.append({**row, "profile": profile, "sha256": hashes[mid]})
                    if compatible(row, payload):
                        series.append(row)
                if len(series) == count:
                    accepted.extend(series)
                else:
                    issues.append(
                        {
                            "series_id": sid,
                            "reason": "incomplete compatible map set",
                            "usable_maps": len(series),
                            "expected_maps": count,
                        }
                    )
                print(
                    f"checked {i}/{len(matches)}, complete {i - len(issues)}, issues {len(issues)}",
                    flush=True,
                )
        finally:
            browser.close()
    save(root / "catalog.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in accepted))
    save(root / "observed.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in observed))
    inventory = {
        "event_id": event_id,
        "event_name": name,
        "circuit": circuit,
        "slug": slug,
        "observed_maps": len(observed),
        "eligible": len(matches),
        "complete": len({r["series_id"] for r in accepted}),
        "maps": len(accepted),
        "hashes": {row["map_id"]: hashes[row["map_id"]] for row in accepted},
        "catalog_sha256": hashlib.sha256((root / "catalog.jsonl").read_bytes()).hexdigest(),
        "issues": issues,
    }
    save(root / "inventory.json", json.dumps(inventory, indent=2))
    print({k: inventory[k] for k in ("eligible", "complete", "maps")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--channel", default="msedge")
    parser.add_argument("--event-id", type=int, default=151)
    parser.add_argument("--event-json", type=Path, help="VCT metadata for an event outside the 2026 registry")
    parser.add_argument("--interval", type=float, default=4.0)
    acquire(**vars(parser.parse_args()))
