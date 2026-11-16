"""Read public Next.js page data without relying on undocumented private APIs."""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Iterator


def flight_objects(html: str) -> Iterator[Any]:
    chunks = []
    for match in re.finditer(r"self\.__next_f\.push\((.*?)\)</script>", html, re.S):
        try:
            values = json.loads(match[1])
            chunks.extend(v for v in values[1:] if isinstance(v, str))
        except (ValueError, TypeError):
            continue
    decoder = json.JSONDecoder()
    for line in "".join(chunks).splitlines():
        payload = line.partition(":")[2]
        if payload.startswith(("[", "{")):
            try:
                yield decoder.raw_decode(payload)[0]
            except ValueError:
                continue


def walk(value: Any) -> Iterator[dict]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)


def page_matches(html: str) -> list[dict]:
    result = {}
    for obj in flight_objects(html):
        for row in walk(obj):
            if all(k in row for k in ("id", "teamA", "teamB", "maps")):
                key = str(row["id"])
                if len(row) > len(result.get(key, {})):
                    result[key] = row
    return list(result.values())


def normalize_team(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def match_catalog(remote: dict, catalog: list[dict]) -> list[dict]:
    """Conservative candidates; map scores/roster still require verification."""
    remote_teams = {normalize_team(remote[k]["name"]) for k in ("teamA", "teamB")}
    grouped: dict[str, list[dict]] = {}
    for row in catalog:
        if {normalize_team(t) for t in row.get("teams", [])} != remote_teams:
            continue
        try:
            delta = abs((date.fromisoformat(str(row["start_date"])[:10]) - date.fromisoformat(remote["date"][:10])).days)
        except (KeyError, ValueError):
            continue
        if delta <= 1:
            grouped.setdefault(str(row["series_id"]), []).append(row)
    result = []
    for series_id, rows in grouped.items():
        rows.sort(key=lambda r: int(r["map_number"]))
        played = remote.get("mapResults")
        names = ([str(m["name"]).lower() for m in played if m.get("played") is True]
                 if played and all("played" in m for m in played) else [str(m).lower() for m in remote["maps"]])
        completed = int(remote.get("scoreA") or 0) + int(remote.get("scoreB") or 0)
        if not played and completed and len(remote.get("timestamps", [])) == completed:
            names = names[:completed]
        if len(rows) != len(names) or [r["map_name"].lower() for r in rows] != names:
            continue
        result.append({"rib_series_id": series_id, "vods_id": str(remote["id"]), "maps": rows,
                       "remote": remote, "status": "needs_video_verification"})
    return result


def read_catalog(root: Path) -> list[dict]:
    rows = {}
    for line in (root / "exports/vct_2026/catalog.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["map_id"]] = row
    return list(rows.values())


def fetch_pages(slugs: list[str], output: Path) -> list[dict]:
    from playwright.sync_api import sync_playwright

    output.mkdir(parents=True, exist_ok=True)
    result = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            for slug in slugs:
                if not re.fullmatch(r"(?:replays|\d+)(?:\?[^\s]*)?", slug):
                    raise ValueError("Expected a public replay page or numeric match id")
                response = page.goto(f"https://vods.space/{slug}", wait_until="domcontentloaded", timeout=45000)
                if response is None or response.status != 200:
                    raise RuntimeError(f"Public page unavailable: {slug}")
                rows = page_matches(response.text())
                if not rows:
                    raise RuntimeError(f"Public page has no recognized match data: {slug}")
                target = output / (re.sub(r"[^a-zA-Z0-9_-]", "_", slug) + ".json")
                target.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
                result.extend(rows)
        finally:
            browser.close()
    return result
