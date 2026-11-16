"""HTTP fetch helpers with retries, cache, and VCT 2026 harvest."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin

import requests

from vlr.parse import (
    discover_completed_matches,
    discover_events,
    merge_match_pages,
)
from vlr.store import DEFAULT_DB, connect, init_db, replace_match, series_is_stored, upsert_event

ROOT = Path(__file__).resolve().parents[2]
# Prefer exports/vlr/raw; allow override when the repo drive is nearly full.
RAW_DIR = Path(os.environ.get("VLR_RAW_DIR", str(ROOT / "exports" / "vlr" / "raw")))
VCT_2026_URL = "https://www.vlr.gg/vct-2026"
BASE = "https://www.vlr.gg"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; vlr-vct-stats/1.0; +local research)",
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}


class FetchError(Exception):
    pass


def request_text(
    url: str,
    *,
    session: requests.Session | None = None,
    delay_s: float = 1.0,
    max_attempts: int = 6,
    timeout: float = 45.0,
    sleeper: Callable[[float], None] = time.sleep,
) -> str:
    sess = session or requests.Session()
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            if attempt > 0 or delay_s:
                sleeper(delay_s if attempt == 0 else min(30.0, delay_s * (2**attempt)))
            resp = sess.get(url, headers=HEADERS, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = FetchError(f"HTTP {resp.status_code} for {url}")
                continue
            if resp.status_code != 200:
                raise FetchError(f"HTTP {resp.status_code} for {url}")
            return resp.text
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.SSLError) as exc:
            last_err = exc
            continue
        except requests.RequestException as exc:
            last_err = exc
            continue
    raise FetchError(f"Failed after {max_attempts} attempts: {url} ({last_err})")


def cache_path(kind: str, key: str) -> Path:
    safe = re_safe(key)
    return RAW_DIR / kind / f"{safe}.html"


def re_safe(key: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in key)


def read_or_fetch(
    url: str,
    cache_file: Path,
    *,
    session: requests.Session,
    delay_s: float,
    refresh: bool = False,
) -> str:
    if cache_file.exists() and not refresh and cache_file.stat().st_size > 0:
        return cache_file.read_text(encoding="utf-8")
    html = request_text(url, session=session, delay_s=delay_s)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(html, encoding="utf-8")
    return html


def event_matches_url(event_id: int, slug: str) -> str:
    return f"{BASE}/event/matches/{event_id}/{slug}/?group=completed"


def match_tab_url(match_path: str, tab: str) -> str:
    path = match_path if match_path.startswith("/") else f"/{match_path}"
    return f"{BASE}{path}?tab={tab}"


def collect_event_matches(
    event: dict[str, Any],
    *,
    session: requests.Session,
    delay_s: float,
) -> list[dict[str, Any]]:
    url = event_matches_url(event["event_id"], event["slug"])
    html = read_or_fetch(
        url,
        cache_path("events", f"{event['event_id']}_matches"),
        session=session,
        delay_s=delay_s,
    )
    matches = discover_completed_matches(html)
    # Follow simple pagination if present
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    page_links = []
    for a in soup.select("a"):
        href = a.get("href") or ""
        if "page=" in href and f"/event/matches/{event['event_id']}/" in href.replace(
            "https://www.vlr.gg", ""
        ):
            page_links.append(urljoin(BASE, href))
    for page_url in sorted(set(page_links)):
        page_html = read_or_fetch(
            page_url,
            cache_path("events", f"{event['event_id']}_matches_{re_safe(page_url[-40:])}"),
            session=session,
            delay_s=delay_s,
        )
        matches.extend(discover_completed_matches(page_html))
    # Dedupe
    seen: set[int] = set()
    uniq = []
    for m in matches:
        mid = m["vlr_match_id"]
        if mid in seen:
            continue
        seen.add(mid)
        uniq.append(m)
    return uniq


def fetch_and_store_match(
    match: dict[str, Any],
    event: dict[str, Any],
    *,
    conn,
    session: requests.Session,
    delay_s: float,
    refresh: bool = False,
    keep_raw: bool = False,
) -> None:
    mid = match["vlr_match_id"]
    path = match["path"]
    source_url = match["source_url"]
    tabs = {}
    cache_files: list[Path] = []
    for tab in ("overview", "performance", "economy"):
        url = match_tab_url(path, tab)
        cpath = cache_path("matches", f"{mid}_{tab}")
        cache_files.append(cpath)
        tabs[tab] = read_or_fetch(
            url,
            cpath,
            session=session,
            delay_s=delay_s,
            refresh=refresh,
        )
    payload = merge_match_pages(
        tabs["overview"],
        tabs["performance"],
        tabs["economy"],
        vlr_match_id=mid,
        source_url=source_url,
        event_fallback=event,
    )
    if payload.get("event_id") is None:
        payload["event_id"] = event["event_id"]
        payload["event"] = {
            "event_id": event["event_id"],
            "name": event["name"],
            "dates": event.get("dates"),
            "source_url": event["source_url"],
        }
    replace_match(conn, payload)
    # Bound disk use on small drives: drop per-match HTML after a successful write.
    # Event/index HTML stays under exports/vlr/raw/ for resume/discovery.
    if not keep_raw:
        for cpath in cache_files:
            try:
                cpath.unlink(missing_ok=True)
            except OSError:
                pass


def run_fetch(
    *,
    db_path: Path | None = None,
    delay_s: float = 1.0,
    refresh: bool = False,
    limit: int | None = None,
    match_ids: list[int] | None = None,
) -> dict[str, Any]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    db = Path(db_path) if db_path else DEFAULT_DB
    conn = connect(db)
    init_db(conn)
    session = requests.Session()

    summary: dict[str, Any] = {
        "events": 0,
        "matches_seen": 0,
        "matches_stored": 0,
        "matches_skipped": 0,
        "failures": [],
    }

    try:
        index_html = read_or_fetch(
            VCT_2026_URL,
            cache_path("index", "vct_2026"),
            session=session,
            delay_s=delay_s,
            refresh=refresh,
        )
        events = discover_events(index_html)
        summary["events"] = len(events)
        for event in events:
            try:
                upsert_event(
                    conn,
                    {
                        "event_id": event["event_id"],
                        "name": event["name"],
                        "dates": event.get("dates"),
                        "source_url": event["source_url"],
                    },
                )
                conn.commit()
            except Exception as exc:
                summary["failures"].append(
                    {"event_id": event["event_id"], "error": f"upsert_event: {exc}"}
                )
                continue

            try:
                matches = collect_event_matches(event, session=session, delay_s=delay_s)
            except Exception as exc:
                summary["failures"].append(
                    {"event_id": event["event_id"], "error": str(exc)}
                )
                continue

            for match in matches:
                if match_ids is not None and match["vlr_match_id"] not in match_ids:
                    continue
                summary["matches_seen"] += 1
                mid = match["vlr_match_id"]
                if not refresh and series_is_stored(conn, mid):
                    summary["matches_skipped"] += 1
                    continue
                try:
                    fetch_and_store_match(
                        match,
                        event,
                        conn=conn,
                        session=session,
                        delay_s=delay_s,
                        refresh=refresh,
                    )
                    summary["matches_stored"] += 1
                    print(f"stored {mid} ({event['name']})", flush=True)
                except Exception as exc:
                    summary["failures"].append(
                        {
                            "vlr_match_id": mid,
                            "event_id": event["event_id"],
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    print(f"FAIL {mid}: {exc}", flush=True)
                if limit is not None and summary["matches_stored"] >= limit:
                    return summary
    finally:
        conn.close()
        session.close()

    return summary
