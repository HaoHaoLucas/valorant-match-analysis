"""Local receiver for rib.gg VCT replay JSON posted from a browser session.

Layout:
  exports/vct_2026/
    catalog.jsonl
    events.json
    <Event>/<Stage>/<matchId>_<TeamA>_vs_<TeamB>/
      match.json
      m1_<map>.json
      m2_<map>.json
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from vct_harvest_bundle import write_match_sidecar

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "exports" / "vct_2026"
CATALOG = OUT_DIR / "catalog.jsonl"
HARVEST_FAILURES = OUT_DIR / "harvest_failures.jsonl"
HOST = "127.0.0.1"
PORT = 8765

SAFE_REL = re.compile(r"^[A-Za-z0-9._\- /\\]+$")


def append_harvest_failure(entry: dict) -> None:
    """Persist browser/download failures without changing replay or catalog data."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with HARVEST_FAILURES.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def slug(value: str, *, fallback: str = "unknown") -> str:
    text = re.sub(r'[<>:"/\\|?*]+', "", (value or "").strip())
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._")
    return text[:80] or fallback


def safe_dest(relpath: str) -> Path:
    rel = Path(relpath.replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("invalid path")
    dest = (OUT_DIR / rel).resolve()
    out_root = OUT_DIR.resolve()
    if dest != out_root and out_root not in dest.parents:
        raise ValueError("path escapes export dir")
    return dest


def index_existing() -> dict[str, str]:
    found: dict[str, str] = {}
    if CATALOG.exists():
        for line in CATALOG.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            map_id = str(row.get("map_id") or "")
            if not map_id:
                continue
            found[map_id] = str(row.get("rel_path") or "")
    if not OUT_DIR.exists():
        return found
    for path in OUT_DIR.rglob("*.json"):
        stem = path.stem
        match = re.match(r"^(\d+-m\d+)", stem)
        if match:
            found[match.group(1)] = str(path.relative_to(OUT_DIR)).replace("\\", "/")
            continue
        if re.fullmatch(r"\d+-m\d+", stem):
            found[stem] = str(path.relative_to(OUT_DIR)).replace("\\", "/")
    return found


def migrate_flat_details() -> int:
    """Move earlier details/752-m1.json files into the hierarchical tree using catalog rows."""
    moved = 0
    if not CATALOG.exists():
        return moved
    for line in CATALOG.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        src_name = Path(str(row.get("details_file") or "")).name
        src = OUT_DIR / "details" / src_name
        if not src.exists() or src.stat().st_size <= 2:
            continue
        event_dir = slug(row.get("event_name") or "event")
        stage_raw = str(row.get("stage") or "Stage").split(":")[0]
        stage_dir = slug(stage_raw)
        match_name = slug(row.get("match_name") or "match")
        series_id = row.get("series_id") or str(row.get("match_id") or "").split("-")[0]
        map_id = str(row.get("map_id") or src.stem)
        map_n = str(row.get("map_number") or "1")
        map_name = slug(row.get("map_name") or "map")
        dest = OUT_DIR / event_dir / stage_dir / f"{series_id}_{match_name}" / f"m{map_n}_{map_name}.json"
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        moved += 1
        print(f"migrated {src} -> {dest}", flush=True)
    return moved


class Handler(BaseHTTPRequestHandler):
    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, X-Relpath, X-Catalog, X-Catalog-B64, X-Kind",
        )
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Max-Age", "600")

    def _send(self, code: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/health"):
            self._send(200, b'{"ok":true}')
            return
        if path == "/job.js":
            js_path = ROOT / "src" / "vct_browser_job.js"
            self._send(200, js_path.read_bytes(), "application/javascript")
            return
        if path == "/existing":
            existing = index_existing()
            payload = json.dumps(
                {"count": len(existing), "map_ids": sorted(existing), "paths": existing},
                ensure_ascii=False,
            ).encode("utf-8")
            self._send(200, payload)
            return
        self._send(404, b'{"error":"not found"}')

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        path = urlparse(self.path).path
        rel = unquote((self.headers.get("X-Relpath") or "").strip())
        kind = (self.headers.get("X-Kind") or "replay").strip()

        if path == "/audit":
            try:
                entry = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send(400, b'{"error":"audit body must be JSON"}')
                return
            if not isinstance(entry, dict):
                self._send(400, b'{"error":"audit body must be an object"}')
                return
            append_harvest_failure(entry)
            self._send(200, b'{"ok":true}')
            return

        if path not in ("/", "/save", "/meta"):
            self._send(404, b'{"error":"not found"}')
            return
        if not rel:
            self._send(400, b'{"error":"X-Relpath required"}')
            return
        try:
            dest = safe_dest(rel)
        except ValueError as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"))
            return

        catalog_raw = self.headers.get("X-Catalog-B64") or self.headers.get("X-Catalog")
        if catalog_raw:
            if self.headers.get("X-Catalog-B64"):
                try:
                    catalog_raw = base64.b64decode(catalog_raw).decode("utf-8")
                except Exception:
                    catalog_raw = None
        row = None
        if catalog_raw:
            try:
                row = json.loads(catalog_raw)
            except json.JSONDecodeError:
                row = None
        if kind == "replay":
            if not isinstance(row, dict):
                entry = {"status": "bad-catalog", "phase": "validate", "rel_path": rel}
                append_harvest_failure(entry)
                self._send(422, json.dumps(entry).encode("utf-8"))
                return
            try:
                from lightgbm.harvest import validate_replay_payload

                payload = json.loads(body.decode("utf-8"))
                verdict = validate_replay_payload(row, payload, path=rel)
            except (UnicodeDecodeError, json.JSONDecodeError):
                verdict = None
            if verdict is None or not verdict.valid:
                entry = {
                    "map_id": str(row.get("map_id") or ""),
                    "series_id": str(row.get("series_id") or ""),
                    "status": "bad-file",
                    "phase": "validate",
                    "rel_path": rel,
                    "issues": ["invalid_json"] if verdict is None else list(verdict.issues),
                }
                append_harvest_failure(entry)
                self._send(422, json.dumps(entry, ensure_ascii=False).encode("utf-8"))
                return

        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        if isinstance(row, dict):
            row["details_file"] = str(dest.relative_to(ROOT)).replace("\\", "/")
            row["rel_path"] = str(dest.relative_to(OUT_DIR)).replace("\\", "/")
            with CATALOG.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            try:
                write_match_sidecar(str(dest.relative_to(OUT_DIR)).replace("\\", "/"), row)
            except Exception as exc:
                print(f"sidecar failed for {dest}: {exc}", flush=True)

        msg = {
            "saved": str(dest.relative_to(OUT_DIR)).replace("\\", "/"),
            "bytes": len(body),
            "kind": kind,
        }
        print(f"saved {msg['saved']} ({msg['bytes']} bytes)", flush=True)
        self._send(200, json.dumps(msg).encode("utf-8"))

    def log_message(self, format: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    migrated = migrate_flat_details()
    existing = index_existing()
    print(f"listening on http://{HOST}:{PORT}", flush=True)
    print(f"out={OUT_DIR} existing_maps={len(existing)} migrated={migrated}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
