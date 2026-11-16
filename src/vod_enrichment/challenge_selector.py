"""Generate and serve the stage-0 challenge-window selector.

The selector is deliberately separate from ``draft-setup`` and the formal
source plan. It reads accepted round boundaries and input-3 provenance,
publishes an empty draft, and never creates a formal sampling batch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mimetypes
import os
import re
import shutil
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SERVER_ROOT = REPO_ROOT / "exports" / "vod_enrichment"
DEFAULT_ACCEPTED_PLAN = (
    DEFAULT_SERVER_ROOT
    / "trajectory"
    / "stage0"
    / "review-intake"
    / "a17af386f8e5e1a9664357460d2b8ea6863e3accb5ead5aff5f4e5417473d152"
    / "next-source-plan.draft.json"
)
DEFAULT_TEMPLATE = (
    DEFAULT_SERVER_ROOT
    / "validation"
    / "stage0_coordination_20261024"
    / "handoff"
    / "challenge-windows.template.json"
)
DEFAULT_INPUT_DIR = (
    DEFAULT_SERVER_ROOT
    / "validation"
    / "stage0_coordination_20261024"
    / "repair"
    / "chat-roster-confirmed"
)
DEFAULT_OUTPUT = (
    DEFAULT_SERVER_ROOT
    / "trajectory"
    / "stage0"
    / "challenge-selector-stage0-5"
)

SELECTOR_SCHEMA = "trajectory-stage0-challenge-selector-runtime-1"
SELECTOR_VERSION = "trajectory-stage0-challenge-selector-2"
BACKUP_SCHEMA = "trajectory-stage0-challenge-selector-backup-1"
SUBMISSION_SCHEMA = "trajectory-stage0-challenge-windows-submission-1"
TARGET_PER_SOURCE = 10
EXPECTED_MAPS = ("270-m1", "274-m2")
EXPECTED_ROUNDS = (2, 13, 17)
DATA_TOKEN = "__CHALLENGE_SELECTOR_DATA__"


class SelectorError(ValueError):
    """Input or output failed a selector contract."""


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _same_number(left: Any, right: Any, tolerance: float = 1e-6) -> bool:
    return (
        isinstance(left, (int, float))
        and not isinstance(left, bool)
        and isinstance(right, (int, float))
        and not isinstance(right, bool)
        and math.isfinite(float(left))
        and math.isfinite(float(right))
        and abs(float(left) - float(right)) <= tolerance
    )


def current_stage0_protocol() -> str:
    # Imported lazily so the selector has a single runtime source of truth.
    from .trajectory_stage0 import VERSION

    return VERSION


def _source_rounds_from_boundaries(
    plan: dict[str, Any], source: dict[str, Any]
) -> list[dict[str, Any]]:
    confirmation = plan.get("boundary_confirmation")
    if not isinstance(confirmation, dict):
        raise SelectorError("accepted plan has no boundary_confirmation")
    if confirmation.get("reviewer_type") != "human":
        raise SelectorError("accepted boundary reviewer_type must be human")
    reviewer = confirmation.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise SelectorError("accepted boundary reviewer must be named")
    try:
        reviewed_at = datetime.fromisoformat(
            str(confirmation.get("reviewed_at") or "").replace("Z", "+00:00")
        )
    except ValueError as exc:
        raise SelectorError("accepted boundary reviewed_at is invalid") from exc
    if reviewed_at.tzinfo is None:
        raise SelectorError("accepted boundary reviewed_at needs a timezone")

    map_id = source.get("map_id")
    rows = (
        ((confirmation.get("sources") or {}).get(map_id) or {}).get("rounds")
        or []
    )
    if len(rows) != len(EXPECTED_ROUNDS):
        raise SelectorError(f"{map_id}: expected three accepted rounds")
    result: list[dict[str, Any]] = []
    for expected in EXPECTED_ROUNDS:
        matches = [row for row in rows if row.get("round_num") == expected]
        if len(matches) != 1:
            raise SelectorError(f"{map_id}: accepted round {expected} is missing")
        row = matches[0]
        if row.get("confirmed") is not True:
            raise SelectorError(f"{map_id} round {expected} is not confirmed")
        if row.get("selection_source") != "original_video":
            raise SelectorError(
                f"{map_id} round {expected} is not original-video confirmed"
            )
        evidence = row.get("selection_evidence")
        if not isinstance(evidence, str) or not evidence.strip():
            raise SelectorError(
                f"{map_id} round {expected} has non-string or empty selection evidence"
            )
        start, end = row.get("start_ms"), row.get("end_ms")
        if not _same_number(start, source_round := next(
            (
                candidate.get("start_ms")
                for candidate in source.get("rounds") or []
                if candidate.get("round_num") == expected
            ),
            None,
        )):
            raise SelectorError(
                f"{map_id} round {expected} start differs from source plan"
            )
        if not _same_number(end, next(
            (
                candidate.get("end_ms")
                for candidate in source.get("rounds") or []
                if candidate.get("round_num") == expected
            ),
            None,
        )):
            raise SelectorError(
                f"{map_id} round {expected} end differs from source plan"
            )
        if not (
            _same_number(start, start)
            and _same_number(end, end)
            and float(start) < float(end)
        ):
            raise SelectorError(f"{map_id} round {expected} has invalid range")
        result.append(
            {
                "round_num": expected,
                "start_ms": float(start),
                "end_ms": float(end),
            }
        )
    return result


def _load_input3(
    input_dir: Path, source: dict[str, Any], accepted_rounds: list[dict[str, Any]]
) -> dict[str, Any]:
    path = input_dir / f"{source['map_id']}.json"
    if not path.is_file():
        raise SelectorError(f"missing current input-3 file: {path}")
    value = read_json(path)
    if value.get("schema_version") != "trajectory-input-3":
        raise SelectorError(f"{path}: current input must be trajectory-input-3")
    if value.get("asset_id") != source.get("asset_id"):
        raise SelectorError(f"{path}: asset_id does not match source plan")
    if value.get("map_name") != source.get("map_name"):
        raise SelectorError(f"{path}: map_name does not match source plan")
    if len(value.get("roster") or []) != 10:
        raise SelectorError(f"{path}: expected ten roster entries")
    input_rounds = value.get("rounds") or []
    for accepted in accepted_rounds:
        matches = [
            row
            for row in input_rounds
            if row.get("round_num") == accepted["round_num"]
        ]
        if len(matches) != 1:
            raise SelectorError(
                f"{path}: round {accepted['round_num']} is missing or duplicated"
            )
        row = matches[0]
        if not _same_number(row.get("video_start_ms"), accepted["start_ms"]):
            raise SelectorError(
                f"{path}: round {accepted['round_num']} start differs from accepted boundary"
            )
        if not _same_number(row.get("video_end_ms"), accepted["end_ms"]):
            raise SelectorError(
                f"{path}: round {accepted['round_num']} end differs from accepted boundary"
            )
    roster_confirmation = value.get("roster_confirmation")
    if not isinstance(roster_confirmation, dict):
        raise SelectorError(f"{path}: roster provenance is missing")
    return {
        "path": path.resolve(),
        "sha256": file_sha256(path),
        "schema_version": value["schema_version"],
        "roster_count": len(value["roster"]),
        "roster_confirmation_sha256": roster_confirmation.get(
            "confirmation_sha256"
        ),
        "roster_verified": value.get("roster_verified"),
    }


def build_selector_payload(
    *,
    accepted_plan_path: Path = DEFAULT_ACCEPTED_PLAN,
    template_path: Path = DEFAULT_TEMPLATE,
    input_dir: Path = DEFAULT_INPUT_DIR,
    server_root: Path = DEFAULT_SERVER_ROOT,
) -> dict[str, Any]:
    """Build an empty selector dataset from accepted, read-only inputs."""

    accepted_plan_path = accepted_plan_path.resolve()
    template_path = template_path.resolve()
    input_dir = input_dir.resolve()
    server_root = server_root.resolve()
    plan = read_json(accepted_plan_path)
    template = read_json(template_path)
    if (template.get("sources") or {}).keys() != set(EXPECTED_MAPS):
        raise SelectorError("handoff template source set is not 270-m1/274-m2")
    if plan.get("review_intake", {}).get("status") != (
        "boundaries_accepted_challenge_selection_pending"
    ):
        raise SelectorError("accepted plan is not in challenge-selection-pending state")

    plan_sources = {
        source.get("map_id"): source for source in plan.get("sources") or []
    }
    if set(plan_sources) != set(EXPECTED_MAPS):
        raise SelectorError("accepted source plan must contain exactly 270-m1/274-m2")

    stage0_protocol = current_stage0_protocol()
    sources: list[dict[str, Any]] = []
    selector_material: list[dict[str, Any]] = []
    windows: dict[str, list[Any]] = {}
    for map_id in EXPECTED_MAPS:
        source = plan_sources[map_id]
        template_source = template["sources"][map_id]
        if template_source.get("map_name") != source.get("map_name"):
            raise SelectorError(f"{map_id}: template map_name differs from plan")
        if template_source.get("asset_id") != source.get("asset_id"):
            raise SelectorError(f"{map_id}: template asset_id differs from plan")
        if template_source.get("source_video_id") != source.get("source_video_id"):
            raise SelectorError(f"{map_id}: template video id differs from plan")
        media_path = Path(source.get("media_path") or "").resolve()
        template_media = Path(template_source.get("media_path") or "").resolve()
        if media_path != template_media:
            raise SelectorError(f"{map_id}: template media path differs from plan")
        if not media_path.is_file():
            raise SelectorError(f"{map_id}: source video does not exist: {media_path}")
        if not media_path.is_relative_to(server_root):
            raise SelectorError(f"{map_id}: source video is outside the server root")

        rounds = _source_rounds_from_boundaries(plan, source)
        template_ranges = {
            row.get("round_num"): row
            for row in template_source.get("accepted_round_ranges") or []
        }
        if set(template_ranges) != set(EXPECTED_ROUNDS):
            raise SelectorError(f"{map_id}: template accepted rounds differ")
        for row in rounds:
            template_row = template_ranges[row["round_num"]]
            if not _same_number(row["start_ms"], template_row.get("start_ms")):
                raise SelectorError(f"{map_id}: template round start differs")
            if not _same_number(row["end_ms"], template_row.get("end_ms")):
                raise SelectorError(f"{map_id}: template round end differs")

        input_receipt = _load_input3(input_dir, source, rounds)
        media_stat = media_path.stat()
        video_url = "/" + media_path.relative_to(server_root).as_posix()
        row = {
            "map_id": map_id,
            "map_name": source["map_name"],
            "split": source["split"],
            "asset_id": source["asset_id"],
            "source_video_id": source["source_video_id"],
            "media_path": str(media_path),
            "video_url": video_url,
            "media_size": media_stat.st_size,
            "media_mtime_ns": media_stat.st_mtime_ns,
            "rounds": rounds,
            "input": {
                "path": str(input_receipt["path"]),
                "sha256": input_receipt["sha256"],
                "schema_version": input_receipt["schema_version"],
                "roster_count": input_receipt["roster_count"],
                "roster_confirmation_sha256": input_receipt[
                    "roster_confirmation_sha256"
                ],
                "roster_verified": input_receipt["roster_verified"],
            },
        }
        sources.append(row)
        windows[map_id] = []
        selector_material.append(
            {
                "map_id": map_id,
                "map_name": row["map_name"],
                "asset_id": row["asset_id"],
                "source_video_id": row["source_video_id"],
                "media_size": row["media_size"],
                "media_mtime_ns": row["media_mtime_ns"],
                "rounds": rounds,
                "input_sha256": row["input"]["sha256"],
                "input_schema_version": row["input"]["schema_version"],
                "roster_confirmation_sha256": row["input"][
                    "roster_confirmation_sha256"
                ],
            }
        )

    selector_id = digest(
        {
            "selector_version": SELECTOR_VERSION,
            "stage0_protocol": stage0_protocol,
            "accepted_plan_sha256": file_sha256(accepted_plan_path),
            "template_sha256": file_sha256(template_path),
            "sources": selector_material,
        }
    )
    return {
        "schema_version": SELECTOR_SCHEMA,
        "selector_version": SELECTOR_VERSION,
        "selector_id": selector_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "draft",
        "stage0_protocol": stage0_protocol,
        "input_schema_version": "trajectory-input-3",
        "template_protocol": template.get("based_on_protocol"),
        "template_sha256": file_sha256(template_path),
        "accepted_plan_sha256": file_sha256(accepted_plan_path),
        "target_per_source": TARGET_PER_SOURCE,
        "human_confirmed_windows": 0,
        "formal_sampling_ready": False,
        "stage0_complete": False,
        "ready_for_stage1": False,
        "sources": sources,
        "challenge_windows": windows,
        "boundary_policy": {
            "rounds_may_repeat": True,
            "equal_count_per_round_required": False,
            "exact_duplicate_ui_block": True,
            "partial_overlap_ui": "warn_and_require_confirmation",
        },
        "difficulty_examples": [
            "选手图标靠得很近或重叠",
            "发生交战，图标快速移动或短暂消失",
            "被烟雾、HUD 或画面元素遮挡",
            "小地图隐藏、转场或布局失效",
        ],
    }


def validate_window(
    window: dict[str, Any], source: dict[str, Any]
) -> list[str]:
    """Validate one canonical five-field window against accepted rounds."""

    errors: list[str] = []
    expected = {
        "round_num",
        "start_ms",
        "end_ms",
        "selection_source",
        "selection_evidence",
    }
    if set(window) != expected:
        errors.append("window fields must be exactly the five canonical fields")
        return errors
    round_num = window.get("round_num")
    if isinstance(round_num, bool) or not isinstance(round_num, int):
        errors.append("round_num must be an integer")
        return errors
    rounds = {row["round_num"]: row for row in source.get("rounds") or []}
    accepted = rounds.get(round_num)
    if not accepted:
        errors.append(f"round_num {round_num} is not accepted")
        return errors
    start, end = window.get("start_ms"), window.get("end_ms")
    if not _same_number(start, start):
        errors.append("start_ms must be a finite number")
    if not _same_number(end, end):
        errors.append("end_ms must be a finite number")
    if isinstance(start, bool) or not isinstance(start, int):
        errors.append("start_ms must be an integer millisecond")
    if isinstance(end, bool) or not isinstance(end, int):
        errors.append("end_ms must be an integer millisecond")
    if errors:
        return errors
    if float(start) >= float(end):
        errors.append("start_ms must be less than end_ms")
    if float(start) < float(accepted["start_ms"]):
        errors.append("start_ms is before the accepted round start")
    if float(end) > float(accepted["end_ms"]):
        errors.append("end_ms is after the accepted round end")
    if window.get("selection_source") != "original_video":
        errors.append("selection_source must be original_video")
    evidence = window.get("selection_evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        errors.append("selection_evidence must be a non-empty string")
    return errors


def preflight(
    payload: dict[str, Any], windows: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Validate selector output without invoking formal stage-0 gates."""

    errors: list[str] = []
    per_source: dict[str, Any] = {}
    sources = {source["map_id"]: source for source in payload["sources"]}
    for map_id, source in sources.items():
        rows = windows.get(map_id) or []
        source_errors: list[str] = []
        if len(rows) != TARGET_PER_SOURCE:
            source_errors.append(
                f"expected {TARGET_PER_SOURCE} windows, found {len(rows)}"
            )
        seen: set[tuple[int, int, int]] = set()
        for index, row in enumerate(rows, 1):
            row_errors = validate_window(row, source)
            source_errors.extend(f"window {index}: {error}" for error in row_errors)
            if row_errors:
                continue
            key = (
                row["round_num"],
                row["start_ms"],
                row["end_ms"],
            )
            if key in seen:
                source_errors.append(f"window {index}: exact duplicate interval")
            seen.add(key)
        per_source[map_id] = {
            "count": len(rows),
            "target": TARGET_PER_SOURCE,
            "complete": not source_errors,
            "errors": source_errors,
        }
        errors.extend(f"{map_id}: {error}" for error in source_errors)
    passed = not errors and set(windows) == set(sources)
    return {
        "stage0_protocol": payload["stage0_protocol"],
        "challenge_windows_preflight_passed": passed,
        "formal_sampling_ready": False,
        "stage0_complete": False,
        "ready_for_stage1": False,
        "total": sum(len(rows) for rows in windows.values()),
        "target_total": TARGET_PER_SOURCE * len(sources),
        "per_source": per_source,
        "errors": errors,
        "limitation": (
            "This preflight validates selector windows only. It does not merge a "
            "canonical source plan or invoke prepare/report/check/freeze."
        ),
    }


def render_selector(payload: dict[str, Any]) -> str:
    template_path = Path(__file__).with_name("challenge_selector.html")
    template = template_path.read_text(encoding="utf-8")
    if template.count(DATA_TOKEN) != 1:
        raise SelectorError("selector HTML must contain the data token exactly once")
    embedded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    ).replace("</", "<\\/")
    return template.replace(DATA_TOKEN, embedded)


def _protected_output(path: Path) -> bool:
    stage_root = DEFAULT_SERVER_ROOT / "trajectory" / "stage0"
    protected = {
        (stage_root / "draft-setup").resolve(),
        (stage_root / "review-intake").resolve(),
        (stage_root / "9a0743834e8c36624b2c").resolve(),
        (stage_root / "challenge-selector-20261025").resolve(),
    }
    return path in protected or any(root in path.parents for root in protected)


def generate(
    *,
    output: Path = DEFAULT_OUTPUT,
    accepted_plan_path: Path = DEFAULT_ACCEPTED_PLAN,
    template_path: Path = DEFAULT_TEMPLATE,
    input_dir: Path = DEFAULT_INPUT_DIR,
    server_root: Path = DEFAULT_SERVER_ROOT,
    replace_generated: bool = False,
) -> dict[str, Any]:
    output = output.resolve()
    if _protected_output(output):
        raise SelectorError("selector output cannot overwrite protected stage-0 data")
    payload = build_selector_payload(
        accepted_plan_path=accepted_plan_path,
        template_path=template_path,
        input_dir=input_dir,
        server_root=server_root,
    )
    data_path = output / "selector-data.json"
    html_path = output / "index.html"
    if (data_path.exists() or html_path.exists()) and not replace_generated:
        raise SelectorError(
            "generated selector output already exists; use a new output directory"
        )
    atomic_json(data_path, payload)
    atomic_text(html_path, render_selector(payload))
    return {
        "output": str(output),
        "html": str(html_path),
        "data": str(data_path),
        "selector_id": payload["selector_id"],
        "stage0_protocol": payload["stage0_protocol"],
        "human_confirmed_windows": payload["human_confirmed_windows"],
        "target_total": TARGET_PER_SOURCE * len(payload["sources"]),
        "formal_sampling_ready": False,
        "stage0_complete": False,
    }


def _content_type(path: Path) -> str:
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _parse_range(header: str, size: int) -> tuple[int, int] | None:
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not match:
        return None
    left, right = match.groups()
    if not left and not right:
        return None
    if not left:
        length = int(right)
        if length <= 0:
            return None
        start, end = max(0, size - length), size - 1
    else:
        start = int(left)
        end = int(right) if right else size - 1
        if start >= size or end < start:
            return None
        end = min(end, size - 1)
    return start, end


class RangeRequestHandler(SimpleHTTPRequestHandler):
    """Loopback static server with a single-range implementation for MP4 seek."""

    server_version = "ChallengeSelector/1"

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def _candidate_path(self) -> Path | None:
        root = Path(self.directory).resolve()
        relative = unquote(urlsplit(self.path).path).lstrip("/")
        candidate = (root / relative).resolve()
        if candidate != root and root not in candidate.parents:
            self.send_error(HTTPStatus.FORBIDDEN, "Path outside selector server root")
            return None
        if candidate.is_dir():
            candidate = candidate / "index.html"
        return candidate

    def _send_range(self) -> bool:
        header = self.headers.get("Range")
        if not header:
            return False
        candidate = self._candidate_path()
        if candidate is None:
            return True
        if not candidate.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return True
        size = candidate.stat().st_size
        window = _parse_range(header, size)
        if window is None:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return True
        start, end = window
        length = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", _content_type(candidate))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        if self.command == "HEAD":
            return True
        with candidate.open("rb") as source:
            source.seek(start)
            remaining = length
            try:
                while remaining:
                    block = source.read(min(64 * 1024, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # Browsers routinely cancel speculative media ranges while seeking.
                pass
        return True

    def do_GET(self) -> None:
        if not self._send_range():
            super().do_GET()

    def do_HEAD(self) -> None:
        if not self._send_range():
            super().do_HEAD()


class SelectorHTTPServer(ThreadingHTTPServer):
    daemon_threads = True


def serve(root: Path, port: int = 8765, pid_file: Path | None = None) -> None:
    root = root.resolve()
    if not root.is_dir():
        raise SelectorError(f"server root does not exist: {root}")
    handler = lambda *args, **kwargs: RangeRequestHandler(  # noqa: E731
        *args, directory=str(root), **kwargs
    )
    httpd = SelectorHTTPServer(("127.0.0.1", port), handler)
    if pid_file:
        atomic_text(pid_file, f"{os.getpid()}\n")
    address, actual_port = httpd.server_address[:2]
    print(f"Challenge selector server: http://{address}:{actual_port}/", flush=True)
    print(f"Repository root served: {root}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if pid_file and pid_file.exists():
            pid_file.unlink()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser(
        "generate", help="Generate a blank selector page from accepted inputs"
    )
    generate_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    generate_parser.add_argument(
        "--accepted-plan", type=Path, default=DEFAULT_ACCEPTED_PLAN
    )
    generate_parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    generate_parser.add_argument("--inputs-dir", type=Path, default=DEFAULT_INPUT_DIR)
    generate_parser.add_argument(
        "--server-root", type=Path, default=DEFAULT_SERVER_ROOT
    )
    generate_parser.add_argument(
        "--replace-generated",
        action="store_true",
        help="Replace only the generated selector files in the chosen output",
    )
    serve_parser = commands.add_parser(
        "serve", help="Serve selector and media on loopback with MP4 Range support"
    )
    serve_parser.add_argument("--root", type=Path, default=DEFAULT_SERVER_ROOT)
    serve_parser.add_argument("--port", type=int, default=8765)
    serve_parser.add_argument("--pid-file", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _build_parser().parse_args(argv)
    if arguments.command == "generate":
        result = generate(
            output=arguments.output,
            accepted_plan_path=arguments.accepted_plan,
            template_path=arguments.template,
            input_dir=arguments.inputs_dir,
            server_root=arguments.server_root,
            replace_generated=arguments.replace_generated,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if arguments.command == "serve":
        serve(
            arguments.root,
            port=arguments.port,
            pid_file=arguments.pid_file,
        )
        return 0
    raise AssertionError(arguments.command)


if __name__ == "__main__":
    raise SystemExit(main())
