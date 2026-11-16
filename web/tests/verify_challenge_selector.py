"""Independent Edge/browser acceptance for the stage-0 challenge selector.

This runner writes only below its ``verification`` directory. It starts its own
loopback server on an ephemeral port, uses an isolated temporary Edge profile,
and never imports records into a formal stage-0 batch.
"""

from __future__ import annotations

import json
import math
import mimetypes
import os
import re
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright


REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFICATION = (
    REPO_ROOT
    / "exports"
    / "vod_enrichment"
    / "validation"
    / "stage0_coordination_20261027"
    / "selector-v2"
)
SERVER_ROOT = REPO_ROOT / "exports" / "vod_enrichment"
PAGE_PATH = "/trajectory/stage0/challenge-selector-stage0-4/index.html"
PAGE_FILE = SERVER_ROOT / PAGE_PATH.lstrip("/")
LEGACY_BASELINE = VERIFICATION / "baseline.json"

sys.path.insert(0, str(REPO_ROOT))
from src.vod_enrichment import challenge_selector as selector  # noqa: E402


class Evidence:
    def __init__(self) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"independent-edge-{stamp}"
        self.output = VERIFICATION / self.run_id
        self.output.mkdir(parents=True, exist_ok=False)
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.checks: list[dict[str, Any]] = []
        self.fatal: dict[str, Any] | None = None
        self.page_errors: list[str] = []
        self.console_errors: list[dict[str, Any]] = []
        self.request_failures: list[dict[str, Any]] = []
        self.media_responses: list[dict[str, Any]] = []
        self.http_error_responses: list[dict[str, Any]] = []
        self.server: selector.SelectorHTTPServer | None = None
        self.server_thread: threading.Thread | None = None
        self.base_url: str | None = None

    def check(self, name: str, passed: bool, detail: Any = None) -> None:
        self.checks.append(
            {
                "name": name,
                "passed": bool(passed),
                "detail": detail,
            }
        )

    def payload(self) -> dict[str, Any]:
        failed = [row for row in self.checks if not row["passed"]]
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "status": (
                "failed"
                if self.fatal
                else "passed_with_findings"
                if failed
                else "passed"
            ),
            "output_dir": str(self.output),
            "server": {
                "bind": (
                    list(self.server.server_address[:2]) if self.server else None
                ),
                "base_url": self.base_url,
                "root": str(SERVER_ROOT),
            },
            "page": str(PAGE_FILE),
            "profile": "temporary persistent Edge profile under the run directory",
            "checks": self.checks,
            "failed_checks": failed,
            "fatal": self.fatal,
            "page_errors": self.page_errors,
            "console_errors": self.console_errors,
            "request_failures": self.request_failures,
            "media_responses": self.media_responses,
            "http_error_responses": self.http_error_responses,
            "real_reference_imports": 0,
            "prepare_invoked": False,
            "freeze_invoked": False,
            "stage0_complete": False,
        }

    def write(self) -> None:
        selector.atomic_json(self.output / "run.json", self.payload())


def request(url: str, *, headers: dict[str, str] | None = None):
    req = urllib.request.Request(url, headers=headers or {})
    return urllib.request.urlopen(req, timeout=15)


def start_server(evidence: Evidence) -> None:
    handler = lambda *args, **kwargs: selector.RangeRequestHandler(  # noqa: E731
        *args, directory=str(SERVER_ROOT), **kwargs
    )
    evidence.server = selector.SelectorHTTPServer(("127.0.0.1", 0), handler)
    evidence.server_thread = threading.Thread(
        target=evidence.server.serve_forever, daemon=True
    )
    evidence.server_thread.start()
    host, port = evidence.server.server_address[:2]
    evidence.base_url = f"http://{host}:{port}"
    evidence.check(
        "isolated server binds loopback",
        host == "127.0.0.1" and int(port) > 0,
        {"host": host, "port": port},
    )


def stop_server(evidence: Evidence) -> None:
    if evidence.server:
        evidence.server.shutdown()
        evidence.server.server_close()
    if evidence.server_thread:
        evidence.server_thread.join(timeout=5)


def test_http(evidence: Evidence) -> None:
    assert evidence.base_url
    page_url = evidence.base_url + PAGE_PATH
    with request(page_url) as response:
        body = response.read()
        evidence.check(
            "real empty page over loopback HTTP",
            response.status == 200 and b"trajectory-stage0-4" in body,
            {
                "status": response.status,
                "content_type": response.headers.get("Content-Type"),
                "body_prefix": body[:100].decode("utf-8", errors="replace"),
                "body_length": len(body),
            },
        )

    media_url = evidence.base_url + "/media/lp-IlWP2raQ.mp4"
    with request(media_url, headers={"Range": "bytes=0-1023"}) as response:
        data = response.read()
        evidence.check(
            "actual source video Range response",
            response.status == 206
            and response.headers.get("Accept-Ranges") == "bytes"
            and re.fullmatch(
                r"bytes 0-1023/\d+", response.headers.get("Content-Range") or ""
            )
            is not None
            and len(data) == 1024,
            {
                "status": response.status,
                "accept_ranges": response.headers.get("Accept-Ranges"),
                "content_range": response.headers.get("Content-Range"),
                "content_length": response.headers.get("Content-Length"),
                "bytes_read": len(data),
            },
        )

    try:
        request(media_url, headers={"Range": "bytes=999999999999999-"})
        invalid_range = {"status": None, "body": "request unexpectedly succeeded"}
    except urllib.error.HTTPError as exc:
        invalid_range = {
            "status": exc.code,
            "content_range": exc.headers.get("Content-Range"),
        }
    evidence.check(
        "invalid Range rejected with 416",
        invalid_range.get("status") == 416,
        invalid_range,
    )


def verify_legacy_hashes(evidence: Evidence) -> None:
    baseline = json.loads(LEGACY_BASELINE.read_text(encoding="utf-8"))
    checks = []
    for row in baseline["files"]:
        path = REPO_ROOT / row["path"]
        current = selector.file_sha256(path)
        checks.append(
            {
                "path": row["path"],
                "baseline_sha256": row["sha256"],
                "current_sha256": current,
                "match": current == row["sha256"],
            }
        )
    evidence.check(
        "legacy review inputs unchanged from pre-handoff baseline",
        all(row["match"] for row in checks),
        checks,
    )


def wait_video(page) -> None:
    page.wait_for_function(
        "() => document.querySelector('#video').readyState >= 1", timeout=90000
    )
    page.wait_for_timeout(500)


def seek_video(page, milliseconds: float) -> dict[str, Any]:
    result = page.evaluate(
        """async (milliseconds) => {
            const video = document.querySelector('#video');
            const target = milliseconds / 1000;
            if (Math.abs(video.currentTime - target) < 0.001) {
                return {currentTime: video.currentTime, target};
            }
            await new Promise((resolve, reject) => {
                const timer = setTimeout(() => reject(new Error('seek timeout')), 30000);
                const done = () => { clearTimeout(timer); resolve(); };
                video.addEventListener('seeked', done, {once: true});
                video.currentTime = target;
            });
            return {currentTime: video.currentTime, target};
        }""",
        milliseconds,
    )
    page.wait_for_timeout(100)
    return result


def fill_candidate(
    page,
    start_ms: float,
    end_ms: float,
    reason: str,
    watched: bool = True,
) -> None:
    page.locator("#startMs").fill(str(start_ms))
    page.locator("#endMs").fill(str(end_ms))
    page.locator("#reason").fill(reason)
    if watched:
        page.locator("#watched").check()
    else:
        page.locator("#watched").uncheck()


def current_state(page) -> dict[str, Any] | None:
    return page.evaluate(
        """() => {
            const key = `trajectory-stage0-challenge-selector:draft:v1:${DATA.selector_id}`;
            const raw = localStorage.getItem(key);
            return raw ? JSON.parse(raw) : null;
        }"""
    )


def storage_raw(page) -> str | None:
    return page.evaluate(
        """() => {
            const key = `trajectory-stage0-challenge-selector:draft:v1:${DATA.selector_id}`;
            return localStorage.getItem(key);
        }"""
    )


def save_download(page, button: str, destination: Path) -> dict[str, Any]:
    with page.expect_download(timeout=30000) as download_info:
        page.locator(button).click()
    download = download_info.value
    download.save_as(destination)
    return json.loads(destination.read_text(encoding="utf-8"))


def fill_to_target(page, map_id: str, evidence: Evidence) -> None:
    page.select_option("#source", map_id)
    page.wait_for_timeout(200)
    data = page.evaluate(
        """() => ({data: DATA, state: state})"""
    )
    source = next(
        row for row in data["data"]["sources"] if row["map_id"] == map_id
    )
    rows = data["state"]["windows"][map_id]
    index = len(rows)
    while index < selector.TARGET_PER_SOURCE:
        accepted = source["rounds"][index % len(source["rounds"])]
        cycle = index // len(source["rounds"])
        start = accepted["start_ms"] + (cycle + 1) * 5000
        end = start + 1000
        page.select_option("#round", str(accepted["round_num"]))
        fill_candidate(
            page,
            start,
            end,
            f"QA synthetic {map_id} window {index + 1}; not human evidence",
            watched=True,
        )
        page.locator("#add").click()
        page.wait_for_timeout(80)
        count = page.evaluate(
            "(mapId) => state.windows[mapId].length", map_id
        )
        if count != index + 1:
            raise AssertionError(
                f"{map_id}: add {index + 1} failed: "
                f"{page.locator('#formStatus').inner_text()}"
            )
        index = count
    evidence.check(
        f"{map_id} reaches exactly 10 via UI",
        len(page.evaluate("(mapId) => state.windows[mapId]", map_id))
        == selector.TARGET_PER_SOURCE,
        page.locator("#progress").inner_text(),
    )


def browser_acceptance(evidence: Evidence) -> None:
    assert evidence.base_url
    profile_parent = evidence.output / "profile"
    profile_parent.mkdir()
    page_url = evidence.base_url + PAGE_PATH

    with tempfile.TemporaryDirectory(
        prefix="edge-profile-", dir=profile_parent
    ) as profile_dir:
        with sync_playwright() as playwright:
            context = playwright.chromium.launch_persistent_context(
                user_data_dir=profile_dir,
                channel="msedge",
                headless=True,
                accept_downloads=True,
                viewport={"width": 1440, "height": 1000},
            )
            page = context.pages[0] if context.pages else context.new_page()

            def page_error(error) -> None:
                evidence.page_errors.append(str(error))

            def console(message) -> None:
                if message.type == "error":
                    evidence.console_errors.append(
                        {"text": message.text, "location": message.location}
                    )

            def request_failed(request) -> None:
                evidence.request_failures.append(
                    {"url": request.url, "failure": request.failure}
                )

            def response(reply) -> None:
                if reply.status >= 400:
                    evidence.http_error_responses.append(
                        {
                            "url": reply.url,
                            "status": reply.status,
                            "method": reply.request.method,
                        }
                    )
                if ".mp4" not in reply.url:
                    return
                request_headers = reply.request.headers
                evidence.media_responses.append(
                    {
                        "url": reply.url,
                        "status": reply.status,
                        "range": request_headers.get("range"),
                        "content_range": reply.headers.get("content-range"),
                        "content_length": reply.headers.get("content-length"),
                        "accept_ranges": reply.headers.get("accept-ranges"),
                    }
                )

            page.on("pageerror", page_error)
            page.on("console", console)
            page.on("requestfailed", request_failed)
            page.on("response", response)

            page.goto(page_url, wait_until="load", timeout=30000)
            wait_video(page)

            initial = page.evaluate(
                """() => ({
                    protocol: DATA.stage0_protocol,
                    selectorId: DATA.selector_id,
                    human: DATA.human_confirmed_windows,
                    formal: DATA.formal_sampling_ready,
                    stage0: DATA.stage0_complete,
                    ready: DATA.ready_for_stage1,
                    sources: DATA.sources.map(s => s.map_id),
                    progress: [...document.querySelectorAll('#progress .pill')].map(x => x.textContent),
                    stored: localStorage.length,
                    videoDuration: document.querySelector('#video').duration,
                    videoCurrentTime: document.querySelector('#video').currentTime,
                    videoSrc: document.querySelector('#video').src
                })"""
            )
            evidence.check(
                "fresh isolated profile starts at 0/20",
                initial["human"] == 0
                and initial["progress"][:2] == ["270-m1 0/10", "274-m2 0/10"]
                and initial["progress"][2] == "总计 0/20"
                and initial["stored"] == 0,
                initial,
            )
            evidence.check(
                "page uses current stage0-4 and completion flags stay false",
                initial["protocol"] == "trajectory-stage0-4"
                and initial["formal"] is False
                and initial["stage0"] is False
                and initial["ready"] is False,
                initial,
            )
            forbidden_ui_terms = (
                "prepare",
                "report",
                "check",
                "freeze",
                "formal_sampling_ready",
                "stage0_complete",
                "ready_for_stage1",
                "selector_id",
                "Selector ID",
                "storageKey",
                "original_video",
            )
            visible_text = page.evaluate(
                """() => {
                    const copy = document.body.cloneNode(true);
                    copy.querySelectorAll('details,script,style').forEach(node => node.remove());
                    return copy.textContent || '';
                }"""
            )
            evidence.check(
                "customer-facing UI hides internal fields and command terminology",
                not any(term in visible_text for term in forbidden_ui_terms),
                {
                    "forbidden_terms_found": [
                        term for term in forbidden_ui_terms if term in visible_text
                    ]
                },
            )
            evidence.check(
                "real video metadata loaded in Edge",
                initial["videoDuration"] > 0,
                {
                    "duration": initial["videoDuration"],
                    "currentTime": initial["videoCurrentTime"],
                    "src": initial["videoSrc"],
                },
            )
            evidence.check(
                "page load has no favicon 404",
                not any(
                    row["url"].endswith("/favicon.ico")
                    and row["status"] == 404
                    for row in evidence.http_error_responses
                ),
                evidence.http_error_responses,
            )
            page.screenshot(
                path=str(evidence.output / "desktop-initial.png"),
                full_page=True,
            )

            first_round = page.evaluate(
                "() => currentSource().rounds[0]"
            )
            first_seek = seek_video(page, first_round["start_ms"])
            evidence.check(
                "real Edge video seek reaches accepted round start",
                abs(first_seek["currentTime"] - first_seek["target"]) <= 0.05,
                first_seek,
            )
            page.locator("#markStart").click()
            marked_start = int(page.locator("#startMs").input_value())
            seek_video(page, first_round["start_ms"] + 4000)
            page.locator("#markEnd").click()
            marked_end = int(page.locator("#endMs").input_value())
            evidence.check(
                "one-key round start produces an in-range savable PTS",
                marked_start >= first_round["start_ms"]
                and marked_start < marked_end <= first_round["end_ms"]
                and marked_start == math.ceil(first_round["start_ms"] - 1e-6)
                and isinstance(marked_start, int)
                and isinstance(marked_end, int),
                {
                    "marked_start": marked_start,
                    "marked_end": marked_end,
                    "round_start": first_round["start_ms"],
                    "rounding_delta_ms": marked_start - first_round["start_ms"],
                    "precision": "start ceil, end floor to integer milliseconds",
                },
            )
            page.locator("#reason").fill(
                "QA synthetic crowded segment; not human evidence"
            )
            page.locator("#watched").check()
            page.locator("#add").click()
            page.wait_for_timeout(100)
            evidence.check(
                "clicked start/end/reason/watched creates one five-field window",
                page.evaluate(
                    "(mapId) => state.windows[mapId].length === 1 && Object.keys(state.windows[mapId][0]).length === 5",
                    "270-m1",
                ),
                page.evaluate("() => state.windows['270-m1'][0]"),
            )

            duplicate_start = page.evaluate(
                "() => state.windows['270-m1'][0].start_ms"
            )
            duplicate_end = page.evaluate(
                "() => state.windows['270-m1'][0].end_ms"
            )
            fill_candidate(
                page,
                duplicate_start,
                duplicate_end,
                "QA synthetic duplicate",
            )
            page.locator("#add").click()
            duplicate_message = page.locator("#formStatus").inner_text()
            evidence.check(
                "UI blocks an exact duplicate interval",
                page.evaluate("() => state.windows['270-m1'].length") == 1
                and "完全相同区间" in duplicate_message,
                duplicate_message,
            )

            overlap_start = duplicate_start + 500
            overlap_end = duplicate_end + 500
            fill_candidate(
                page,
                overlap_start,
                overlap_end,
                "QA synthetic partial overlap",
            )
            page.locator("#add").click()
            warning = page.locator("#formStatus").inner_text()
            count_after_warning = page.evaluate(
                "() => state.windows['270-m1'].length"
            )
            count_before_overlap_confirmation = count_after_warning
            page.locator("#add").click()
            page.wait_for_timeout(100)
            count_after_confirmation = page.evaluate(
                "() => state.windows['270-m1'].length"
            )
            evidence.check(
                "partial overlap warns once and accepts only after confirmation",
                count_after_warning == 1
                and count_after_confirmation == count_before_overlap_confirmation + 1
                and "部分重叠" in warning,
                {"warning": warning, "counts": [count_after_warning, count_after_confirmation]},
            )

            first_row = page.locator("#windows tr").first
            first_row.get_by_role("button", name="编辑", exact=True).click()
            edit_watched = page.locator("#watched").is_checked()
            edit_message = page.locator("#formStatus").inner_text()
            page.locator("#reason").fill(
                "QA synthetic edited segment; not human evidence"
            )
            page.locator("#watched").check()
            page.locator("#add").click()
            page.wait_for_timeout(100)
            evidence.check(
                "edit requires fresh watched confirmation",
                edit_watched is False and "重新勾选" in edit_message,
                edit_message,
            )

            page.once("dialog", lambda dialog: dialog.accept())
            page.locator("#windows tr").nth(1).get_by_role(
                "button", name="删除", exact=True
            ).click()
            page.wait_for_timeout(100)
            count_after_delete = count_after_confirmation - 1
            evidence.check(
                "delete removes one window and restores capacity",
                page.evaluate("() => state.windows['270-m1'].length")
                == count_after_delete,
                page.evaluate("() => state.windows['270-m1']"),
            )

            invalid_cases = [
                ("start equals end", 120000, 120000, "取整后开始必须早于结束"),
                ("start before round", 1, 2000, "开始早于"),
                ("end after round", 169000, 180000, "结束晚于"),
                (
                    "rounds to empty interval",
                    first_round["start_ms"] + 10000.1,
                    first_round["start_ms"] + 10000.9,
                    "取整后开始必须早于结束",
                ),
            ]
            invalid_results = {}
            for label, start, end, expected in invalid_cases:
                fill_candidate(page, start, end, f"QA {label}")
                page.locator("#add").click()
                message = page.locator("#formStatus").inner_text()
                invalid_results[label] = message
            fill_candidate(
                page, 120000, 121000, "QA missing confirmation", watched=False
            )
            page.locator("#add").click()
            invalid_results["missing watched"] = page.locator(
                "#formStatus"
            ).inner_text()
            fill_candidate(page, 120000, 121000, "   ")
            page.locator("#add").click()
            invalid_results["empty reason"] = page.locator(
                "#formStatus"
            ).inner_text()
            evidence.check(
                "time and required-confirmation error boundaries are visible",
                all(
                    expected in invalid_results[label]
                    for label, _, _, expected in invalid_cases
                )
                and "缺少已观看" in invalid_results["missing watched"]
                and "困难原因不能为空" in invalid_results["empty reason"],
                invalid_results,
            )

            incomplete_backup = save_download(
                page,
                "#backup",
                evidence.output / "incomplete-backup.json",
            )
            evidence.check(
                "incomplete draft export is explicitly restorable and not formal",
                incomplete_backup["submission_status"]
                == "draft_incomplete_restorable"
                and incomplete_backup["formal_sampling_ready"] is False
                and incomplete_backup["stage0_complete"] is False,
                {
                    "submission_status": incomplete_backup["submission_status"],
                    "preflight": incomplete_backup["preflight"],
                },
            )
            page.reload(wait_until="load")
            wait_video(page)
            evidence.check(
                "reload restores incomplete draft",
                page.evaluate("() => state.windows['270-m1'].length")
                == count_after_delete
                and "已恢复" in page.locator("#exportStatus").inner_text(),
                {
                    "state": current_state(page),
                    "status": page.locator("#exportStatus").inner_text(),
                },
            )

            page.select_option("#source", "274-m2")
            wait_video(page)
            source_switch = page.evaluate(
                """() => ({
                    source: state.current_source,
                    round: state.current_round,
                    form: state.form,
                    video: document.querySelector('#video').src,
                    readyState: document.querySelector('#video').readyState,
                    duration: document.querySelector('#video').duration,
                    count: state.windows['274-m2'].length
                })"""
            )
            evidence.check(
                "source switch changes video, resets round/form, and isolates rows",
                source_switch["source"] == "274-m2"
                and source_switch["round"] == 2
                and source_switch["count"] == 0
                and source_switch["form"]["start_ms"] is None
                and "wxLBIUFxLTg.mp4" in source_switch["video"]
                and source_switch["readyState"] >= 1
                and source_switch["duration"] > 0,
                source_switch,
            )

            page.select_option("#round", "13")
            page.wait_for_timeout(500)
            round_switch = page.evaluate(
                """() => ({
                    round: state.current_round,
                    target: currentRound().start_ms / 1000,
                    currentTime: document.querySelector('#video').currentTime
                })"""
            )
            evidence.check(
                "source and round switching loads the Haven round-13 seek target",
                round_switch["round"] == 13
                and abs(round_switch["currentTime"] - round_switch["target"]) < 0.1,
                round_switch,
            )

            fill_to_target(page, "274-m2", evidence)
            fill_to_target(page, "270-m1", evidence)
            page.wait_for_timeout(200)
            completed = page.evaluate(
                """() => ({
                    counts: {270: state.windows['270-m1'].length, 274: state.windows['274-m2'].length},
                    total: Object.values(state.windows).reduce((n, rows) => n + rows.length, 0),
                    submitDisabled: document.querySelector('#submit').disabled,
                    progress: document.querySelector('#progress').innerText
                })"""
            )
            evidence.check(
                "20/20 enables complete export only after both sources reach 10",
                completed["counts"] == {"270": 10, "274": 10}
                and completed["total"] == 20
                and completed["submitDisabled"] is False,
                completed,
            )
            page.screenshot(
                path=str(evidence.output / "desktop-complete.png"),
                full_page=True,
            )

            complete_backup = save_download(
                page,
                "#backup",
                evidence.output / "complete-backup.json",
            )
            submission = save_download(
                page,
                "#submit",
                evidence.output / "complete-submission.json",
            )
            submission_rows = [
                row
                for source in submission["sources"].values()
                for row in source["challenge_windows"]
            ]
            five_fields = {
                "round_num",
                "start_ms",
                "end_ms",
                "selection_source",
                "selection_evidence",
            }
            evidence.check(
                "complete export has 20 five-field windows and truthful gate flags",
                submission["preflight"]["challenge_windows_preflight_passed"]
                is True
                and submission["preflight"]["formal_sampling_ready"] is False
                and submission["preflight"]["stage0_complete"] is False
                and submission["formal_sampling_ready"] is False
                and submission["stage0_complete"] is False
                and submission["ready_for_stage1"] is False
                and submission["importable"] is False
                and submission["direct_prepare_supported"] is False
                and submission["direct_freeze_supported"] is False
                and all(
                    source["progress"]["complete"] is True
                    for source in submission["sources"].values()
                )
                and all(
                    source["complete"] is True
                    for source in submission["preflight"]["per_source"].values()
                )
                and len(submission_rows) == 20
                and all(set(row) == five_fields for row in submission_rows),
                {
                    "submission_status": submission["submission_status"],
                    "preflight": submission["preflight"],
                    "rows": len(submission_rows),
                },
            )

            page.locator("#windows tr").first.get_by_role(
                "button", name="删除", exact=True
            ).click()
            page.wait_for_timeout(100)
            page.locator("#restore").set_input_files(
                str(evidence.output / "complete-submission.json")
            )
            page.wait_for_timeout(300)
            evidence.check(
                "valid complete submission re-import restores exactly 20",
                page.evaluate(
                    "() => Object.values(state.windows).reduce((n, r) => n + r.length, 0)"
                )
                == 20
                and "导入成功" in page.locator("#exportStatus").inner_text(),
                {
                    "status": page.locator("#exportStatus").inner_text(),
                    "state": current_state(page),
                },
            )

            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(200)
            mobile = page.evaluate(
                """() => ({
                    width: innerWidth,
                    scrollWidth: document.documentElement.scrollWidth,
                    videoWidth: document.querySelector('#video').getBoundingClientRect().width
                })"""
            )
            evidence.check(
                "narrow 390x844 layout has no horizontal overflow",
                mobile["scrollWidth"] <= mobile["width"] + 1
                and mobile["videoWidth"] > 0,
                mobile,
            )
            page.screenshot(
                path=str(evidence.output / "mobile-complete.png"),
                full_page=True,
            )
            page.set_viewport_size({"width": 1440, "height": 1000})

            # Isolated adversarial import checks. All files are synthetic QA exports.
            page.evaluate("() => localStorage.clear()")
            page.reload(wait_until="load")
            wait_video(page)
            page.locator("#restore").set_input_files(
                str(evidence.output / "complete-submission.json")
            )
            page.wait_for_timeout(200)
            raw_before_bad_source = storage_raw(page)
            bad_source = json.loads(
                (evidence.output / "complete-backup.json").read_text(encoding="utf-8")
            )
            bad_source["state"]["current_source"] = "not-a-source"
            bad_source_path = evidence.output / "invalid-current-source-backup.json"
            selector.atomic_json(bad_source_path, bad_source)
            page.locator("#restore").set_input_files(str(bad_source_path))
            page.wait_for_timeout(400)
            status_after_bad_source = page.locator("#exportStatus").inner_text()
            stored_after_bad_source = page.evaluate(
                """() => {
                    const key = `trajectory-stage0-challenge-selector:draft:v1:${DATA.selector_id}`;
                    const raw = localStorage.getItem(key);
                    return raw ? JSON.parse(raw) : null;
                }"""
            )
            evidence.check(
                "invalid backup rolls back without overwriting saved state",
                stored_after_bad_source
                and stored_after_bad_source.get("current_source") == "270-m1"
                and "当前草稿未改动" in status_after_bad_source
                and storage_raw(page) == raw_before_bad_source,
                {
                    "status": status_after_bad_source,
                    "stored_current_source": (
                        stored_after_bad_source or {}
                    ).get("current_source"),
                    "stored_total": (
                        sum(len(x) for x in stored_after_bad_source.get("windows", {}).values())
                        if stored_after_bad_source
                        else None
                    ),
                },
            )
            page.screenshot(
                path=str(evidence.output / "invalid-import-rollback.png"),
                full_page=True,
            )

            page.evaluate("() => localStorage.clear()")
            page.reload(wait_until="load")
            wait_video(page)
            page.locator("#restore").set_input_files(
                str(evidence.output / "complete-submission.json")
            )
            page.wait_for_timeout(200)
            raw_before_bad_binding = storage_raw(page)
            bad_binding = json.loads(
                (evidence.output / "complete-backup.json").read_text(encoding="utf-8")
            )
            bad_binding["accepted_plan_sha256"] = "0" * 64
            bad_binding_path = evidence.output / "invalid-binding-backup.json"
            selector.atomic_json(bad_binding_path, bad_binding)
            page.locator("#restore").set_input_files(str(bad_binding_path))
            page.wait_for_timeout(300)
            evidence.check(
                "import rejects mismatched accepted-plan/input/source binding header",
                "导入失败" in page.locator("#exportStatus").inner_text()
                and storage_raw(page) == raw_before_bad_binding,
                {
                    "status": page.locator("#exportStatus").inner_text(),
                    "tampered_plan_sha256": bad_binding["accepted_plan_sha256"],
                },
            )
            page.screenshot(
                path=str(evidence.output / "invalid-binding-import.png"),
                full_page=True,
            )

            bad_video_binding = json.loads(
                (evidence.output / "complete-backup.json").read_text(encoding="utf-8")
            )
            bad_video_binding["source_bindings"][0]["source_video_id"] = "wrong-video"
            bad_video_path = evidence.output / "invalid-video-binding-backup.json"
            selector.atomic_json(bad_video_path, bad_video_binding)
            raw_before_bad_video = storage_raw(page)
            page.locator("#restore").set_input_files(str(bad_video_path))
            page.wait_for_timeout(300)
            evidence.check(
                "import rejects mismatched video identity and preserves the complete draft",
                "导入失败" in page.locator("#exportStatus").inner_text()
                and (current_state(page) or {}).get("windows", {}).get("270-m1")
                and len((current_state(page) or {}).get("windows", {}).get("270-m1", [])) == 10
                and storage_raw(page) == raw_before_bad_video,
                {
                    "status": page.locator("#exportStatus").inner_text(),
                    "stored_total": (
                        sum(len(x) for x in (current_state(page) or {}).get("windows", {}).values())
                        if current_state(page)
                        else None
                    ),
                },
            )

            bad_state = json.loads(
                (evidence.output / "complete-backup.json").read_text(encoding="utf-8")
            )
            bad_state["state"]["current_round"] = 999
            bad_state_path = evidence.output / "invalid-state-backup.json"
            selector.atomic_json(bad_state_path, bad_state)
            raw_before_bad_state = storage_raw(page)
            page.locator("#restore").set_input_files(str(bad_state_path))
            page.wait_for_timeout(300)
            evidence.check(
                "import rejects invalid active state before replacing the draft",
                "导入失败" in page.locator("#exportStatus").inner_text()
                and (current_state(page) or {}).get("current_source") == "270-m1"
                and (current_state(page) or {}).get("current_round") == 2
                and storage_raw(page) == raw_before_bad_state,
                {
                    "status": page.locator("#exportStatus").inner_text(),
                    "state": current_state(page),
                },
            )

            page.evaluate("() => localStorage.clear()")
            page.reload(wait_until="load")
            wait_video(page)
            page.locator("#restore").set_input_files(
                str(evidence.output / "complete-submission.json")
            )
            page.wait_for_timeout(200)
            raw_before_bad_window = storage_raw(page)
            bad_window = json.loads(
                (evidence.output / "complete-backup.json").read_text(encoding="utf-8")
            )
            bad_window["state"]["windows"]["270-m1"][0]["round_num"] = 999
            bad_window_path = evidence.output / "invalid-window-backup.json"
            selector.atomic_json(bad_window_path, bad_window)
            page.locator("#restore").set_input_files(str(bad_window_path))
            page.wait_for_timeout(300)
            stored_bad_window = current_state(page)
            evidence.check(
                "import rejects semantically invalid window before replacing state",
                stored_bad_window
                and stored_bad_window["windows"]["270-m1"][0]["round_num"] == 2
                and storage_raw(page) == raw_before_bad_window,
                {
                    "status": page.locator("#exportStatus").inner_text(),
                    "stored_round_num": (
                        (stored_bad_window or {})
                        .get("windows", {})
                        .get("270-m1", [{}])[0]
                        .get("round_num")
                        if stored_bad_window
                        else None
                    ),
                },
            )
            page.screenshot(
                path=str(evidence.output / "invalid-window-import.png"),
                full_page=True,
            )

            raw_before_shape_checks = storage_raw(page)
            shape_statuses = {}
            for label, mutate in (
                (
                    "numeric-evidence",
                    lambda row: row.update(selection_evidence=123),
                ),
                (
                    "extra-field",
                    lambda row: row.update(watched_confirmed=True),
                ),
            ):
                tampered = json.loads(
                    (evidence.output / "complete-backup.json").read_text(
                        encoding="utf-8"
                    )
                )
                mutate(tampered["state"]["windows"]["270-m1"][0])
                tampered_path = evidence.output / f"invalid-{label}-backup.json"
                selector.atomic_json(tampered_path, tampered)
                page.locator("#restore").set_input_files(str(tampered_path))
                page.wait_for_timeout(250)
                shape_statuses[label] = page.locator("#exportStatus").inner_text()
            evidence.check(
                "import enforces the five-field string contract and preserves the draft",
                all("导入失败" in value for value in shape_statuses.values())
                and storage_raw(page) == raw_before_shape_checks
                and page.evaluate(
                    "() => Object.values(state.windows).reduce((n, rows) => n + rows.length, 0)"
                )
                == 20,
                shape_statuses,
            )

            page.evaluate("() => localStorage.clear()")
            page.reload(wait_until="load")
            wait_video(page)
            errors_before_save_failure = len(evidence.page_errors)
            page.evaluate(
                """() => {
                    Storage.prototype.setItem = function() {
                        throw new DOMException('forced quota failure', 'QuotaExceededError');
                    };
                }"""
            )
            fill_candidate(
                page,
                120000,
                121000,
                "QA synthetic save failure; not human evidence",
            )
            page.wait_for_timeout(300)
            save_status = page.locator("#storageState").inner_text()
            evidence.check(
                "localStorage save failure is caught and shown to the user",
                "无法自动保存" in save_status
                and page.locator("#startMs").input_value() == "120000"
                and page.locator("#endMs").input_value() == "121000"
                and not evidence.page_errors[errors_before_save_failure:],
                {
                    "status": save_status,
                    "form": {
                        "start": page.locator("#startMs").input_value(),
                        "end": page.locator("#endMs").input_value(),
                    },
                    "new_page_errors": evidence.page_errors[errors_before_save_failure:],
                },
            )
            page.locator("#add").click()
            page.wait_for_timeout(100)
            backup_after_save_failure = save_download(
                page,
                "#backup",
                evidence.output / "save-failure-backup.json",
            )
            evidence.check(
                "content remains exportable after localStorage failure",
                backup_after_save_failure["state"]["windows"]["270-m1"]
                and backup_after_save_failure["state"]["windows"]["270-m1"][-1][
                    "selection_evidence"
                ]
                == "QA synthetic save failure; not human evidence",
                {
                    "rows": len(
                        backup_after_save_failure["state"]["windows"]["270-m1"]
                    )
                },
            )
            page.screenshot(
                path=str(evidence.output / "save-failure.png"),
                full_page=True,
            )

            evidence.check(
                "real browser run has no page, console, or HTTP errors",
                not evidence.page_errors
                and not evidence.console_errors
                and not evidence.http_error_responses,
                {
                    "page_errors": evidence.page_errors,
                    "console_errors": evidence.console_errors,
                    "http_errors": evidence.http_error_responses,
                },
            )
            context.close()


def main() -> int:
    evidence = Evidence()
    try:
        verify_legacy_hashes(evidence)
        start_server(evidence)
        test_http(evidence)
        browser_acceptance(evidence)
    except Exception as exc:
        evidence.fatal = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        stop_server(evidence)
        evidence.write()
    payload = evidence.payload()
    print(
        json.dumps(
            {
                "run_id": payload["run_id"],
                "status": payload["status"],
                "output": payload["output_dir"],
                "failed_checks": [
                    row["name"] for row in payload["failed_checks"]
                ],
                "fatal": payload["fatal"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if payload["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
