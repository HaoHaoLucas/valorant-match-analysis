from __future__ import annotations

import copy
import json
import math
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src.vod_enrichment import challenge_selector as selector
from src.vod_enrichment.trajectory_stage0 import VERSION


ROUNDS = {
    "270-m1": (
        (2, 108041.26666666668, 170239.429),
        (13, 1686501.4833333332, 1757312.9833333334),
        (17, 2158039.216666667, 2218950.066666667),
    ),
    "274-m2": (
        (2, 2618615.9, 2679080.716666667),
        (13, 3948527.9166666665, 3988918.2666666666),
        (17, 4314877.131999999, 4383996.283333333),
    ),
}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def fixture(tmp_path: Path) -> dict[str, Path]:
    server_root = tmp_path / "exports" / "vod_enrichment"
    media_dir = server_root / "media"
    media_dir.mkdir(parents=True)
    assets = {
        "270-m1": ("6705de0b0495de7dcd058bd9", "lp-IlWP2raQ", "split"),
        "274-m2": ("6d7c03d85e570dc1805f411c", "wxLBIUFxLTg", "haven"),
    }
    plan_sources = []
    confirmation_sources = {}
    template_sources = {}
    for map_id, (asset_id, video_id, map_name) in assets.items():
        media = media_dir / f"{video_id}.mp4"
        media.write_bytes(b"synthetic-selector-video")
        rounds = [
            {
                "round_num": round_num,
                "start_ms": start,
                "end_ms": end,
                "selection_reason": "synthetic fixture",
                "scenario_status": "unverified",
            }
            for round_num, start, end in ROUNDS[map_id]
        ]
        plan_sources.append(
            {
                "map_id": map_id,
                "map_name": map_name,
                "split": "train" if map_id == "270-m1" else "dev",
                "series_id": map_id.split("-")[0],
                "asset_id": asset_id,
                "source_video_id": video_id,
                "media_path": str(media),
                "rounds": rounds,
            }
        )
        confirmation_sources[map_id] = {
            "rounds": [
                {
                    "round_num": round_num,
                    "start_ms": start,
                    "end_ms": end,
                    "confirmed": True,
                    "selection_source": "original_video",
                    "selection_evidence": "synthetic accepted boundary",
                }
                for round_num, start, end in ROUNDS[map_id]
            ]
        }
        template_sources[map_id] = {
            "map_name": map_name,
            "asset_id": asset_id,
            "source_video_id": video_id,
            "media_path": str(media),
            "accepted_round_ranges": [
                {"round_num": round_num, "start_ms": start, "end_ms": end}
                for round_num, start, end in ROUNDS[map_id]
            ],
        }

    plan = {
        "version": "trajectory-stage0-2",
        "sources": plan_sources,
        "boundary_confirmation": {
            "reviewer": "synthetic-reviewer",
            "reviewer_type": "human",
            "reviewed_at": "2026-10-24T00:00:00+00:00",
            "sources": confirmation_sources,
        },
        "review_intake": {
            "status": "boundaries_accepted_challenge_selection_pending"
        },
    }
    template = {
        "template_version": "synthetic-selector-template",
        "based_on_protocol": "trajectory-stage0-2",
        "official_target_protocol": None,
        "draft_only": True,
        "importable": False,
        "sources": template_sources,
    }
    plan_path = tmp_path / "accepted-plan.json"
    template_path = tmp_path / "handoff-template.json"
    write_json(plan_path, plan)
    write_json(template_path, template)

    inputs_dir = tmp_path / "inputs"
    for source in plan_sources:
        write_json(
            inputs_dir / f"{source['map_id']}.json",
            {
                "schema_version": "trajectory-input-3",
                "mode": "video_only",
                "input_profile": "manual_video",
                "asset_id": source["asset_id"],
                "map_uid": f"synthetic-{source['map_id']}",
                "map_name": source["map_name"],
                "roster": [{"player_uid": f"p{i}"} for i in range(10)],
                "roster_verified": False,
                "roster_confirmation": {
                    "confirmation_sha256": f"confirmation-{source['map_id']}"
                },
                "rounds": [
                    {
                        "round_uid": f"{source['map_id']}-r{row['round_num']}",
                        "round_num": row["round_num"],
                        "video_start_ms": row["start_ms"],
                        "video_end_ms": row["end_ms"],
                    }
                    for row in source["rounds"]
                ],
            },
        )
    return {
        "plan": plan_path,
        "template": template_path,
        "inputs": inputs_dir,
        "server_root": server_root,
        "output": tmp_path / "selector-output",
    }


def payload(fixture_paths: dict[str, Path]) -> dict:
    return selector.build_selector_payload(
        accepted_plan_path=fixture_paths["plan"],
        template_path=fixture_paths["template"],
        input_dir=fixture_paths["inputs"],
        server_root=fixture_paths["server_root"],
    )


def ten_windows(source: dict) -> list[dict]:
    rows = []
    rounds = source["rounds"]
    for index in range(10):
        accepted = rounds[index % len(rounds)]
        start = math.ceil(
            accepted["start_ms"] + (index // len(rounds) + 1) * 1000
        )
        rows.append(
            {
                "round_num": accepted["round_num"],
                "start_ms": start,
                "end_ms": start + 500,
                "selection_source": "original_video",
                "selection_evidence": f"synthetic window {index}",
            }
        )
    return rows


def test_builds_blank_payload_with_current_protocol_and_boundaries(
    tmp_path: Path,
) -> None:
    fixture_paths = fixture(tmp_path)
    value = payload(fixture_paths)

    assert value["stage0_protocol"] == VERSION
    assert selector.SELECTOR_VERSION == "trajectory-stage0-challenge-selector-2"
    assert selector.DEFAULT_OUTPUT.name == "challenge-selector-stage0-5"
    assert value["input_schema_version"] == "trajectory-input-3"
    assert value["human_confirmed_windows"] == 0
    assert value["formal_sampling_ready"] is False
    assert value["stage0_complete"] is False
    assert value["challenge_windows"] == {"270-m1": [], "274-m2": []}
    assert [source["map_id"] for source in value["sources"]] == list(
        selector.EXPECTED_MAPS
    )
    for source in value["sources"]:
        assert [row["round_num"] for row in source["rounds"]] == [2, 13, 17]
        assert source["input"]["schema_version"] == "trajectory-input-3"
        assert source["input"]["roster_count"] == 10
        assert source["input"]["roster_verified"] is False
        assert source["video_url"].startswith("/media/")


def test_generate_writes_isolated_blank_page_and_refuses_replacement(
    tmp_path: Path,
) -> None:
    fixture_paths = fixture(tmp_path)
    result = selector.generate(
        output=fixture_paths["output"],
        accepted_plan_path=fixture_paths["plan"],
        template_path=fixture_paths["template"],
        input_dir=fixture_paths["inputs"],
        server_root=fixture_paths["server_root"],
    )

    html = Path(result["html"]).read_text(encoding="utf-8")
    data = json.loads(Path(result["data"]).read_text(encoding="utf-8"))
    assert selector.DATA_TOKEN not in html
    assert "选手图标靠得很近或重叠" in html
    assert "不要求每个回合数量相同" in html
    assert data["human_confirmed_windows"] == 0
    with pytest.raises(selector.SelectorError, match="already exists"):
        selector.generate(
            output=fixture_paths["output"],
            accepted_plan_path=fixture_paths["plan"],
            template_path=fixture_paths["template"],
            input_dir=fixture_paths["inputs"],
            server_root=fixture_paths["server_root"],
        )


def test_preflight_requires_exact_counts_and_allows_partial_overlap(
    tmp_path: Path,
) -> None:
    fixture_paths = fixture(tmp_path)
    value = payload(fixture_paths)
    rows = {source["map_id"]: ten_windows(source) for source in value["sources"]}
    result = selector.preflight(value, rows)

    assert result["challenge_windows_preflight_passed"] is True
    assert result["formal_sampling_ready"] is False
    assert result["stage0_complete"] is False
    assert result["total"] == 20

    overlapping = copy.deepcopy(rows)
    first = overlapping["270-m1"][0]
    second = overlapping["270-m1"][1]
    second["round_num"] = first["round_num"]
    second["start_ms"] = first["start_ms"] + 100
    second["end_ms"] = second["start_ms"] + 500
    assert first["start_ms"] < second["end_ms"]
    assert second["start_ms"] < first["end_ms"]
    assert selector.preflight(value, overlapping)[
        "challenge_windows_preflight_passed"
    ]

    duplicate = copy.deepcopy(rows)
    duplicate["270-m1"][1] = copy.deepcopy(duplicate["270-m1"][0])
    duplicate_result = selector.preflight(value, duplicate)
    assert duplicate_result["challenge_windows_preflight_passed"] is False
    assert any("exact duplicate" in error for error in duplicate_result["errors"])

    too_many = copy.deepcopy(rows)
    too_many["274-m2"].append(copy.deepcopy(too_many["274-m2"][0]))
    too_many_result = selector.preflight(value, too_many)
    assert too_many_result["challenge_windows_preflight_passed"] is False
    assert "expected 10 windows, found 11" in " ".join(
        too_many_result["per_source"]["274-m2"]["errors"]
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda row: row.update(start_ms=row["end_ms"]), "start_ms must be less"),
        (lambda row: row.update(start_ms=0), "before the accepted round start"),
        (lambda row: row.update(end_ms=10**12), "after the accepted round end"),
        (lambda row: row.update(round_num=1), "not accepted"),
        (lambda row: row.update(selection_source=None), "original_video"),
        (lambda row: row.update(selection_evidence=""), "non-empty string"),
        (lambda row: row.update(selection_evidence=123), "non-empty string"),
        (lambda row: row.update(selection_evidence=["crowded"]), "non-empty string"),
        (lambda row: row.update(selection_evidence={"text": "crowded"}), "non-empty string"),
    ],
)
def test_window_validation_rejects_invalid_contract(
    tmp_path: Path, mutation, message: str
) -> None:
    fixture_paths = fixture(tmp_path)
    value = payload(fixture_paths)
    row = ten_windows(value["sources"][0])[0]
    mutation(row)
    errors = selector.validate_window(row, value["sources"][0])
    assert any(message in error for error in errors)


def test_window_validation_rejects_extra_ui_metadata(tmp_path: Path) -> None:
    fixture_paths = fixture(tmp_path)
    value = payload(fixture_paths)
    row = ten_windows(value["sources"][0])[0]
    row["watched_confirmed"] = True
    errors = selector.validate_window(row, value["sources"][0])
    assert errors == ["window fields must be exactly the five canonical fields"]


def test_window_validation_rejects_fractional_milliseconds(tmp_path: Path) -> None:
    fixture_paths = fixture(tmp_path)
    value = payload(fixture_paths)
    row = ten_windows(value["sources"][0])[0]
    row["start_ms"] += 0.25
    errors = selector.validate_window(row, value["sources"][0])
    assert "start_ms must be an integer millisecond" in errors


def test_generate_refuses_to_replace_legacy_selector_directory() -> None:
    legacy = (
        selector.DEFAULT_SERVER_ROOT
        / "trajectory"
        / "stage0"
        / "challenge-selector-20261025"
    )
    assert selector._protected_output(legacy / "index.html")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("reviewer", 123, "reviewer"),
        ("selection_evidence", 123, "selection evidence"),
        ("selection_evidence", ["watched"], "selection evidence"),
        ("selection_evidence", {"text": "watched"}, "selection evidence"),
    ],
)
def test_generator_rejects_non_string_accepted_boundary_evidence(
    tmp_path: Path, field: str, value, message: str
) -> None:
    fixture_paths = fixture(tmp_path)
    accepted = json.loads(fixture_paths["plan"].read_text(encoding="utf-8"))
    if field == "reviewer":
        accepted["boundary_confirmation"]["reviewer"] = value
    else:
        accepted["boundary_confirmation"]["sources"]["270-m1"]["rounds"][0][
            field
        ] = value
    write_json(fixture_paths["plan"], accepted)
    with pytest.raises(selector.SelectorError, match=message):
        payload(fixture_paths)


def test_loopback_server_serves_full_and_range_requests(tmp_path: Path) -> None:
    root = tmp_path / "serve"
    root.mkdir()
    media = root / "sample.mp4"
    media.write_bytes(bytes(range(200)))
    handler = lambda *args, **kwargs: selector.RangeRequestHandler(  # noqa: E731
        *args, directory=str(root), **kwargs
    )
    server = selector.SelectorHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"
    try:
        request = urllib.request.Request(
            f"{base}/sample.mp4", headers={"Range": "bytes=100-149"}
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            assert response.status == 206
            assert response.headers["Accept-Ranges"] == "bytes"
            assert response.headers["Content-Range"] == "bytes 100-149/200"
            assert response.headers["Content-Length"] == "50"
            assert response.read() == bytes(range(100, 150))

        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(
                urllib.request.Request(
                    f"{base}/sample.mp4", headers={"Range": "bytes=999-"}
                ),
                timeout=5,
            )
        assert error.value.code == 416
        assert error.value.headers["Content-Range"] == "bytes */200"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
