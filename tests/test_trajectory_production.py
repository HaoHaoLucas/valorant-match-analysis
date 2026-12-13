import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from src.vod_enrichment import media_digest as digest
from src.vod_enrichment import trajectory_route_export as exporter
from src.vod_enrichment import trajectory_v2_continuity as continuity
from src.vod_enrichment import trajectory_video_recovery as video


def test_digest_batch_reuse_and_invalidation(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"first")
    opens = []
    real_open = Path.open

    def counted(p, *args, **kwargs):
        if p == path and args == ("rb",):
            opens.append(p)
        return real_open(p, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counted)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert set(pool.map(digest.media_sha256, [path] * 24)) == {
            hashlib.sha256(b"first").hexdigest()
        }
    assert len(opens) == 1
    batch = {str(path.resolve()): digest.receipt(path)}
    monkeypatch.setattr(digest, "_cache", {})  # fresh worker
    assert digest.media_sha256(path, batch) == batch[str(path)]["sha256"]
    assert len(opens) == 1
    stamp = path.stat().st_mtime_ns
    path.write_bytes(b"other")
    os.utime(path, ns=(stamp, stamp + 2_000_000_000))
    assert digest.media_sha256(path, batch) == hashlib.sha256(b"other").hexdigest()
    assert len(opens) == 2
    stamp = path.stat().st_mtime_ns
    path.write_bytes(b"longer")
    os.utime(path, ns=(stamp, stamp))
    assert digest.media_sha256(path, batch) == hashlib.sha256(b"longer").hexdigest()
    assert len(opens) == 3
    os.utime(path, ns=(stamp, stamp + 4_000_000_000))
    assert digest.media_sha256(path, batch) == hashlib.sha256(b"longer").hexdigest()
    assert len(opens) == 4


def test_digest_retries_if_file_changes_during_scan(tmp_path, monkeypatch):
    path = tmp_path / "changing.mp4"
    path.write_bytes(b"original")
    scan = hashlib.file_digest
    calls = []

    def changing(stream, name):
        result = scan(stream, name)
        if not calls:
            with path.open("ab") as out:
                out.write(b" extended")
        calls.append(result.hexdigest())
        return result

    monkeypatch.setattr(hashlib, "file_digest", changing)
    assert digest.media_sha256(path) == hashlib.sha256(b"original extended").hexdigest()
    assert len(calls) == 2


def test_broadcast_cli_default_and_overrides(monkeypatch):
    import inspect
    import sys

    base = [
        "video",
        "--video",
        "v",
        "--config",
        "c",
        "--map-id",
        "m",
        "--round",
        "1",
        "--models",
        "m",
        "--output",
        "o",
    ]
    expected = dict(
        pipeline="v2",
        observer_continuity=True,
        scoring="weighted_sum",
        speed_window=2000,
        lookback=True,
        deaths=None,
        movements=True,
        team_groups=True,
        team_color_chain=True,
        killfeed_decode_threads=1,
        overlap_arcs=False,
    )
    signature = inspect.signature(video.run)
    assert {k: signature.parameters[k].default for k in expected} == expected
    calls = []
    monkeypatch.setattr(video, "run", lambda **kw: calls.append(kw))
    monkeypatch.setattr(sys, "argv", base)
    video.main()
    assert {k: calls[-1][k] for k in expected} == expected
    monkeypatch.setattr(
        sys, "argv", base + ["--no-lookback", "--killfeed-decode-threads", "3", "--no-observer-continuity"]
    )
    video.main()
    assert not calls[-1]["lookback"] and calls[-1]["killfeed_decode_threads"] == 3
    assert calls[-1]["observer_continuity"] is False


@pytest.mark.parametrize("layout,override,deaths,expected", [
    ({}, {}, None, True),
    ({"killfeed_layout": None}, {}, None, False),
    ({}, {"killfeed_layout": None}, None, False),
    ({"killfeed_layout": None}, {"killfeed_layout": {"rect": [1470, 90, 450, 240]}}, None, True),
    ({"killfeed_layout": None}, {}, True, True),
])
def test_default_deaths_follow_effective_round_layout(monkeypatch, tmp_path, layout, override, deaths, expected):
    source = {"map_id": "map", **layout, "round_layouts": {"2": override}}
    monkeypatch.setattr(video, "read", lambda _: {"sources": {"map": source}})
    monkeypatch.setattr(video, "media_sha256", lambda *_: "sha")

    class TimelineCalled(Exception):
        pass

    def timeline(source, number, digest, hud, options):
        assert options["observe_returns"] is expected
        raise TimelineCalled

    monkeypatch.setattr(video, "timeline", timeline)
    with pytest.raises(TimelineCalled):
        video.run("video", "config", "map", 2, "models", tmp_path / "round", deaths=deaths)


def test_map_export_preserves_both_teams_hud_on_disabled_killfeed(tmp_path, monkeypatch):
    from test_trajectory_v2 import clip as raw_clip

    raw = raw_clip([[]])
    rid = "map-r001"
    raw.update(map_uid="map", asset_id="clip", mode="video_only", route_hud=[], spike_carrier_samples={},
               hud_mapping={"round_uid": rid, "intervals": []})
    raw["frames"][0].update(round_uid=rid, validity={})
    raw["observations"][0]["round_uid"] = rid
    for roster, player, life in zip(raw["roster"], raw["frames"][0]["players"], ["alive", "dead"]):
        roster.update(team_uid=roster["player_uid"], agent="hush", name=roster["player_uid"])
        player.update(life_state=life, life_source="hud", life_segment_id=None,
                      life_observed_at_ms=0, position=None, position_source=None, observation_ids=[], identity_status="unassigned")

    media = tmp_path / "video"
    media.write_bytes(b"video")
    (tmp_path / "models.json").write_text("{}")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"sources": {"map": dict(
        map_id="map", media_path=str(media), models="models.json", avatar_diameter_px=10,
        minimap_team_uid="a", roster=raw["roster"], round_layouts={"1": {"killfeed_layout": None}},
        registration=dict(rect=[0, 0, 100, 100], homography=np.eye(3).tolist()),
    )}}))
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(raw))
    monkeypatch.setattr(video, "timeline", lambda *args: raw)

    def fake_detector(timeline, source, mapping, models, **kwargs):
        return json.loads(json.dumps(timeline))

    monkeypatch.setattr(video, "detect_bundle", fake_detector)
    output = tmp_path / "routes"
    receipt = exporter.run(input_path, config, output)
    assert receipt["killfeed_status"] == "layout_disabled"
    assert "experiments" not in receipt and "continuity" not in receipt
    assert not receipt["death_constraints"] and receipt["hud_only_death_constraints"]
    players = json.loads((output / "routes.json").read_bytes())["frames"][0]["players"]
    assert [(p["life_state"], p["life_observed_at_ms"]) for p in players] == [("alive", 0), ("dead", 0)]
    assert players[1]["position"] is None


def test_route_export_dispatches_multi_round_and_legacy_video(tmp_path, monkeypatch):
    mid = "map"
    clip = tmp_path / "video"
    clip.write_bytes(b"verified")
    config = tmp_path / "config"
    config.write_text(
        json.dumps(
            {
                "sources": {
                    mid: {"map_id": mid, "media_path": str(clip), "models": "manifest"}
                }
            }
        )
    )
    frames = [dict(round_uid=f"map-r{n:03d}", video_ms=100 * n) for n in (1, 2)]
    raw = tmp_path / "raw"
    raw.write_text(
        json.dumps(
            dict(
                map_uid=mid,
                mode="video_only",
                frames=frames,
                route_hud=frames,
                provenance=dict(media_sha256=digest.media_sha256(clip)),
            )
        )
    )
    calls = []
    real = video.run

    def build(v, cfg, mid, number, models, output, *, hud, **kwargs):
        data = json.loads(hud.read_bytes())
        assert data["frames"] == data["route_hud"] == [frames[number - 1]]
        assert models == config.parent / "manifest"
        calls.append((number, kwargs["observer_continuity"]))
        output.mkdir()
        return {"routes_sha256": "hash"}

    monkeypatch.setattr(video, "run", build)
    result = exporter.run(raw, config, tmp_path / "map")
    assert calls == [(1, True), (2, True)] and len(result["rounds"]) == 2
    from src.vod_enrichment import trajectory_reconstruction

    calls.clear()
    trajectory_reconstruction.main([
        "routes", "--reconstruction", str(raw), "--config", str(config),
        "--output", str(tmp_path / "rollback"), "--no-observer-continuity",
    ])
    assert calls == [(1, False), (2, False)]
    monkeypatch.setattr(exporter, "run", lambda *args, **kw: kw)
    fallback = real(
        clip, config, mid, 1, None, tmp_path / "legacy", pipeline="legacy", hud=raw
    )
    assert (
        fallback["pipeline"] == "legacy"
        and fallback["round_uid"] == frames[0]["round_uid"]
    )


@pytest.mark.parametrize("source_team", [None, "visible"])
def test_legacy_scope_uses_selected_round_layout(tmp_path, monkeypatch, source_team):
    clip = tmp_path / "video"
    clip.write_bytes(b"video")
    source = dict(map_id="map", media_path=str(clip), minimap_team_uid=source_team,
                  round_layouts={"1": {"minimap_team_uid": None}, "2": {"minimap_team_uid": "visible"}})
    config = tmp_path / "source.json"
    config.write_text(json.dumps({"sources": {"map": source}}))
    bundle = tmp_path / "raw.json"
    bundle.write_text(json.dumps(dict(map_uid="map", frames=[
        {"round_uid": "r1", "video_ms": 0}, {"round_uid": "r2", "video_ms": 100}
    ])))
    monkeypatch.setattr(exporter, "_run_round", lambda *args: "exported")
    assert exporter.run(bundle, config, tmp_path / "first", round_uid="r1", pipeline="legacy") == "exported"
    with pytest.raises(ValueError, match="minimap_team_uid requires V2"):
        exporter.run(bundle, config, tmp_path / "second", round_uid="r2", pipeline="legacy")


@pytest.mark.parametrize("map_uid, number, stored, requested", [
    ("215-m2", 3, "215-m2:r3", "215-m2-r003"),
    ("215-m2", 3, "215-m2-r003", "215-m2:r3"),
    ("215-m2", 3, "r003", "r003"),
    ("270-m1", 2, "video-lp-IlWP2raQ-split-r002", "270-m1:r2"),
    ("270-m1", 2, "video-lp-IlWP2raQ-split-r002", "video-lp-IlWP2raQ-split-r002"),
])
def test_routes_selects_round_and_normalizes_hud(tmp_path, monkeypatch, map_uid, number, stored, requested):
    from src.vod_enrichment import trajectory_reconstruction

    media = tmp_path / "clip"
    media.write_bytes(b"video")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"sources": {map_uid: {"media_path": str(media), "models": "manifest"}}}))
    rows = [dict(round_uid=rid, video_ms=100, marker=i) for i, rid in enumerate((f"{map_uid}-r001", stored))]
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(dict(map_uid=map_uid, mode="video_only", frames=rows, route_hud=rows,
                                   provenance=dict(media_sha256=digest.media_sha256(media)))))
    calls = []

    def recover(video_path, config_path, mid, number, models, output, *, hud, **options):
        data = json.loads(hud.read_bytes())
        expected = [dict(rows[1], round_uid=f"{mid}-r{number:03d}")]
        assert data["frames"] == data["route_hud"] == expected
        calls.append((mid, number))
        return {}

    monkeypatch.setattr(video, "run", recover)
    trajectory_reconstruction.main(["routes", "--reconstruction", str(raw), "--config", str(config),
                                    "--round-uid", requested, "--output", str(tmp_path / "out")])
    assert calls == [(map_uid, number)]
    with pytest.raises(ValueError, match="native round UID"):
        exporter.run(raw, config, tmp_path / "other", round_uid=f"video-other-split-r{number:03d}")


@pytest.mark.parametrize("multiple", [False, True])
def test_unresolved_victim_pauses_export_with_durable_evidence(tmp_path, monkeypatch, multiple):
    from src.vod_enrichment.trajectory_alias_review import AliasReviewRequired

    media = tmp_path / "video"
    media.write_bytes(b"video")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"sources": {"map": {
        "map_id": "map", "media_path": str(media), "models": "models.json",
        "killfeed_layout": None,
        "round_layouts": {"2": {"killfeed_layout": {"rect": [1470, 129, 450, 240]}}},
    }}}))
    (tmp_path / "models.json").write_text("{}")
    rids = ["map-r001", "map-r002"] if multiple else ["map-r002"]
    roster = [dict(player_uid="p", team_uid="team", name="Player", agent="sage")]
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(dict(map_uid="map", mode="video_only", roster=roster,
                                   frames=[dict(round_uid=r, video_ms=i*100) for i, r in enumerate(rids)],
                                   provenance=dict(media_sha256=digest.media_sha256(media)))))
    monkeypatch.setattr(video, "timeline", lambda *args: dict(
        frames=[dict(round_uid="map-r002")], roster=roster, hud_mapping=dict(round_uid="map-r002")))
    feed = dict(status="alias_review_required", round_uid="map-r002", asset_id="asset",
                alias_sha256="sha", unresolved_aliases=[dict(text="TEAM NewName", video_ms=3000)],
                events=[])
    def scan(bundle, source, **kwargs):
        assert source["killfeed_layout"] == {"rect": [1470, 129, 450, 240]}
        return feed

    monkeypatch.setattr(video.killfeed, "scan", scan)
    original = video.run

    def run(*args, **opts):
        if args[3] == 1:
            return {"routes_sha256": "first-round"}
        return original(*args, **opts)

    monkeypatch.setattr(video, "run", run)
    out = tmp_path / "routes"
    with pytest.raises(AliasReviewRequired, match="TEAM NewName"):
        exporter.run(raw, config, out)
    assert not out.exists()
    report = json.loads((tmp_path / "routes.alias-review.json").read_bytes())
    assert report["roster"] == roster
    assert report["round_uid"] == "map-r002"
    assert report["unresolved_aliases"] == feed["unresolved_aliases"]


def clip(points, sources, dt=100):
    return {
        "asset_id": "test-asset",
        "frames": [
            dict(
                round_uid="r",
                video_ms=i * dt,
                view_valid=True,
                players=[
                    dict(
                        player_uid="p",
                        life_state="alive",
                        life_segment_id="one",
                        position_source=src,
                        identity_status="ambiguous"
                        if src == "prior_only"
                        else "assigned",
                        position=xy,
                        observation_ids=[] if src == "prior_only" else [str(i)],
                    )
                ],
            )
            for i, (xy, src) in enumerate(zip(points, sources))
        ]
    }


def test_edge_approach_and_unsupported_reacquisition():
    a, b = [0, 1], [4, 1]
    srcs = ["tracked", "prior_only", "prior_only", "observed"]
    routes = clip([a, a, a, b], srcs)

    class Surface:
        def distance_at(self, xy):
            return max(0, 1.5 - 0.5 * xy[0])

    continuity.reconcile(routes, {}, Surface())
    states = [f["players"][0] for f in routes["frames"]]
    assert [s["position_source"] for s in states] == [
        "tracked",
        "interpolated",
        "interpolated",
        "observed",
    ]
    assert all(s["support_ids"] == ["0", "3"] for s in states[1:3])
    assert not states[-1]["break_before"]
    blocked = clip([a, a, a, [20, 1]], srcs)
    continuity.reconcile(blocked, {}, Surface())
    assert (
        blocked["frames"][-1]["players"][0]["boundary_reason"]
        == "unsupported_prior_reacquisition"
    )
    direct = clip([a, [20, 1]], ["observed", "observed"])
    continuity.reconcile(direct, {}, Surface())
    assert "break_before" not in direct["frames"][1]["players"][0]


@pytest.mark.parametrize(
    "entrance_change,cut,expected",
    [(True, False, 1), (False, False, 0), (True, True, 0)],
)
def test_occluded_portal_requires_synchronous_native_pixels(
    monkeypatch, entrance_change, cut, expected
):
    _, a, b = continuity.BIND_PORTALS[0]
    a, b = list(a), list(b)
    routes = clip(
        [a] * 6 + [b] * 5, ["tracked"] * 3 + ["prior_only"] * 3 + ["tracked"] * 5, dt=50
    )
    routes["frames"][4]["validity"] = {"cut": cut}
    source = dict(
        media_path="v",
        avatar_diameter_px=8,
        registration=dict(
            overview_sha256=continuity.BIND_OVERVIEW,
            rect=[0, 0, 400, 400],
            homography=[[0.25, 0, 0], [0, 0.25, 0], [0, 0, 1]],
        ),
    )
    texture = np.random.default_rng(42).integers(50, 255, (9, 9, 3), dtype=np.uint8)

    def crops(_v, _rect, times):
        for t in times:
            image = np.zeros((400, 400, 3), dtype=np.uint8)
            for on, xy in [(t < 250 or not entrance_change, a), (t >= 250, b)]:
                if on:
                    x, y = np.rint(4 * np.array(xy)).astype(int)
                    image[y - 4 : y + 5, x - 4 : x + 5] = texture
            yield t, image

    monkeypatch.setattr(continuity.visual, "_crops_at", crops)
    events = continuity.reconcile(routes, source, None)
    assert len(events) == expected
    if events:
        assert events[0]["asset_id"] == routes["asset_id"]
        assert events[0]["video_ms"] == 250 and events[0]["observation_ids"] == [
            "2",
            "6",
        ]
        assert (
            routes["frames"][5]["players"][0]["verified_displacement"]["portal"]
            == events[0]["portal"]
        )


def test_legacy_can_bootstrap_native_detections_without_hud(tmp_path, monkeypatch):
    media = tmp_path / "video.mp4"
    media.write_bytes(b"local")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"sources": {"map": {"map_id": "map", "media_path": str(media)}}})
    )
    models = tmp_path / "models.json"
    models.write_text("{}")
    rid = "map-r001"
    monkeypatch.setattr(
        video,
        "timeline",
        lambda *args: dict(
            frames=[dict(round_uid=rid)], hud_mapping=dict(round_uid=rid)
        ),
    )

    def detect(timeline, cfg, mapping, manifest, stage, **opts):
        assert opts["direct"] and not opts["evidence_only"] and not opts["color_chain"]
        stage.mkdir()
        (stage / "raw.json").write_text("{}")

    monkeypatch.setattr(video, "detect", detect)

    def export(raw, source, output, **opts):
        assert raw.is_file() and opts["pipeline"] == "legacy"
        return dict(engine="legacy")

    monkeypatch.setattr(exporter, "run", export)
    assert video.run(
        media, config, "map", 1, models, tmp_path / "out", pipeline="legacy"
    ) == dict(engine="legacy")


def test_assisted_hud_needs_explicit_pixel_lineage():
    lineage = dict(
        matched_replay_positions_used=False,
        life_sha256="hud",
        external_inputs=["round_interval", "map_roster_and_agents", "video_HUD_order"],
    )
    assert video.video_hud_provenance(dict(mode="rib_assisted", provenance=lineage))
    assert not video.video_hud_provenance(dict(mode="rib_assisted", provenance={}))
    assert not video.video_hud_provenance(
        dict(mode="rib_assisted", provenance=dict(lineage, external_inputs=["rib_life"]))
    )


@pytest.mark.parametrize("hud", [
    {"provenance": {}},
    {"mode": "unknown", "provenance": {}},
    {"mode": "video_only", "provenance": {"external_inputs": ["rib_life"]}},
    {"mode": "video_only", "provenance": {"life_source": "rib_life"}},
    {"mode": "video_only", "provenance": {"timeline_producer": {"external_inputs": ["rib_life"]}}},
    {"mode": "video_only", "provenance": {"matched_replay_positions_used": True}},
])
def test_timeline_rejects_unverified_life_before_decoding(hud):
    with pytest.raises(ValueError, match="video-only HUD evidence"):
        video.timeline({}, 3, "sha", hud)
