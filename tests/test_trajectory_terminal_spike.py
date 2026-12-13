"""Synthetic terminal banners and content-addressed round inputs."""

import gzip
import hashlib

import cv2
import numpy as np
import orjson
import pytest

from experiments.trajectory_corridor import terminal_spike as ts

ROSTER = [
    {"player_uid": "1-m1-a", "name": "Aster"},
    {"player_uid": "1-m1-b", "name": "Basil"},
]
ALIASES = {"leaf": "aster"}


class Reader:
    def __init__(self, labels=(("AA Leaf", 0.95), ("AAleaf", 0.98))):
        self.labels = labels

    def text_rec(self, images):
        assert len(images) == 2
        return self.labels, 0.0


def banner():
    strip = np.zeros((240, 450, 3), np.uint8)
    strip[10:37, 90:430] = [90, 150, 80]
    strip[13:34, 248:273] = (70 + 175 * ts._glyph())[:, :, None]
    portrait = np.random.default_rng(7).integers(15, 240, (27, 46, 3), dtype=np.uint8)
    strip[10:37, 377:423] = portrait
    strip[10:37, 97:143] = portrait[:, ::-1]
    return strip


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inputs(tmp_path, monkeypatch, *, fault=None):
    def pin(name, data):
        (tmp_path / name).write_bytes(data)
        return {"path": name, "sha256": digest(data)}

    video = pin("clip.mp4", b"fake-video")
    roster = ROSTER
    route = dict(
        map_uid="1-m1",
        roster=roster,
        provenance={
            "upstream": {
                "media_sha256": video["sha256"],
                "matched_replay_positions_used": False,
            }
        },
        frames=[
            dict(
                round_uid="1-m1-r001",
                video_ms=t,
                view_valid=True,
                players=[
                    dict(player_uid=p["player_uid"], life_state="unknown")
                    for p in roster
                ],
            )
            for t in range(0, 15000, 50)
        ],
    )
    frames = route["frames"]
    # Only 14,500 and 14,750 ms have positive OCR. The intervening native
    # frame at 14,600 ms is deliberately absent from the four-Hz samples.
    mid = frames[292]
    if fault == "cut":
        mid["validity"] = {"cut": True}
    if fault == "replay":
        mid["validity"] = {"broadcast_replay": True}
    if fault == "clock_gap":
        mid["validity"] = {"clock_span_kind": "missing"}
    if fault == "unregistered":
        mid["validity"] = {"registration_valid": False}
    if fault == "gap":
        del frames[292:294]
    if fault == "wrong_round":
        mid["round_uid"] = "1-m1-r002"
    if fault == "duplicate":
        mid["video_ms"] = frames[291]["video_ms"]
    if fault == "truncated":
        del frames[-4:]
    if fault == "assisted":
        route["provenance"]["upstream"]["matched_replay_positions_used"] = True
    if fault == "wrong_media":
        route["provenance"]["upstream"]["media_sha256"] = "0" * 64
    job = dict(
        round_uid="1-m1-r001",
        round_ms=[0, 15000],
        video=video,
        roster=roster,
        replay_ms=[[14610, 14620]] if fault == "between_frames" else [],
        recognizer_sha256="e" * 64,
        killfeed_layout={"rect": [1470, 90, 450, 240]},
        route=pin("route.gz", gzip.compress(orjson.dumps(route))),
        aliases=pin(
            "aliases.json",
            orjson.dumps({"name_aliases": {"Leaf": {"canonical": "Aster"}}}),
        ),
    )
    if fault == "wrong_roster":
        job["roster"] = list(reversed(roster))
    if fault in ("video", "route", "aliases"):
        job[fault]["sha256"] = "d" * 64
    if fault == "video":
        route["provenance"]["upstream"]["media_sha256"] = "d" * 64
        job["route"] = pin("route.gz", gzip.compress(orjson.dumps(route)))
    pinned = pin("job.json", orjson.dumps(job))

    def decode(path, a, b, fps, *, decode_threads):
        assert (path, a, b, fps, decode_threads) == (
            (tmp_path / "clip.mp4").resolve(),
            1750,
            15000,
            4,
            1,
        )
        clear = np.zeros((1080, 1920, 3), np.uint8)
        im = clear.copy()
        im[90:330, 1470:1920] = banner()
        for t in range(1750, 15000, 250):
            yield (
                (t + 1 if fault == "bad_pts" and t == 14500 else t),
                im if t >= 14500 else clear,
            )

    monkeypatch.setattr(ts, "frames", decode)
    monkeypatch.setattr(ts, "_reader", lambda digest: (Reader(), "synthetic"))
    return tmp_path / "job.json", pinned["sha256"]


def test_disabled_does_not_open_inputs(tmp_path):
    assert ts.run(tmp_path / "missing", None) == dict(
        status="disabled", terminal_candidates=[]
    )


def test_cli_writes_one_separate_record_and_preserves_inputs(tmp_path, monkeypatch):
    job, pin = inputs(tmp_path, monkeypatch)
    original = {p: p.read_bytes() for p in tmp_path.iterdir()}
    out = tmp_path / "evidence.json"
    args = ["--enable", "--job", str(job), "--job-sha256", pin, "--output", str(out)]
    ts.main(args)
    evidence = orjson.loads(out.read_bytes())
    assert evidence["input_sha256"]["job"] == pin
    assert evidence["scan_ms"] == [1750, 15000]
    assert evidence["sample_count"] == evidence["live_sample_count"] == 53
    assert "events" not in evidence and "sync" not in evidence
    (event,) = evidence["terminal_candidates"]
    assert (event["player_uid"], event["first_seen_ms"], event["confirmed_ms"]) == (
        "1-m1-a",
        14500,
        14750,
    )
    assert [r["video_ms"] for r in event["readings"]] == [14500, 14750]
    with pytest.raises(FileExistsError):
        ts.main(args)
    assert all(p.read_bytes() == old for p, old in original.items())


@pytest.mark.parametrize(
    "fault", ["cut", "replay", "clock_gap", "gap", "unregistered", "between_frames"]
)
def test_native_barrier_between_sampled_frames_resets_confirmation(
    tmp_path, monkeypatch, fault
):
    job, pin = inputs(tmp_path, monkeypatch, fault=fault)
    assert ts.run(job, pin, enabled=True)["terminal_candidates"] == []


@pytest.mark.parametrize(
    "fault",
    [
        "job",
        "video",
        "route",
        "aliases",
        "wrong_round",
        "wrong_media",
        "wrong_roster",
        "assisted",
        "duplicate",
        "bad_pts",
        "truncated",
    ],
)
def test_rejects_mismatched_inputs(tmp_path, monkeypatch, fault):
    job, pin = inputs(tmp_path, monkeypatch, fault=fault)
    with pytest.raises(ValueError):
        ts.run(job, "f" * 64 if fault == "job" else pin, enabled=True)


@pytest.mark.parametrize(
    "case",
    [
        "sage_ring",
        "flat_portrait",
        "enemy_colour",
        "different_names",
        "weak_ocr",
        "one_read",
        "ambiguous_alias",
    ],
)
def test_refuses_other_banners_or_partial_evidence(case):
    im = banner()
    reader = Reader()
    roster = ROSTER
    if case == "sage_ring":
        im[10:37, 243:278] = [80, 160, 80]
        cv2.circle(im, (260, 23), 11, (255, 255, 255), 2)
    elif case == "flat_portrait":
        im[10:37, 377:423] = 0
    elif case == "enemy_colour":
        im[10:37, 281:365] = [50, 55, 170]
    elif case == "different_names":
        reader = Reader((("AA Leaf", 0.95), ("AA Basil", 0.99)))
    elif case == "weak_ocr":
        reader = Reader((("AA Leaf", 0.95), ("AA Leaf", 0.70)))
    elif case == "ambiguous_alias":
        roster = ROSTER + [{"player_uid": "1-m1-c", "name": "Leaf"}]
    samples = [(0, im, 1), (250, im, 1)] if case != "one_read" else [(0, im, 1)]
    assert ts._scan(samples, roster, ALIASES, reader)["terminal_candidates"] == []
