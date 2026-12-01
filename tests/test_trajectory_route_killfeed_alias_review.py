from types import SimpleNamespace

import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_killfeed as feed


def reading(t, text="ENVYkeznitdeuS", row=0, **overrides):
    return dict(
        dict(video_ms=t, text=text, row=row, player_uid=None, color="red",
             victim_status_badge=False, ocr_score=.97),
        **overrides,
    )


def analyze(readings, *, barriers=(), different=(), badges=()):
    native = [dict(video_ms=t, view_valid=True) for t in range(0, 1520, 20)]
    samples = {}
    for r in readings:
        vector = np.array([1, 0]) if r["video_ms"] not in different else np.array([0, 1])
        samples.setdefault(r["video_ms"], {})[r["row"]] = (1, 30, vector, vector)
    bound = feed._events([r for r in readings if r["player_uid"]], barriers)
    sig = (1, 30, np.array([1, 0]), np.array([1, 0]))
    return feed._unresolved_aliases(readings, samples, native, barriers, bound,
                                    {t: {0: sig} for t in badges})


def test_persistent_unknown_survives_spacing_and_row_scroll():
    rows = [reading(1000), reading(1250, "ENVY keznitdeuS", row=1)]
    assert analyze(rows) == [dict(
        text="ENVYkeznitdeuS", normalized_text="envykeznitdeus", color="red",
        video_ms=1000, last_seen_ms=1250, readings=rows,
    )]


def test_read_frame_uses_conservative_unknown_ocr_threshold(monkeypatch):
    crops = [(row, None, 1, row == 3, None) for row in range(4)]
    monkeypatch.setattr(feed, "_banner_parts", lambda image: crops)
    monkeypatch.setattr(feed, "_replay_label", lambda image, recognizer: None)
    recognizer = SimpleNamespace(text_rec=lambda images: (
        [("EG known", .85), ("EG readable", .91), ("EG uncertain", .89), ("EG badge", .99)], None,
    ))
    roster = [dict(name="known", player_uid="p")]
    rows = feed._read_frame(1000, None, roster, recognizer)
    assert [(r["text"], r["player_uid"]) for r in rows] == [("EG known", "p"), ("EG readable", None)]


@pytest.mark.parametrize("rows,options", [
    ([reading(1000)], {}),
    ([reading(1000), reading(1000)], {}),
    ([reading(1000), reading(1250)], {"different": (1250,)}),
    ([reading(1000), reading(1250)], {"barriers": (1100,)}),
    ([reading(1000), reading(1250, replay_label_score=.99)], {}),
    ([reading(1000), reading(1250, victim_status_badge=True)], {}),
    ([reading(1000), reading(1250)], {"badges": (1500,)}),
    ([reading(1000), reading(1250), reading(1500, "ENVY canonical", player_uid="p"),
      reading(1750, "ENVY canonical", player_uid="p")], {}),
    ([reading(1000), reading(1250), reading(1500, replay_label_score=.99)], {}),
    ([reading(1600), reading(1750)], {}),
])
def test_unreliable_or_already_bound_banner_is_not_a_blocker(rows, options):
    assert analyze(rows, **options) == []


def test_known_player_on_different_banner_does_not_suppress_blocker():
    rows = [reading(1000), reading(1250), reading(1000, "ENVY canonical", row=1, player_uid="p"),
            reading(1250, "ENVY canonical", row=1, player_uid="p")]
    assert len(analyze(rows)) == 1


def test_one_named_read_is_insufficient_to_clear_blocker():
    rows = [reading(1000), reading(1250), reading(1500, "ENVY canonical", player_uid="p")]
    assert len(analyze(rows)) == 1


def test_end_of_round_frames_can_only_confirm_visible_unknowns(monkeypatch):
    native = [dict(video_ms=t, view_valid=True) for t in range(0, 1520, 20)]

    def read(t, image, roster, recognizer, samples):
        rows = [reading(t)] if t >= 1500 else []
        if t > 1500:
            rows.append(reading(t, "EG other", row=1))
        sig = (1, 30, np.array([1, 0]), np.array([1, 0]))
        samples[t] = {r["row"]: sig for r in rows}
        return rows

    def decode(path, start, end, fps):
        times = (1250, 1500) if fps == 4 else (1500, 1625, 1750)
        return ((t, None) for t in times)

    monkeypatch.setattr(feed, "_read_frame", read)
    samples = {}
    rows = feed._scan_readings(native, "unused", [], None, samples, decode)
    unresolved = feed._unresolved_aliases(rows, samples, native, ())
    assert [(r["text"], r["video_ms"], r["last_seen_ms"]) for r in unresolved] == [
        ("ENVYkeznitdeuS", 1500, 1750),
    ]


@pytest.mark.parametrize(("raw", "tag", "name"), [
    ("AG14ngeer", "AG", "f4ngeer"),
    ("C90XY", "C9", "OXY"),
    ("LOUD Virty", "LOUD", "Virtyy"),
])
def test_reread_records_optical_witness_for_unique_roster_name(raw, tag, name, monkeypatch):
    crop = np.zeros((23, 80, 3), dtype=np.uint8)
    crop[:, 8:28] = crop[:, 34:72] = 255
    monkeypatch.setattr(feed, "_banner_parts", lambda image: [(0, crop, 1, False, None)])
    monkeypatch.setattr(feed, "_replay_label", lambda *args: None)

    def recognize(images):
        if len(images) == 1:
            return [(raw, .95)], None
        return [(raw, .95)] * (len(images) - 3) + [(tag, .97), (name, .96), (name, .91)], None

    row, = feed._read_frame(1000, None, [dict(name=name, player_uid="p")],
                            SimpleNamespace(text_rec=recognize), aliases={})
    assert (row["player_uid"], row["text"]) == ("p", raw)
    assert row["ocr_reread"] == {"text": f"{tag} {name}", "ocr_score": .96}


@pytest.mark.parametrize(("raw", "names", "rereads"), [
    ("C90XY", ["OXY"], ["C90XY"]),
    ("C90XY", ["OXY", "oxyy"], ["C9 OXY", "C9 oxyy"]),
    ("AG14ngeer", ["f4ngeer", "14nggeer"], ["AG f4ngeer"]),
    ("AG14ngeer", ["14ngeer", "4ngeer", "f4ngeer"], ["AG f4ngeer"]),
    ("C90 XY", ["OXY"], ["C9 OXY"]),
    ("LOUD Virt", ["Virtyy"], ["LOUD Virtyy"]),
])
def test_unwitnessed_or_conflicting_rereads_stay_unbound(raw, names, rereads):
    roster = [dict(name=name, player_uid=name) for name in names]
    crop = np.zeros((23, 80, 3), dtype=np.uint8)
    recognizer = SimpleNamespace(text_rec=lambda images: ([(s, .98) for s in rereads], None))
    assert feed._reread_victim(raw, crop, roster, {}, recognizer) is None


def test_opposite_portrait_hue_on_same_team_banner_is_insufficient():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    strip = frame[90:330, 1470:]
    strip[11:36, 190:360, 1] = 150
    strip[11:36, 190:210] = (0, 0, 150)
    assert list(feed._banner_parts(frame)) == []


def test_isolated_optical_correction_preserves_persistent_unknown():
    witness = {"text": "C9 OXY", "ocr_score": .96}
    first = reading(1000, "C90XY", player_uid="p", ocr_reread=witness)
    second = reading(1250, "C90XY")
    assert [r["text"] for r in analyze([first, second])] == ["C90XY"]
    assert analyze([first, dict(second, player_uid="p", ocr_reread=witness)]) == []
