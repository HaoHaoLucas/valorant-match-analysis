import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_persistent_conflicts as review


@pytest.mark.parametrize(
    ("claim", "human", "want"), [(False, False, 5), (False, True, 4), (True, False, 0)]
)
def test_static_decoy_requires_an_unclaimed_supported_portrait(
    monkeypatch, claim, human, want
):
    rng = np.random.default_rng(39)
    face = rng.integers(10, 245, (15, 15, 3), dtype=np.uint8)
    glyph = rng.integers(10, 245, (15, 15, 3), dtype=np.uint8)
    media = {}
    frames = []
    observations = []
    for t in [0, 600, 1200, 5000, 5200, 5400, 5600, 5800]:
        im = np.zeros((99, 99, 3), dtype=np.uint8)
        if t < 2000:
            position = (77, 75)
            samples = [("seed", position, face, 0.95)]
        else:
            position = (15, 20)
            samples = [("old", position, glyph, 0.52), ("free", (46, 44), face, 0.94)]
        state = dict(
            player_uid="p",
            position=position,
            position_source="observed",
            identity_status="assigned",
            life_state="alive",
            observation_ids=[samples[0][0] + str(t)],
        )
        if human and t == 5400:
            state["provenance"] = {"human_confirmed": True}
        cells = [state]
        if claim and t >= 5000:
            cells.append(
                dict(
                    state,
                    player_uid="q",
                    position=(46, 44),
                    observation_ids=["free" + str(t)],
                )
            )
        frames.append(
            dict(round_uid="round", video_ms=t, view_valid=True, players=cells)
        )
        detections = []
        for key, (x, y), pattern, score in samples:
            im[y - 7 : y + 8, x - 7 : x + 8] = pattern
            detections.append(
                dict(
                    detection_id=key + str(t),
                    center_px=[x, y],
                    center_plot=[x, y],
                    detector_score=score,
                )
            )
        media[t] = im
        observations.append(
            dict(video_ms=t, round_uid="round", view_valid=True, detections=detections)
        )
    source = dict(
        avatar_diameter_px=14,
        media_path="native",
        registration=dict(rect=[0, 0, 99, 99]),
    )
    bundle = dict(
        frames=frames, roster=[dict(player_uid=u, agent="jett") for u in ("p", "q")]
    )

    class Recognizer:
        def __init__(self, _):
            pass

        def classify(self, roi, diameter, rows):
            for r in rows:
                r.update(
                    agent="jett",
                    color="teal",
                    color_score=0.98,
                    score=0.995,
                    readable=0.4 if r["id"].startswith("free") else 0.95,
                )
            return rows

    monkeypatch.setattr(review, "CameraPortraits", Recognizer)
    monkeypatch.setattr(
        review.visual,
        "_crops_at",
        lambda path, rect, times: ((t, media[t]) for t in sorted(times)),
    )
    output, changes = review.resolve(bundle, source, "test", observations)
    assert len(changes) == want
    assert frames[-1]["players"][0]["observation_ids"] == ["old5800"]
    if changes:
        assert output["frames"][-1]["players"][0]["observation_ids"] == ["free5800"]
        assert all(
            len(c["exemplar_ids"]) == 3 and len(c["witness_ids"]) >= 4 for c in changes
        )
    if human:
        assert output["frames"][-3]["players"][0]["observation_ids"] == ["old5400"]
