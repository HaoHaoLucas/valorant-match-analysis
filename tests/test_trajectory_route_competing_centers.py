import pytest

from src.vod_enrichment import trajectory_route_competing_centers as centers


@pytest.mark.parametrize(
    "conflict",
    [None, "other_agent", "other_color", "owned", "cut", "human", "duplicate"],
)
def test_replace_only_a_confirmed_competing_center(monkeypatch, conflict):
    def detection(i, x, score):
        return dict(
            detection_id=i,
            center_px=[x, 20],
            center_plot=[x / 2, 10],
            detector_score=score,
        )

    obs, frames = [], []
    for t in (0, 200, 400):
        rows = [detection(str(t), 30 + t / 200, 0.89)]
        p = dict(
            player_uid="u",
            position=None,
            life_state="alive",
            identity_status="unassigned",
        )
        peer = dict(p, player_uid="v")
        if t == 200:
            rows.append(detection("offset", 40, 0.52))
            p.update(
                position=[20, 10],
                observation_ids=["offset"],
                identity_status="assigned",
                position_source="observed",
                provenance=dict(human_confirmed=conflict == "human"),
            )
            if conflict == "owned":
                peer["observation_ids"] = ["200"]
        if t == 400 and conflict == "duplicate":
            rows.append(detection("peer", 32, 0.85))
        obs.append(dict(round_uid="r", view_valid=True, video_ms=t, detections=rows))
        frames.append(
            dict(round_uid="r", view_valid=True, video_ms=t, players=[p, peer])
        )
    if conflict == "cut":
        frames.insert(1, dict(frames[0], video_ms=100, view_valid=False))

    class Reader:
        def __init__(self, manifest):
            pass

        def classify(self, t, diameter, rows):
            return [
                dict(
                    r,
                    agent="omen" if conflict == "other_agent" and t == 0 else "jett",
                    color="red" if conflict == "other_color" and t == 400 else "teal",
                    score=0.995,
                    color_score=0.995,
                    readable=0.1 if r["id"] == "200" else 0.9,
                )
                for r in rows
            ]

    monkeypatch.setattr(centers, "CameraPortraits", Reader)
    monkeypatch.setattr(
        centers.visual, "_crops_at", lambda media, rect, times: [(t, t) for t in times]
    )
    bundle = dict(
        roster=[dict(player_uid="u", agent="jett"), dict(player_uid="v", agent="omen")],
        frames=frames,
        observations=obs,
    )
    corrected, changes = centers.resolve(
        bundle,
        dict(avatar_diameter_px=18, media_path="", registration={"rect": []}),
        "",
    )
    if conflict:
        assert corrected is bundle and not changes
    else:
        assert frames[1]["players"][0]["observation_ids"] == ["offset"]
        assert corrected["frames"][1]["players"][0]["observation_ids"] == ["200"]
        assert corrected["frames"][1]["players"][0]["position"] == [15.5, 10]
        assert changes[0]["witness_ids"] == ["0", "400"]
