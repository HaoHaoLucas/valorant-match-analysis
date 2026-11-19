from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_route_portrait_sequences as sequences


def scene():
    # The subject's single-frame readability is poor, but its class and team
    # remain stable while the circle moves through different background pixels.
    roster = [
        dict(player_uid=uid, agent=agent, team_uid=team)
        for uid, agent, team in [
            ("u", "jett", "a"),
            ("a1", "sage", "a"),
            ("a2", "raze", "a"),
            ("b1", "sage", "b"),
            ("b2", "omen", "b"),
        ]
    ]
    frames, samples, pixels = [], [], {}
    for i in range(6):
        t = i * 200
        players, detections, rows = [], [], []
        for j, p in enumerate(roster):
            uid = p["player_uid"]
            did = f"{uid}/{t}"
            xy = [10 + 24 * j + i, 10 + 2 * i]
            named = uid != "u"
            players.append(
                dict(
                    player_uid=uid,
                    life_state="alive",
                    position=xy if named else None,
                    position_source="observed" if named else None,
                    observation_ids=[did] if named else [],
                    identity_status="assigned" if named else "unassigned",
                )
            )
            detections.append(dict(center_px=xy, position=[x / 2 for x in xy], id=did))
            rows.append(
                dict(
                    agent=p["agent"],
                    color="teal" if p["team_uid"] == "a" else "red",
                    score=0.995,
                    color_score=0.995,
                    readable=0.2 if not named else 0.99,
                )
            )
        frames.append(dict(video_ms=t, view_valid=True, round_uid="r", players=players))
        samples.append(dict(video_ms=t, detections=detections))
        pixels[t] = rows
    return dict(roster=roster, frames=frames), dict(frames=samples), pixels


def search(monkeypatch, bundle, centers, pixels, classifications=None):
    class Reader:
        def __init__(self, manifest):
            pass

        def classify(self, t, diameter, rows):
            return [
                dict(row, **info) for row, info in zip(rows, pixels[t], strict=True)
            ]

    monkeypatch.setattr(sequences, "CameraPortraits", Reader)
    monkeypatch.setattr(
        sequences.visual,
        "_crops_at",
        lambda media, rect, times: [(t, t) for t in times],
    )
    evidence = dict(exemplars=[dict(uid=q["player_uid"]) for q in bundle["roster"][1:]])
    return sequences.search(
        bundle,
        dict(avatar_diameter_px=10, media_path="", registration={"rect": []}),
        centers,
        evidence,
        "models",
        classifications,
    )


def test_separated_moving_portrait_recovered_without_promoting_its_readability(
    monkeypatch,
):
    bundle, centers, pixels = scene()
    results = search(monkeypatch, bundle, centers, pixels)
    assert len(results) == 6
    for row in results:
        assert row["player_uid"] == "u" and set(row["palette_witnesses"]) == {
            "a1",
            "a2",
        }
        assert row["readability"] == 0.2 and len(set(row["sequence_support"])) == 3


def test_cached_pixels_are_reused_but_ownership_is_recomputed(monkeypatch):
    bundle, centers, pixels = scene()
    cache = {}
    assert len(search(monkeypatch, bundle, centers, pixels, cache)) == 6
    for frame, sample in zip(bundle["frames"], centers["frames"], strict=True):
        frame["players"][1]["observation_ids"].append(sample["detections"][0]["id"])
    # Reclassifying would index this empty pixel table.
    assert not search(monkeypatch, bundle, centers, {}, cache)


@pytest.mark.parametrize(
    "reason",
    ["static", "crowded", "duplicate", "owned", "contradictory_palette", "cut", "dead"],
)
def test_contradictory_or_unsupported_track_abstains(monkeypatch, reason):
    bundle, centers, pixels = scene()
    for frame, sample in zip(bundle["frames"], centers["frames"]):
        t = frame["video_ms"]
        target, peer = sample["detections"][:2]
        if reason == "static":
            target["center_px"] = [10, 10]
        elif reason == "crowded":
            peer["center_px"] = list(target["center_px"])
        elif reason == "duplicate":
            sample["detections"].append(
                dict(deepcopy(target), center_px=[120, 90], id=f"extra/{t}")
            )
            pixels[t].append(dict(pixels[t][0]))
        elif reason == "owned":
            frame["players"][1]["observation_ids"].append(target["id"])
        elif reason == "contradictory_palette":
            pixels[t][2]["color"] = "red"
        elif reason == "cut" and t in (400, 600):
            frame["view_valid"] = False
        elif reason == "dead" and t in (400, 600):
            frame["players"][0]["life_state"] = "dead"
    assert not search(monkeypatch, bundle, centers, pixels)
