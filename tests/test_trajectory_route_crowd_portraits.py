from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_route_crowd_portraits as crowd


@pytest.mark.parametrize(
    "case", ["confirmed", "one_frame", "unaccounted", "duplicate", "static", "protected", "cut"]
)
def test_obscured_player_needs_independent_roster_and_moving_pair(monkeypatch, case):
    roster = [dict(player_uid=uid, agent=uid, team_uid="A") for uid in ("clove", "jett", "omen")]
    frames, classes = [], {}
    for i in range(41):
        t = i * 50
        x = 20 + (0 if case == "static" else i / 8)
        players = []
        for player in roster:
            uid = player["player_uid"]
            named = uid != "clove" and i == 20 and (case != "unaccounted" or uid != "omen")
            state = dict(
                player_uid=uid,
                position=[x, 26],
                life_state="alive",
                position_source="observed" if named else "prior_only",
                identity_status="assigned" if named else "ambiguous",
                observation_ids=[uid] if named else [],
            )
            if case == "protected" and i == 20 and uid == "clove":
                state["provenance"] = {"human_confirmed": True}
            players.append(state)
        frames.append(dict(video_ms=t, round_uid="r", view_valid=case != "cut" or i != 20, players=players))
        if i % 4 == 0 and 8 <= i <= 32:
            classes[t] = [
                dict(
                    id=uid,
                    agent=uid,
                    score=0.97 if uid != "clove" else 0.76,
                    margin=0.6,
                    detection=0.8,
                    color="red",
                    color_score=0.99,
                    center=[4 * x + dx, 80],
                    position=[x + dx / 4, 20],
                )
                for uid, dx in (("clove", 0), ("jett", 8), ("omen", 80))
            ]
    native = [dict(r, score=0.98) for r in classes[1000]]
    if case == "duplicate":
        native.append(dict(native[0], id="conflicting-clove"))
    monkeypatch.setattr(crowd.visual, "_crops_at", lambda path, rect, times: ((t, t) for t in times))

    class Model:
        def __init__(self, manifest):
            pass

        def read(self, t, diameter):
            return native if case != "one_frame" or t == 1000 else []

    monkeypatch.setattr(crowd, "CameraPortraits", Model)
    routes = dict(roster=roster, frames=frames)
    original = deepcopy(frames)
    source = dict(registration=dict(rect=[0, 0, 400, 400]), avatar_diameter_px=16, media_path="mock")
    crowd.apply(routes, source, dict(team_colors=dict(red="A", teal="B")), classes, "models")
    if case != "confirmed":
        assert frames == original
        return
    fixed = frames[20]["players"][0]
    assert fixed["position"] == [23.5, 20]
    assert (fixed["position_source"], fixed["identity_status"]) == ("prior_only", "ambiguous")
    assert fixed["method"] == "roster_supported_crowd" and fixed["observation_ids"] == []
    assert fixed["identity_candidates"] == ["clove", "jett"]
    assert set(fixed["group_evidence_ids"]) == {"clove", "jett"}
    (proof,) = fixed["support"]
    assert proof["companion_uid"] == "jett" and len(proof["native_confirmations"]) >= 3
    assert all(f["players"][1:] == b["players"][1:] for f, b in zip(frames, original))
    assert frames[0] == original[0] and frames[-1] == original[-1]
