from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_route_icon_continuity as repair


def state(uid, xy, observed):
    return dict(
        player_uid=uid,
        life_state="alive",
        position=list(xy),
        position_source="observed" if observed else "interpolated",
        method="input_reconstruction" if observed else "bracketed_motion",
        identity_status="assigned",
        observation_ids=[uid] if observed else [],
    )


@pytest.mark.parametrize("block", ["", "human", "split", "no_peer", "different_team"])
def test_reversal_requires_competing_identity_on_both_sides(block):
    frames = []
    for i in range(15):
        p = state("p", (20, 20) if i != 7 else (20, 40), i in (0, 7, 14))
        peer = state("q", (20, 40), i == 6 or (i == 8 and block != "no_peer"))
        if block == "human" and i == 7:
            p["provenance"] = dict(human_confirmed=True)
        frames.append(
            dict(
                video_ms=i * 100,
                round_uid="round",
                view_valid=i != 5 or block != "split",
                players=[p, peer],
            )
        )
    routes = dict(
        frames=frames,
        roster=[
            dict(player_uid="p", team_uid="a"),
            dict(player_uid="q", team_uid="b" if block == "different_team" else "a"),
        ],
    )
    original = deepcopy(routes)
    repair.apply(routes, dict(registration=dict(rect=[0, 0, 400, 400]), avatar_diameter_px=16))
    if block:
        assert routes == original
    else:
        p = frames[7]["players"][0]
        assert p["position"] == [20, 20] and not p["observation_ids"]
        assert p["retracted_binding"]["competing_player_uid"] == "q"
        assert p["identity_status"] == "ambiguous"
        assert [f["players"][1] for f in frames] == [f["players"][1] for f in original["frames"]]


@pytest.mark.parametrize("pattern", ["simultaneous", "crowded", "unconfirmed", "gradual", "protected"])
def test_departure_requires_pixel_evidence_and_records_uncertainty(monkeypatch, pattern):
    times = list(range(0, 1001, 100))
    seq = [state("p", (10 if i <= 2 else 42, 10), i in (0, 2, 10)) for i in range(11)]
    peer = [state("q", (42, 10), i in (6, 9)) for i in range(11)]
    if pattern == "protected":
        seq[6]["provenance"] = dict(human_confirmed=True)
    scores = [[0.98, 0.15]] * 4 + [[0.18, 0.98 if pattern == "simultaneous" else 0.42]] * 5
    if pattern == "gradual":
        scores[3] = [0.66, 0.25]
        scores[4] = [0.61, 0.25]
    monkeypatch.setattr(
        repair.displacements, "_native_change", lambda *a: (6, dict(native_switch_score_pairs=scores))
    )
    original = deepcopy(seq)
    peers = [(peer, [6, 9])] if pattern == "crowded" else []
    repair._retime(seq, [], times, {}, 4, peers, 0, 2, 10)
    if pattern in ("gradual", "unconfirmed", "protected"):
        assert seq == original
    else:
        assert seq[5]["position"] == [10, 10] and seq[6]["position"] == [42, 10]
        assert seq[6]["break_before"] and seq[6]["icon_departure"]["destination_obscured"] == (
            pattern == "crowded"
        )
        assert seq[6]["position_source"] == ("prior_only" if pattern == "crowded" else "tracked")
        assert seq[6]["identity_status"] == ("ambiguous" if pattern == "crowded" else "assigned")
        assert seq[2] == original[2] and seq[10] == original[10]


@pytest.mark.parametrize("case", ["confirmed", "far", "cut", "unnamed", "protected"])
def test_reacquired_endpoint_needs_adjacent_named_confirmation(monkeypatch, case):
    frames = []
    for i in range(12):
        p = state("p", (10 if i < 10 else 42, 10), i in (0, 1, 2, 11))
        if i == 10:
            p.update(position_source="tracked", method="reacquired_portrait")
        if i == 11:
            if case == "far":
                p["position"][0] += 6
            elif case == "unnamed":
                p["observation_ids"] = []
            elif case == "protected":
                p["provenance"] = dict(human_confirmed=True)
        frames.append(dict(round_uid="r", video_ms=100 * i, view_valid=case != "cut" or i != 11, players=[p]))
    original = deepcopy(frames)
    scores = [[0.98, 0.1]] * 4 + [[0.1, 0.98]] * 5
    monkeypatch.setattr(
        repair.displacements, "_native_change", lambda *args: (6, dict(native_switch_score_pairs=scores))
    )
    routes = dict(roster=[dict(player_uid="p", team_uid="A", agent="omen")], frames=frames)
    repair.apply(
        routes, dict(registration=dict(rect=[0, 0, 400, 400]), avatar_diameter_px=16, media_path="mock")
    )
    if case != "confirmed":
        assert frames == original
        return
    switch = frames[6]["players"][0]
    assert frames[5]["players"][0]["position"] == [10, 10]
    assert switch["break_before"] and switch["position"] == [42, 10]
    assert switch["support"][-1]["video_ms"] == 1100
    assert frames[10:] == original[10:]
