"""A brief implausible excursion requires independent support on both sides."""

from copy import deepcopy
import math
import pytest

from . import excursions
from .expanded import retained, score


class Floor:
    def bridge(self, *args):
        return None

    def distance_at(self, xy):
        return 0


def fixture():
    roster = [dict(player_uid="u", team_uid="A")]
    frames = []
    for k in range(61):
        time = k * 100.0
        anchor = k <= 20 or k >= 40
        away = k in (29, 30, 31)
        p = dict(
            player_uid="u",
            life_state="alive",
            life_segment_id="live",
            position=[20.0 if k <= 20 else 24.0 if k >= 40 else 65.0, 30.0],
            position_source="observed"
            if anchor
            else "tracked"
            if away
            else "interpolated",
            identity_status="assigned" if anchor else "ambiguous",
            method="v2_track_assignment" if anchor or away else "v2_bracket",
            observation_ids=[f"r:{time:.6f}:0"] if anchor or away else [],
        )
        frames.append(dict(video_ms=time, round_uid="r", players=[p], view_valid=True))
    route = dict(
        asset_id="sample", coordinate_space="plot_percent", roster=roster, frames=frames
    )
    return retained(deepcopy(route)), route


def test_restores_local_path_and_preserves_anchors(monkeypatch):
    monkeypatch.setattr(excursions, "registered_artwork", lambda _: Floor())
    raw, route = fixture()
    before = deepcopy(route)
    audit = excursions.repair_excursions(raw, route, {})
    assert len(audit) == 1 and audit[0]["status"] == "applied"
    assert audit[0]["replaced_direct"] == 3
    for k, f in enumerate(route["frames"]):
        if 20 < k < 40:
            p = f["players"][0]
            assert p["position"] == pytest.approx([20 + 0.2 * (k - 20), 30])
            assert p["support_ids"] == ["r:2000.000000:0", "r:4000.000000:0"]
            assert p["observation_ids"] == [] and p["identity_status"] == "ambiguous"
            assert (
                math.dist(
                    p["position"], route["frames"][k - 1]["players"][0]["position"]
                )
                <= 1.8
            )
        else:
            assert before["frames"][k] == f
    copy = deepcopy(route)
    excursions.repair_excursions(raw, route, {})
    assert route == copy


@pytest.mark.parametrize(
    "flag",
    [
        "allied",
        "cut",
        "dead",
        "segment",
        "return",
        "teleport",
        "unknown",
        "invalid",
        "region",
        "strong",
        "map",
        "wall",
        "drift",
        "short",
        "no_return",
        "peer",
    ],
)
def test_boundaries_and_abstention(monkeypatch, flag):
    floor = Floor()
    if flag == "wall":
        floor.distance_at = lambda xy: 2.0
    monkeypatch.setattr(
        excursions, "registered_artwork", lambda _: None if flag == "map" else floor
    )
    raw, route = fixture()
    p = route["frames"][30]["players"][0]
    if flag == "cut":
        raw["observations"][20]["cut"] = True
    if flag == "allied":
        raw["minimap_team_uid"] = "A"
    if flag == "segment":
        p["life_segment_id"] = "other"
    if flag in ("unknown", "dead"):
        p["life_state"] = flag
    if flag == "return":
        p["verified_life_return"] = True
    if flag == "teleport":
        p["verified_displacement"] = {"kind": "arrival"}
    if flag == "invalid":
        raw["frames"][27]["view_valid"] = False
    if flag == "region":
        p["position_region"] = {"center": [22.0, 30.0]}
    if flag == "peer":
        p["method"] = "visual_team_corridor"
    if flag == "short":
        del route["frames"][:10]
        del raw["frames"][:10]
    if flag == "strong":
        for k in range(25, 36):
            route["frames"][k]["players"][0].update(
                method="v2_track_assignment",
                position_source="observed",
                observation_ids=[str(k)],
            )
    if flag in ("no_return", "drift"):
        for f in route["frames"][40:]:
            f["players"][0]["position"] = [65.0, 30.0] if flag == "drift" else None
    before = deepcopy(route)
    excursions.repair_excursions(raw, route, {})
    assert route == before


def test_reference_pairing_is_fail_closed():
    row = dict(pts=1, pid="a", rib_ms=100, available=1, accurate=1, severe=0)
    with pytest.raises(ValueError):
        score([row], [dict(row, rib_ms=102)])
    with pytest.raises(ValueError):
        score([row], [])
    metrics, _ = score([row], [dict(row, accurate=0, severe=1)])
    assert metrics["lost_accurate"] == metrics["gained_severe"] == 1


def test_retained_centers_omit_synthetic_and_inferred_positions():
    _, route = fixture()
    route["frames"][0]["players"][0]["observation_ids"] = ["portrait:0.000000:u"]
    times = {o["video_ms"] for o in retained(route)["observations"]}
    assert 0 not in times and 2100 not in times and 2000 in times
