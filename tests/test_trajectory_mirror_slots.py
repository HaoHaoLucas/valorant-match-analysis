"""A static team mark must not displace either of two overlapping mirror portraits."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment.trajectory_decisions import Decisions
from src.vod_enrichment.trajectory_mirror_slots import ORIGIN, propose_mirror_slots


class Floor:
    def distance_at(self, xy):
        return 0


def _box(did, x, y, team, scores):
    px = [x + 0.5, y + 0.5]
    return dict(
        detection_id=did,
        center_px=px,
        center_plot=[v / 3.2 for v in px],
        visual_team_uid=team,
        detector_score=0.9,
        visual_identity_scores=scores,
    )


def _dual(mode=""):
    roster = [
        dict(player_uid="own", team_uid="one", agent="astra"),
        dict(player_uid="rival", team_uid="two", agent="astra"),
    ]
    rect = [0, 0, 320, 320]
    source = dict(
        avatar_diameter_px=18,
        media_sha256="4" * 64,
        registration=dict(
            rect=rect, homography=[[0.3125, 0, 0], [0, 0.3125, 0], [0, 0, 1]]
        ),
    )
    provenance = dict(media_sha256=source["media_sha256"])
    route = dict(frames=[], roster=roster, provenance=dict(upstream=provenance))
    raw = dict(
        observations=[],
        roster=roster,
        avatar_diameter_px=18,
        provenance=provenance,
        coordinate_space="plot_percent",
    )
    for i in range(221):
        t = 10000 + 50 * i
        pair = 60 <= i <= 70
        old = _box(f"mark-{i}", 230, 220, "one", {"own": 0.01})
        rival = _box(f"rival-{i}", 108, 110, "two", {"rival": 0.99})
        own = _box(
            f"own-{i}",
            100 if pair else 70,
            110,
            None if pair else "one",
            {"own": 0.65, "rival": 0.28} if pair else {"own": 0.97},
        )
        q = dict(
            player_uid="rival",
            life_state="alive",
            life_segment_id=1,
            position_source="observed",
            identity_status="assigned",
            observation_ids=[rival["detection_id"]] if i % 2 == 0 else [],
            position=rival["center_plot"],
            method="v2_track_assignment",
            break_before=False,
        )
        p = dict(
            q,
            player_uid="own",
            position=own["center_plot"],
            observation_ids=[own["detection_id"]] if i % 2 == 0 else [],
        )
        if pair:
            p.update(
                position=old["center_plot"],
                identity_status="ambiguous",
                method="v2_last_team_slot",
                position_source="tracked" if i % 2 == 0 else "interpolated",
                observation_ids=[old["detection_id"]] if i % 2 == 0 else [],
                break_before=i == 60,
            )
        if i > 70:
            p.update(
                position=None,
                position_source=None,
                method="dead",
                life_state="dead",
                life_source="named_opponent_killfeed",
                identity_status="unassigned",
                observation_ids=[],
                break_before=True,
            )
        frame = dict(round_uid="r", video_ms=t, view_valid=True, players=[p, q])
        route["frames"].append(frame)
        if i % 2:
            continue
        dets = [old, rival]
        if i <= 70:
            dets.append(own)
        raw["observations"].append(
            dict(
                round_uid="r", video_ms=t, view_valid=True, detections=dets, roi_px=rect
            )
        )
    raw["frames"] = deepcopy(route["frames"])

    teal, red = [200, 240, 15], [12, 15, 225]
    dy, dx = np.mgrid[-9:10, -9:10]
    disk = dx**2 + dy**2 <= 81
    ring = disk & (dx**2 + dy**2 > 36)

    def paint(img, x, color):
        a = img[101:120, x - 9 : x + 10]
        a[disk] = [75, 70, 75]
        a[ring] = color

    ref = np.full((320, 320, 3), 70, np.uint8)
    paint(ref, 70, teal)
    paint(ref, 108, red)
    merged = ref.copy()
    if mode != "one":
        paint(merged, 100, red if mode == "swap" else teal)
        paint(merged, 108, teal if mode == "swap" else red)
    if mode == "old_ring":
        merged[211:230, 221:240][ring] = teal

    def read(media, stamps, rect, scale):
        return {
            t: (
                t + (3 if mode == "stale" else 0),
                merged if 13000 <= t <= 13500 else ref,
            )
            for t in stamps
        }

    return raw, route, source, read


def _proposal(raw, route, source, read):
    return propose_mirror_slots(raw, route, surface=Floor(), source=source, read=read)


def test_pair_is_bounded_to_native_witnesses_and_first_old_support_survives():
    raw, route, source, read = _dual()
    route["frames"][59]["players"][0]["support_ids"] = ["mark-60"]
    old = deepcopy(route)
    report = _proposal(raw, route, source, read)
    assert route == old
    assert report["proposed"] == 1, report["windows"]
    detail = report["windows"][0]
    assert detail["witnesses"][0]["video_ms"] == 13000
    assert detail["start_ms"] == 13050
    decision = Decisions(route, None).alternatives({ORIGIN: report})
    assert decision["applied_cells"] == 10
    assert decision["providers"][ORIGIN]["retired_observations"] == 5
    for i, (f, g) in enumerate(zip(route["frames"], old["frames"])):
        if not 61 <= i <= 70:
            assert f == g
            continue
        assert f["players"][1] == g["players"][1]
        p = f["players"][0]
        assert p["position"] == pytest.approx([100.5 / 3.2, 110.5 / 3.2])
        assert p["break_before"] == (i == 61)
        assert p["position_source"] == "interpolated"
        assert p["identity_status"] == "ambiguous"
        assert not p["observation_ids"]
        assert len(set(p["support_ids"])) == 4
        left, right = p["partial_portrait_pts"]
        assert left < f["video_ms"] <= right


@pytest.mark.parametrize(
    "case",
    [
        "one",
        "swap",
        "old_ring",
        "stale",
        "cut",
        "fork",
        "claimed",
        "shift",
        "weak",
        "hidden_rival",
        "different_agent",
        "no_death",
        "unsupported_history",
        "rival_conflict",
        "unknown_life",
        "dependent",
        "unsafe_exit",
    ],
)
def test_unique_native_pair_and_two_colour_directions_required(case):
    raw, route, source, read = _dual(case)
    obs = raw["observations"][32]
    d = obs["detections"][-1]
    states = [f["players"][0] for f in route["frames"]]
    if case == "cut":
        raw["frames"][61]["cut"] = True
    if case == "fork":
        obs["detections"].append(dict(d, detection_id="fork"))
    if case == "claimed":
        route["frames"][64]["players"].append(
            dict(states[64], player_uid="other", observation_ids=["own-64"])
        )
        route["roster"].append(dict(player_uid="other", team_uid="one", agent="omen"))
        for i, f in enumerate(route["frames"]):
            if i != 64:
                f["players"].append(
                    dict(
                        states[i],
                        player_uid="other",
                        method="other",
                        observation_ids=[],
                    )
                )
        raw["frames"] = deepcopy(route["frames"])
    if case == "shift":
        d["center_plot"] = [31.6, 34.6]
        d["center_px"] = [104, 110]
    if case == "weak":
        d["visual_identity_scores"] = {"own": 0.51, "rival": 0.50}
    if case == "hidden_rival":
        obs["detections"].pop(1)
    if case == "different_agent":
        raw["roster"][1]["agent"] = "sage"
    if case == "no_death":
        for p in states[71:]:
            p.pop("life_source", None)
    if case == "unsupported_history":
        for p in states[:60]:
            p.update(identity_status="ambiguous")
    if case == "rival_conflict":
        route["frames"][65]["players"][1]["identity_conflict"] = True
    if case == "unknown_life":
        states[64]["life_state"] = "unknown"
    if case == "dependent":
        states[8]["native_neighbor_ids"] = ["mark-66"]
    if case == "unsafe_exit":
        states[71].update(position=[71, 70], break_before=False)
    assert not _proposal(raw, route, source, read)["proposals"]


@pytest.mark.parametrize("patch", [(108, 112, 90, 94), (102, 119, 92, 94)])
def test_colour_noise_outside_a_single_ring_is_not_a_second_portrait(patch):
    raw, route, source, read = _dual("one")
    img = read(None, [13100], None, None)[13100][1]
    top, bottom, left, right = patch
    img[top:bottom, left:right] = [200, 240, 15]
    assert not _proposal(raw, route, source, read)["proposals"]


@pytest.mark.parametrize(
    "case", ["hidden", "collision", "tie", "reversed_tie", "rival_tie"]
)
def test_splits_need_a_unique_identity_and_a_visible_rival_between_ticks(case):
    raw, route, source, read = _dual()
    for frame in (route["frames"][63], raw["frames"][63]):
        p = frame["players"][1]
        if case == "hidden":
            p["position"] = None
        elif case == "collision":
            p["position"] = [100.5 / 3.2, 110.5 / 3.2]
    for o in raw["observations"][30:36]:
        if case == "rival_tie":
            o["detections"][1]["visual_identity_scores"] = {
                "rival": 0.93,
                "other": 0.93,
            }
        elif case in ("tie", "reversed_tie"):
            votes = {"own": 0.45, "other": 0.45, "rival": 0.05}
            if case == "reversed_tie":
                votes = dict(reversed(votes.items()))
            o["detections"][2]["visual_identity_scores"] = votes
    assert not _proposal(raw, route, source, read)["proposals"]


@pytest.mark.parametrize(
    "field", ["native_neighbor_ids", "identity_support_ids", "support_ids"]
)
def test_other_players_cannot_still_rely_on_retired_evidence(field):
    raw, route, source, read = _dual()
    route["frames"][69]["players"][1][field] = ["mark-68"]
    report = _proposal(raw, route, source, read)
    original = deepcopy(route)
    assert not Decisions(route, None).alternatives({ORIGIN: report})["applied_cells"]
    assert route == original


def test_solid_team_coloured_patch_does_not_form_an_independent_rim():
    raw, route, source, read = _dual("one")
    read(None, [13100], None, None)[13100][1][104:116, 87:99] = [200, 240, 15]
    assert not _proposal(raw, route, source, read)["proposals"]
