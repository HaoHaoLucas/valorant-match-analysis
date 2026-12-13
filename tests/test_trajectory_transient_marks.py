"""A colour anomaly needs a separate confirmed player and one coherent team path."""

from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.vod_enrichment import trajectory_transient_marks as marks
from src.vod_enrichment.trajectory_decisions import Decisions


class Floor:
    def distance_at(self, xy):
        return 1.3 if xy[0] > 80 and xy[1] > 60 else 0


def _fixture(monkeypatch, *, opening=False, mode=""):
    roster = [
        dict(player_uid="who", team_uid="alpha", agent="astra"),
        dict(player_uid="ally", team_uid="alpha", agent="neon"),
        dict(player_uid="other", team_uid="beta", agent="astra"),
    ]
    rect = [0, 0, 320, 320]
    provenance = dict(media_sha256="c" * 64)
    reg = dict(
        rect=rect,
        native_size=[320, 320],
        homography=[[0.3125, 0, 0], [0, 0.3125, 0], [0, 0, 1]],
    )
    source = dict(
        **provenance, registration=reg, roster=roster, map_id="m", avatar_diameter_px=18
    )
    mapping = dict(teal=dict(team_uid="alpha"), red=dict(team_uid="beta"))
    if mode in {"swapped", "red_portrait"}:
        mapping["teal"], mapping["red"] = mapping["red"], mapping["teal"]
    row = dict(
        round_uid="r", status="resolved", start_ms=10000, end_ms=30000, mapping=mapping
    )
    route = dict(
        frames=[],
        map_uid="m",
        roster=roster,
        asset_id="a",
        provenance=dict(upstream=provenance),
    )
    raw = dict(
        map_uid="m",
        roster=roster,
        asset_id="a",
        provenance=provenance,
        coordinate_space="plot_percent",
        observations=[],
        hud_mapping=dict(round_uid="r", intervals=[row]),
        spike_carrier_samples={},
        avatar_diameter_px=18,
    )

    def box(name, i, x, y, color, who, score):
        return dict(
            detection_id=f"{name}-{i}",
            center_px=[x + 0.5, y + 0.5],
            center_plot=[(x + 0.5) / 3.2, (y + 0.5) / 3.2],
            visual_team_uid=color,
            detector_score=0.9,
            visual_identity_scores={who: score},
        )

    def player(uid, d):
        return dict(
            player_uid=uid,
            life_state="alive",
            life_segment_id=1,
            identity_status="assigned",
            method="v2_track_assignment",
            position_source="observed",
            position=d["center_plot"],
            observation_ids=[d["detection_id"]],
        )

    for i in range(181):
        t = 10000 + 100 * i
        wrong = i < 12 if opening else 60 <= i < 72
        prior = opening and 12 <= i < 28
        marker = box("glyph", i, 270, 220, "alpha", "who", 0.56)
        own = box("own", i, 100, 100, "alpha", "who", 0.99)
        ally = box("ally", i, 101, 100, "alpha", "ally", 0.99)
        other = box("other", i, 60, 220, "beta", "other", 0.99)
        p = player("who", marker if wrong or prior else own)
        if wrong:
            p.update(identity_status="ambiguous", position_source="tracked")
        if prior:
            p.update(
                identity_status="ambiguous",
                method="v2_last_or_next_location",
                position_source="prior_only",
                observation_ids=[],
                support_ids=["glyph-11"],
            )
        if opening and i < 2:
            p.update(life_state="unknown", life_segment_id=None)
        if opening and i == 28:
            p.update(
                break_before=True, boundary_reason="unsupported_prior_reacquisition"
            )
        f = dict(
            round_uid="r",
            video_ms=t,
            view_valid=True,
            players=[p, player("ally", ally), player("other", other)],
        )
        route["frames"].append(f)
        boxes = [ally, other]
        if mode != "no_static" or wrong:
            boxes.append(marker)
        if not wrong and not prior:
            boxes.append(own)
        if opening and (wrong or prior):
            boxes.append(
                box(
                    "candidate",
                    i,
                    100,
                    100,
                    "alpha",
                    "who",
                    0.2 if mode == "unnamed" else 0.87,
                )
            )
        if (
            opening
            and 2 <= i < 28
            and mode != "no_badge"
            or not opening
            and wrong
            and mode == "badge_conflict"
        ):
            raw["spike_carrier_samples"][str(t)] = dict(
                video_ms=t,
                player_uid="who",
                method="named_hud_and_minimap_spike",
                hud_badge_score=0.8,
                radius_percent=5,
                center=(own if opening else marker)["center_plot"],
                evidence_ids=["badge" if mode == "duplicate" else f"badge-{i}"],
            )
        raw["observations"].append(
            dict(
                round_uid="r",
                video_ms=t,
                view_valid=True,
                detections=boxes,
                roi_px=rect,
            )
        )
    raw["frames"] = deepcopy(route["frames"])
    img = np.zeros((320, 320, 3), np.uint8)
    cv2.circle(
        img,
        (270, 220),
        8,
        (130, 240, 60)
        if mode == "portrait"
        else (40, 45, 230)
        if mode == "red_portrait"
        else (255, 255, 255),
        2,
    )

    def read(media, stamps, rect, scale):
        assert scale == 1
        return {t: (t + 2 if mode == "pts" else t, img) for t in stamps}

    monkeypatch.setattr(marks, "crop_reader", read)
    return raw, route, dict(surface=Floor(), source=source, media="bound-local-video")


def test_stationary_reappearance_has_provenance_and_no_transfer(monkeypatch):
    raw, route, opts = _fixture(monkeypatch)
    before = deepcopy(route)
    report = marks.propose_transient_marks(raw, route, **opts)
    assert route == before
    assert report["proposed"] == 1
    assert report["windows"][0]["evidence"] == "neutral_ring"
    result = Decisions(route, None).alternatives({marks.ORIGIN: report}, native=raw)
    assert result["applied_cells"] == 12
    for i in range(60, 72):
        p, peer, _ = route["frames"][i]["players"]
        assert p["observation_ids"] == [] and p["identity_status"] == "ambiguous"
        assert p["rejected_observation_ids"] == [f"glyph-{i}"]
        assert p["method"] == marks.METHOD
        assert p["position"] == peer["position"]
        assert peer == before["frames"][i]["players"][1]


@pytest.mark.parametrize(
    "mode", ["pts", "portrait", "no_static", "badge_conflict", "red_portrait"]
)
def test_pixel_timing_and_identity_veto(monkeypatch, mode):
    raw, route, opts = _fixture(monkeypatch, mode=mode)
    assert not marks.propose_transient_marks(raw, route, **opts)["proposals"]


@pytest.mark.parametrize(
    "kind",
    [
        "unknown",
        "life_return",
        "barrier",
        "cut",
        "identity",
        "reference",
        "manual",
        "transform",
        "digest",
        "colour",
    ],
)
def test_closed_path_protection(monkeypatch, kind):
    raw, route, opts = _fixture(monkeypatch)
    p = route["frames"][65]["players"][0]
    if kind == "unknown":
        p["life_state"] = "unknown"
    elif kind == "life_return":
        p["verified_life_return"] = True
    elif kind == "barrier":
        p["verified_displacement"] = True
    elif kind == "identity":
        p["identity_conflict"] = True
    elif kind == "reference":
        route["frames"][20]["players"][1]["identity_support_ids"] = ["glyph-65"]
    elif kind == "manual":
        p["provenance"] = {"human_confirmed": True}
    elif kind == "transform":
        opts["source"]["registration"]["homography"][0][2] = 3
    elif kind == "digest":
        opts["source"]["media_sha256"] = "a" * 64
    elif kind == "colour":
        raw["hud_mapping"]["intervals"][0]["status"] = "conflict"
    else:
        raw["observations"][65]["cut"] = True
    assert not marks.propose_transient_marks(raw, route, **opts)["proposals"]


def test_opening_updates_only_the_prior_and_keeps_both_breaks(monkeypatch):
    raw, route, opts = _fixture(monkeypatch, opening=True)
    before = deepcopy(route)
    report = marks.propose_transient_opening(raw, route, **opts)
    assert report["proposed"] == 1
    outcome = Decisions(route, None).alternatives({marks.OPENING: report}, native=raw)
    assert outcome["applied_cells"] == 16
    assert before["frames"][:12] == route["frames"][:12]
    assert before["frames"][28:] == route["frames"][28:]
    assert route["frames"][12]["players"][0]["break_before"]
    assert route["frames"][28]["players"][0]["break_before"]


@pytest.mark.parametrize("mode", ["unnamed", "no_badge", "duplicate"])
def test_opening_needs_independent_badge_and_native_support(monkeypatch, mode):
    raw, route, opts = _fixture(monkeypatch, opening=True, mode=mode)
    assert not marks.propose_transient_opening(raw, route, **opts)["proposals"]


def test_ambiguous_disjoint_alternatives_cancel_both(monkeypatch):
    def change(oid):
        return [dict(replacement=dict(support_ids=[oid], position=[1, 1]))]

    plans = {
        i: (SimpleNamespace(uid=i, opening=False, diameter=4), change("shared"))
        for i in (0, 1)
    }
    reports = [{}, {}]
    monkeypatch.setattr(marks, "_closed_path", lambda *args: [])
    monkeypatch.setattr(
        marks, "_changes", lambda case, *args: change(f"other-{case.uid}")
    )
    marks._distinct(plans, reports, None, None)
    assert plans == {}
    assert all(row["status"] == "competing_support" for row in reports)


def test_colour_assignment_follows_named_mapping(monkeypatch):
    raw, route, _ = _fixture(monkeypatch, mode="swapped")
    teams = {p["player_uid"]: p["team_uid"] for p in route["roster"]}
    assert marks._side(raw, teams, "who", 16000, 16500) == 1
    assert marks._side(raw, teams, "other", 16000, 16500) == 0
    row = raw["hud_mapping"]["intervals"][0]
    raw["hud_mapping"]["intervals"].append(deepcopy(row))
    assert marks._side(raw, teams, "who", 16000, 16500) is None


def test_only_one_nearby_reroute_is_accepted(monkeypatch):
    def change(oid):
        return [dict(replacement=dict(support_ids=[oid], position=[1, 1]))]

    plans = {
        i: (SimpleNamespace(uid=i, opening=False, diameter=4), change("common"))
        for i in (0, 1)
    }
    reports = [{}, {}]
    monkeypatch.setattr(marks, "_closed_path", lambda *args: [])
    monkeypatch.setattr(
        marks, "_changes", lambda case, *args: change("free") if case.uid == 0 else []
    )
    marks._distinct(plans, reports, None, None)
    assert marks._used(plans[0][1]) == {"free"}
    assert marks._used(plans[1][1]) == {"common"}
    assert reports[0]["disjoint_path"]


def test_incomplete_or_tampered_revision_is_rejected(monkeypatch):
    raw, route, opts = _fixture(monkeypatch)
    report = marks.propose_transient_marks(raw, route, **opts)
    del report["proposals"][4]
    assert not Decisions(route, None).alternatives({marks.ORIGIN: report}, native=raw)[
        "applied_cells"
    ]
    report = marks.propose_transient_marks(raw, route, **opts)
    report["proposals"][4]["replacement"]["identity_status"] = "assigned"
    assert not Decisions(route, None).alternatives({marks.ORIGIN: report}, native=raw)[
        "applied_cells"
    ]


@pytest.mark.parametrize("team", ["own", "opposite"])
def test_one_real_rim_vetoes_a_stationary_symbol(monkeypatch, team):
    raw, route, opts = _fixture(monkeypatch)
    base = marks.crop_reader

    def read(*args):
        result = base(*args)
        t = sorted(result)[3]
        img = result[t][1].copy()
        color = (130, 240, 60) if team == "own" else (40, 45, 230)
        cv2.circle(img, (270, 220), 8, color, 2)
        result[t] = (t, img)
        return result

    monkeypatch.setattr(marks, "crop_reader", read)
    assert not marks.propose_transient_marks(raw, route, **opts)["proposals"]


@pytest.mark.parametrize("opening", [False, True])
@pytest.mark.parametrize(
    "issue",
    [
        "absent",
        "foreign",
        "suppressed",
        "cross_pts",
        "shared",
        "protected",
        "teleport",
        "forged",
    ],
)
def test_cited_endpoint_and_all_changed_cells_are_verified(monkeypatch, opening, issue):
    raw, route, opts = _fixture(monkeypatch, opening=opening)
    r = 28 if opening else 72

    def det(i, prefix):
        return next(
            d
            for d in raw["observations"][i]["detections"]
            if d["detection_id"] == f"{prefix}-{i}"
        )

    own = det(r, "own")
    if issue == "absent":
        raw["observations"][r]["detections"].remove(own)
    elif issue == "foreign":
        own["visual_team_uid"] = "beta"
    elif issue == "suppressed":
        own["suppressed_uids"] = ["who"]
    elif issue == "cross_pts":
        route["frames"][r]["players"][0]["observation_ids"] = [f"own-{r + 1}"]
    elif issue == "shared":
        route["frames"][r]["players"][1]["observation_ids"] = [f"own-{r}"]
    elif issue == "protected":
        det(5 if opening else 65, "glyph")["native_portrait_evidence"] = {
            "exemplar_observation_ids": ["own-100"]
        }
    provider = (
        marks.propose_transient_opening if opening else marks.propose_transient_marks
    )
    before = deepcopy(route)
    report = provider(raw, route, **opts)
    if issue in ("teleport", "forged"):
        change = report["proposals"][5]["replacement"]
        if issue == "teleport":
            change["position"] = [0, 0]
        else:
            change["support_ids"] = ["unrelated"]
    else:
        assert not report["proposals"]
    result = Decisions(route, None).alternatives(
        {marks.OPENING if opening else marks.ORIGIN: report}, native=raw
    )
    assert not result["applied_cells"]
    assert route == before


@pytest.mark.parametrize(
    "issue", ["duplicate_time", "prefix_only", "stronger_peer", "tied_peer"]
)
def test_badge_and_identity_votes_cover_modified_interval(monkeypatch, issue):
    raw, route, opts = _fixture(monkeypatch, opening=True)
    badges = raw["spike_carrier_samples"]
    if issue == "duplicate_time":
        raw["spike_carrier_samples"] = {
            str(t) + "." + "0" * n: dict(badges[str(t)], evidence_ids=[f"fake-{n}-{t}"])
            for t in (10200, 12500)
            for n in range(1, 6)
        }
    else:
        for i in range(2, 28):
            if issue == "prefix_only" and i < 12:
                continue
            d = next(
                d
                for d in raw["observations"][i]["detections"]
                if d["detection_id"] == f"candidate-{i}"
            )
            d["visual_identity_scores"] = {
                "who": 0.7,
                "ally": 0.7 if issue == "tied_peer" else 0.99,
            }
    assert not marks.propose_transient_opening(raw, route, **opts)["proposals"]


@pytest.mark.parametrize("reverse", [False, True])
def test_opponent_requires_an_actual_lead(monkeypatch, reverse):
    raw, route, opts = _fixture(monkeypatch)
    from src.vod_enrichment.trajectory_team_paths import observer_timeline

    case = next(
        marks._cases(
            raw, opts["source"], observer_timeline(raw, route), opts["surface"], False
        )
    )
    for (_, d), i in zip(case.weak, case.group):
        d["visual_identity_scores"] = dict(
            [("who", 0.5), ("other", 0.5)][:: -1 if reverse else 1]
        )
        route["frames"][i]["players"][2]["position"] = d["center_plot"]
    assert not marks._opponent(case, raw["roster"])
