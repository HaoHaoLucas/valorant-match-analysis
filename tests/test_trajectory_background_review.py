"""In-memory tests for off-surface-occlusion review, no media, labels, patches or mocks."""

from copy import deepcopy
import pytest
from types import SimpleNamespace
from src.vod_enrichment import trajectory_background_squads as bg
from src.vod_enrichment.trajectory_decisions import Decisions
from src.vod_enrichment.trajectory_occlusion_review import BACKGROUND
from src.vod_enrichment.trajectory_slot_visual import native_point
from src.vod_enrichment.trajectory_symbol_excursions import retire_measurements


def _island():
    """A moving group leaves each end clear when seen from the other end."""
    roster = [
        dict(player_uid=u, team_uid="T" if j < 5 else "Z", agent=f"hero-{u}")
        for j, u in enumerate("abcdefghij")
    ]
    routes = dict(
        roster=roster,
        frames=[],
        coordinate_space="plot_percent",
        map_uid="m",
        provenance={"upstream": {"media_sha256": "m"}},
    )
    raw = dict(
        roster=roster,
        frames=[],
        coordinate_space="plot_percent",
        observations=[],
        avatar_diameter_px=18,
        map_uid="m",
        provenance={"media_sha256": "m"},
    )
    reg = dict(rect=[0, 0, 200, 200], homography=[[0.5, 0, 0], [0, 0.5, 0], [0, 0, 1]])
    source = dict(
        roster=roster,
        registration=reg,
        avatar_diameter_px=18,
        media_sha256="m",
        map_id="m",
    )
    surface = SimpleNamespace(distance_at=lambda p: 6 if p[0] > 90 else 0)
    for i in range(49):
        t = i * 100
        f = dict(video_ms=t, round_uid="r", view_valid=True, players=[])
        obs = dict(
            video_ms=t,
            round_uid="r",
            view_valid=True,
            roi_px=reg["rect"],
            segment_id=1,
            detections=[],
        )
        for j, u in enumerate("abcdefghij"):
            x, y = (
                (
                    (10 + 15 * j, 20)
                    if i < 10
                    else (20.25 + min(17, max(0, i - 12) * 0.5), 40.25 + 4 * (j - 1))
                )
                if j < 5
                else (10 + 15 * (j - 5), 80)
            )
            oid = f"{u}{i}"
            p = dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=0,
                position=[x, y],
                method=bg.DIRECT,
                identity_candidates=[u],
                identity_status="assigned",
                position_source="observed",
                observation_ids=[oid],
                break_before=False,
            )
            d = dict(
                detection_id=oid,
                center_plot=[x, y],
                center_px=[2 * x, 2 * y],
                detector_score=0.96,
                visual_team_uid=roster[j]["team_uid"],
                visual_identity_scores={u: 0.98},
                identity_scores={u: 0.98},
            )
            if u == "a" and i >= 10:
                p.update(
                    method=bg.MISSING,
                    position_source="unknown",
                    position=None,
                    observation_ids=[],
                    identity_status="unassigned",
                    break_before=True,
                )
                if 28 <= i <= 32:
                    p.update(
                        position=[93, 7],
                        method=bg.PRIOR,
                        position_source="prior_only",
                        identity_status="ambiguous",
                        support_ids=["a30"],
                        break_before=(i == 28),
                    )
                    if i == 30:
                        p.update(
                            position_source="tracked",
                            method=bg.DIRECT,
                            observation_ids=[oid],
                            identity_support_ids=[oid],
                        )
                        p.pop("support_ids")
                if i in (29, 30, 31):
                    d.update(
                        center_plot=[93, 7],
                        center_px=[186, 14],
                        detector_score=0.51,
                        visual_identity_scores={"a": 0.4 if i == 30 else 0.9},
                    )
                else:
                    d = None
            f["players"].append(p)
            if d:
                obs["detections"].append(d)
        routes["frames"].append(f)
        raw["frames"].append(deepcopy(f))
        raw["observations"].append(obs)
    return routes, raw, source, surface


def _proposal(case):
    shift = 100 if case == "offset" else -6
    data, raw, source, surface = _island()
    c = next(bg.candidates(raw, data, source, surface))
    refs = {
        u: [d["detection_id"] for _, d in entries] for u, entries in c["refs"].items()
    }
    samples = []
    stamps = [10, 11, 12, 28, 29, 30, 31, 32, 46, 47, 48]
    for i in stamps:
        xy = native_point(
            data["frames"][i]["players"][1]["position"], c["reg"], c["scale"]
        )
        samples.append(
            dict(
                t=100 * i,
                peer="b",
                offset=[shift, 0],
                xy=[round(xy[0] + shift), round(xy[1])],
                loss=12,
                margin=7,
                n=56,
                background_margin=11,
            )
        )
    if case == "repeat":
        samples[3:8] = [
            deepcopy(samples[3]),
            deepcopy(samples[3]),
            deepcopy(samples[7]),
        ]
    # Even an impossible common translation has a stable temporal fit.
    fit = bg._fit(samples, 2800, 3200)
    assert fit and bg._clear(raw, c, fit, surface)
    path, checks = bg._path(c, fit, samples)
    report = dict(
        status="proposed",
        start_ms=2800,
        end_ms=3200,
        player_uid="a",
        ref_ids=refs,
        track=fit,
        peer="b",
        checks=checks,
        marker_ids=[d["detection_id"] for _, d in c["weak"]],
    )
    fault = {
        "no_pixels": {"n": 0},
        "weak": {"margin": -25},
        "large_loss": {"loss": 20.01},
        "missing_background": {"background_margin": 9.99},
        "not_finite": {"loss": float("nan")},
        "not_closest": {"xy": [40, 88], "offset": [0, 8]},
        "off_center": {"xy": [35, 80]},
        "wrong_time": {"t": 2300},
        "wrong_cover": {"peer": "c"},
    }
    if case in fault:
        fit["before"][0].update(fault[case])
    if case == "bad_middle":
        checks[1]["offset"] = [20, 0]
    if case == "bad_count":
        checks[2]["n"] = 17
    if case == "wrong_registration":
        raw["observations"][28]["detections"][0]["center_px"] = [99, 45]
    ctx = stamps if case != "missing" else [12, 13, 14, 15, 46]
    support = refs["a"] + [f"b{i}" for i in ctx]
    proposals = []
    for j in range(28, 33):
        old = c["states"][j]
        new = dict(old)
        retire_measurements(old, new)
        new.update(
            position=path(j * 100),
            position_source="interpolated",
            method=bg.METHOD,
            identity_candidates=["a"],
            support_ids=list(support),
            partial_portrait_pts=[1200, 4600],
            uncertainty={"radius_percent": 8},
            identity_status="ambiguous",
        )
        proposals.append(
            dict(player_uid="a", video_ms=100 * j, window_id=0, replacement=new)
        )
    return data, raw, source, surface, dict(windows=[report], proposals=proposals)


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "offset",
        "weak",
        "no_pixels",
        "large_loss",
        "missing_background",
        "not_finite",
        "not_closest",
        "off_center",
        "wrong_time",
        "wrong_cover",
        "bad_middle",
        "bad_count",
        "missing",
        "repeat",
        "wrong_registration",
    ],
)
def test_background_island_rechecks_native_witnesses_atomically(case):
    routes, raw, source, surface, provider = _proposal(case)
    old = deepcopy(routes)
    receipt = Decisions(routes, None).alternatives(
        {BACKGROUND: provider}, native=raw, source=source, surface=surface
    )
    if case == "ok":
        assert receipt["applied_cells"] == 5
        assert routes["frames"][30]["players"][0]["position"] == pytest.approx(
            [26.25, 40.25]
        )
    else:
        assert receipt["applied_cells"] == 0
        assert routes == old
