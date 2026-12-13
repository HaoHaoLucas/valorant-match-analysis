"""Synthetic tests for an isolated off-surface candidate. No media or labels."""

from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest

from src.vod_enrichment import trajectory_background_squads as bg

REG = dict(rect=[0, 0, 200, 200], homography=[[0.5, 0, 0], [0, 0.5, 0], [0, 0, 1]])


def _island():
    times = list(range(0, 901, 100))
    states = []
    for i, t in enumerate(times):
        p = dict(
            player_uid="q",
            life_state="alive",
            position=None,
            method=bg.MISSING,
            observation_ids=[],
            identity_status="unassigned",
        )
        if 2 <= i <= 6:
            p.update(
                position=[40.0, 40.0],
                method=bg.PRIOR,
                position_source="prior_only",
                identity_status="ambiguous",
                support_ids=["root"],
            )
        if i == 4:
            p.update(
                position_source="tracked",
                method=bg.DIRECT,
                identity_candidates=["q"],
                observation_ids=["root"],
                identity_support_ids=["root"],
            )
            p.pop("support_ids")
        states.append(p)
    fs = [dict(video_ms=t, players=[p]) for t, p in zip(times, states)]
    return fs, times, states, 4


def test_exact_dependency_scope_does_not_touch_unknowns():
    args = _island()
    before = deepcopy(args)
    assert bg._standalone(*args) == (2, 6)
    assert args == before


@pytest.mark.parametrize(
    "fault",
    ["shared", "trusted", "new_owner", "gap", "revive", "human", "second", "direction"],
)
def test_anchored_shoulder_is_atomic(fault):
    args = _island()
    fs, _, ps, _ = args
    if fault == "shared":
        fs[7]["players"].append(dict(player_uid="r", support_ids=["root"]))
    if fault == "trusted":
        ps[4]["position_source"] = "observed"
    if fault == "new_owner":
        ps[2]["observation_ids"] = ["new"]
    if fault == "gap":
        ps[5]["break_before"] = True
    if fault == "revive":
        ps[6]["verified_life_return"] = True
    if fault == "human":
        ps[2]["provenance"] = {"human_confirmed": True}
    if fault == "second":
        ps[4]["identity_support_ids"].append("other")
    if fault == "direction":
        ps[3]["support_ids"] = ["newer"]
    assert bg._standalone(*args) is None


def _box(tag, x, score):
    return dict(
        detection_id=tag,
        center_plot=[x, 5],
        center_px=[2 * x, 10],
        visual_identity_scores={"q": score},
        visual_team_uid="ally",
    )


def test_replacement_burst_needs_distinct_times_and_unshared_off_map_votes():
    surf = SimpleNamespace(distance_at=lambda xy: 6.0)
    obs = {
        0: dict(detections=[_box("root", 50, 0.4), _box("a", 55, 0.9)]),
        100: dict(detections=[_box("b", 57, 0.83)]),
    }

    def get():
        return bg._aliases(obs, [0, 100], 0, ["root"], "q", "ally", surf, REG, 1)

    assert len(get()) == 3
    obs[100]["detections"][0]["shared_uids"] = ["q", "r"]
    assert not get()
    obs[100]["detections"][0].pop("shared_uids")
    surf.distance_at = lambda xy: 0.0
    assert not get()


def _witness(t, peer="p", delta=0):
    return dict(t=t, peer=peer, offset=[2 + delta, 3])


def test_both_sides_must_repeatedly_choose_the_same_cover():
    rows = [_witness(t) for t in (0, 100, 200, 1100, 1200, 1300)]
    fit = bg._fit(rows, 600, 700)
    assert fit["peer"] == "p" and bg._offset(fit, 650) == [2, 3]
    assert not bg._fit(rows[:-1], 600, 700)
    assert not bg._fit(rows[:3] + [_witness(1100, "other")] + rows[4:], 600, 700)
    assert not bg._fit(rows[:3] + [_witness(1100, delta=7)] + rows[4:], 600, 700)
    assert not bg._fit(rows[:3] + [_witness(1400)] + rows[4:], 600, 700)
    assert not bg._fit(rows + [_witness(1300)], 600, 700)


def test_blank_background_and_tiny_exposures_are_inconclusive():
    rng = np.random.default_rng(1)
    chip = rng.integers(0, 255, (21, 21, 3), dtype=np.uint8)
    im = np.zeros((50, 50, 3), np.uint8)
    im[15:36, 15:36] = chip
    empty = np.zeros_like(im)
    bank = {"u": chip}
    result = {"xy": [25, 25]}
    assert bg._background_margin(im, empty, bank, "u", [], result) > 10
    assert bg._background_margin(im, im, bank, "u", [], result) is None
    assert bg._background_margin(im, empty, bank, "u", [(25, 25)], result) is None
    assert bg._background_margin(empty, im, bank, "u", [], result) is None


def test_early_exit_does_not_trigger_any_media_on_single_team_or_invalid_registration():
    raw = dict(minimap_team_uid="red", roster=[], avatar_diameter_px=18)
    routes = dict(frames=[])
    for src in (None, dict(registration=REG, avatar_diameter_px=18, media_sha256="m")):
        proposal = bg.propose_background_squads(
            raw,
            routes,
            surface=object(),
            source=src,
            read=lambda *_: pytest.fail("unexpected decode"),
        )
        assert not proposal["windows"] and not proposal["proposals"]
