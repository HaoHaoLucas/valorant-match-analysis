"""Run the same exclusion checks against otherwise successful rule fixtures."""

from functools import partial

import pytest

from . import global_assignment, opening_contacts, overlap_ownership, weak_observation
from .test_global_assignment import _capture as dual
from .test_overlap_ownership import _capture as contact
from .test_recovery_review import scene
from .test_weak_observation import capture

CASES = [
    (weak_observation, capture, "p", "q"),
    (global_assignment, dual, "target", "peer"),
    (opening_contacts, scene, "u", "v"),
    (overlap_ownership, contact, "target", "peer"),
]


@pytest.mark.parametrize("rule,fixture,uid,peer", CASES)
@pytest.mark.parametrize(
    "exclusion", ["suppressed", "name", "shared", "pov", "arc", "independent"]
)
def test_unassigned_portraits_respect_v2_exclusions(
    rule, fixture, uid, peer, exclusion
):
    raw, route, source = fixture()
    assert rule.proposals(raw, route, source)
    for tick, frame in zip(raw["observations"], route["frames"], strict=True):
        claimed = {
            oid for p in frame["players"] for oid in p.get("observation_ids", ())
        }
        for det in tick["detections"]:
            if det["detection_id"] in claimed:
                continue
            if exclusion == "suppressed":
                det["suppressed_uids"] = [uid]
            elif exclusion == "name":
                det["named_pov_evidence"] = dict(player_uid=peer)
            elif exclusion == "shared":
                det["shared_uids"] = [peer]
            elif exclusion == "pov":
                det["pov_uids"] = [peer]
            elif exclusion == "arc":
                det["native_arc_evidence"] = dict(team_uid="other")
        if exclusion == "independent":
            tick["pov_nameplate"] = dict(player_uid=uid)
            tick["detections"].append(
                dict(
                    detection_id=f"marker-{tick['video_ms']}",
                    center_plot=[0, 0],
                    named_pov_evidence=dict(player_uid=uid),
                )
            )
    assert not rule.proposals(raw, route, source)


@pytest.mark.parametrize(
    "rule,fixture,uid",
    [
        *((rule, fixture, uid) for rule, fixture, uid, _ in CASES),
        (opening_contacts, partial(scene, prior=True), "v"),
        (weak_observation, partial(capture, escort=True), "q"),
        (overlap_ownership, contact, "peer"),
    ],
)
@pytest.mark.parametrize("field", ["visual_relocations", "possible_visual_relocations"])
def test_relocation_interval_overlaps_evidence(rule, fixture, uid, field):
    raw, route, source = fixture()
    assert rule.proposals(raw, route, source)
    end = route["frames"][-1]["video_ms"]
    raw[field] = [dict(player_uid=uid, previous_video_ms=100, video_ms=end + 100)]
    assert not rule.proposals(raw, route, source)
    raw[field][0]["previous_video_ms"] = end + 50
    assert rule.proposals(raw, route, source)
