from copy import deepcopy
import json
import sys
import unittest

import pytest

from src.vod_enrichment.trajectory_v2 import main, recover, withhold_expired_observer_priors


def clip(detections):
    frames = []
    observations = []
    for i, items in enumerate(detections):
        t = 100 * i
        frames.append(
            dict(
                round_uid="r1",
                video_ms=t,
                view_valid=True,
                players=[
                    dict(
                        player_uid=uid,
                        life_state="unknown",
                        position=[99, 99],
                        position_source="prior_only",
                    )
                    for uid in ("a", "b")
                ],
            )
        )
        observations.append(
            dict(
                round_uid="r1",
                video_ms=t,
                view_valid=True,
                detections=[
                    dict(
                        detection_id=f"{i}-{j}",
                        center_plot=[x, 20],
                        identity_scores=scores,
                    )
                    for j, (x, scores) in enumerate(items)
                ],
            )
        )
    return dict(
        frames=frames,
        observations=observations,
        coordinate_space="plot_percent",
        roster=[{"player_uid": "a"}, {"player_uid": "b"}],
    )


@pytest.mark.parametrize("source", ["frames", "observations"])
@pytest.mark.parametrize("flag", [
    {"cut": True, "validity": {"cut": False}},
    {"broadcast_replay": True},
    {"validity": {"cut": True}},
    {"validity": {"registration_valid": False}},
    {"validity": {"layout_valid": False}},
    {"validity": {"clock_span_kind": "unresolved"}},
])
def test_rejected_batches_never_supply_or_reserve_an_observation(source, flag):
    raw = clip([[(10, {"a": 1})]])
    raw[source][0].update(flag)
    assert recover(raw)["frames"][0]["players"][0]["position"] is None
    raw = clip([[(10, {"a": 1})], [(40, {"a": 1})]])
    raw[source][0].update(flag)
    raw["observations"][0]["detections"][0]["detection_id"] = "1-0"
    assert recover(raw)["frames"][1]["players"][0]["position"] == [40, 20]


def test_raw_export_expires_only_single_anchor_after_five_seconds(tmp_path, monkeypatch):
    detections = [[] for _ in range(103)]
    detections[0] = [(40, {"b": 1})]
    detections[51] = [(10, {"a": 1})]
    detections[-1] = [(42, {"b": 1})]
    raw = clip(detections)
    # Discarded batches can reuse IDs and must not reset the age of a live hold.
    raw["observations"][100].update(cut=True, detections=[{"detection_id": "51-0"}])
    source, target = tmp_path / "raw.json", tmp_path / "routes.json"
    source.write_text(json.dumps(raw))
    monkeypatch.setattr(sys, "argv", ["trajectory_v2", str(source), str(target)])
    main()
    frames = json.loads(target.read_bytes())["frames"]
    for i in (0, -1):
        player = frames[i]["players"][0]
        assert player["position"] is None and player["method"] == "expired_observer_prior"
        assert player["life_state"] == "unknown" and player["rejected_prior_id"] == "51-0"
        assert "uncertainty" not in player and "conditional_alive" not in player
        assert "support_ids" not in player and player["break_before"]
    assert frames[1]["players"][0]["break_before"]
    for i in (1, -2):
        assert frames[i]["players"][0]["method"] == "v2_last_or_next_location"
        assert frames[i]["players"][0]["conditional_alive"]
    assert frames[51]["players"][0]["position_source"] == "observed"
    assert frames[51]["players"][1]["method"] == "v2_bracket"


def test_ignored_frames_cannot_overwrite_a_prior_anchor_time():
    detections = [[] for _ in range(104)]
    detections[51] = [(10, {"a": 1})]
    raw = clip(detections)
    raw["frames"][102]["validity"] = {"broadcast_replay": True}
    for player in raw["frames"][103]["players"]:
        player["life_state"] = "dead"
    for observation in raw["observations"][102:]:
        observation["detections"] = [{"detection_id": "51-0"}]
    routes = recover(raw)
    assert withhold_expired_observer_priors(routes, raw) == 1
    assert routes["frames"][0]["players"][0]["method"] == "expired_observer_prior"
    assert routes["frames"][1]["players"][0]["position"] == [10, 20]
    assert routes["frames"][101]["players"][0]["position"] == [10, 20]


class RouteRecoveryV2Test(unittest.TestCase):
    def test_future_observation_identifies_anonymous_segment(self):
        raw = clip([[(10, {})], [(10.5, {})], [(11, {"a": 1})]])
        original = deepcopy(raw)
        out = recover(raw)["frames"]
        self.assertEqual(raw, original)
        self.assertEqual(
            [f["players"][0]["position_source"] for f in out],
            ["tracked", "tracked", "observed"],
        )
        self.assertTrue(all(f["players"][1]["position"] is None for f in out))

    def test_tied_owners_do_not_get_confident_or_duplicate_detections(self):
        f = recover(clip([[(10, {"a": 0.5, "b": 0.5})]]))["frames"][0]
        placed = [p for p in f["players"] if p["position"] is not None]
        self.assertEqual(len(placed), 1)
        self.assertEqual(placed[0]["identity_status"], "ambiguous")
        self.assertEqual(set(placed[0]["identity_candidates"]), {"a", "b"})

    def test_shared_group_survives_overlap_and_separation(self):
        raw = clip(
            [
                [(10, {"a": 1}), (12, {"b": 1})],
                [(11, {})],
                [(12, {"a": 1}), (10, {"b": 1})],
            ]
        )
        raw["observations"][1]["detections"][0]["shared_uids"] = ["a", "b"]
        f = recover(raw)["frames"]
        self.assertEqual(
            [p["position_source"] for p in f[1]["players"]], ["group_shared"] * 2
        )
        self.assertEqual([p["position"][0] for p in f[2]["players"]], [12, 10])

    def test_shared_capacity_can_be_derived_before_identity_assignment(self):
        raw = clip(
            [
                [(10, {"a": 1}), (12, {"b": 1})],
                [(11, {})],
                [(12, {"a": 1}), (10, {"b": 1})],
            ]
        )
        middle = recover(raw)["frames"][1]["players"]
        for p in middle:
            self.assertEqual(p["position_source"], "group_shared")
            self.assertEqual(p["identity_candidates"], ["a", "b"])
            self.assertIn("0-0", p["identity_support_ids"])
            self.assertIn("2-1", p["identity_support_ids"])

    def test_replay_and_respawn_are_evidence_boundaries(self):
        raw = clip([[(10, {"a": 1})], [], [], []])
        raw["frames"][1]["validity"] = {"broadcast_replay": True}
        raw["frames"][3]["players"][0]["life_segment_id"] = "revived"
        frames = recover(raw)["frames"]
        self.assertEqual(
            [f["players"][0]["position"] for f in frames], [[10, 20], None, None, None]
        )

    def test_alive_evidence_before_a_death_is_not_discarded(self):
        raw = clip([[(10, {"a": 1})], [(10, {})]])
        raw["frames"][1]["players"][0]["life_state"] = "dead"
        frames = recover(raw)["frames"]
        self.assertEqual(frames[0]["players"][0]["position"], [10, 20])
        self.assertIsNone(frames[1]["players"][0]["position"])

    def test_native_jitter_between_two_detector_ticks_remains_continuous(self):
        raw = clip([[(10, {"a": 1})], [], [], [], [(12.8, {"a": 1})]])
        for i, (frame, observation) in enumerate(zip(raw["frames"], raw["observations"])):
            frame["video_ms"] = observation["video_ms"] = i * 1000 / 60
        states = [frame["players"][0] for frame in recover(raw)["frames"]]
        for i, state in enumerate(states):
            self.assertAlmostEqual(state["position"][0], 10 + 0.7 * i)
        self.assertEqual(states[2]["position_source"], "interpolated")

    def test_saved_uncertain_transition_keeps_only_its_players_unseen_interval_empty(self):
        raw = clip([[(10, {"a": 1}), (50, {"b": 1})], [], [], [], [], [],
                    [(15, {"a": 1}), (53, {"b": 1})]])
        before = recover(raw)["frames"]
        raw["asset_id"] = "asset"
        raw["possible_visual_relocations"] = [dict(
            kind="possible_visual_relocation", verified=False, player_uid="a",
            evidence_id="native-window", asset_id="asset", round_uid="r1",
            previous_video_ms=100, video_ms=500,
        )]
        states = [f["players"][0] for f in recover(raw, bridge_dropouts=True)["frames"]]
        self.assertEqual([p["position"] for p in states],
                         [[10, 20], [10, 20], None, None, None, [15, 20], [15, 20]])
        self.assertTrue(states[5]["break_before"])
        self.assertEqual(states[5]["boundary_reason"], "native_teleport_timing_unconfirmed")
        self.assertFalse(any(p.get("verified_displacement") for p in states))
        new = recover(raw)["frames"]
        self.assertEqual([f["players"][1] for f in before], [f["players"][1] for f in new])
        raw["possible_visual_relocations"][0]["round_uid"] = "different-round"
        with self.assertRaisesRegex(ValueError, "misaligned native relocation"):
            recover(raw)

    def test_saved_verified_switch_with_two_witnesses_keeps_transit_empty(self):
        raw = clip([[(10, {"a": 1})], [], [], [], [(16, {"a": 1})]])
        raw["asset_id"] = "asset"
        raw["visual_relocations"] = [dict(
            kind="visual_relocation", verified=True, player_uid="a", evidence_id="pixels",
            asset_id="asset", round_uid="r1", previous_video_ms=0, video_ms=300,
        )]
        states = [f["players"][0] for f in recover(raw, bridge_dropouts=True)["frames"]]
        self.assertEqual([p["position"] for p in states], [[10, 20], None, None, [16, 20], [16, 20]])
        self.assertTrue(states[3]["break_before"])
        self.assertEqual(states[3]["verified_displacement"]["evidence_id"], "pixels")

    def test_no_straight_interpolation_through_unreachable_artwork(self):
        class Wall:
            def distance_at(self, point):
                return 2 if 10.4 < point[0] < 11.6 else 0

            def bridge(self, *args):
                return None

        raw = clip([[(10, {"a": 1})], [], [(12, {"a": 1})]])
        state = recover(raw, Wall())["frames"][1]["players"][0]
        self.assertEqual(state["position_source"], "prior_only")
        self.assertEqual(state["position"], [10, 20])

    def test_cut_life_and_missing_evidence(self):
        raw = clip([[(10, {"a": 1})], [], [], [], []])
        raw["frames"][2]["validity"] = {"cut": True}
        self.assertEqual(
            [f["players"][0]["position_source"] for f in recover(raw)["frames"]],
            ["observed", "prior_only", None, None, None],
        )
        raw["frames"][2]["validity"] = {}
        raw["frames"][2]["players"][0]["life_state"] = "dead"
        self.assertEqual(
            [f["players"][0]["position_source"] for f in recover(raw)["frames"]],
            ["observed", "prior_only", None, None, None],
        )

    def test_raw_binding_requires_same_frame_observation_id(self):
        raw = clip([[(10, {})], [], [(12, {})]])
        for i in (0, 2):
            raw["frames"][i]["players"][0].update(
                position=[10 + i, 20],
                position_source="observed",
                identity_status="assigned",
                observation_ids=[f"{i}-0"],
            )
        self.assertIsNone(recover(raw)["frames"][1]["players"][0]["position"])
        for i in (0, 2):
            raw["observations"][i]["detections"][0].pop("identity_scores")
        frames = recover(raw)["frames"]
        self.assertEqual(frames[1]["players"][0]["position"], [11, 20])
        self.assertEqual(frames[1]["players"][0]["observation_ids"], [])
        self.assertEqual(frames[1]["players"][0]["support_ids"], ["0-0", "2-0"])
        raw["observations"][2]["detections"][0]["detection_id"] = "0-0"
        with self.assertRaises(ValueError):
            recover(raw)
