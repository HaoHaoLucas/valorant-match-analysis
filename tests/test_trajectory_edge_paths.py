"""Whole-window, native-clock checks for observer edge repairs."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
import numpy as np

from src.vod_enrichment.trajectory_branch_paths import _arbitrate, _REFERENCES
from src.vod_enrichment.trajectory_edge_paths import edge_repairs
from src.vod_enrichment.trajectory_observer_index import ObserverIndex


def _box(oid, x=20, uid="p"):
    return dict(
        detection_id=oid,
        center_plot=[x, 30],
        center_px=[4 * x + 0.5, 120.5],
        visual_team_uid="A",
        detector_score=0.95,
        visual_identity_scores={uid: 0.96},
    )


def _fixture():
    roster = [
        dict(player_uid=u, team_uid="A", agent=a)
        for u, a in [("p", "sova"), ("q", "omen")]
    ]
    source = dict(
        map_id="arena",
        roster=roster,
        media_sha256="clip",
        avatar_diameter_px=18,
        registration=dict(rect=[0, 0, 400, 400], homography=np.eye(3).tolist()),
    )
    raw = dict(
        roster=roster,
        map_uid="arena",
        asset_id="clip",
        coordinate_space="plot_percent",
        frames=[],
        observations=[],
        avatar_diameter_px=18,
        provenance=dict(media_sha256="clip"),
    )
    routes = dict(
        roster=roster,
        map_uid="arena",
        asset_id="clip",
        frames=[],
        provenance=dict(upstream=raw["provenance"]),
    )
    for i in range(14):
        base = dict(
            video_ms=i * 100, round_uid="arena-r001", view_valid=True, validity={}
        )
        live = [
            dict(player_uid=u, life_state="alive", life_segment_id="life")
            for u in ("p", "q")
        ]
        raw["frames"].append(dict(base, players=live))
        dets = [_box(f"p{i}"), _box(f"q{i}", 70, "q")]
        p, q = [
            dict(
                life,
                position=d["center_plot"],
                observation_ids=[d["detection_id"]],
                position_source="observed",
                identity_status="assigned",
                method="v2_track_assignment",
            )
            for life, d in zip(live, dets, strict=True)
        ]
        if i in (3, 4):
            dets.append(_box(f"edge{i}", 45))
            p.update(
                position=[45, 30],
                observation_ids=[f"edge{i}"],
                break_before=i == 3,
                identity_support_ids=["edge3", "edge4"],
            )
        elif 5 <= i <= 10:
            p.update(
                position=[45, 30],
                observation_ids=[],
                support_ids=["edge4", "p11"],
                identity_status="ambiguous",
                method="v2_registered_edge_approach",
                position_source="interpolated",
                uncertainty={"radius_percent": 11},
            )
        routes["frames"].append(dict(base, players=[p, q]))
        raw["observations"].append(
            dict(
                base, segment_id=1, cut=False, roi_px=[0, 0, 400, 400], detections=dets
            )
        )
    return raw, routes, source


class LocalEdgeTests(unittest.TestCase):
    def setUp(self):
        self.raw, self.routes, self.src = _fixture()
        self.surface = SimpleNamespace(
            distance_at=lambda p: 1.5 if 42 <= p[0] <= 47 else 0.0
        )
        self.flaw = None
        self.frames = self.routes["frames"]
        self.obs = self.raw["observations"]

    def read(self, media, times, rect, scale):
        rng = np.random.default_rng(30)
        face, mark = rng.integers(0, 255, (2, 21, 21, 3), np.uint8)
        out = {}
        for t in times:
            img = np.zeros((400, 400, 3), np.uint8)
            img[110:131, 70:91] = (
                mark if self.flaw == "interior" and 300 <= t <= 1000 else face
            )
            img[110:131, 170:191] = face if self.flaw == "real" else mark
            out[t] = (t + int(self.flaw == "offset"), img)
        return {} if self.flaw == "missing" else out

    def apply(self):
        scene = ObserverIndex(self.raw, self.routes, self.src)
        plans, _ = edge_repairs(
            scene, self.routes, self.surface, _REFERENCES, read=self.read
        )
        return _arbitrate(scene, plans, surface=self.surface)

    def closed(self):
        old = deepcopy(self.routes)
        self.assertEqual(self.apply()["applied_cells"], 0)
        self.assertEqual(self.routes, old)

    def test_only_dependent_cells_move_and_keep_provenance(self):
        raw, old = deepcopy((self.raw, self.frames))
        self.assertEqual(self.apply()["applied_cells"], 8)
        self.assertEqual(self.raw, raw)
        for i, frame in enumerate(self.frames):
            p, q = frame["players"]
            self.assertEqual(q, old[i]["players"][1])
            if not 3 <= i <= 10:
                self.assertEqual(frame, old[i])
                continue
            self.assertEqual(p["life_state"], "alive")
            self.assertEqual(p["position"], [20, 30])
            self.assertFalse(p["observation_ids"])
            self.assertEqual(p["identity_status"], "ambiguous")
            self.assertIn(f"p{i}", p["support_ids"])
            self.assertFalse({"edge3", "edge4"}.intersection(p["support_ids"]))
            if i > 4:
                self.assertGreaterEqual(p["uncertainty"]["radius_percent"], 11)
        self.assertEqual(
            self.frames[3]["players"][0]["rejected_observation_ids"], ["edge3"]
        )
        self.assertTrue(self.frames[3]["players"][0]["break_before"])
        self.closed()

    def test_native_images_are_required_on_both_paths(self):
        for self.flaw in ("offset", "real", "missing", "interior"):
            with self.subTest(self.flaw):
                self.closed()

    def test_weak_or_protected_flank(self):
        for i in (1, 2):
            self.obs[i]["detections"][0]["visual_identity_scores"] = {"p": 0.44}
        self.closed()

    def test_real_nearby_portrait(self):
        self.obs[5]["detections"].append(_box("confirmed", 46))
        self.closed()

    def test_no_dangling_teammate_or_real_measurement(self):
        self.frames[4]["players"][1]["support_ids"] = ["edge3"]
        self.closed()
        del self.frames[4]["players"][1]["support_ids"]
        self.frames[6]["players"][0].update(
            method="v2_track_assignment", observation_ids=["p6"]
        )
        self.closed()

    def test_cut_replay_life_human_and_relocation_veto(self):
        for target, field, value in (
            (self.raw["frames"][3], "cut", True),
            (self.obs[8], "cut", True),
            (self.frames[5]["validity"], "broadcast_replay", True),
            (self.frames[6]["players"][0], "provenance", {"human_confirmed": True}),
            (self.raw["frames"][7]["players"][0], "verified_life_return", True),
            (self.frames[1]["players"][0], "life_state", "unknown"),
            (self.frames[5]["players"][0], "life_segment_id", "after"),
            (self.frames[7]["players"][0], "verified_displacement", True),
            (self.frames[5]["players"][0], "break_before", True),
        ):
            with self.subTest(field):
                old = deepcopy(target)
                target[field] = value
                self.closed()
                target.clear()
                target.update(old)

    def test_ineligible_or_wrong_team_paths(self):
        for fields in (
            dict(suppressed_uids=["p"]),
            dict(visual_team_uid="B"),
            dict(shared_uids=["p", "q"]),
            dict(visual_identity_scores={"q": 0.99}),
        ):
            with self.subTest(fields):
                for i in range(3, 11):
                    self.obs[i]["detections"][0] = dict(_box(f"p{i}"), **fields)
                self.closed()

    def test_hud_carrier_or_decoys(self):
        self.raw["spike_carrier_samples"] = {"400": {"player_uid": "p"}}
        self.closed()
        self.raw.pop("spike_carrier_samples")
        self.src["roster"][1]["agent"] = "yoru"
        self.closed()

    def test_capture_must_match(self):
        self.src["minimap_team_uid"] = "A"
        self.closed()
        self.src.pop("minimap_team_uid")
        self.src["media_sha256"] = "other"
        self.closed()


def _reacquisition():
    raw, routes, src = _fixture()
    src["registration"]["rect"] = [18, 18, 400, 400]
    src["roster"].append(dict(player_uid="w", team_uid="A", agent="fade"))
    for frames in (raw["frames"], raw["observations"], routes["frames"]):
        frames.clear()
    badges = raw["spike_carrier_samples"] = {}
    for i in range(19):
        t = i * 100
        row = dict(video_ms=t, round_uid="arena-r001", view_valid=True, validity={})
        live = [
            dict(player_uid=u, life_state="alive", life_segment_id="L")
            for u in ("p", "q", "w")
        ]
        raw["frames"].append(dict(row, players=live))
        players = []
        dets = []
        for state, uid, x in zip(live, "pqw", (25, 25, 26), strict=True):
            d = _box(f"{uid}{i}", x, uid)
            p = dict(
                state,
                method="v2_track_assignment",
                position=d["center_plot"],
                observation_ids=[d["detection_id"]],
                identity_status="assigned",
                position_source="observed",
            )
            if uid == "p" and i < 16:
                p.update(
                    position=[80, 30],
                    method="v2_last_or_next_location",
                    position_source="extrapolated",
                    observation_ids=[],
                    support_ids=["bad8", "bad9"],
                )
                if i == 0:
                    p.update(
                        method="expired_observer_prior", position=None, support_ids=[]
                    )
                if i in (8, 9):
                    d = _box(f"bad{i}", 80)
                    d.update(
                        visual_team_uid=None,
                        detector_score=0.39,
                        visual_identity_scores={"p": 0.56},
                    )
                    dets.append(d)
                    p.update(
                        method="v2_track_assignment",
                        observation_ids=[f"bad{i}"],
                        position_source="tracked",
                    )
            else:
                dets.append(d)
                if uid == "p" and i == 16:
                    p.update(
                        break_before=True,
                        boundary_reason="unsupported_prior_reacquisition",
                    )
            players.append(p)
        routes["frames"].append(dict(row, players=players))
        raw["observations"].append(
            dict(
                row, segment_id=1, cut=False, roi_px=[18, 18, 400, 400], detections=dets
            )
        )
        if 1 <= i <= 15:
            center = [i * 18, 83] if i <= 4 else [25, 30]
            badges[t] = dict(
                player_uid="q",
                video_ms=t,
                center=center,
                radius_percent=4,
                method="named_hud_and_minimap_spike",
                hud_badge_score=0.85,
                evidence_ids=[f"badge{i}"],
            )
    return raw, routes, src


class OneSidedEdgeTests(unittest.TestCase):
    def setUp(self):
        self.raw, self.routes, self.src = _reacquisition()
        self.badges = self.raw["spike_carrier_samples"]
        self.surface = SimpleNamespace(
            distance_at=lambda xy: 12.0 if max(xy) > 75 else 0.0
        )
        self.duplicate = False

    def read(self, media, times, rect, scale):
        self.assertEqual(rect, [0, 0, 436, 436])
        rng = np.random.default_rng(72)
        face, texture = rng.integers(0, 255, (2, 21, 21, 3), np.uint8)
        img = np.zeros((436, 436, 3), np.uint8)
        img[128:149, 108:129] = face
        img[128:149, 328:349] = face if self.duplicate else texture
        return {t: (t, img) for t in times}

    def apply(self):
        scene = ObserverIndex(self.raw, self.routes, self.src)
        plans, _ = edge_repairs(
            scene, self.routes, self.surface, _REFERENCES, read=self.read
        )
        return _arbitrate(scene, plans, surface=self.surface)

    def closed(self):
        snapshot = deepcopy(self.routes)
        self.assertEqual(self.apply()["applied_cells"], 0)
        self.assertEqual(snapshot, self.routes)

    def test_only_backfill_the_isolated_component(self):
        prev = deepcopy(self.routes["frames"])
        badges = deepcopy(self.badges)
        result = self.apply()
        self.assertEqual(result["applied_cells"], 15)
        rec = result["windows"][0]
        self.assertEqual(rec["carrier_readings"], 11)
        self.assertEqual(rec["detached_badges"], [100, 200, 300, 400])
        self.assertEqual(self.badges, badges)
        for i, frame in enumerate(self.routes["frames"]):
            self.assertEqual(frame["players"][1:], prev[i]["players"][1:])
            if not 1 <= i <= 15:
                self.assertEqual(frame, prev[i])
                continue
            p = frame["players"][0]
            self.assertFalse(p["observation_ids"])
            self.assertEqual(p["position_source"], "extrapolated")
            self.assertEqual(p["identity_status"], "ambiguous")
            self.assertLessEqual(p["position"][0], 26)

    def test_realistic_motion_cannot_be_set_aside(self):
        for i in range(1, 5):
            self.badges[100 * i]["center"] = [i + 20, 83]
        self.closed()

    def test_inconsistent_carrier_reused_reading_or_distinct_possible_path(self):
        for field, value in (
            ("player_uid", "w"),
            ("player_uid", "p"),
            ("evidence_ids", ["badge5"]),
            ("center", [15, 20]),
            ("hud_badge_score", 0.4),
        ):
            with self.subTest(field, value=value):
                old = self.badges[600][field]
                self.badges[600][field] = value
                self.closed()
                self.badges[600][field] = old

    def test_no_group_without_independent_named_or_visual_support(self):
        self.duplicate = True
        self.closed()
        self.duplicate = False
        self.badges.clear()
        self.closed()

    def test_no_other_live_portrait_cut_or_weak_terminal(self):
        self.raw["observations"][6]["detections"].append(_box("other", 41))
        self.closed()
        self.raw["observations"][6]["detections"].pop()
        self.raw["frames"][12]["cut"] = True
        self.closed()
        self.raw["frames"][12]["cut"] = False
        for i in (16, 17, 18):
            self.raw["observations"][i]["detections"][0]["visual_identity_scores"] = {
                "p": 0.2
            }
        self.closed()
