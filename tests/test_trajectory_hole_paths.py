"""Native-pixel and ownership controls for map-symbol repairs."""

from copy import deepcopy
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.vod_enrichment import trajectory_branch_paths as branch
from src.vod_enrichment.trajectory_hole_paths import hole_repairs
from src.vod_enrichment.trajectory_map_holes import _centers, map_hole_windows
from src.vod_enrichment.trajectory_observer_index import ObserverIndex


class Surface:
    scale = 4

    def __init__(self):
        y, x = np.ogrid[:400, :400]
        self.distance = np.maximum(0, (10 - np.hypot(x - 300, y - 120)) / 4)

    def distance_at(self, xy):
        return self.distance[round(xy[1] * 4), round(xy[0] * 4)]


def fixture():
    roster = [
        dict(player_uid=u, team_uid="A", agent=agent)
        for u, agent in (("target", "sage"), ("front", "neon"))
    ]
    source = dict(
        roster=roster,
        media_sha256="test",
        avatar_diameter_px=18,
        map_id="arena",
        registration=dict(
            rect=[0, 0, 400, 400], homography=np.diag([0.25, 0.25, 1]).tolist()
        ),
    )
    raw = dict(
        roster=roster,
        map_uid="arena",
        avatar_diameter_px=18,
        coordinate_space="plot_percent",
        asset_id="clip",
        provenance=dict(media_sha256="test"),
        frames=[],
        observations=[],
    )
    route = dict(
        roster=roster,
        map_uid="arena",
        asset_id="clip",
        provenance=dict(upstream=raw["provenance"]),
        frames=[],
    )
    rng = np.random.default_rng(72)
    imgs = {}
    back = rng.integers(0, 220, (17, 17, 3), dtype=np.uint8)
    front = rng.integers(0, 220, (17, 17, 3), dtype=np.uint8)
    for i in range(131):
        t = i * 100
        stamp = dict(
            video_ms=t, view_valid=True, valid=True, validity={}, round_uid="arena-r001"
        )
        live = dict(life_state="alive", life_segment_id=1)
        raw["frames"].append(
            dict(stamp, players=[dict(live, player_uid=u) for u in ("target", "front")])
        )
        dets = []

        def state(u, x, y, oid):
            xy = [(x + 0.5) / 4, (y + 0.5) / 4]
            dets.append(
                dict(
                    detection_id=oid,
                    center_plot=xy,
                    detector_score=0.95,
                    visual_team_uid="A",
                    visual_identity_scores={u: 0.96},
                )
            )
            return dict(
                live,
                player_uid=u,
                position=xy,
                observation_ids=[oid],
                position_source="observed",
                identity_status="assigned",
                method="v2_track_assignment",
            )

        mark = state("target", 300, 120, f"site{i}")
        peer = state("front", 200, 180, f"front{i}")
        if 50 <= i <= 80:
            p = mark
            x = 211
        elif i in (49, 81):
            p = dict(live, player_uid="target", position=None, observation_ids=[])
            x = 120
        else:
            p = state("target", 120, 180, f"free{i}")
            x = 120
        if 10 <= i <= 120:
            image = np.zeros((400, 400, 3), dtype=np.uint8)
            image[172:189, x - 8 : x + 9] = back
            image[172:189, 192:209] = front
            imgs[t] = (t, image)
        route["frames"].append(dict(stamp, players=[p, peer]))
        raw["observations"].append(dict(stamp, detections=dets, cut=False))
    return ObserverIndex(raw, route, source), route, Surface(), imgs


class HolePath(TestCase):
    def setUp(self):
        self.scene, self.routes, self.surface, self.images = fixture()

    def proposals(self):
        def read(_, times, rect, scale):
            return {t: self.images[t] for t in times}

        return hole_repairs(
            self.scene, self.routes, self.surface, branch._REFERENCES, read=read
        )

    def windows(self):
        return list(map_hole_windows(self.scene, self.surface, 4.5, branch._REFERENCES))

    def test_pixels_repair_one_assignment_only(self):
        before = deepcopy(self.routes)
        self.assertEqual(len(self.windows()), 1)
        plans, counts = self.proposals()
        self.assertEqual(len(plans), 1, counts)
        self.assertEqual(before, self.routes)
        receipt = branch._arbitrate(self.scene, plans, surface=self.surface)
        self.assertEqual(receipt["applied_cells"], 31)
        for i, (old, new) in enumerate(zip(before["frames"], self.routes["frames"])):
            if not 50 <= i <= 80:
                self.assertEqual(old, new)
                continue
            point, peer = new["players"]
            self.assertEqual(peer, old["players"][1])
            self.assertLess(abs(point["position"][0] - 52.875), 0.5)
            self.assertEqual(point["identity_status"], "ambiguous")
            self.assertEqual(point["position_source"], "interpolated")
            self.assertEqual(point["observation_ids"], [])
            self.assertEqual(point["rejected_observation_ids"], [f"site{i}"])
            self.assertIn(f"front{i}", point["support_ids"])
            self.assertEqual(point["life_segment_id"], 1)

    def test_no_portrait_no_inference(self):
        for t, (_, im) in self.images.items():
            if 5000 <= t <= 8000:
                im[:, 209:] = 0
        self.assertFalse(self.proposals()[0])

    def test_visible_original_overrides_recurring_site(self):
        self.images[6000][1][112:129, 292:309] = self.images[4000][1][172:189, 112:129]
        self.assertFalse(self.proposals()[0])

    def test_named_observer_wins(self):
        self.scene.obs[5500]["detections"].append(
            dict(named_pov_evidence=dict(player_uid="target"))
        )
        self.assertFalse(self.proposals()[0])

    def test_wrong_pts_disables_repair(self):
        self.images[6100] = (6102, self.images[6100][1])
        self.assertFalse(self.proposals()[0])

    def test_unrelated_live_portrait(self):
        self.scene.obs[6300]["detections"].append(self.scene.dets["free3"][1])
        self.assertFalse(self.proposals()[0])

    def test_off_grid_and_border_components(self):
        surface = self.surface
        self.assertEqual(len(list(_centers(surface, 4.5))), 1)
        surface.distance[120, :301] = 2
        self.assertFalse(list(_centers(surface, 4.5)))

    def test_recurrence_without_contradiction(self):
        for i, t in enumerate(self.scene.times):
            if not 50 <= i <= 80:
                self.scene.player(t, "target")["position_source"] = "prior_only"
        self.assertFalse(self.windows())

    def test_true_target_on_opposite_team_has_same_portrait(self):
        self.scene.roster["enemy"] = dict(agent="Sage", team_uid="B")
        self.assertFalse(self.proposals()[0])

    def test_no_own_team_decoys(self):
        self.scene.roster["front"]["agent"] = "yoru"
        self.assertFalse(self.proposals()[0])

    def test_source_pov_veto(self):
        self.scene.src["minimap_team_uid"] = "A"
        self.assertFalse(self.proposals()[0])

    def test_boundaries_and_protected_frames(self):
        p = self.scene.player(6000, "target")
        for change in (
            dict(life_state="dead"),
            dict(life_state="unknown"),
            dict(life_segment_id=2),
            dict(break_before=True),
            dict(verified_displacement=True),
            dict(provenance=dict(human_confirmed=True)),
        ):
            with self.subTest(change=change), patch.dict(p, change):
                self.assertFalse(self.windows())
        self.scene.tm[6000]["cut"] = True
        self.assertFalse(self.windows())

    def test_changing_foreground_cannot_be_bridged(self):
        self.scene.player(6000, "front")["life_segment_id"] = 2
        self.assertFalse(self.proposals()[0])

    def test_synthetic_root_needs_exact_owner_and_time(self):
        scene = self.scene
        old = scene.player(6000, "target")
        oid = "portrait:6000.000000:target"
        scene.owners.pop("site60")
        scene.owners[oid] = ["target"]
        old.update(method="native_portrait_evidence", observation_ids=[oid])
        plans, _ = self.proposals()
        self.assertEqual(len(plans), 1)
        plan = plans[0]
        self.assertIn(oid, plan["rejected_roots"])
        self.assertTrue(branch._revision(scene, plan))
        with patch.dict(old, method="v2_track_assignment"):
            self.assertIsNone(branch._revision(scene, plan))
        with patch.dict(scene.owners, {oid: ["target", "front"]}):
            self.assertIsNone(branch._revision(scene, plan))
        scene.player(9100, "front")["support_ids"] = [oid]
        self.assertIsNone(branch._revision(scene, plan))

    def test_adjacent_plans_cannot_combine_into_jump(self):
        scene = Obj(
            times=[0, 100],
            frames=[dict(players=[{}]), dict(players=[{}])],
            slots={"p": 0},
        )
        rows = [{0: dict(position=[10, 10])}, {1: dict(position=[19, 10])}]
        with patch.object(branch, "_revision", side_effect=rows):
            receipt = branch._arbitrate(scene, [dict(uid="p"), dict(uid="p")])
        self.assertEqual(receipt["applied_cells"], 0)
        self.assertTrue(all(not f["players"][0] for f in scene.frames))
