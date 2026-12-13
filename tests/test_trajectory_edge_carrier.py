"""Small synthetic veto checks. No videos, labels or game-specific names."""

from types import SimpleNamespace as Obj
from unittest import TestCase, main
from unittest.mock import patch
from collections import Counter
from src.vod_enrichment import trajectory_edge_carrier as model


import numpy as np

from src.vod_enrichment.trajectory_observer_index import ObserverIndex
from src.vod_enrichment.trajectory_branch_paths import _REFERENCES, _arbitrate
from src.vod_enrichment.trajectory_edge_paths import edge_repairs


def hit(t, x=10.0, y=10.0, peer="carrier", middle=False):
    return dict(
        t=t,
        pos=[x, y],
        peer=peer,
        hard=not middle,
        middle=middle,
        near=True,
        core=12,
        fit=0.87,
        anchor="free" if middle else None,
    )


def bursts():
    return (
        [hit(80 * i) for i in range(6)]
        + [hit(1300, middle=True)]
        + [hit(2200 + 80 * i) for i in range(6)]
    )


class TestEvidence(TestCase):
    def setUp(self):
        self.q = Obj(start=0, end=2600, D=4)
        self.rows = bursts()

    def match(self):
        return model.brackets(self.q, self.rows, "carrier")

    def test_two_bursts_and_independent_middle(self):
        self.assertEqual(self.match(), self.rows)

    def test_no_middle(self):
        self.rows.pop(6)
        self.assertIsNone(self.match())

    def test_fragmented_tail(self):
        self.rows.pop(-3)
        self.rows.pop(-3)
        self.assertIsNone(self.match())

    def test_duplicate_ambiguity(self):
        self.rows.insert(1, hit(0, x=17.0))
        self.assertIsNone(self.match())

    def test_other_carrier(self):
        self.rows[6]["peer"] = "other"
        self.assertIsNone(self.match())

    def test_tiny_core_only(self):
        for h in self.rows[-6:]:
            h["core"] = 6
        self.assertIsNone(self.match())

    def test_impossible_jump(self):
        self.rows[6]["pos"] = [85, 85]
        self.assertIsNone(self.match())

    def test_no_free_center(self):
        for h in self.rows[:6]:
            h["near"] = False
        self.assertIsNone(self.match())

    def test_extrapolation_limit(self):
        self.q.end += 151
        self.assertIsNone(self.match())

    def test_stationary_offset_moves_with_peer(self):
        pos = {0: [7, 9], 500: [9, 10], 1000: [7, 9]}
        s = Obj(player=lambda t, uid: {"position": pos[t]})
        v = model.interpolate(s, "carrier", [hit(0), hit(1000)], 500)
        self.assertEqual(v, [12, 11])
        self.assertNotEqual(v, pos[500])


class TestPlan(TestCase):
    def setUp(self):
        self.site = {
            "uid": "target",
            "carrier": "carrier",
            "root": "old",
            "track": [(0, "other")],
            "badges": [0],
        }
        self.out = Counter()
        self.ticks = list(range(0, 2601, 50))
        self.q = Obj(
            start=0,
            end=2600,
            D=4,
            ticks=self.ticks,
            team="same",
            bank={"target": (None, None, ["reference"])},
            at=lambda t: [h for h in bursts() if h["t"] == t],
            core_at=lambda t, xy: (20, 0.8, 34, 27),
            original=lambda root: dict(rim=[0, 0], fit=0.04, mae=82),
        )
        self.q.ticks = sorted(set(self.ticks + [h["t"] for h in bursts()]))
        self.s = Obj(
            index={t: i for i, t in enumerate(self.ticks)},
            times=self.ticks,
            dets={"old": (0, {"center_plot": [71, 92]})},
            player=lambda t, u: {"position": [9, 9]},
            obs={t: {"detections": []} for t in self.q.ticks},
        )
        self.sf = Obj(distance_at=lambda xy: 0.0)

    def propose(self):
        with (
            patch.object(model, "Search", return_value=self.q),
            patch.object(model, "_allowed", return_value=True),
        ):
            return model.propose(self.s, self.site, self.sf, self.out)

    def test_no_reassignment(self):
        p = self.propose()
        self.assertEqual(p["rejected_roots"], ["old"])
        self.assertEqual(len(p["points"]), len(self.ticks))
        self.assertTrue(all(ids == ["other", "free"] for t, pos, ids in p["points"]))

    def test_preserve_visible_root(self):
        self.q.original = lambda _: dict(rim=[10, 1], fit=0.10, mae=80)
        self.assertIsNone(self.propose())
        self.assertEqual(self.out["original_not_refuted"], 1)

    def test_insufficient_unused_evidence(self):
        self.q.core_at = lambda *a: (11, 0.98, 70, 20)
        self.assertIsNone(self.propose())
        self.assertEqual(self.out["no_unused_evidence"], 1)

    def test_contradiction(self):
        self.q.core_at = lambda *a: (17, 0.14, 61, 70)
        self.assertIsNone(self.propose())
        self.assertEqual(self.out["visual_contradiction"], 1)

    def test_forbidden_surface(self):
        self.sf.distance_at = lambda xy: 2.0
        self.assertIsNone(self.propose())
        self.assertEqual(self.out["surface_or_motion"], 1)


def _scene():
    """Render two distinct textures. Hide one under the carrier for most ticks."""
    rng = np.random.default_rng(510)
    face, carrier = rng.integers(20, 240, (2, 17, 17, 1), dtype=np.uint8)
    roster = [dict(player_uid=u, team_uid="A", agent=u) for u in ("p", "q")]
    source = dict(
        roster=roster,
        media_sha256="clip",
        avatar_diameter_px=18,
        map_id="arena",
        registration=dict(
            rect=[0, 0, 200, 200], homography=np.diag([0.5, 0.5, 1]).tolist()
        ),
    )
    raw = dict(
        roster=roster,
        avatar_diameter_px=18,
        coordinate_space="plot_percent",
        asset_id="video",
        map_uid="arena",
        provenance=dict(media_sha256="clip"),
        frames=[],
        observations=[],
        spike_carrier_samples={},
    )
    route = dict(
        roster=roster,
        frames=[],
        asset_id="video",
        map_uid="arena",
        provenance=dict(upstream=raw["provenance"]),
    )
    frames = {}
    for i in range(43):
        t = i * 100
        live = dict(life_state="alive", life_segment_id=1)
        stamp = dict(view_valid=True, round_uid="arena-r001", video_ms=t, validity={})
        raw["frames"].append(
            dict(stamp, players=[dict(live, player_uid=u) for u in ("q", "p")])
        )
        dets = []
        image = np.zeros((200, 200, 3), np.uint8)
        frames[t] = (t, image)

        def add(u, x):
            oid = f"{u}{i}"
            center = [(x + 0.5) / 2, 50.25]
            dets.append(
                dict(
                    detection_id=oid,
                    center_plot=center,
                    detector_score=0.95,
                    visual_team_uid="A",
                    visual_identity_scores={u: 0.94},
                )
            )
            return dict(
                live,
                player_uid=u,
                position=center,
                observation_ids=[oid],
                position_source="observed",
                identity_status="assigned",
                method="v2_track_assignment",
            )

        q = add("q", 70)
        if i < 7 or i > 35:
            image[92:109, 102:119] = face
            p = add("p", 110)
        elif i in (7, 35):
            p = dict(live, player_uid="p", position=None, observation_ids=[])
        else:
            if i == 21:
                p = add("p", 160)
                p.update(position_source="tracked", identity_status="ambiguous")
            else:
                p = dict(
                    live,
                    player_uid="p",
                    position=[80.25, 50.25],
                    observation_ids=[],
                    support_ids=["p21"],
                    method="v2_last_or_next_location",
                    position_source="prior_only",
                    break_before=i == 8,
                    identity_status="ambiguous",
                )
            if 9 <= i <= 14 or 28 <= i <= 33 or i == 21:
                image[92:109, 71:88] = face
                add("p", 79)
                dets[-1]["detection_id"] = f"free{i}"
            else:
                # Only the core is visible. Reserve these ticks for verification.
                image[94:107, 73:86] = face[2:-2, 2:-2]
            raw["spike_carrier_samples"][t] = dict(
                player_uid="q",
                video_ms=t,
                center=[32, 52],
                method="named_hud_and_minimap_spike",
                evidence_ids=[f"hud{i}", f"minimap{i}"],
                hud_badge_score=0.95,
                radius_percent=8,
            )
        image[92:109, 62:79] = carrier
        route["frames"].append(dict(stamp, players=[p, q]))
        raw["observations"].append(dict(stamp, detections=dets, cut=False))
    scene = ObserverIndex(raw, route, source)
    surface = Obj(distance_at=lambda xy: 2 if xy[0] > 75 else 0)
    return scene, route, surface, frames


class TestCarrierIntegration(TestCase):
    def setUp(self):
        self.scene, self.route, self.surface, self.frames = _scene()

    def run_plan(self):
        def read(_, times, rect, scale):
            return {t: self.frames[t] for t in times}

        plans, stats = edge_repairs(
            self.scene, self.route, self.surface, _REFERENCES, read=read
        )
        return _arbitrate(self.scene, plans, surface=self.surface), stats

    def test_masked_pixels_to_atomic_revision(self):
        before = [dict(self.scene.player(t, "q")) for t in self.scene.times]
        result, stats = self.run_plan()
        self.assertEqual(result["applied_cells"], 27, stats)
        self.assertEqual([self.scene.player(t, "q") for t in self.scene.times], before)
        for t in self.scene.times[8:35]:
            p = self.scene.player(t, "p")
            self.assertEqual(p["position"], [39.75, 50.25])
            self.assertEqual(
                p["position_source"],
                "interpolated" if 900 <= t <= 3300 else "extrapolated",
            )
            self.assertIn("free21", p["support_ids"])
            self.assertEqual(p["observation_ids"], [])
            self.assertEqual(p["identity_status"], "ambiguous")
        self.assertEqual(
            self.scene.player(2100, "p")["rejected_observation_ids"], ["p21"]
        )

    def test_middle_witness_already_supports_another_player(self):
        self.scene.player(1800, "q")["support_ids"] = ["free21"]
        result, stats = self.run_plan()
        self.assertEqual(result["applied_cells"], 0)
        self.assertEqual(stats["reserved_carrier_witness"], 1)

    def test_missing_image_pts(self):
        self.frames[2100] = (2101, self.frames[2100][1])
        self.assertEqual(self.run_plan()[0]["applied_cells"], 0)

    def test_raw_life_veto_with_different_roster_order(self):
        self.scene.raw["frames"][15]["players"][1]["life_state"] = "unknown"
        self.assertEqual(self.run_plan()[0]["applied_cells"], 0)

    def test_disputed_badge(self):
        self.scene.raw["spike_carrier_samples"][1800]["player_uid"] = "p"
        self.assertEqual(self.run_plan()[0]["applied_cells"], 0)


if __name__ == "__main__":
    main()
