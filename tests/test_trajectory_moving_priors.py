"""Synthetic video-only fixtures for future-prior recovery. No files or media."""

import unittest
from copy import deepcopy
from src.vod_enrichment.trajectory_moving_priors import propose_moving_priors


class SyntheticSurface:
    def __init__(self, block=False):
        self.block = block

    def distance_at(self, p):
        return 2.0 if self.block and p[0] < 25 else 0.0


def scene(kind="slot", *, stationary=False, neutral=False):
    roster = [
        dict(player_uid=v, team_uid="A", agent="unknown")
        for v in ("target", "peer", "other", "remote")
    ]
    base = dict(
        asset_id="video", map_uid="map", coordinate_space="plot_percent", roster=roster
    )
    raw = dict(
        base,
        frames=[],
        observations=[],
        avatar_diameter_px=18,
        provenance=dict(media_sha256="digest"),
    )
    routes = dict(
        base, frames=[], provenance=dict(upstream=dict(media_sha256="digest"))
    )
    for i in range(58):
        t = i * 100
        row = dict(
            view_valid=True,
            round_uid="round",
            video_ms=t,
            validity=dict(cut=False, broadcast_replay=False),
        )
        raw["frames"].append(dict(row))
        players = []
        dets = []
        x = 32 if stationary else 20 + 0.003 * min(t, 4000)
        peer = [x, 50.0]
        pts = {
            "target": [34.0, 50.0],
            "peer": peer,
            "other": [x + 1, 53.0] if kind == "cohort" else [55.0, 62.0],
            "remote": [75.0, 30.0],
        }
        for u in ("target", "peer", "other", "remote"):
            pt = pts[u]
            oid = f"{u}-{i}"
            p = dict(
                position=pt,
                player_uid=u,
                life_state="alive",
                life_segment_id="life1",
                break_before=False,
                position_source="observed",
                identity_status="assigned",
                observation_ids=[oid],
                method="v2_track_assignment",
                identity_candidates=[u],
            )
            if u == "target" and t < 4000:
                p.update(
                    method="v2_last_or_next_location",
                    position_source="prior_only",
                    identity_status="ambiguous",
                    support_ids=["target-40"],
                    observation_ids=[],
                )
                if kind == "group" and t >= 3600:
                    p.update(
                        position=peer,
                        method="v2_visible_team_group",
                        position_source="group_shared",
                        observation_ids=[f"peer-{i}"],
                        identity_candidates=[u, "peer"],
                    )
            else:
                color = None if neutral and u == "peer" and t == 4000 else "A"
                dets.append(
                    dict(
                        detection_id=oid,
                        visual_team_uid=color,
                        visual_identity_scores={u: 0.96},
                        detector_score=0.9,
                        center_plot=pt,
                    )
                )
            players.append(p)
        if (kind == "slot" and 400 <= t <= 2100) or (
            kind == "cohort" and 3300 <= t <= 3500
        ):
            dets.append(
                dict(
                    detection_id=f"extra-{i}",
                    visual_team_uid="A",
                    visual_identity_scores={"peer": 0.6},
                    detector_score=0.87,
                    center_plot=[x + 1, 50.0],
                )
            )
        routes["frames"].append(dict(row, players=players))
        raw["observations"].append(dict(row, detections=dets, roi_px=[0, 0, 420, 420]))
    return raw, routes


def run(args, *, block=False):
    return propose_moving_priors(*args, surface=SyntheticSurface(block))


class MovingPriors(unittest.TestCase):
    def test_spare_slot_keeps_measurements(self):
        args = scene()
        clone = deepcopy(args)
        r = run(args)
        self.assertEqual(
            [w["why"] for w in r["windows"] if w["status"] == "proposed"],
            ["residual_slot"],
        )
        self.assertEqual(len(r["proposals"]), 40)
        for q in r["proposals"]:
            self.assertEqual(q["player_uid"], "target")
            self.assertLess(q["video_ms"], 4000)
            self.assertFalse(q["replacement"]["observation_ids"])
            self.assertEqual(q["replacement"]["identity_status"], "ambiguous")
        self.assertEqual(args, clone)

    def test_shared_end_preserved(self):
        r = run(scene("group"))
        self.assertEqual(len(r["proposals"]), 36)
        self.assertEqual(r["windows"][0]["why"], "visible_group")

    def test_moving_cluster_with_late_evidence(self):
        r = run(scene("cohort"))
        self.assertEqual(r["windows"][0]["why"], "moving_cluster")

    def test_neutral_endpoint_requires_consistent_preceding_identity(self):
        args = scene(neutral=True)
        self.assertTrue(run(args)["proposals"])
        for i in (38, 39):
            args[0]["observations"][i]["detections"][0]["visual_identity_scores"] = {
                "peer": 0.2
            }
        self.assertFalse(run(args)["proposals"])

    def test_no_new_coverage(self):
        args = scene()
        p = args[1]["frames"][15]["players"][0]
        p.update(
            position=None,
            position_source=None,
            method="vacated_prior_site",
            break_before=True,
        )
        args[1]["frames"][16]["players"][0]["break_before"] = True
        r = run(args)
        self.assertEqual(len(r["proposals"]), 39)
        self.assertNotIn(1500, [q["video_ms"] for q in r["proposals"]])

    def test_no_corroboration(self):
        self.assertFalse(run(scene("no_evidence"))["proposals"])

    def test_stationary_teammate(self):
        self.assertFalse(run(scene(stationary=True))["proposals"])

    def test_unknown_life_cut_and_other_anchor(self):
        for who, field, value in (
            (0, "life_state", "unknown"),
            (0, "life_segment_id", "life2"),
            (0, "break_before", True),
            (1, "break_before", True),
            (0, "verified_life_return", True),
            (0, "camera_gap_estimate", True),
        ):
            args = scene()
            args[1]["frames"][15]["players"][who][field] = value
            with self.subTest(field=field):
                self.assertFalse(run(args)["proposals"])
        args = scene()
        args[0]["observations"][15]["cut"] = True
        self.assertFalse(run(args)["proposals"])

    def test_outside_surface(self):
        self.assertFalse(run(scene(), block=True)["proposals"])
        self.assertFalse(propose_moving_priors(*scene(), surface=None)["proposals"])

    def test_opposing_color_endpoint(self):
        args = scene()
        args[0]["observations"][40]["detections"][1]["visual_team_uid"] = "B"
        self.assertFalse(run(args)["proposals"])

    def test_unverified_future_identity(self):
        args = scene()
        for row in args[0]["observations"][40:]:
            row["detections"][0]["visual_identity_scores"] = {"target": 0.1}
        self.assertFalse(run(args)["proposals"])

    def test_competing_target_and_spike(self):
        args = scene()
        args[0]["observations"][16]["detections"].append(
            dict(
                detection_id="real",
                visual_team_uid="A",
                visual_identity_scores={"target": 0.99},
                detector_score=0.95,
                center_plot=[70.0, 30.0],
            )
        )
        self.assertFalse(run(args)["proposals"])
        args = scene()
        args[0]["spike_carrier_samples"] = {
            str(t): dict(
                video_ms=t,
                player_uid="target",
                center=[80.0, 20.0],
                radius_percent=4.25,
                hud_badge_score=0.8,
                method="named_hud_and_minimap_spike",
                evidence_ids=[f"hud-{t}", f"spike-{t}"],
            )
            for t in (100, 300, 500)
        }
        self.assertFalse(run(args)["proposals"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
