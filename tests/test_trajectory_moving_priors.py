"""Synthetic video-only fixtures for future-prior recovery. No files or media."""

import unittest
from copy import deepcopy
from src.vod_enrichment.trajectory_decisions import Decisions
from src.vod_enrichment.trajectory_moving_priors import propose_moving_priors
from src.vod_enrichment.trajectory_prior_paths import propose_prior_paths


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


class OpeningAgreement(unittest.TestCase):
    def build(self, variant=None):
        raw, route = scene("slot" if variant == "diverge" else "cohort")
        if variant == "diverge":
            raw["avatar_diameter_px"] = 6
            for f in route["frames"]:
                target, peer, other, _ = f["players"]
                target["position"][0] = 32.5
                other["position"][:] = [peer["position"][0] + 1, 53.0]
        if variant in ("weak", "terminal"):
            start, stop = (17, 24) if variant == "weak" else (38, 40)
            for tick in raw["observations"][start:stop]:
                tick["detections"][0]["visual_identity_scores"]["peer"] = 0.71
        if variant == "hole":
            route["frames"][15]["players"][0].update(
                position=None,
                position_source=None,
                method="unsupported_identity_prior",
                identity_status="unassigned",
                support_ids=[],
            )
        raw["spike_carrier_samples"] = {
            str(t): dict(
                video_ms=t,
                method="named_hud_and_minimap_spike",
                player_uid="peer",
                hud_badge_score=0.82,
                evidence_ids=[f"badge:{t}"],
                radius_percent=4.5,
                center=f["players"][1]["position"],
            )
            for f in route["frames"]
            if (t := f["video_ms"]) < 4000
        }
        surface = SyntheticSurface()
        providers = {
            "opening-priors": propose_prior_paths(raw, route, surface=surface)[
                "opening-priors"
            ],
            "moving-priors": propose_moving_priors(raw, route, surface=surface),
        }
        for report in providers.values():
            self.assertEqual(len(report["proposals"]), 39 if variant == "hole" else 40)
        return raw, route, providers

    def test_keep_crowd_estimate_in_either_order_and_preserve_gaps(self):
        for variant in (None, "hole"):
            raw, initial, providers = self.build(variant)
            expected = deepcopy(initial)
            for p in providers["opening-priors"]["proposals"]:
                expected["frames"][p["video_ms"] // 100]["players"][0] = p[
                    "replacement"
                ]
            for order in (providers, dict(reversed(providers.items()))):
                route = deepcopy(initial)
                result = Decisions(route, None).alternatives(
                    order, native=raw, surface=SyntheticSurface()
                )
                self.assertEqual(
                    result["window_decisions"],
                    {"accepted": 1, "corroborates_opening": 1},
                )
                self.assertEqual(
                    result["applied_cells"], 39 if variant == "hole" else 40
                )
                self.assertEqual(route, expected)

    def test_unconfirmed_agreement_never_relaxes_the_collision_veto(self):
        for variant in (
            "diverge",
            "weak",
            "terminal",
            "missing",
            "trim_both",
            "edited",
            "swap_peer",
            "duplicate",
            "extra_claim",
            "camera",
            "human",
            "no_native",
            "no_surface",
        ):
            with self.subTest(variant=variant):
                raw, route, providers = self.build(variant)
                moving = providers["moving-priors"]
                rows = moving["proposals"]
                if variant == "missing":
                    rows.pop()
                elif variant == "trim_both":
                    for p in providers.values():
                        p["proposals"].pop(4)
                elif variant == "edited":
                    rows[7]["replacement"]["position"][0] += 0.01
                elif variant == "swap_peer":
                    moving["windows"][0]["companion"] = "other"
                elif variant == "duplicate":
                    rows.append(deepcopy(rows[0]))
                elif variant == "extra_claim":
                    providers["offmap-paths"] = {"proposals": rows[:1]}
                elif variant == "camera":
                    raw["observations"][7]["validity"]["cut"] = True
                    raw["observations"][7]["cut"] = True
                elif variant == "human":
                    route["frames"][7]["players"][0]["provenance"] = {
                        "human_confirmed": True
                    }
                original = deepcopy(route)
                result = Decisions(route, None).alternatives(
                    providers,
                    native=None if variant == "no_native" else raw,
                    surface=None if variant == "no_surface" else SyntheticSurface(),
                )
                self.assertEqual(result["applied_cells"], 0)
                self.assertEqual(route, original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
