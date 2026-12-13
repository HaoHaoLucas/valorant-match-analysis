"""Portable positives and counterexamples. All names, times, geometry and detections are synthetic."""

import unittest
from copy import deepcopy
from math import dist
from unittest.mock import patch

from src.vod_enrichment import trajectory_branch_paths as branch
from src.vod_enrichment import trajectory_mark_paths as mark
from src.vod_enrichment.trajectory_branch_paths import group_repairs as propose
from src.vod_enrichment.trajectory_branch_paths import dual_repairs as propose_dual
from collections import defaultdict


class Scene:
    def __init__(self, agent="sage"):
        self.eligibility = {}
        self.barriers = set()
        self.slots = {"target": 0, "peer": 1, "witness": 2, "carrier": 3}
        self.roster = {
            u: {"agent": agent if u == "target" else "sage"} for u in self.slots
        }
        self.teams = {u: "alpha" for u in self.slots}
        self.raw = {"avatar_diameter_px": 18}
        self.src = {"registration": {"rect": [0, 0, 420, 420]}}
        self.times = self.ot = list(range(0, 5500, 100))
        self.index = {t: i for i, t in enumerate(self.times)}
        self.tm = {
            t: {
                "view_valid": True,
                "validity": {"broadcast_replay": False, "cut": False},
            }
            for t in self.times
        }
        self.obs = {
            t: {"video_ms": t, "segment_id": 1, "detections": [], "view_valid": True}
            for t in self.times
        }
        self.serial = 0
        self.dets = {}
        self.spk = {}
        self.owners = defaultdict(list)
        self.rows = {}
        for t in self.times:
            for i, u in enumerate(self.slots):
                xy = [20 + t / 2000, 25 + i]
                self.put(t, u, xy, "observed", [self.detect(t, u, xy)])

    def player(self, t, u):
        return self.rows[t, u]

    def nearby(self, t):
        return min(self.ot, key=lambda x: abs(t - x))

    def detect(self, t, u, xy, det=0.95, vote=0.98, team="alpha"):
        self.serial += 1
        oid = f"{t}/{self.serial}"
        q = dict(
            detection_id=oid,
            center_plot=xy,
            detector_score=det,
            visual_team_uid=team,
            visual_identity_scores={u: vote},
        )
        self.obs[t]["detections"].append(q)
        self.dets[oid] = (t, q)
        return oid

    def put(self, t, u, xy, source, ids=(), support=(), ambiguous=False):
        for oid in self.rows.get((t, u), {}).get("observation_ids", []):
            self.owners[oid].remove(u)
            if not self.owners[oid]:
                self.obs[t]["detections"].remove(self.dets[oid][1])
                del self.dets[oid]
        self.rows[t, u] = dict(
            position=xy,
            position_source=source,
            method="v2_track_assignment",
            observation_ids=list(ids),
            support_ids=list(support),
            identity_status="ambiguous" if ambiguous else "assigned",
            life_state="alive",
            life_segment_id=0,
            break_before=False,
        )
        for oid in ids:
            self.owners[oid].append(u)


def group(clutter=False):
    a = Scene()
    last = None
    for t in range(600, 4000, 100):
        far = [65 + t / 3000, 59]
        if clutter and t > 1200:
            a.put(t, "target", far, "prior_only", support=[last], ambiguous=True)
            continue
        last = a.detect(t, "target", far, 0.4, 0.65)
        a.put(
            t,
            "target",
            far,
            "tracked" if clutter or t == 600 else "group_shared",
            [last],
            ambiguous=True,
        )
        if clutter:
            for i in range(8):
                a.detect(t, "none", [i, 0], 0.25, 0.1, team=None)
        else:
            a.spk[t] = dict(
                video_ms=t,
                hud_badge_score=0.92,
                evidence_ids=[f"hud-{t}", f"map-{t}"],
                player_uid="carrier",
                center=far,
                radius_percent=4.25,
                method="named_hud_and_minimap_spike",
            )
            if t != 600:
                a.put(t, "carrier", far, "observed", [last])
    return a


def twin(switch=False):
    a = Scene("yoru")
    for t in a.times:
        primary = [20 + min(t, 2500) * 0.004, 20]
        other = [30 + t * 0.0002, 42]
        last = 4200 if switch else 4600
        if t <= 3900:
            a.put(
                t,
                "target",
                primary,
                "observed",
                [a.detect(t, "target", primary)],
                ambiguous=True,
            )
        elif t <= last:
            a.put(t, "target", primary, "interpolated", ambiguous=True)
        else:
            pt = [42, 19] if switch else other
            a.put(t, "target", pt, "observed", [a.detect(t, "target", pt)])
        if 1000 <= t <= last:
            a.detect(t, "target", other)
        if switch and t > last:
            a.detect(t, "target", primary)
    return a


class GroupCases(unittest.TestCase):
    def test_named_badge(self):
        accepted = propose(group())[0]
        self.assertEqual([p["kind"] for p in accepted], ["carrier_collision"])
        self.assertEqual(len(accepted[0]["points"]), 34)

    def test_clutter_prior(self):
        self.assertEqual(
            [p["kind"] for p in propose(group(True))[0]], ["detector_clutter"]
        )

    def test_needs_named_badge(self):
        a = group()
        a.spk.clear()
        self.assertFalse(propose(a)[0])

    def test_no_density_no_background_override(self):
        a = group(True)
        for t in a.ot:
            a.obs[t]["detections"] = [
                q for q in a.obs[t]["detections"] if q.get("visual_team_uid")
            ]
        self.assertFalse(propose(a)[0])

    def test_preserve_independent_cluster(self):
        a = group()
        for t in (1100, 1200, 1300):
            a.detect(t, "target", [71, 66])
        self.assertFalse(propose(a)[0])

    def test_no_second_companion(self):
        a = group()
        for t in a.ot:
            a.player(t, "witness")["position"] = [70, 25]
        self.assertFalse(propose(a)[0])

    def test_boundary(self):
        for key, value in (
            ("life_state", "dead"),
            ("life_segment_id", 1),
            ("break_before", True),
        ):
            a = group()
            a.player(1100, "target")[key] = value
            with self.subTest(key=key):
                self.assertFalse(propose(a)[0])
        a = group()
        a.tm[1200]["validity"]["broadcast_replay"] = True
        self.assertFalse(propose(a)[0])


class TwinCases(unittest.TestCase):
    def test_rejoin(self):
        self.assertEqual(
            [p["kind"] for p in propose_dual(twin())[0]], ["alternative_rejoined"]
        )

    def test_stationary_twin_after_switch(self):
        self.assertEqual(
            [p["kind"] for p in propose_dual(twin(True))[0]],
            ["stationary_duplicate_after_switch"],
        )

    def test_wrong_agent(self):
        a = twin()
        a.roster["target"]["agent"] = "sage"
        self.assertFalse(propose_dual(a)[0])

    def test_assigned_branch_untouched(self):
        a = twin()
        for t in a.ot:
            a.player(t, "target")["identity_status"] = "assigned"
        self.assertFalse(propose_dual(a)[0])

    def test_other_team_twin(self):
        a = twin()
        for t, q in a.dets.values():
            if q["center_plot"][1] > 40:
                q["visual_team_uid"] = "beta"
        self.assertFalse(propose_dual(a)[0])

    def test_occupied_alternative_is_not_taken(self):
        a = twin()
        for t, q in a.dets.values():
            if q["center_plot"][1] > 40:
                a.owners[q["detection_id"]].append("peer")
        self.assertFalse(propose_dual(a)[0])

    def test_carrier_is_protected(self):
        a = twin()
        a.spk[2600] = dict(player_uid="target", center=[30, 20], radius_percent=4.25)
        self.assertFalse(propose_dual(a)[0])

    def test_short_dual(self):
        a = twin()
        for t in a.ot:
            if t < 2700:
                a.player(t, "target")["identity_status"] = "assigned"
        self.assertFalse(propose_dual(a)[0])

    def test_no_stationary_post_switch(self):
        a = twin(True)
        for t in a.ot:
            if t > 4200:
                a.obs[t]["detections"] = [
                    q for q in a.obs[t]["detections"] if q["center_plot"] != [30, 20]
                ]
        self.assertFalse(propose_dual(a)[0])

    def test_ordinary_turn_not_straight_clone(self):
        a = twin()
        a.player(1700, "target")["position"][1] += 1.2
        self.assertFalse(propose_dual(a)[0])

    def test_bad_segment(self):
        a = twin()
        a.obs[3200]["segment_id"] = 2
        self.assertFalse(propose_dual(a)[0])

    def test_no_cross_life(self):
        a = twin()
        a.player(3200, "target")["life_state"] = "dead"
        self.assertFalse(propose_dual(a)[0])


def indexed(a):
    roster = [dict(p, player_uid=u, team_uid=a.teams[u]) for u, p in a.roster.items()]
    native = [dict(a.tm[t], video_ms=t, round_uid="r") for t in a.times]
    frames = [
        dict(
            f, players=[dict(a.player(f["video_ms"], u), player_uid=u) for u in a.slots]
        )
        for f in native
    ]
    meta = dict(
        roster=roster, asset_id="asset", map_uid="m", coordinate_space="plot_percent"
    )
    raw = dict(
        a.raw,
        **meta,
        frames=native,
        observations=list(a.obs.values()),
        spike_carrier_samples=a.spk,
        provenance={"media_sha256": "s"},
    )
    routes = dict(**meta, frames=frames, provenance={"upstream": raw["provenance"]})
    src = dict(
        a.src, roster=roster, map_id="m", media_sha256="s", avatar_diameter_px=18
    )
    return branch.ObserverIndex(raw, routes, src), routes


class Floor:
    def distance_at(self, xy):
        return 0


def run(a):
    scene, routes = indexed(a)
    result = branch.refine(scene.raw, routes, scene.src, surface=Floor())
    return scene, result


class PublicationCases(unittest.TestCase):
    def test_joint_publication_preserves_peers_and_retires_only_old_support(self):
        for a in (group(), group(True), twin(), twin(True)):
            with self.subTest(case=a):
                old = deepcopy(a.rows)
                scene, report = run(a)
                self.assertGreater(report["applied_cells"], 0)
                self.assertEqual(report["windows"][0]["status"], "accepted")
                retired = set()
                for t in scene.times:
                    p = scene.player(t, "target")
                    retired.update(p.get("rejected_observation_ids", ()))
                    for u in ("peer", "witness", "carrier"):
                        self.assertEqual(
                            scene.player(t, u), dict(old[t, u], player_uid=u)
                        )
                self.assertTrue(retired)
                for t in scene.times:
                    p = scene.player(t, "target")
                    for key in branch._REFERENCES:
                        self.assertFalse(retired.intersection(p.get(key, ())))
                    if p.get("rejected_observation_ids"):
                        self.assertEqual(p["identity_status"], "ambiguous")
                        self.assertTrue(p["support_ids"])

    def test_suppression_and_named_pov_cannot_be_undone(self):
        for mode in ("suppression", "nameplate"):
            a = twin()
            for t, q in a.dets.values():
                if q["center_plot"][1] <= 40 or t > 4600:
                    continue
                if mode == "suppression":
                    q["suppressed_uids"] = ["target"]
                elif a.player(t, "target")["observation_ids"]:
                    primary = a.player(t, "target")["observation_ids"][0]
                    a.obs[t]["pov_nameplate"] = {"player_uid": "target"}
                    a.dets[primary][1]["named_pov_evidence"] = {"player_uid": "target"}
            with self.subTest(mode=mode):
                self.assertEqual(run(a)[1]["applied_cells"], 0)

    def test_full_dual_run_including_time_before_fitted_sprint(self):
        for mode in ("segment", "life", "cut", "replay", "relocation"):
            a = twin()
            for t in range(100, 1000, 100):
                a.detect(t, "target", [30 + t * 0.0002, 42])
            if mode == "segment":
                a.obs[300]["segment_id"] = 0
            if mode == "life":
                a.player(300, "target")["life_segment_id"] = -1
            if mode == "cut":
                a.obs[300]["cut"] = True
            if mode == "replay":
                a.obs[300]["validity"] = {"broadcast_replay": True}
            if mode == "relocation":
                a.raw["possible_visual_relocations"] = [
                    dict(
                        player_uid="target",
                        previous_video_ms=200,
                        video_ms=400,
                        asset_id="asset",
                        round_uid="r",
                        verified=False,
                        evidence_id="ev",
                        kind="possible_visual_relocation",
                    )
                ]
            with self.subTest(mode=mode):
                self.assertEqual(run(a)[1]["applied_cells"], 0)

    def test_invalid_flank_or_prior_human_review(self):
        for mode in ("raw", "flank", "human", "rejected"):
            a = group(True)
            if mode == "flank":
                a.obs[400]["segment_id"] = 2
            if mode == "human":
                a.player(1500, "target")["provenance"] = {"human_confirmed": True}
            if mode == "rejected":
                a.player(1500, "target")["rejected_observation_ids"] = ["old"]
            scene, routes = indexed(a)
            if mode == "raw":
                scene.raw["frames"][14]["view_valid"] = False
            with self.subTest(mode=mode):
                self.assertEqual(
                    branch.refine(scene.raw, routes, scene.src, surface=Floor())[
                        "applied_cells"
                    ],
                    0,
                )

    def test_protected_evidence_cannot_be_retired(self):
        for field in (
            "named_pov_evidence",
            "native_portrait_evidence",
            "native_arc_evidence",
            "pov_uids",
        ):
            a = group(True)
            oid = a.player(600, "target")["observation_ids"][0]
            a.dets[oid][1][field] = (
                ["target"] if field == "pov_uids" else {"player_uid": "target"}
            )
            with self.subTest(field=field):
                self.assertEqual(run(a)[1]["applied_cells"], 0)

    def test_foreign_references_and_concurrent_claims_abort_atomically(self):
        for attr in ("identity_support_ids", "native_neighbor_ids", "support_ids"):
            a = twin()
            a.player(2200, "peer")[attr] = list(
                a.player(2100, "target")["observation_ids"]
            )
            with self.subTest(attr=attr):
                self.assertEqual(run(a)[1]["applied_cells"], 0)
        a = group()
        q = a.player(2100, "target")
        a.put(2100, "peer", q["position"], "group_shared", q["observation_ids"])
        self.assertEqual(run(a)[1]["applied_cells"], 0)
        scene, _ = indexed(group(True))
        plans = propose(scene)[0]
        initial = deepcopy(scene.frames)
        report = branch._arbitrate(scene, plans + plans)
        self.assertEqual(
            [p["status"] for p in report["windows"]], ["conflicting_evidence"] * 2
        )
        self.assertEqual(initial, scene.frames)

    def test_absent_stale_or_duplicate_badge_stream(self):
        for mode in ("duplicate", "single", "stale", "weak"):
            a = group()
            if mode == "single":
                a.spk = {800: a.spk[800]}
            for v in a.spk.values():
                if mode == "duplicate":
                    v["evidence_ids"] = ["same_hud", "same_dot"]
                if mode == "stale":
                    v["video_ms"] += 10
                if mode == "weak":
                    v["hud_badge_score"] = 0.01
            with self.subTest(mode=mode):
                self.assertEqual(run(a)[1]["applied_cells"], 0)

    def test_no_badge_credit_after_carrier_death(self):
        a = group()
        for t in range(0, 700, 100):
            xy = [65 + t / 3000, 59]
            a.put(t, "carrier", xy, "observed", [a.detect(t, "carrier", xy)])
        last = a.player(900, "target")["observation_ids"][0]
        for t in range(900, 5500, 100):
            a.put(t, "carrier", None, "missing")
            a.player(t, "carrier").update(life_state="dead", life_segment_id=1)
            if t == 900:
                a.player(t, "target").update(position_source="tracked")
            if 1000 <= t < 4000:
                a.put(
                    t,
                    "target",
                    a.player(t, "target")["position"],
                    "prior_only",
                    support=[last],
                    ambiguous=True,
                )
        a.spk = {t: v for t, v in a.spk.items() if t <= 900}
        self.assertEqual(len(a.spk), 4)
        self.assertEqual(run(a)[1]["applied_cells"], 0)

    def test_existing_accepted_repair_is_protected(self):
        a = group()
        a.player(2400, "target").update(method="occluded_peer_prediction")
        self.assertEqual(run(a)[1]["applied_cells"], 0)

    def test_recompute_peer_interpolation_from_verified_observations(self):
        a = group(True)
        a.times = sorted([*a.times, 1650])
        a.tm[1650] = deepcopy(a.tm[1600])
        for u in a.slots:
            state = a.player(1600, u)
            ids = [
                oid
                for s in (1600, 1700)
                for oid in (
                    a.player(s, u)["observation_ids"] or a.player(s, u)["support_ids"]
                )
            ]
            xy = [86, 85] if u in ("peer", "witness") else state["position"]
            a.put(1650, u, xy, "interpolated", support=ids, ambiguous=True)
        scene, report = run(a)
        self.assertGreater(report["applied_cells"], 0)
        self.assertLess(
            dist(
                scene.player(1650, "target")["position"],
                scene.player(1600, "target")["position"],
            ),
            1,
        )
        self.assertEqual(scene.player(1650, "peer")["position"], [86, 85])

    def test_do_not_copy_foreign_support_or_skip_one_cell(self):
        a = group(True)
        later = a.player(5400, "carrier")["observation_ids"]
        for u in ("peer", "witness", "carrier"):
            a.put(1800, u, a.player(1800, u)["position"], "interpolated", support=later)
        scene, report = run(a)
        self.assertGreater(report["applied_cells"], 0)
        self.assertFalse(
            set(later).intersection(scene.player(1800, "target")["support_ids"])
        )
        a = group(True)
        xy = [20.8, 30]
        a.put(
            1600,
            "target",
            xy,
            "tracked",
            [a.detect(1600, "target", xy, 0.4, 0.65)],
            ambiguous=True,
        )
        self.assertEqual(run(a)[1]["applied_cells"], 0)

    def test_no_implicit_jump_at_boundary(self):
        scene, _ = indexed(group(True))
        plan = propose(scene)[0][0]
        plan["points"][0][1] = [90, 95]
        self.assertEqual(branch._arbitrate(scene, [plan])["applied_cells"], 0)

    def test_mismatch_or_unregistered_surface_is_a_noop(self):
        scene, routes = indexed(group(True))
        for src, floor in (
            (dict(scene.src, media_sha256="other"), Floor()),
            (dict(scene.src, roster=[]), Floor()),
            (scene.src, None),
        ):
            self.assertFalse(
                branch.refine(scene.raw, routes, src, surface=floor)["applied_cells"]
            )


def mark_scene(opening=False):
    a = Scene()
    begin = 0 if opening else 1100
    run = range(begin if opening else 3200, begin + 300 if opening else 3500, 100)
    ids = []
    for t in run:
        xy = [80, 5]
        oid = a.detect(t, "target", xy)
        ids.append(oid)
        a.put(t, "target", xy, "tracked", [oid], ambiguous=True)
    for t in range(begin, 4000, 100):
        if t not in run:
            a.put(
                t, "target", [70, 15], "interpolated", support=[ids[-1]], ambiguous=True
            )
        if opening and t < 500:
            a.player(t, "target").update(life_state="unknown", conditional_alive=True)
        a.detect(t, "target", [20 + t / 2000, 25], 0.9, 0.66)
    a.src["media_path"] = "match.mp4"
    a.player(2500, "target").update(
        break_before=True, boundary_reason="unsupported_prior_reacquisition"
    )
    return a, ids


class MarkCases(unittest.TestCase):
    def evaluate(self, a, ids):
        scene, routes = indexed(a)
        group = dict(
            player_uid="target",
            detection_ids=ids,
            kind="inner_color_disc",
            reference_ids=["r1", "r2", "r3"],
        )
        plan = dict(queries=[{}] * len(ids), requests=[{}])
        with (
            patch.object(mark, "plan_marks", return_value=plan) as ask,
            patch.object(mark, "media_sha256", return_value="s") as hashed,
            patch.object(mark, "read_mark_crops", return_value={}) as decode,
            patch.object(mark, "assess_marks", return_value=dict(groups=[group])),
        ):
            result = branch.refine(scene.raw, routes, scene.src, surface=Floor())
        if ask.called:
            self.assertTrue(set(ids) <= set(ask.call_args.kwargs["wanted"]))
            hashed.assert_called_once_with("match.mp4")
            self.assertEqual(decode.call_args.kwargs["verified_media_sha256"], "s")
        return scene, result

    def test_only_complete_vetted_islands(self):
        for opening in (True, False):
            a, ids = mark_scene(opening)
            scene, result = self.evaluate(a, ids)
            with self.subTest(opening=opening):
                self.assertEqual(result["applied_cells"], 40 if opening else 29)
                for t in scene.times:
                    p = scene.player(t, "target")
                    self.assertFalse(
                        set(ids).intersection(p["support_ids"] + p["observation_ids"])
                    )
                    self.assertEqual(
                        p["life_state"], a.player(t, "target")["life_state"]
                    )
                    self.assertEqual(
                        p["break_before"], a.player(t, "target")["break_before"]
                    )
                p = scene.player(2000, "target")
                self.assertEqual(p["method"], "portrait_checked_team_path")
                self.assertEqual(p["identity_status"], "ambiguous")
                self.assertLess(p["position"][0], 25)
                self.assertEqual(p["observation_ids"], [])
                self.assertEqual(
                    p["position_source"], "extrapolated" if opening else "interpolated"
                )
                self.assertEqual(self.evaluate(a, ids[:2])[1]["applied_cells"], 0)

    def test_noisy_cluster_cannot_displace_a_separate_visible_portrait(self):
        for noisy, challenger in (
            (True, None),
            (True, (0.79, 0.98)),
            (False, (0.86, 0.89)),
        ):
            a, ids = mark_scene()
            for t in a.times:
                for who, dy in (("peer", 4.5), ("witness", 12), ("carrier", 20)):
                    a.player(t, who)["position"][1] = 25 + dy
                if challenger and 1400 <= t <= 3600:
                    y = 25 - min(12, (t - 1000) * 0.01, (4000 - t) * 0.01)
                    a.detect(t, "target", [20 + t / 2000, y], *challenger)
            for _, d in a.dets.values():
                if d["detection_id"] in ids:
                    d.update(
                        detector_score=0.52, visual_identity_scores={"target": 0.35}
                    )
                elif noisy and d["visual_identity_scores"].get("target") == 0.66:
                    d.update(
                        detector_score=0.28,
                        visual_identity_scores={"target": 0.02, "peer": 0.93},
                    )
            with self.subTest(noisy=noisy, challenger=challenger):
                self.assertEqual(self.evaluate(a, ids)[1]["applied_cells"], 0)

    def test_competing_repeated_portrait(self):
        a, ids = mark_scene()
        for t in (1800, 1900, 2000):
            a.detect(t, "target", [60, 50])
        self.assertEqual(self.evaluate(a, ids)[1]["applied_cells"], 0)

    def test_independent_badges_and_life_boundaries_protect_track(self):
        for name in ("badge", "life", "segment", "invalid", "unknown"):
            a, ids = mark_scene()
            if name == "badge":
                for t in (1800, 1900, 2000, 2100):
                    a.spk[t] = dict(
                        player_uid="target",
                        center=[70, 15],
                        method="named_hud_and_minimap_spike",
                        video_ms=t,
                        hud_badge_score=0.85,
                        evidence_ids=[f"hud-{t}", f"map-{t}"],
                        radius_percent=4.25,
                    )
            if name == "life":
                a.player(2100, "target")["life_segment_id"] = 1
            if name == "segment":
                a.obs[2100]["segment_id"] = 2
            if name == "invalid":
                a.tm[2100]["view_valid"] = False
            if name == "unknown":
                a.player(2100, "target").update(
                    life_state="unknown", conditional_alive=True
                )
            with self.subTest(name=name):
                self.assertEqual(self.evaluate(a, ids)[1]["applied_cells"], 0)

    def test_opening_needs_unambiguous_free_group(self):
        a, ids = mark_scene(True)
        a.detect(0, "target", [58, 50])
        self.assertEqual(self.evaluate(a, ids)[1]["applied_cells"], 0)

    def test_no_decoding_for_regular_tracks(self):
        scene, routes = indexed(Scene())
        scene.src["media_path"] = "not-accessible"
        with patch.object(mark, "media_sha256") as read_media:
            self.assertEqual(
                branch.refine(scene.raw, routes, scene.src, surface=Floor())[
                    "applied_cells"
                ],
                0,
            )
            read_media.assert_not_called()


if __name__ == "__main__":
    unittest.main()
