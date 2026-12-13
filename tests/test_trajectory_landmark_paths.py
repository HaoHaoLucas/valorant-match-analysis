"""Synthetic observer fixtures, with native PTS and no video or score files."""

import unittest
from collections import defaultdict
from types import SimpleNamespace

import cv2
import numpy as np

from src.vod_enrichment.trajectory_branch_paths import _REFERENCES, _arbitrate
from src.vod_enrichment.trajectory_observer_index import ObserverIndex
from src.vod_enrichment.trajectory_landmark_paths import landmark_repairs

U, V = "subject", "other"
REAL, FALSE = [66.25, 50.25], [25.25, 50.25]


def sample():
    s = ObserverIndex.__new__(ObserverIndex)
    s.teams = {U: "A", V: "B"}
    roster = [
        dict(player_uid=u, agent="Test", team_uid=team) for u, team in s.teams.items()
    ]
    s.roster = {z["player_uid"]: z for z in roster}
    reg = dict(rect=[0, 0, 200, 200], homography=[[0.5, 0, 0], [0, 0.5, 0], [0, 0, 1]])
    s.src = dict(
        registration=reg,
        avatar_diameter_px=16,
        media_sha256="synthetic",
        roster=roster,
        map_id="test",
    )
    s.raw = dict(
        roster=roster,
        avatar_diameter_px=16,
        map_uid="test",
        provenance={"media_sha256": "synthetic"},
    )
    s.routes = dict(roster=roster)
    s.sf = SimpleNamespace(distance_at=lambda xy: 0)
    s.times = s.ot = list(range(0, 2200, 100))
    s.index = {t: i for i, t in enumerate(s.times)}
    s.slots = {U: 0, V: 1}
    s.obs, s.tm, s.dets, s.eligibility, s.barriers = {}, {}, {}, {}, set()
    s.owners = defaultdict(list)
    s.im = np.zeros((200, 200, 3), dtype="uint8")
    cv2.circle(s.im, (50, 100), 8, (75, 65, 127), -1)
    cv2.circle(s.im, (50, 100), 3, (72, 59, 145), 1)
    s.im[92:109, 124:141] = np.where(
        (np.indices((17, 17)).sum(0) % 2)[..., None], 54, 198
    )
    for t in s.times:
        inside = 100 <= t <= 2000
        at = FALSE if inside else REAL
        oid = f"assigned:{t}"
        p = dict(
            player_uid=U,
            observation_ids=[oid],
            method="v2_track_assignment",
            life_state="alive",
            position=at,
            position_source="observed",
            identity_status="assigned",
        )
        q = dict(player_uid=V, life_state="alive", position=[14, 16])
        s.tm[t] = dict(video_ms=t, view_valid=True, players=[p, q])
        tick = s.obs[t] = dict(video_ms=t, view_valid=True, detections=[])
        s.owners[oid] = [U]
        for key, pos in [(oid, at)] + ([(f"free:{t}", REAL)] if inside else []):
            d = dict(
                detection_id=key,
                detector_score=0.95,
                center_plot=pos,
                visual_team_uid="A",
                visual_identity_scores={U: 0.88, V: 0.01},
            )
            s.dets[key] = t, d
            tick["detections"].append(d)
    s.frames = list(s.tm.values())
    return s


def proposals(s, *, shift=0):
    def read(media, times, rect, scale):
        return {t: (t + shift, s.im) for t in times}

    return landmark_repairs(s, s.routes, s.sf, _REFERENCES, read=read)[0]


class TestLandmarks(unittest.TestCase):
    def test_complete_path_with_arbiter(self):
        s = sample()
        offers = proposals(s)
        self.assertEqual(len(offers), 1)
        p = offers[0]
        self.assertEqual((p["supported_ticks"], len(p["rejected_roots"])), (20, 20))
        self.assertTrue(all(type(v) is float for v in p["disk_ratios"]))
        self.assertEqual(_arbitrate(s, offers, surface=s.sf)["applied_cells"], 20)
        self.assertEqual(s.player(500, U)["position"], REAL)
        self.assertEqual(s.player(500, U)["rejected_observation_ids"], ["assigned:500"])
        self.assertEqual(s.player(500, U)["identity_status"], "ambiguous")
        self.assertEqual(s.player(500, U)["observation_ids"], [])
        self.assertEqual(s.player(500, V)["position"], [14, 16])

    def test_cut_invalid_life_and_segment_veto(self):
        for scope, change in [
            ("frame", dict(cut=True)),
            ("tick", dict(view_valid=False)),
            ("frame", dict(broadcast_replay=True)),
            ("p", dict(life_state="dead")),
            ("p", dict(life_segment_id="new")),
            ("p", dict(break_before=True)),
            ("p", dict(verified_displacement=True)),
        ]:
            with self.subTest(scope=scope, change=change):
                s = sample()
                {"frame": s.tm[800], "tick": s.obs[800], "p": s.player(800, U)}[
                    scope
                ].update(change)
                self.assertFalse(proposals(s))

    def test_visual_and_ownership_veto(self):
        for mode in (
            "shared",
            "used",
            "teammate",
            "rival",
            "old_real",
            "new_blank",
            "weak",
            "blocked",
            "timing",
            "conflicting_center",
            "bad_registration",
        ):
            with self.subTest(mode=mode):
                s = sample()
                if mode == "shared":
                    s.owners["assigned:1100"].append(V)
                if mode == "old_real":
                    s.im[92:109, 42:59] = s.im[92:109, 124:141]
                if mode == "new_blank":
                    s.im[92:109, 124:141] = 80
                if mode == "bad_registration":
                    s.src["registration"]["homography"][0][2] = 2
                for t in s.ot[1:-1]:
                    oid = f"free:{t}"
                    d = s.dets[oid][1]
                    if mode == "used":
                        s.player(t, V)["support_ids"] = [oid]
                    if mode == "teammate":
                        s.player(t, V)["position"] = REAL
                    if mode == "rival":
                        d["visual_team_uid"] = "B"
                    if mode == "weak":
                        d["visual_identity_scores"][U] = 0.35
                    if mode == "blocked":
                        s.eligibility[oid] = [V]
                    if mode == "conflicting_center":
                        duplicate = dict(d, detection_id=f"second:{t}")
                        s.obs[t]["detections"].append(duplicate)
                        s.dets[duplicate["detection_id"]] = t, duplicate
                self.assertFalse(proposals(s, shift=(mode == "timing")))

    def test_respect_named_observer_and_repeated_competitor(self):
        for veto in ("observer", "competitor", "pov_scope"):
            s = sample()
            if veto == "observer":
                s.dets["free:1100"][1]["named_pov_evidence"] = {"player_uid": U}
            elif veto == "pov_scope":
                s.src["minimap_team_uid"] = "A"
            else:
                for t in (300, 400, 500, 600):
                    s.dets[f"free:{t}"][1]["visual_identity_scores"] = {U: 0.1, V: 0.84}
            self.assertFalse(proposals(s), veto)

    def test_sparse_support_does_not_allow_a_long_bridge(self):
        s = sample()
        for t in (1000, 1100):
            s.dets[f"free:{t}"][1]["detector_score"] = 0.1
        self.assertFalse(proposals(s))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    unittest.main()
