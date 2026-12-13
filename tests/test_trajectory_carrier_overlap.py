"""Synthetic tests for the overlap verifier. No video, references or external data."""

from math import pi, sin
import unittest
from src.vod_enrichment.trajectory_carrier_overlap import carrier_overlap_support


def fixture(borrow=range(32, 36), transfer=True, duplicate=False):
    times = list(range(0, 8001, 100))
    frames = []
    obs = {}
    states = []
    path = []
    layers = []
    spike = {}
    teams = {u: "A" for u in ("target", "holder", "other", "fourth")}
    for i, t in enumerate(times):
        pt = [20 + 0.003 * t, 30 + 14 * sin(pi * t / 8000)]
        positions = {
            "target": [pt[0], 30],
            "holder": [pt[0] + 1.2, pt[1] + 0.2],
            "other": [48, 80],
            "fourth": [35, 60],
        }
        players = []
        dets = []
        options = []
        oid = f"q-{i}"

        def det(point, did, owner):
            dets.append(
                dict(
                    detection_id=did,
                    visual_team_uid="A",
                    center_plot=point,
                    detector_score=0.92,
                )
            )
            options.append((point, did, owner, True))

        def direct(u, point, did):
            return dict(
                player_uid=u,
                position=point,
                life_state="alive",
                method="v2_track_assignment",
                observation_ids=[did],
                position_source="observed",
                identity_status="ambiguous",
            )

        owner = "target" if i in (0, 80) else "holder" if i in borrow else None
        det(pt, oid, owner)
        path.append((t, pt, oid, owner, True))
        if i in (0, 80):
            p = direct("target", pt, oid)
        else:
            p = dict(
                player_uid="target",
                position=positions["target"],
                life_state="alive",
                method="v2_bracket",
                observation_ids=[],
                position_source="interpolated",
                identity_status="ambiguous",
            )
            who = "holder" if transfer and i >= 77 else "target"
            spike[str(t)] = dict(
                player_uid=who,
                video_ms=t,
                center=[pt[0] - 1, pt[1] + 1.3],
                method="named_hud_and_minimap_spike",
                radius_percent=4.25,
                hud_badge_score=0.78,
                evidence_ids=[f"hud-{i}", f"map-{i}"],
            )
        players.append(p)
        states.append(p)
        for u in ("holder", "other", "fourth"):
            if owner == u:
                players.append(direct(u, pt, oid))
                continue
            did = f"{u}-{i}"
            det(positions[u], did, u)
            players.append(direct(u, positions[u], did))
        if duplicate:
            det([pt[0] + 0.2, pt[1]], f"extra-{i}", None)
        frames.append(dict(players=players, view_valid=True, video_ms=t))
        obs[t] = dict(view_valid=True, video_ms=t, detections=dets)
        layers.append((t, options))
    timeline = (
        frames,
        times,
        {t: i for i, t in enumerate(times)},
        teams,
        obs,
        times,
        set(),
    )
    return [
        dict(spike_carrier_samples=spike),
        timeline,
        states,
        0,
        80,
        path,
        layers,
        4.25,
        dict(far_fraction=0.5, max_delta=14.0),
    ]


class CarrierOverlap(unittest.TestCase):
    def test_short_overlap_and_end_handoff(self):
        args = fixture()
        self.assertTrue(carrier_overlap_support(*args))
        self.assertEqual(args[-1]["transfer_excluded"], 3)
        self.assertEqual(args[-1]["remaining_slot"], 72)
        self.assertNotIn("hud-79", args[-1]["carrier_support_ids"])
        self.assertNotIn("hud-34", args[-1]["carrier_support_ids"])
        self.assertEqual(args[1][0][34]["players"][1]["observation_ids"], ["q-34"])

    def test_no_handoff(self):
        self.assertTrue(carrier_overlap_support(*fixture(transfer=False)))

    def test_foreign_middle_is_not_handoff(self):
        a = fixture()
        a[0]["spike_carrier_samples"]["3200"]["player_uid"] = "holder"
        self.assertFalse(carrier_overlap_support(*a))

    def test_single_foreign_reading_is_not_handoff(self):
        a = fixture(transfer=False)
        a[0]["spike_carrier_samples"]["7900"]["player_uid"] = "holder"
        self.assertFalse(carrier_overlap_support(*a))

    def test_bad_handoff_contact(self):
        a = fixture()
        a[1][0][79]["players"][1]["position"] = [3, 4]
        self.assertFalse(carrier_overlap_support(*a))

    def test_duplicate_hud_or_spike_id(self):
        a = fixture()
        a[0]["spike_carrier_samples"]["4000"]["evidence_ids"][0] = "hud-35"
        self.assertFalse(carrier_overlap_support(*a))

    def test_duplicated_sample_or_non_independent_ids(self):
        for mode in ("repeat_time", "repeat_id", "string", "empty"):
            a = fixture()
            samples = a[0]["spike_carrier_samples"]
            reading = samples["4000"]
            if mode == "repeat_time":
                samples["4000.0"] = dict(reading, hud_badge_score=0.9)
            elif mode == "repeat_id":
                reading["evidence_ids"].append(reading["evidence_ids"][1])
            elif mode == "string":
                reading["evidence_ids"] = "xx-y"
            else:
                reading["evidence_ids"][0] = ""
            with self.subTest(mode=mode):
                self.assertFalse(carrier_overlap_support(*a))

    def test_unverified_or_dead_badge_holder(self):
        for tick, slot in ((40, 0), (78, 1)):
            for defect in (
                dict(life_state="dead"),
                dict(life_state="unknown"),
                dict(identity_conflict=True),
            ):
                a = fixture()
                a[1][0][tick]["players"][slot].update(defect)
                with self.subTest(tick=tick, defect=defect):
                    self.assertFalse(carrier_overlap_support(*a))

    def test_stale_or_low_quality_badge(self):
        for key, value in (
            ("video_ms", 0),
            ("hud_badge_score", 0.20),
            ("center", None),
        ):
            a = fixture()
            a[0]["spike_carrier_samples"]["4000"][key] = value
            with self.subTest(key=key):
                self.assertFalse(carrier_overlap_support(*a))

    def test_excessive_borrow(self):
        self.assertFalse(carrier_overlap_support(*fixture(borrow=range(32, 43))))

    def test_no_spare_slot(self):
        self.assertFalse(carrier_overlap_support(*fixture(duplicate=True)))

    def test_other_player_unlocated(self):
        a = fixture()
        for frame in a[1][0]:
            frame["players"][2]["position_source"] = "interpolated"
        self.assertFalse(carrier_overlap_support(*a))

    def test_unsupported_or_suppressed_anchor(self):
        a = fixture()
        a[1][4][0]["detections"][0]["suppressed_uids"] = ["target"]
        self.assertFalse(carrier_overlap_support(*a))

    def test_nearby_baseline_preserved(self):
        a = fixture()
        a[-1]["max_delta"] = 4.0
        self.assertFalse(carrier_overlap_support(*a))

    def test_badge_follows_original_instead_of_candidate(self):
        a = fixture()
        for t, b in a[0]["spike_carrier_samples"].items():
            b["center"] = a[2][int(t) // 100]["position"]
        self.assertFalse(carrier_overlap_support(*a))


if __name__ == "__main__":
    unittest.main(verbosity=2)
