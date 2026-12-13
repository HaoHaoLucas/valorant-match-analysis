"""Opt-in compact HUD evidence must not affect the position solver."""

from copy import deepcopy
from unittest import TestCase

import cv2
import numpy as np

from src.vod_enrichment.trajectory_compact_life import apply_readings
from src.vod_enrichment.trajectory_video_hud import RoundHUD


def color(hue):
    return cv2.cvtColor(np.array([[[hue, 240, 240]]], np.uint8), cv2.COLOR_HSV2BGR)[
        0, 0
    ]


def fixture():
    image = np.zeros((1080, 1920, 3), np.uint8)
    templates = []
    roster = []
    for i in range(10):
        roster.append(
            dict(
                player_uid=str(i),
                name=f"player{i}",
                team_uid="A" if i < 5 else "B",
                agent="sage" if i == 6 else "other",
            )
        )
        x, y = (95 if i < 5 else 1680), 586 + 100 * (i % 5)
        mask = np.zeros((21, 145), np.uint8)
        mask[4:17, 11 + 2 * i : 32 + 2 * i] = 1
        image[y : y + 21, x : x + 145][mask > 0] = 225
        templates.append(
            dict(
                rect=[x, y, 145, 21],
                shape=list(mask.shape),
                white_pixels=np.flatnonzero(mask).tolist(),
            )
        )
        side = image if i < 5 else image[:, ::-1]
        side[y : y + 21, 32:74] = (45, 50, 160)
    source = dict(
        roster=roster,
        name_templates=templates,
        hud_card_profile="name_over_hp",
        map_id="m",
        media_sha256="clip",
    )
    return source, image


def bar(image, source, i, strict=0.7, gray=False):
    side = image if i < 5 else image[:, ::-1]
    y = source["name_templates"][i]["rect"][1]
    if gray:
        side[y : y + 21, 32:74] = 100
    side[y + 24 : y + 38, 116:135] = 249
    stripe = side[y + 28 : y + 34, 158:242]
    stripe[:] = color(168)
    stripe[:, : round(strict * 84)] = color(171)


class TestCompactReader(TestCase):
    def setUp(self):
        self.source, self.im = fixture()

    def observe(self, enabled=True, *, visible=True, replay=False):
        hud = RoundHUD(
            self.source, dict(collect_compact_life=enabled, observe_returns=True)
        )
        hud.observe("round", 0, self.im, visible, broadcast_replay=replay)
        return hud

    def test_collect_evidence_without_influencing_any_existing_signal(self):
        for i in (2, 7):
            bar(self.im, self.source, i)
        bar(self.im, self.source, 8, strict=1.0)
        a, b = self.observe(False), self.observe()
        self.assertFalse(a.compact_life_readings)
        self.assertEqual([r["slot_index"] for r in b.compact_life_readings], [2, 7])
        self.assertEqual(set(a.life), {"8"})
        for field in ("slots", "return_cards", "observations", "details", "life"):
            self.assertEqual(getattr(a, field), getattr(b, field))
        self.assertIsNone(b.return_cards["7"][0])

    def test_strict_name_visibility_and_color(self):
        bar(self.im, self.source, 7, gray=True)
        bar(self.im, self.source, 1, strict=0.4)
        bar(self.im, self.source, 3)
        x, y, w, h = self.source["name_templates"][3]["rect"]
        self.im[y : y + h, x : x + w] = 0
        self.assertFalse(self.observe().compact_life_readings)

    def test_no_resized_or_replay_evidence(self):
        bar(self.im, self.source, 7)
        self.assertFalse(self.observe("false").compact_life_readings)
        self.assertFalse(self.observe(replay=True).compact_life_readings)
        self.assertFalse(self.observe(visible=False).compact_life_readings)
        self.im = cv2.resize(self.im, (1280, 720))
        self.assertFalse(self.observe().compact_life_readings)


def grid():
    source, image = fixture()
    bar(image, source, 7)
    roster = source["roster"]
    evidence = RoundHUD(source, dict(collect_compact_life=True))
    frames = []
    for t in range(0, 501, 50):
        evidence.observe("round", t, image, True)
        players = [
            dict(
                player_uid=p["player_uid"],
                life_state="unknown",
                life_segment_id=None,
                conditional_alive=True,
                position=[10, 20],
                identity_status="ambiguous",
                observation_ids=[f"obs-{t}-{i}"],
                position_source="tracked",
            )
            for i, p in enumerate(roster)
        ]
        frames.append(
            dict(
                round_uid="round",
                video_ms=t,
                view_valid=True,
                validity={},
                players=players,
            )
        )
    base = dict(
        map_uid="m", asset_id="clip", roster=roster, mode="video_only", frames=frames
    )
    producer = dict(
        media_sha256="clip",
        matched_replay_positions_used=False,
        hud_card_profile="name_over_hp",
        life_source="named_health_bar",
    )
    raw = dict(
        base,
        compact_life_readings=evidence.compact_life_readings,
        route_hud=evidence.slots,
        provenance=dict(
            media_sha256="clip",
            matched_replay_positions_used=False,
            timeline_producer=producer,
        ),
    )
    feed = dict(asset_id="clip", round_uid="round", status="scanned", events=[])
    return raw, deepcopy(base), source, feed, []


class TestCompactOverlay(TestCase):
    def test_position_and_owner_grid_are_immutable(self):
        raw, v, s, feed, deaths = grid()
        raw["compact_life_readings"].pop()
        backup = deepcopy(raw)
        before = deepcopy(v)
        result = apply_readings(raw, v, s, feed, deaths)
        self.assertEqual(result["updated_player_frames"], 8)
        for i, f in enumerate(v["frames"]):
            if i < 8:
                p = before["frames"][i]["players"][7]
                p.update(
                    life_state="alive",
                    life_observed_at_ms=(i // 4) * 200,
                    life_source="named_compact_red_bar",
                )
                p.pop("conditional_alive")
        self.assertEqual(before, v)
        self.assertEqual(raw, backup)
        self.assertFalse(
            apply_readings(raw, v, s, feed, deaths)["updated_player_frames"]
        )

    def test_protect_priors_and_existing_life(self):
        args = grid()
        rows = args[1]["frames"]
        rows[0]["players"][7]["position_source"] = "prior_only"
        rows[2]["players"][7].update(life_state="alive", life_observed_at_ms=99)
        rows[4]["players"][7].update(provenance=dict(human_confirmed=True))
        apply_readings(*args)
        self.assertEqual(rows[0]["players"][7]["life_state"], "unknown")
        self.assertEqual(rows[1]["players"][7]["life_state"], "alive")
        self.assertEqual(rows[2]["players"][7]["life_observed_at_ms"], 99)
        self.assertEqual(rows[4]["players"][7]["life_state"], "unknown")

    def test_prior_death_and_return_veto(self):
        for reason in ("feed", "special", "resolved", "raw", "revival"):
            with self.subTest(reason=reason):
                raw, v, s, feed, deaths = grid()
                event = dict(
                    player_uid="7",
                    video_ms=1800,
                    readings=[dict(player_uid="7", video_ms=1150)],
                )
                if reason == "feed":
                    feed["events"] = [event]
                if reason == "special":
                    feed["special_banners"] = [event]
                if reason == "resolved":
                    deaths.append(dict(player_uid="7", video_ms=1800, dead_from_ms=900))
                if reason == "raw":
                    raw["frames"][-1]["players"][7]["life_state"] = "dead"
                if reason == "revival":
                    v["frames"][-1]["players"][7]["verified_life_return"] = True
                self.assertFalse(
                    apply_readings(raw, v, s, feed, deaths)["updated_player_frames"]
                )

    def test_two_uninterrupted_samples_required(self):
        for change in (
            "cut",
            "replay",
            "missing_name",
            "duplicate",
            "wrong_slot",
            "off_grid",
            "weak",
            "one",
        ):
            with self.subTest(change=change):
                raw, v, s, feed, deaths = grid()
                readings = raw["compact_life_readings"]
                readings.pop()
                if change == "one":
                    readings.pop()
                if change == "weak":
                    readings[1]["strict_red_fraction"] = 0.5
                if change == "replay":
                    v["frames"][1]["validity"]["broadcast_replay"] = True
                if change == "cut":
                    raw["frames"][2]["validity"]["cut"] = True
                if change == "missing_name":
                    raw["route_hud"][1]["hud_life"]["slots"] = []
                if change == "duplicate":
                    readings.append(dict(readings[1]))
                if change == "wrong_slot":
                    readings[0]["slot_index"] = 1
                if change == "off_grid":
                    readings[1]["video_ms"] += 0.5
                self.assertEqual(
                    apply_readings(raw, v, s, feed, deaths)["updated_player_frames"], 0
                )

    def test_strict_neighbor_and_deadline(self):
        raw, v, s, feed, deaths = grid()
        del raw["compact_life_readings"][1:]
        raw["frames"][4]["players"][7].update(
            life_state="alive", life_observed_at_ms=200
        )
        self.assertEqual(
            apply_readings(raw, v, s, feed, deaths)["updated_player_frames"], 4
        )
        self.assertEqual(v["frames"][4]["players"][7]["life_state"], "unknown")

    def test_unsupported_input_bypasses_confirmation(self):
        for case in ("supplied", "alias", "feed", "source", "media", "pov", "roster"):
            with self.subTest(case=case):
                raw, v, s, feed, deaths = grid()
                if case == "supplied":
                    raw["provenance"]["timeline_producer"]["life_source"] = (
                        "supplied_hud"
                    )
                if case == "alias":
                    feed["unresolved_aliases"] = ["missing"]
                if case == "feed":
                    feed["status"] = "disabled"
                if case == "source":
                    s["hud_card_profile"] = "standard"
                if case == "media":
                    s["media_sha256"] = "replaced"
                if case == "pov":
                    v["minimap_team_uid"] = "A"
                if case == "roster":
                    v["roster"].reverse()
                before = deepcopy(v)
                self.assertEqual(
                    apply_readings(raw, v, s, feed, deaths)["status"], "unsupported"
                )
                self.assertEqual(v, before)

    def test_grid_mismatch_rejected_before_editing(self):
        args = grid()
        args[1]["frames"][-1]["video_ms"] += 1
        before = deepcopy(args[1])
        with self.assertRaisesRegex(ValueError, "presentation grid"):
            apply_readings(*args)
        self.assertEqual(before, args[1])
