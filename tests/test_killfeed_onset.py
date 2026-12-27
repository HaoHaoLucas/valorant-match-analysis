"""A banner's animation, confirmed name and life evidence have distinct times."""
from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.vod_enrichment import killfeed_onset as feed

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None


@unittest.skipIf(cv2 is None or np is None, "requires OpenCV and NumPy")
class KillfeedOnsetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "media"
        path.write_bytes(b"recording")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.source = dict(media_path=str(path), media_sha256=digest, map_id="map",
                           registration=dict(native_size=[1280, 720]))
        self.frames = [dict(video_ms=i * 33, round_uid="map-r003", view_valid=True)
                       for i in range(81)]
        self.events = []
        self.raw = dict(asset_id="asset", map_uid="map", provenance=dict(media_sha256=digest),
                        frames=self.frames, killfeed_evidence=dict(status="scanned", asset_id="asset",
                        round_uid="map-r003", events=self.events,
                        killfeed_layout=dict(rect=[1470, 90, 450, 240])))
        self.blank = np.zeros((240, 450, 3), np.uint8)
        self.images = {}
        rng = np.random.default_rng(32)
        # Simultaneous eliminations share all the imagery to the left.
        self.attacker = rng.integers(20, 200, (23, 230, 3), dtype=np.uint8)
        self.victims = {p: rng.integers(20, 200, (23, 128, 3), dtype=np.uint8)
                        for p in ("A", "B")}

    def strips(self, path, start, stop, rect, size, decode_threads):
        for i in range(81):
            if start <= i * 33 < stop and self.images.get(i, self.blank) is not None:
                yield i * 33, self.images.get(i, self.blank)

    def banner(self, uid, start, stop, row, *, entry=True):
        y = feed._ROW_CENTERS[row]
        for i in range(start, stop):
            image = self.images.setdefault(i, self.blank.copy())
            if entry and i < start + 2:
                image[y - 11:y + 12, 60:430] = (89, 78, 215)
            else:
                image[y - 11:y + 12, 70:300] = self.attacker
                image[y - 11:y + 12, 300:428] = self.victims[uid]

    def named(self, uid, first, row):
        reads = [dict(player_uid=uid, video_ms=i * 33, row=row, color="teal")
                 for i in (first, first + 4)]
        self.events.append(dict(player_uid=uid, video_ms=first * 33, readings=reads,
                                source="named_opponent_killfeed"))

    def run_feed(self):
        with patch.object(feed, "_strips", self.strips):
            return feed.banner_episodes(self.raw, self.source)

    def standard(self):
        self.banner("A", 30, 50, 0)
        self.named("A", 36, 0)

    def test_ocr_and_onset_share_the_strip_without_retaining_video_frames(self):
        for h, w in ((720, 1280), (1080, 1920), (1440, 2560)):
            with self.subTest(height=h):
                image = np.random.default_rng(1).integers(0, 256, (h, w, 3), dtype=np.uint8)
                rect = (1467, 99, 450, 240)
                ref = image[round(99*h/1080):round(339*h/1080),
                            round(1467*w/1920):round(1917*w/1920)]
                with patch.object(feed, "frames", return_value=[(11, image)]):
                    (t, got), = feed._strips(None, 0, 20, rect, (w, h), 1)
                self.assertEqual(t, 11)
                self.assertFalse(np.shares_memory(got, image))
                np.testing.assert_array_equal(got, cv2.resize(ref, (450, 240)))

    def test_preserves_original_and_named_read_and_dates_native_entry(self):
        self.standard()
        self.events[0]["video_ms"] = 33 * 33  # legacy sparse backfill
        before = deepcopy(self.raw)
        episode, = self.run_feed()
        self.assertIsNone(episode["reason"])
        self.assertEqual([episode[k] for k in ("previous_ms", "onset_ms", "first_matched_ms",
                                              "original_ms", "first_read_ms")],
                         [i * 33 for i in (29, 30, 32, 33, 36)])
        self.assertEqual(self.raw, before)

    def test_late_duplicate_survives_scroll_light_change_and_hud_cut(self):
        self.banner("A", 30, 47, 2)
        self.banner("A", 47, 73, 0, entry=False)
        self.images[51] += 40
        self.images[52] = self.blank
        self.frames[52].update(view_valid=False, cut=True)
        self.named("A", 36, 2)
        self.named("A", 60, 0)
        combined, = self.run_feed()
        self.assertIsNone(combined["reason"])
        self.assertEqual(combined["event_indices"], [0, 1])
        self.assertEqual(combined["bridged_ms"], [52 * 33])
        self.assertEqual(combined["row_changes"], [dict(video_ms=47 * 33, from_row=2, to_row=0)])
        self.events.pop()
        first, = self.run_feed()
        self.assertEqual(first["onset_ms"], combined["onset_ms"])
        self.assertEqual(first["first_read_ms"], combined["first_read_ms"])

    def test_simultaneous_kills_same_attacker_are_distinct(self):
        for row, uid in enumerate(("A", "B")):
            self.banner(uid, 30, 60, row)
            self.named(uid, 37, row)
        a, b = self.run_feed()
        self.assertEqual((a["player_uid"], b["player_uid"]), ("A", "B"))
        self.assertEqual((a["onset_ms"], b["onset_ms"]), (990, 990))
        self.assertNotEqual(a["onset_row"], b["onset_row"])

    def test_revived_player_with_same_killer_is_not_a_duplicate(self):
        self.standard()
        self.banner("A", 57, 75, 0)
        self.named("A", 65, 0)
        first, second = self.run_feed()
        self.assertEqual([first["onset_ms"], second["onset_ms"]], [990, 57 * 33])
        self.assertEqual([first["event_indices"], second["event_indices"]], [[0], [1]])

    def test_same_pixels_with_conflicting_names_provide_no_clock_anchor(self):
        self.standard()
        self.named("B", 39, 0)
        a, b = self.run_feed()
        self.assertEqual([e["reason"] for e in (a, b)], ["conflicting_identities"] * 2)

    def test_indistinguishable_rows_are_ambiguous(self):
        self.standard()
        self.banner("A", 30, 50, 1)
        episode, = self.run_feed()
        self.assertIsNotNone(episode["reason"])
        self.assertIsNone(episode["onset_ms"])

    def test_no_entry_or_uniform_full_screen_flash_is_not_an_onset(self):
        self.banner("A", 32, 50, 0, entry=False)
        self.named("A", 36, 0)
        for flash in (False, True):
            with self.subTest(flash=flash):
                if flash:
                    self.images[31] = self.blank.copy()
                    self.images[31][:] = (89, 78, 215)
                episode, = self.run_feed()
                self.assertEqual(episode["reason"], "lost_banner")
                self.assertIsNone(episode["onset_ms"])

    def test_lost_frames_are_not_an_ordinary_one_frame_observer_cut(self):
        self.standard()
        for mode in ("missing", "metadata_gap", "two_blank", "unexplained", "missing_confirmation"):
            with self.subTest(mode=mode):
                before = deepcopy(self.raw)
                images = self.images.copy()
                if mode == "missing":
                    self.images[34] = None
                elif mode == "metadata_gap":
                    self.frames.pop(34)
                elif mode == "two_blank":
                    for k in (33, 34):
                        self.frames[k]["view_valid"] = False
                        self.images[k] = self.blank
                elif mode == "unexplained":
                    self.images[34] = self.blank
                else:
                    self.images[39] = None
                episode, = self.run_feed()
                self.assertIsNotNone(episode["reason"])
                self.assertIsNone(episode["onset_ms"])
                self.raw, self.frames, self.images = before, before["frames"], images

    def test_known_non_live_boundaries_are_never_bridged(self):
        self.standard()
        for k in (29, 31, 34, 36, 38):
            with self.subTest(frame=k):
                self.frames[k].update(view_valid=False, validity={"broadcast_replay": True})
                episode, = self.run_feed()
                self.assertIsNotNone(episode["reason"])
                self.assertIsNone(episode["onset_ms"])
                self.frames[k].update(view_valid=True, validity={})
        self.raw["broadcast_replay_intervals_ms"] = [[34 * 33 + 1, 34 * 33 + 2]]
        self.assertIsNotNone(self.run_feed()[0]["reason"])

    def test_does_not_join_two_reads_across_replay(self):
        self.banner("A", 30, 75, 0)
        self.named("A", 36, 0)
        self.named("A", 63, 0)
        self.raw["broadcast_replay_intervals_ms"] = [[50 * 33, 52 * 33]]
        first, second = self.run_feed()
        self.assertEqual(first["onset_ms"], 990)
        self.assertIsNone(second["onset_ms"])
        self.assertIsNotNone(second["reason"])

    def test_wrong_file_source_and_raw_digest_are_all_rejected(self):
        self.standard()
        for obj in (self.source, self.raw["provenance"]):
            with patch.dict(obj, media_sha256="0" * 64), self.assertRaisesRegex(ValueError, "media"):
                self.run_feed()
        Path(self.source["media_path"]).write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "media"):
            self.run_feed()

    def test_strip_and_dimensions_use_the_current_round_layout(self):
        self.standard()
        layout = dict(registration={"native_size": [1920, 1080]},
                      killfeed_layout=deepcopy(self.raw["killfeed_evidence"]["killfeed_layout"]))
        self.source.update(killfeed_layout=None, round_layouts={"3": layout, "4": {"killfeed_layout": None}})
        original = deepcopy(self.source)
        with patch.object(feed, "_strips", wraps=self.strips) as strips:
            self.assertEqual(feed.banner_episodes(self.raw, self.source)[0]["onset_ms"], 990)
            self.assertEqual(strips.call_args.args[4], (1920, 1080))
        self.assertEqual(self.source, original)
        layout["killfeed_layout"] = None
        with self.assertRaisesRegex(ValueError, "layout"):
            self.run_feed()

    def test_rejects_wrong_geometry_provenance_and_impossible_timestamps(self):
        self.standard()
        for obj, change in ((self.frames[2], {"round_uid": "wrong"}),
                            (self.raw["killfeed_evidence"], {"asset_id": "wrong"}),
                            (self.source, {"killfeed_layout": None}),
                            (self.frames[3], {"video_ms": float("nan")}),
                            (self.frames[3], {"video_ms": 33}),
                            (self.events[0], {"readings": []}),
                            (self.events[0]["readings"][0], {"video_ms": float("inf")})):
            with self.subTest(change=change), patch.dict(obj, change), self.assertRaises(ValueError):
                self.run_feed()
        with patch.object(feed, "frames", return_value=[(990, self.blank)]):
            with self.assertRaisesRegex(ValueError, "dimensions"):
                feed.banner_episodes(self.raw, self.source)

    def test_empty_scan_needs_no_decode(self):
        with patch.object(feed, "frames", side_effect=AssertionError("unexpected decode")):
            self.assertEqual(feed.banner_episodes(self.raw, self.source), [])
