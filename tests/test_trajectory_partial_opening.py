"""Synthetic visible-core and repeated-evidence checks. No real assets needed."""

from types import SimpleNamespace
import unittest

import numpy as np

from src.vod_enrichment import trajectory_partial_opening as partial


def fixture():
    rng = np.random.default_rng(148)
    roster = ["candidate", "peer", "third", "fourth", "last"]
    seeds = {uid: rng.integers(15, 240, (17, 17, 3), dtype=np.uint8) for uid in roster}
    images, obs, pool, bank = {}, {}, {}, {}
    for j, (uid, patch) in enumerate(seeds.items()):
        frame = np.zeros((54, 54, 3), np.uint8)
        frame[17:34, 17:34] = patch
        images[900 + j] = frame
        bank[uid] = [(900 + j, dict(center_px=(25, 25)))]
    yy, xx = np.mgrid[:54, :54]
    for t in range(0, 401, 80):
        frame = np.zeros((54, 54, 3), np.uint8)
        frame[17:34, 17:34] = seeds["candidate"]
        # The peer covers one side, leaving a contiguous visible crescent.
        frame[(xx - 32) ** 2 + (yy - 25) ** 2 <= 8**2] = [110, 20, 250]
        images[t] = frame
        pool[t] = [dict(center_px=(25, 25))]
        obs[t] = dict(
            detections=[dict(detection_id="p", center_px=(32, 25), detector_score=0.9)]
        )
    scene = SimpleNamespace(obs=obs, owners={"p": ["peer"]})
    return scene, pool, bank, images


class TestPartialOpening(unittest.TestCase):
    def setUp(self):
        self.scene, self.pool, self.bank, self.images = fixture()

    def match(self, uid="candidate"):
        return partial._prefix(self.scene, uid, self.pool, self.bank, 16, self.images)

    def test_unclaimed_visible_crescent_wins_against_all_teammates(self):
        hits = self.match()
        self.assertEqual(len(hits), 6)
        self.assertTrue(all(item[-1] >= 50 for item in hits))
        self.assertEqual(self.match("peer"), [])

    def test_same_appearance_is_not_distinguishable(self):
        self.images[901] = self.images[900].copy()
        self.assertEqual(self.match(), [])

    def test_mostly_hidden_portrait_rejected(self):
        for row in self.scene.obs.values():
            row["detections"][0]["center_px"] = (26, 25)
        self.assertEqual(self.match(), [])

    def test_temporal_gap_rejected(self):
        del self.pool[160], self.pool[240]
        self.assertEqual(self.match(), [])

    def test_two_matching_regions_rejected(self):
        self.pool[160] *= 2
        self.assertEqual(self.match(), [])

    def test_wrong_appearance_rejected(self):
        for t in self.pool:
            self.images[t] = self.images[903]
        self.assertEqual(self.match(), [])

    def test_clipped_crop_rejected(self):
        for t in self.pool:
            self.pool[t][0]["center_px"] = (8, 8)
        self.assertEqual(self.match(), [])

    def test_disabled_without_surface_or_on_player_view(self):
        for raw, surface in [({}, None), ({"minimap_team_uid": "T"}, object())]:
            self.assertEqual(
                partial.propose_partial_opening(
                    raw,
                    {},
                    surface=surface,
                    get_images=lambda _: self.fail("unnecessary decode"),
                )["proposals"],
                [],
            )


if __name__ == "__main__":
    unittest.main()
