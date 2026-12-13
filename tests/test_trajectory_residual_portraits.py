"""Standalone negative controls for the optional residual portrait measurement."""

import unittest
from types import SimpleNamespace as Obj
from src.vod_enrichment import trajectory_residual_portraits as detector


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.times = [0, 70, 140, 210, 300, 370, 440]
        self.scene = Obj(
            times=self.times,
            index={t: i for i, t in enumerate(self.times)},
            continuous=lambda times, u: True,
        )
        self.points = [
            dict(
                t=t,
                peer="a",
                pos=[30.0, 20.0],
                fit=0.87,
                core=20,
                err=15.0,
                ce=8.0,
                nch=9,
                lead=21.0,
            )
            for t in self.times
        ]

    def check(self, rows, **kw):
        return detector.runs(self.scene, "candidate", rows, **kw)

    def test_five_times_and_three_hundred_ms(self):
        self.assertEqual(len(self.check(self.points[:5])), 1)
        self.assertFalse(self.check(self.points[:4]))
        self.assertFalse(self.check(self.points[2:6] + [self.points[2]]))

    def test_other_foreground_is_not_the_same_series(self):
        self.points[3:] = [dict(r, peer="b") for r in self.points[3:]]
        self.assertFalse(self.check(self.points))

    def test_life_change_in_either_player(self):
        for actor in ("candidate", "a"):
            self.scene.continuous = lambda times, u: u != actor
            self.assertFalse(self.check(self.points))

    def test_colorless_shape_only(self):
        self.assertFalse(self.check([dict(r, nch=3) for r in self.points]))

    def test_close_runner_up(self):
        self.assertFalse(self.check([dict(r, lead=9) for r in self.points]))

    def test_late_jump_is_not_smooth(self):
        for r in self.points[-2:]:
            r["pos"] = [34.0, 22.0]
        self.assertEqual(len(self.check(self.points)[0]["witnesses"]), 5)

    def test_duplicate_pts_does_not_inflate_support(self):
        self.assertFalse(self.check([self.points[0]] * 8 + [self.points[-1]]))

    def test_reference_closure_is_transitive(self):
        def state(oid, refs):
            return dict(observation_ids=[oid], identity_support_ids=refs)

        frames = {
            1: {"players": [state("a", [])]},
            2: {"players": [state("b", ["a"])]},
            3: {"players": [state("c", ["b"])]},
        }
        scene = Obj(
            ot=[1, 2, 3],
            tm=frames,
            dets={i: (t, dict(center_plot=[30, 20])) for t, i in enumerate("abc", 1)},
        )
        self.assertEqual(
            detector.excluded(scene, Obj(distance_at=lambda p: 0), {"a"}), set("abc")
        )

    def test_blocked_gallery(self):
        q = Obj(bank={"x": (None, None, ["bad"])})
        self.assertEqual(detector.visible_witnesses(q, None, {"bad"}), [])


if __name__ == "__main__":
    unittest.main()
