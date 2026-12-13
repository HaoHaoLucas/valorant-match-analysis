"""Order statistics for the native portrait-to-marker transition."""

import unittest
import numpy as np

from src.vod_enrichment.trajectory_route_death_transitions import _third_largest


class CrossSupportTests(unittest.TestCase):
    def test_reference_order_statistic_including_ties_and_strides(self):
        rng = np.random.default_rng(35)
        for n in (3, 4, 5, 8, 23, 81):
            with self.subTest(n=n):
                data = rng.integers(-5, 6, size=(n, 31, 23)).astype(np.float32)
                data[:, :, 0] = -9
                data[:, 0, :] = 3
                data[-2:, :, 2] = 12
                previous = data.copy()
                frames = [frame[:, ::2] for frame in data]
                expected = np.partition(np.stack(frames), -3, axis=0)[-3]
                actual = _third_largest(frames)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(actual.dtype, data.dtype)
                self.assertFalse(np.shares_memory(data, actual))
                np.testing.assert_array_equal(previous, data)
