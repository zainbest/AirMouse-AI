import math
import unittest

import numpy as np

from airmouse.vision.geometry import angle_at, clamp01, distance, ramp, unit


class GeometryTests(unittest.TestCase):
    def test_angle_straight_right_and_folded(self):
        self.assertAlmostEqual(angle_at([0, 0, 0], [1, 0, 0], [2, 0, 0]), 180.0, places=6)
        self.assertAlmostEqual(angle_at([1, 0, 0], [0, 0, 0], [0, 1, 0]), 90.0, places=6)
        self.assertAlmostEqual(angle_at([1, 0, 0], [0, 0, 0], [1, 0, 0]), 0.0, places=4)

    def test_angle_degenerate_is_nan(self):
        self.assertTrue(math.isnan(angle_at([1, 1, 1], [1, 1, 1], [2, 2, 2])))

    def test_angle_is_rotation_and_scale_invariant(self):
        a, b, c = np.array([1.0, 0, 0]), np.zeros(3), np.array([0.3, 0.9, 0.2])
        rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
        self.assertAlmostEqual(angle_at(a, b, c), angle_at(5 * a @ rot.T, b, 5 * c @ rot.T), places=6)

    def test_distance(self):
        self.assertAlmostEqual(distance([0, 0, 0], [3, 4, 0]), 5.0)

    def test_unit(self):
        self.assertIsNone(unit([0, 0, 0]))
        self.assertAlmostEqual(float(np.linalg.norm(unit([3, 4, 12]))), 1.0)

    def test_ramp_and_clamp(self):
        self.assertEqual(ramp(0.0, 1.0, 2.0), 0.0)
        self.assertEqual(ramp(5.0, 1.0, 2.0), 1.0)
        self.assertAlmostEqual(ramp(1.5, 1.0, 2.0), 0.5)
        self.assertTrue(math.isnan(ramp(math.nan, 0, 1)))
        self.assertEqual(clamp01(-3), 0.0)
        self.assertEqual(clamp01(3), 1.0)
