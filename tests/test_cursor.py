import unittest

from airmouse.vision.cursor import CursorSmoother


class CursorSmootherTests(unittest.TestCase):
    def test_first_position_is_immediate(self):
        smoother = CursorSmoother()
        self.assertEqual(smoother.update(100, 200), (100.0, 200.0))

    def test_small_movement_is_smoothed(self):
        smoother = CursorSmoother(alpha=0.2, fast_alpha=0.6)
        smoother.update(0, 0)
        x, y = smoother.update(10, 0)
        self.assertGreater(x, 0)
        self.assertLess(x, 10)
        self.assertEqual(y, 0)

    def test_large_movement_uses_faster_response(self):
        smoother = CursorSmoother(alpha=0.2, fast_alpha=0.8)
        smoother.update(0, 0)
        x, _ = smoother.update(1000, 0)
        self.assertAlmostEqual(x, 800)

    def test_reset_makes_next_position_immediate(self):
        smoother = CursorSmoother()
        smoother.update(100, 100)
        smoother.reset()
        self.assertEqual(smoother.position, None)
        self.assertEqual(smoother.update(500, 400), (500.0, 400.0))

    def test_invalid_coordinates_are_rejected(self):
        smoother = CursorSmoother()
        for x, y in [
            (float("nan"), 0),
            (0, float("inf")),
            ("bad", 0),
            (True, 0),
        ]:
            with self.subTest(x=x, y=y):
                with self.assertRaises(ValueError):
                    smoother.update(x, y)

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            CursorSmoother(alpha=0)
        with self.assertRaises(ValueError):
            CursorSmoother(alpha=0.7, fast_alpha=0.5)
        with self.assertRaises(ValueError):
            CursorSmoother(responsive_distance=0)


if __name__ == "__main__":
    unittest.main()
