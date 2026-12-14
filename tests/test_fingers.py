import math
import unittest

import numpy as np

from airmouse.core.config import FingerConfig
from airmouse.vision.fingers import FingerAnalyzer
from airmouse.vision.hand_types import Finger as F, FingerState as S, HandDirection, HandPose as P, PalmFacing
from airmouse.vision.landmarks import Handedness
from synthetic_hands import ASPECT, fist, make_hand, open_palm, pointing, two_fingers

U, D = S.UP, S.DOWN
ANALYZER = FingerAnalyzer()

# name -> (factory, expected thumb/index/middle/ring/pinky, expected pose)
POSES = {
    "open_palm":          (lambda **k: open_palm(**k),                (U, U, U, U, U), P.OPEN_PALM),
    "fist":               (lambda **k: fist(**k),                     (D, D, D, D, D), P.FIST),
    "pointing":           (lambda **k: pointing(**k),                 (D, U, D, D, D), P.POINTING),
    "pointing_thumb_out": (lambda **k: pointing("extended", **k),     (U, U, D, D, D), P.POINTING),
    "two_fingers":        (lambda **k: two_fingers(**k),              (D, U, U, D, D), P.TWO_FINGERS),
    "two_fingers_thumb":  (lambda **k: two_fingers("extended", **k),  (U, U, U, D, D), P.TWO_FINGERS),
    "palm_thumb_tucked":  (lambda **k: make_hand({}, "tucked", **k),  (D, U, U, U, U), P.OPEN_PALM),
}


def run(h, world=True, aspect=ASPECT):
    return ANALYZER.analyze_points(h.image, h.world if world else None, h.handedness, aspect)


def states_of(r):
    return tuple(r.states[f] for f in F)


class FingerStateTests(unittest.TestCase):
    def check(self, name, hand, world=True, msg=""):
        _, expected_states, expected_pose = POSES[name]
        r = run(hand, world)
        self.assertTrue(r.valid, msg)
        self.assertEqual(states_of(r), expected_states, f"{name} {msg}")
        self.assertEqual(r.pose, expected_pose, f"{name} {msg}")

    def test_all_five_fingers_right_hand(self):
        for name, (factory, *_) in POSES.items():
            with self.subTest(pose=name):
                self.check(name, factory())

    def test_all_five_fingers_left_hand(self):
        for name, (factory, *_) in POSES.items():
            with self.subTest(pose=name):
                h = factory(left=True)
                self.assertEqual(h.handedness, Handedness.LEFT)
                self.check(name, h)

    def test_back_of_hand_gives_same_states(self):
        for name, (factory, *_) in POSES.items():
            for left in (False, True):
                with self.subTest(pose=name, left=left):
                    self.check(name, factory(back=True, left=left))

    def test_in_plane_rotation_all_directions(self):
        for roll in (-135, -90, -45, 30, 45, 90, 135, 180):
            for name, (factory, *_) in POSES.items():
                for left in (False, True):
                    with self.subTest(roll=roll, pose=name, left=left):
                        self.check(name, factory(roll_deg=roll, left=left))

    def test_pitch_and_yaw_tilts(self):
        for pitch, yaw in ((35, 0), (-35, 0), (0, 30), (0, -30), (25, 25)):
            for name, (factory, *_) in POSES.items():
                with self.subTest(pitch=pitch, yaw=yaw, pose=name):
                    self.check(name, factory(pitch_deg=pitch, yaw_deg=yaw))

    def test_hand_size_does_not_matter(self):
        for scale in (0.6, 0.8, 1.3):
            for name, (factory, *_) in POSES.items():
                with self.subTest(scale=scale, pose=name):
                    self.check(name, factory(scale=scale))

    def test_image_landmarks_only(self):
        """No world landmarks: image coordinates with aspect-ratio correction must also work."""
        for name, (factory, *_) in POSES.items():
            for roll in (0, 90, 200):
                with self.subTest(pose=name, roll=roll):
                    self.check(name, factory(roll_deg=roll), world=False)

    def test_robust_to_landmark_noise(self):
        for name, (factory, *_) in POSES.items():
            for seed in range(15):
                with self.subTest(pose=name, seed=seed):
                    self.check(name, factory(noise_m=0.002, seed=seed), msg=f"seed={seed}")

    def test_thumb_alongside_hand_is_down(self):
        r = run(make_hand({}, "side"))
        self.assertEqual(r.states[F.THUMB], D)
        self.assertEqual(r.pose, P.OPEN_PALM)

    def test_partial_curl_is_ambiguous_not_a_confident_pose(self):
        h = make_hand({"index": 0.5, "middle": 1, "ring": 1, "pinky": 1}, "tucked")
        r = run(h)
        self.assertTrue(r.valid)
        self.assertLess(r.finger(F.INDEX).confidence, 0.5)
        self.assertEqual(r.pose, P.UNKNOWN)

    def test_extension_is_monotonic_with_curl(self):
        values = [run(make_hand({"index": c, "middle": 1, "ring": 1, "pinky": 1}, "tucked")).finger(F.INDEX).extension
                  for c in np.linspace(0, 1, 9)]
        self.assertTrue(all(a >= b - 1e-9 for a, b in zip(values, values[1:])), values)
        self.assertGreater(values[0], 0.9)
        self.assertLess(values[-1], 0.1)

    def test_every_valid_finger_is_up_or_down(self):
        for factory, *_ in POSES.values():
            r = run(factory())
            self.assertEqual(len(r.fingers), 5)
            for fa in r.fingers:
                self.assertIn(fa.state, (U, D))
                self.assertTrue(0.0 <= fa.extension <= 1.0)
                self.assertTrue(0.0 <= fa.confidence <= 1.0)


class MeasurementTests(unittest.TestCase):
    def test_joint_angles(self):
        straight, curled = run(open_palm()), run(fist())
        self.assertGreater(straight.finger(F.INDEX).joint_angles[1], 170)  # PIP of a straight finger
        self.assertLess(curled.finger(F.INDEX).joint_angles[1], 100)
        self.assertEqual(len(straight.finger(F.INDEX).joint_angles), 3)
        self.assertEqual(len(straight.finger(F.THUMB).joint_angles), 2)

    def test_normalised_distances_are_scale_invariant(self):
        a, b = run(fist(scale=0.7)), run(fist(scale=1.4))
        self.assertAlmostEqual(a.pinch_distance, b.pinch_distance, places=4)
        self.assertAlmostEqual(a.finger(F.INDEX).tip_to_wrist, b.finger(F.INDEX).tip_to_wrist, places=4)
        self.assertAlmostEqual(a.finger(F.INDEX).tip_to_base, b.finger(F.INDEX).tip_to_base, places=4)

    def test_extended_finger_reaches_farther_than_curled(self):
        up, down = run(open_palm()), run(fist())
        self.assertGreater(up.finger(F.MIDDLE).tip_to_wrist, 1.7)
        self.assertLess(down.finger(F.MIDDLE).tip_to_wrist, 1.2)
        self.assertGreater(up.pinch_distance, down.pinch_distance)

    def test_palm_size_positive_and_spread_finite(self):
        r = run(two_fingers())
        self.assertGreater(r.palm_size, 0.05)
        self.assertTrue(math.isfinite(r.index_middle_spread))


class PalmOrientationTests(unittest.TestCase):
    def test_facing_front_and_back_both_hands(self):
        table = [(False, False, PalmFacing.FRONT), (False, True, PalmFacing.BACK),
                 (True, False, PalmFacing.FRONT), (True, True, PalmFacing.BACK)]
        for left, back, expected in table:
            for roll in (0, 70, 180, -100):
                with self.subTest(left=left, back=back, roll=roll):
                    r = run(open_palm(left=left, back=back, roll_deg=roll))
                    self.assertEqual(r.palm.facing, expected)

    def test_wrong_handedness_label_flips_facing(self):
        """Documents that facing relies on the handedness label being correct."""
        h = open_palm(label=Handedness.LEFT)  # a right hand labelled LEFT
        self.assertEqual(run(h).palm.facing, PalmFacing.BACK)
        self.assertEqual(run(h).pose, P.OPEN_PALM)  # finger states do NOT depend on the label

    def test_unknown_handedness(self):
        r = run(open_palm(label=Handedness.UNKNOWN))
        self.assertEqual(r.palm.facing, PalmFacing.UNKNOWN)
        self.assertEqual(r.pose, P.OPEN_PALM)

    def test_edge_on_is_side(self):
        r = run(open_palm(yaw_deg=90))
        self.assertEqual(r.palm.facing, PalmFacing.SIDE)

    def test_rotation_and_direction(self):
        table = [(0, HandDirection.UP), (90, HandDirection.RIGHT), (-90, HandDirection.LEFT),
                 (180, HandDirection.DOWN), (40, HandDirection.UP), (-130, HandDirection.LEFT)]
        for roll, direction in table:
            with self.subTest(roll=roll):
                r = run(open_palm(roll_deg=roll))
                self.assertEqual(r.palm.direction, direction)
                diff = (r.palm.rotation_deg - roll + 180) % 360 - 180
                self.assertLess(abs(diff), 6.0)  # synthetic palm axis is ~2.5 degrees off vertical

    def test_normal_is_unit_and_flips_with_back(self):
        front, back = run(open_palm()).palm.normal, run(open_palm(back=True)).palm.normal
        self.assertAlmostEqual(float(np.linalg.norm(front)), 1.0, places=5)
        self.assertLess(front[2] * back[2], 0)


class InvalidInputTests(unittest.TestCase):
    def assert_invalid(self, r):
        self.assertFalse(r.valid)
        self.assertEqual(r.pose, P.UNKNOWN)
        self.assertEqual(r.pose_confidence, 0.0)
        self.assertEqual(r.fingers, ())
        self.assertTrue(all(s == S.UNKNOWN for s in r.states.values()))
        self.assertEqual(r.fingers_up, 0)

    def test_none_and_garbage_types(self):
        for bad in (None, "hand", 5, [], [[1, 2, 3]] * 21 + [[1]], object()):
            with self.subTest(bad=repr(bad)[:30]):
                self.assert_invalid(ANALYZER.analyze_points(bad))

    def test_wrong_shapes(self):
        for shape in ((20, 3), (21, 2), (21,), (1, 21, 3), (0, 3)):
            with self.subTest(shape=shape):
                self.assert_invalid(ANALYZER.analyze_points(np.zeros(shape)))

    def test_nan_and_inf(self):
        h = open_palm()
        for poison in (np.nan, np.inf, -np.inf):
            pts = h.image.copy()
            pts[7, 1] = poison
            with self.subTest(poison=poison):
                self.assert_invalid(ANALYZER.analyze_points(pts))

    def test_collapsed_and_scattered_landmarks(self):
        self.assert_invalid(ANALYZER.analyze_points(np.full((21, 3), 0.5)))
        pts = open_palm().image.copy()
        pts[8] = [0.95, 0.02, 0.0]      # one landmark flung across the frame
        pts[20] = [0.02, 0.98, 0.0]
        self.assert_invalid(ANALYZER.analyze_points(pts, None, Handedness.RIGHT, ASPECT))
        rng = np.random.default_rng(1)
        for _ in range(20):
            self.assert_invalid(ANALYZER.analyze_points(rng.random((21, 3)), None, Handedness.RIGHT, ASPECT))

    def test_bad_world_falls_back_to_image(self):
        h = fist()
        bad_world = h.world.copy()
        bad_world[3, 0] = np.nan
        r = ANALYZER.analyze_points(h.image, bad_world, h.handedness, ASPECT)
        self.assertTrue(r.valid)
        self.assertEqual(r.pose, P.FIST)

    def test_bad_aspect_ratio_uses_default(self):
        h = pointing()
        for aspect in (None, 0, -1, math.nan, math.inf):
            with self.subTest(aspect=aspect):
                r = ANALYZER.analyze_points(h.image, None, h.handedness, aspect)
                self.assertTrue(r.valid)
                self.assertEqual(r.pose, P.POINTING)

    def test_input_arrays_are_not_modified(self):
        h = pointing()
        before_i, before_w = h.image.copy(), h.world.copy()
        ANALYZER.analyze_points(h.image, h.world, h.handedness, ASPECT)
        np.testing.assert_array_equal(h.image, before_i)
        np.testing.assert_array_equal(h.world, before_w)

    def test_analyze_accepts_handlandmarks(self):
        for with_world in (True, False):
            r = ANALYZER.analyze(pointing().landmarks(with_world), ASPECT)
            self.assertEqual(r.pose, P.POINTING)

    def test_invalid_config_rejected(self):
        with self.assertRaises(Exception):
            FingerAnalyzer(FingerConfig(finger_up_threshold=2.0))

    def test_deterministic(self):
        h = two_fingers(noise_m=0.001, seed=3)
        a, b = run(h), run(h)
        self.assertEqual(states_of(a), states_of(b))
        self.assertEqual(a.pose_confidence, b.pose_confidence)
