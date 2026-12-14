import unittest

from airmouse.core.config import FingerConfig
from airmouse.vision.fingers import FingerAnalyzer
from airmouse.vision.hand_types import Finger, FingerState, HandPose
from airmouse.vision.smoothing import HandAnalysisSmoother, StateStabilizer
from synthetic_hands import ASPECT, fist, open_palm, pointing


def analyse(h):
    return FingerAnalyzer().analyze_points(h.image, h.world, h.handedness, ASPECT)


class StabilizerTests(unittest.TestCase):
    def test_first_value_adopted_then_needs_confirmation(self):
        s = StateStabilizer[str](3)
        self.assertEqual(s.update("A"), "A")
        self.assertEqual(s.update("B"), "A")
        self.assertEqual(s.update("B"), "A")
        self.assertEqual(s.update("B"), "B")

    def test_single_frame_flicker_is_ignored(self):
        s = StateStabilizer[str](3)
        s.update("A")
        for v in ("B", "A", "B", "A", "A"):
            self.assertEqual(s.update(v), "A")

    def test_confirm_one_is_immediate(self):
        s = StateStabilizer[str](1)
        s.update("A")
        self.assertEqual(s.update("B"), "B")

    def test_invalid_arg_and_reset(self):
        with self.assertRaises(ValueError):
            StateStabilizer(0)
        s = StateStabilizer[int](2)
        s.update(1)
        s.reset()
        self.assertIsNone(s.value)


class SmootherTests(unittest.TestCase):
    def test_pose_flicker_suppressed_then_switch_accepted(self):
        sm = HandAnalysisSmoother(FingerConfig(smoothing_frames=3))
        for _ in range(3):
            out = sm.update(analyse(fist()))
        self.assertEqual(out.pose, HandPose.FIST)
        out = sm.update(analyse(open_palm()))          # one noisy frame
        self.assertEqual(out.pose, HandPose.FIST)
        self.assertEqual(out.states[Finger.INDEX], FingerState.DOWN)
        for _ in range(3):
            out = sm.update(analyse(open_palm()))
        self.assertEqual(out.pose, HandPose.OPEN_PALM)
        self.assertEqual(out.states[Finger.INDEX], FingerState.UP)

    def test_dropout_is_held_stale_then_reset(self):
        sm = HandAnalysisSmoother(FingerConfig(max_missing_frames=2))
        sm.update(analyse(pointing()))
        for _ in range(2):
            held = sm.update(None)
            self.assertTrue(held.stale)
            self.assertEqual(held.pose, HandPose.POINTING)
        self.assertIsNone(sm.update(None))       # grace exhausted
        self.assertIsNone(sm.update(None))
        fresh = sm.update(analyse(fist()))       # starts clean, no stale carry-over
        self.assertFalse(fresh.stale)
        self.assertEqual(fresh.pose, HandPose.FIST)

    def test_invalid_analysis_counts_as_missing(self):
        sm = HandAnalysisSmoother(FingerConfig(max_missing_frames=1))
        sm.update(analyse(fist()))
        bad = FingerAnalyzer().analyze_points(None)
        self.assertTrue(sm.update(bad).stale)
        self.assertIsNone(sm.update(bad))

    def test_no_hand_ever_returns_none(self):
        self.assertIsNone(HandAnalysisSmoother().update(None))
