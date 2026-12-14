import unittest
from dataclasses import replace

from airmouse.vision.fingers import FingerAnalyzer
from airmouse.vision.gestures import Gesture, GestureRecognizer
from synthetic_hands import open_palm, fist, pointing, two_fingers


class GestureRecognitionTests(unittest.TestCase):

    def setUp(self):
        self.analyzer = FingerAnalyzer()
        self.recognizer = GestureRecognizer(confirm_frames=3)

    def analyse(self, synthetic_hand):
        return self.analyzer.analyze_points(
            synthetic_hand.image,
            synthetic_hand.world,
            synthetic_hand.handedness,
            4 / 3,
        )

    def test_open_palm(self):
        hand = self.analyse(open_palm())
        self.assertTrue(hand.valid)
        self.assertEqual(self.recognizer.classify(hand), Gesture.OPEN_PALM)

    def test_fist(self):
        hand = self.analyse(fist())
        self.assertTrue(hand.valid)
        self.assertEqual(self.recognizer.classify(hand), Gesture.FIST)

    def test_pointing(self):
        hand = self.analyse(pointing())
        self.assertTrue(hand.valid)
        self.assertEqual(self.recognizer.classify(hand), Gesture.POINTING)

    def test_two_fingers(self):
        hand = self.analyse(two_fingers())
        self.assertTrue(hand.valid)
        self.assertEqual(self.recognizer.classify(hand), Gesture.TWO_FINGERS)

    def test_pinch_has_priority_over_pointing(self):
        hand = self.analyse(pointing())
        hand = replace(hand, pinch_distance=0.10)
        self.assertEqual(self.recognizer.classify(hand), Gesture.PINCH)

    def test_gesture_requires_three_frames(self):
        hand = self.analyse(open_palm())

        first = self.recognizer.update(hand)
        second = self.recognizer.update(hand)
        third = self.recognizer.update(hand)

        self.assertEqual(first.gesture, Gesture.NONE)
        self.assertEqual(second.gesture, Gesture.NONE)
        self.assertEqual(third.gesture, Gesture.OPEN_PALM)
        self.assertTrue(third.active)

    def test_none_releases_immediately(self):
        hand = self.analyse(open_palm())

        for _ in range(3):
            result = self.recognizer.update(hand)

        self.assertEqual(result.gesture, Gesture.OPEN_PALM)

        no_gesture = replace(hand, pose_confidence=0.0)
        result = self.recognizer.update(no_gesture)

        self.assertEqual(result.gesture, Gesture.NONE)
        self.assertFalse(result.active)

    def test_stale_hand_cannot_activate_gesture(self):
        hand = self.analyse(open_palm())
        stale = replace(hand, stale=True)

        result = self.recognizer.update(stale)

        self.assertEqual(result.gesture, Gesture.NONE)
        self.assertFalse(result.active)

    def test_invalid_hand_cannot_activate_gesture(self):
        hand = self.analyse(open_palm())
        invalid = replace(hand, valid=False)

        result = self.recognizer.update(invalid)

        self.assertEqual(result.gesture, Gesture.NONE)
        self.assertFalse(result.active)

    def test_pinch_requires_finite_distance(self):
        hand = self.analyse(pointing())
        hand = replace(hand, pinch_distance=float("nan"))

        self.assertEqual(self.recognizer.classify(hand), Gesture.POINTING)

    def test_reset_clears_active_gesture(self):
        hand = self.analyse(open_palm())
        for _ in range(3):
            self.recognizer.update(hand)

        self.recognizer.reset()

        self.assertEqual(
            self.recognizer.update(hand).gesture,
            Gesture.NONE,
        )


if __name__ == "__main__":
    unittest.main()
