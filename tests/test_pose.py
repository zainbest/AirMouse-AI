import unittest

from airmouse.vision.hand_types import Finger as F, FingerState as S, HandPose as P
from airmouse.vision.pose import classify_pose

U, D, X = S.UP, S.DOWN, S.UNKNOWN


def st(thumb, i, m, r, p):
    return {F.THUMB: thumb, F.INDEX: i, F.MIDDLE: m, F.RING: r, F.PINKY: p}


class PoseRuleTests(unittest.TestCase):
    def test_rule_table(self):
        cases = [
            (st(U, U, U, U, U), P.OPEN_PALM), (st(D, U, U, U, U), P.OPEN_PALM),
            (st(D, D, D, D, D), P.FIST),
            (st(U, D, D, D, D), P.UNKNOWN),                  # thumbs-up is not a fist
            (st(D, U, D, D, D), P.POINTING), (st(U, U, D, D, D), P.POINTING),
            (st(D, U, U, D, D), P.TWO_FINGERS), (st(U, U, U, D, D), P.TWO_FINGERS),
            (st(D, U, U, U, D), P.UNKNOWN),                  # three fingers: not a defined pose
            (st(D, D, U, D, D), P.UNKNOWN),                  # middle finger only
            (st(D, U, D, U, D), P.UNKNOWN), (st(D, D, D, D, U), P.UNKNOWN),
            (st(D, U, U, U, U), P.OPEN_PALM),
        ]
        for states, expected in cases:
            with self.subTest(states=states):
                self.assertEqual(classify_pose(states).pose, expected)

    def test_unknown_finger_state_is_unknown_pose(self):
        for finger in F:
            states = st(D, U, D, D, D)
            states[finger] = X
            with self.subTest(finger=finger):
                result = classify_pose(states)
                if finger == F.THUMB:
                    self.assertEqual(result.pose, P.POINTING)   # thumb is free for POINTING
                else:
                    self.assertEqual(result.pose, P.UNKNOWN)

    def test_missing_keys_and_empty(self):
        self.assertEqual(classify_pose({}).pose, P.UNKNOWN)
        self.assertEqual(classify_pose({F.INDEX: U}).pose, P.UNKNOWN)

    def test_low_confidence_rejects(self):
        states = st(D, U, D, D, D)
        good = {f: 1.0 for f in F}
        weak = {**good, F.RING: 0.05}
        self.assertEqual(classify_pose(states, good).pose, P.POINTING)
        self.assertEqual(classify_pose(states, weak, 0.15).pose, P.UNKNOWN)
        self.assertAlmostEqual(classify_pose(states, weak, 0.01).confidence, 0.05)

    def test_thumb_confidence_only_matters_for_fist(self):
        shaky_thumb = {f: 1.0 for f in F}
        shaky_thumb[F.THUMB] = 0.0
        self.assertEqual(classify_pose(st(D, U, D, D, D), shaky_thumb).pose, P.POINTING)
        self.assertEqual(classify_pose(st(D, D, D, D, D), shaky_thumb).pose, P.UNKNOWN)
