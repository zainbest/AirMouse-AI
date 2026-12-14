"""Phase 2 -> Phase 3 integration with a fake landmarker (no camera, no model file)."""
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from airmouse.core.config import FingerConfig, HandConfig
from airmouse.vision.fingers import FingerAnalyzer
from airmouse.vision.hand_detector import HandDetector
from airmouse.vision.hand_types import HandPose
from airmouse.vision.overlay import draw_analysis, draw_hands
from airmouse.vision.smoothing import HandAnalysisSmoother
from synthetic_hands import ASPECT, fist, open_palm, pointing, two_fingers


class SequenceLandmarker:
    """Replays synthetic hands through the same interface MediaPipe exposes."""

    def __init__(self, hands):
        self.hands, self.i = hands, 0

    def detect_for_video(self, image, ts):
        h = self.hands[min(self.i, len(self.hands) - 1)]
        self.i += 1
        if h is None:
            return NS(hand_landmarks=[], hand_world_landmarks=[], handedness=[])
        pt = lambda arr: [NS(x=float(a), y=float(b), z=float(c)) for a, b, c in arr]
        return NS(hand_landmarks=[pt(h.image)], hand_world_landmarks=[pt(h.world)],
                  handedness=[[NS(category_name=h.handedness.value, score=0.97)]])

    def close(self):
        pass


class Phase3PipelineTests(unittest.TestCase):
    frame = np.zeros((480, 640, 3), np.uint8)

    def detector(self, hands):
        return HandDetector(Path("x.task"), HandConfig(), lambda p, c: SequenceLandmarker(hands))

    def test_detector_output_feeds_analyzer(self):
        cases = [(open_palm(), HandPose.OPEN_PALM), (fist(left=True), HandPose.FIST),
                 (pointing(roll_deg=90), HandPose.POINTING), (two_fingers(left=True, back=True), HandPose.TWO_FINGERS)]
        analyzer = FingerAnalyzer()
        det = self.detector([h for h, _ in cases])
        for i, (_, expected) in enumerate(cases):
            res = det.detect(self.frame, 100 + i)
            a = analyzer.analyze(res.hands[0], aspect_ratio=640 / 480)
            self.assertEqual(a.pose, expected)

    def test_sequence_with_dropout_and_flicker(self):
        analyzer, smoother = FingerAnalyzer(), HandAnalysisSmoother(FingerConfig(smoothing_frames=2, max_missing_frames=2))
        seq = [fist()] * 3 + [open_palm()] + [fist()] * 2 + [None, None, None, None]
        det = self.detector(seq)
        poses, stale = [], []
        for i in range(len(seq)):
            res = det.detect(self.frame, i + 1)
            a = analyzer.analyze(res.hands[0], 640 / 480) if res.hands else None
            out = smoother.update(a)
            poses.append(None if out is None else out.pose)
            stale.append(None if out is None else out.stale)
        self.assertEqual(poses[:6], [HandPose.FIST] * 6)           # single OPEN_PALM frame suppressed
        self.assertEqual(stale[6:8], [True, True])                 # brief loss bridged, flagged stale
        self.assertEqual(poses[8:], [None, None])                  # then dropped

    def test_overlay_draws_panels_without_error(self):
        det = self.detector([pointing()])
        res = det.detect(self.frame, 1)
        a = FingerAnalyzer().analyze(res.hands[0], 640 / 480)
        img = np.zeros((480, 640, 3), np.uint8)
        draw_hands(img, res)
        draw_analysis(img, [("Right", a), ("Left", FingerAnalyzer().analyze_points(None))])
        self.assertGreater(int(img.sum()), 0)

    def test_many_random_inputs_never_crash(self):
        rng, analyzer = np.random.default_rng(7), FingerAnalyzer()
        accepted = 0
        for _ in range(2000):
            r = analyzer.analyze_points(rng.normal(size=(21, 3)) * rng.choice([0.01, 1.0, 100.0]))
            accepted += r.valid
            self.assertIn(r.pose, list(HandPose))
        self.assertLess(accepted / 2000, 0.01)   # random garbage is almost never accepted as a hand
