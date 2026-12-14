import os
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from airmouse.core.config import HandConfig
from airmouse.core.errors import ModelNotFoundError, VisionError
from airmouse.core.paths import hand_model_path
from airmouse.vision.hand_detector import HandDetector
from airmouse.vision.landmarks import Handedness, HandLandmarks
from airmouse.vision.overlay import draw_hands


def fake_raw(n_hands=1, side="Right", score=0.93):
    lm = [NS(x=0.1 + i * 0.02, y=0.2 + i * 0.01, z=-0.01 * i) for i in range(21)]
    return NS(hand_landmarks=[lm] * n_hands,
              hand_world_landmarks=[lm] * n_hands,
              handedness=[[NS(category_name=side, score=score)]] * n_hands)


class FakeLandmarker:
    def __init__(self, raw):
        self.raw, self.timestamps, self.closed, self.last_shape = raw, [], False, None

    def detect_for_video(self, mp_image, ts):
        self.timestamps.append(ts)
        self.last_shape = mp_image.numpy_view().shape
        return self.raw

    def close(self):
        self.closed = True


def make(raw, cfg=None):
    lm = FakeLandmarker(raw)
    return HandDetector(Path("fake.task"), cfg or HandConfig(), landmarker_factory=lambda p, c: lm), lm


class HandDetectorTests(unittest.TestCase):
    frame = np.zeros((480, 640, 3), np.uint8)

    def test_converts_21_landmarks_and_handedness(self):
        det, _ = make(fake_raw(2, "Left", 0.8))
        res = det.detect(self.frame, 100)
        self.assertEqual(len(res.hands), 2)
        h = res.hands[0]
        self.assertEqual(h.points.shape, (21, 3))
        self.assertEqual(h.handedness, Handedness.RIGHT)
        self.assertAlmostEqual(h.score, 0.8, places=5)
        self.assertEqual(h.world.shape, (21, 3))

    def test_no_hands(self):
        det, _ = make(NS(hand_landmarks=[], hand_world_landmarks=[], handedness=[]))
        res = det.detect(self.frame, 1)
        self.assertFalse(res.has_hands)

    def test_timestamps_are_strictly_increasing(self):
        det, lm = make(fake_raw())
        for ts in (10, 10, 5, 11):
            det.detect(self.frame, ts)
        self.assertEqual(lm.timestamps, [10, 11, 12, 13])

    def test_downscales_before_inference(self):
        det, lm = make(fake_raw(), HandConfig(inference_width=320))
        det.detect(self.frame, 1)
        self.assertEqual(lm.last_shape[:2], (240, 320))

    def test_malformed_landmark_count_is_skipped(self):
        raw = fake_raw()
        raw.hand_landmarks = [raw.hand_landmarks[0][:10]]
        det, _ = make(raw)
        self.assertEqual(det.detect(self.frame, 1).hands, ())

    def test_bad_input_and_closed(self):
        det, lm = make(fake_raw())
        with self.assertRaises(VisionError):
            det.detect(np.zeros((10, 10), np.uint8), 1)
        det.close()
        self.assertTrue(lm.closed)
        with self.assertRaises(VisionError):
            det.detect(self.frame, 2)

    def test_missing_model_file(self):
        with self.assertRaises(ModelNotFoundError):
            HandDetector(Path("does_not_exist.task"), HandConfig())

    def test_landmark_shape_validation(self):
        with self.assertRaises(ValueError):
            HandLandmarks(np.zeros((5, 3), np.float32), None, Handedness.LEFT, 0.5)

    def test_overlay_draws_something(self):
        det, _ = make(fake_raw())
        res = det.detect(self.frame, 1)
        img = np.zeros((480, 640, 3), np.uint8)
        draw_hands(img, res)
        self.assertGreater(int(img.sum()), 0)


@unittest.skipUnless(hand_model_path().is_file(), "real model not present (set AIRMOUSE_HAND_MODEL)")
class RealModelTests(unittest.TestCase):
    def test_real_model_loads_and_handles_blank_frames(self):
        with HandDetector(hand_model_path(), HandConfig()) as det:
            for i in range(3):
                res = det.detect(np.zeros((480, 640, 3), np.uint8), 1000 + i * 33)
                self.assertFalse(res.has_hands)
                self.assertGreater(res.inference_ms, 0)
