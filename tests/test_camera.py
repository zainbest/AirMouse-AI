import time
import unittest

import numpy as np

from airmouse.camera.camera import CameraState, CameraWorker
from airmouse.core.config import CameraConfig
from airmouse.core.errors import CameraError


class FakeBackend:
    def __init__(self, can_open=True, frames_before_fail=None):
        self.can_open, self.limit = can_open, frames_before_fail
        self.reads, self.released = 0, 0

    def open(self):
        return self.can_open

    def read(self):
        self.reads += 1
        if self.limit is not None and self.reads > self.limit:
            return False, None
        img = np.zeros((4, 6, 3), np.uint8)
        img[:, 0] = 255  # marks the left column so mirroring is observable
        time.sleep(0.002)
        return True, img

    def release(self):
        self.released += 1


def cfg(**kw):
    return CameraConfig(max_consecutive_failures=5, **kw)


class CameraWorkerTests(unittest.TestCase):
    def test_delivers_frames_and_mirrors(self):
        w = CameraWorker(cfg(mirror=True), FakeBackend())
        w.start()
        try:
            f = w.latest_frame()
            self.assertIsNotNone(f)
            self.assertEqual(w.state, CameraState.RUNNING)
            self.assertEqual(int(f.image[0, -1, 0]), 255)  # left column moved to the right
            self.assertEqual(int(f.image[0, 0, 0]), 0)
        finally:
            w.stop()
        self.assertEqual(w.state, CameraState.STOPPED)
        self.assertIsNone(w.latest_frame())

    def test_no_mirror(self):
        w = CameraWorker(cfg(mirror=False), FakeBackend())
        w.start()
        try:
            self.assertEqual(int(w.latest_frame().image[0, 0, 0]), 255)
        finally:
            w.stop()

    def test_open_failure_raises_and_state_failed(self):
        b = FakeBackend(can_open=False)
        w = CameraWorker(cfg(), b)
        with self.assertRaises(CameraError):
            w.start()
        self.assertEqual(w.state, CameraState.FAILED)
        self.assertGreaterEqual(b.released, 1)

    def test_camera_loss_is_detected_and_resources_released(self):
        b = FakeBackend(frames_before_fail=3)
        w = CameraWorker(cfg(), b)
        w.start()
        deadline = time.time() + 3
        while w.state != CameraState.FAILED and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(w.state, CameraState.FAILED)
        self.assertIsNone(w.latest_frame())  # stale frame must not remain usable
        self.assertGreaterEqual(b.released, 1)
        w.stop()

    def test_stop_is_idempotent(self):
        w = CameraWorker(cfg(), FakeBackend())
        w.stop()
        w.start()
        w.stop()
        w.stop()

    def test_state_callback(self):
        states = []
        w = CameraWorker(cfg(), FakeBackend(), on_state_change=states.append)
        w.start()
        w.stop()
        self.assertIn(CameraState.RUNNING, states)
        self.assertEqual(states[-1], CameraState.STOPPED)
