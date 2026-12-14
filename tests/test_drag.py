import unittest
from airmouse.vision.drag import DragController


class DragControllerTests(unittest.TestCase):
    def test_pinch_starts_drag(self):
        d = DragController()
        self.assertEqual(d.update(True), "press")
        self.assertTrue(d.dragging)

    def test_held_pinch_continues_drag(self):
        d = DragController()
        d.update(True)
        self.assertEqual(d.update(True), "hold")

    def test_brief_detection_loss_does_not_release(self):
        d = DragController(release_frames_required=8)
        d.update(True)
        for _ in range(7):
            self.assertEqual(d.update(False), "hold")
        self.assertTrue(d.dragging)

    def test_release_after_eight_non_pinch_frames(self):
        d = DragController(release_frames_required=8)
        d.update(True)
        for _ in range(7):
            d.update(False)
        self.assertEqual(d.update(False), "release")
        self.assertFalse(d.dragging)

    def test_pinch_resets_release_counter(self):
        d = DragController(release_frames_required=8)
        d.update(True)
        for _ in range(5):
            d.update(False)
        self.assertEqual(d.update(True), "hold")
        self.assertEqual(d.release_frames, 0)

    def test_tracking_loss_releases_immediately(self):
        d = DragController()
        d.update(True)
        self.assertEqual(
            d.update(False, tracking_valid=False), "release"
        )
        self.assertFalse(d.dragging)

    def test_pause_releases_drag(self):
        d = DragController()
        d.update(True)
        self.assertEqual(d.update(True, enabled=False), "release")

    def test_idle_does_not_click(self):
        d = DragController()
        self.assertEqual(d.update(False), "idle")


if __name__ == "__main__":
    unittest.main()
