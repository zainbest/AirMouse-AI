import unittest
from airmouse.vision.advanced_clicks import AdvancedClickController


class AdvancedClickTests(unittest.TestCase):
    def test_right_click(self):
        c = AdvancedClickController()
        self.assertEqual(c.update(0.2), "right_click")

    def test_held_right_pinch_triggers_once(self):
        c = AdvancedClickController()
        self.assertEqual(c.update(0.2), "right_click")
        self.assertEqual(c.update(0.2), "idle")
        self.assertEqual(c.update(0.2), "idle")

    def test_releasing_allows_next_right_click(self):
        c = AdvancedClickController()
        self.assertEqual(c.update(0.2, now=0.0), "right_click")
        self.assertEqual(c.update(0.5, now=0.1), "idle")
        self.assertEqual(c.update(0.2, now=0.7), "right_click")

    def test_drag_blocks_right_click(self):
        c = AdvancedClickController()
        self.assertEqual(c.update(0.2, dragging=True), "idle")

    def test_disabled_blocks_right_click(self):
        c = AdvancedClickController()
        self.assertEqual(c.update(0.2, enabled=False), "idle")

    def test_invalid_distance(self):
        c = AdvancedClickController()
        self.assertEqual(c.update(float("nan")), "idle")


if __name__ == "__main__":
    unittest.main()

