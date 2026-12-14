"""Stable right-click gesture detection with hysteresis and cooldown."""

import math
import time


class AdvancedClickController:
    def __init__(
        self,
        right_click_threshold=0.22,
        release_threshold=0.38,
        cooldown=0.6,
    ):
        self.right_click_threshold = right_click_threshold
        self.release_threshold = release_threshold
        self.cooldown = cooldown

        self._right_pinch_was_active = False
        self._last_click_time = float("-inf")

    def update(
        self,
        right_pinch_distance,
        index_pinch_active=False,
        dragging=False,
        enabled=True,
        now=None,
    ):
        if now is None:
            now = time.monotonic()

        if right_pinch_distance is None or not math.isfinite(right_pinch_distance):
            self._right_pinch_was_active = False
            return "idle"

        if not enabled or dragging or index_pinch_active:
            self._right_pinch_was_active = (
                right_pinch_distance <= self.release_threshold
            )
            return "idle"

        if self._right_pinch_was_active:
            active = right_pinch_distance <= self.release_threshold
        else:
            active = right_pinch_distance <= self.right_click_threshold

        trigger = active and not self._right_pinch_was_active
        self._right_pinch_was_active = active

        if trigger and now - self._last_click_time >= self.cooldown:
            self._last_click_time = now
            return "right_click"

        return "idle"
