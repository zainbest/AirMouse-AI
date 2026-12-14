"""Phase 4: safe, debounced hand gesture recognition."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from .fingers import HandAnalysis
from .hand_types import HandPose


class Gesture(str, Enum):
    NONE = "NONE"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    POINTING = "POINTING"
    TWO_FINGERS = "TWO_FINGERS"
    PINCH = "PINCH"


@dataclass(frozen=True)
class GestureResult:
    gesture: Gesture
    confidence: float
    active: bool


class GestureRecognizer:
    """Recognizes gestures and requires consecutive frames before activation.

    Invalid or stale input immediately clears the active gesture.
    NONE also clears immediately so a previous gesture cannot remain active
    while the user changes hand position.
    """

    def __init__(
        self,
        confirm_frames: int = 3,
        pinch_threshold: float = 0.35,
        min_pose_confidence: float = 0.15,
    ) -> None:
        if confirm_frames < 1:
            raise ValueError("confirm_frames must be >= 1")
        if not (0.05 <= pinch_threshold <= 1.0):
            raise ValueError("pinch_threshold must be within 0.05..1.0")
        if not (0.0 <= min_pose_confidence <= 1.0):
            raise ValueError("min_pose_confidence must be within 0..1")

        self.confirm_frames = confirm_frames
        self.pinch_threshold = pinch_threshold
        self.min_pose_confidence = min_pose_confidence
        self.reset()

    def reset(self) -> None:
        self._active = Gesture.NONE
        self._pending = Gesture.NONE
        self._count = 0
        self._confidence = 0.0

    def classify(self, hand: HandAnalysis) -> Gesture:
        """Classify one fresh, valid hand analysis."""
        if hand is None or not hand.valid or hand.stale:
            return Gesture.NONE

        # Pinch takes priority because pointing intentionally allows
        # the thumb to move freely.
        pinch = hand.pinch_distance
        if math.isfinite(pinch) and 0.0 <= pinch <= self.pinch_threshold:
            return Gesture.PINCH

        if hand.pose_confidence < self.min_pose_confidence:
            return Gesture.NONE

        mapping = {
            HandPose.OPEN_PALM: Gesture.OPEN_PALM,
            HandPose.FIST: Gesture.FIST,
            HandPose.POINTING: Gesture.POINTING,
            HandPose.TWO_FINGERS: Gesture.TWO_FINGERS,
        }
        return mapping.get(hand.pose, Gesture.NONE)

    def update(self, hand: HandAnalysis | None) -> GestureResult:
        """Update recognition using one frame and return the confirmed gesture."""
        if hand is None or not hand.valid or hand.stale:
            self.reset()
            return GestureResult(Gesture.NONE, 0.0, False)

        candidate = self.classify(hand)

        # Release immediately when the hand is valid but no supported
        # gesture is being shown.
        if candidate == Gesture.NONE:
            self._active = Gesture.NONE
            self._pending = Gesture.NONE
            self._count = 0
            self._confidence = 0.0
            return GestureResult(Gesture.NONE, 0.0, False)

        confidence = (
            1.0 if candidate == Gesture.PINCH
            else max(0.0, min(1.0, hand.pose_confidence))
        )

        if candidate == self._active:
            self._pending = Gesture.NONE
            self._count = 0
            self._confidence = confidence
        elif candidate == self._pending:
            self._count += 1
            if self._count >= self.confirm_frames:
                self._active = candidate
                self._pending = Gesture.NONE
                self._count = 0
                self._confidence = confidence
        else:
            self._pending = candidate
            self._count = 1
            if self.confirm_frames == 1:
                self._active = candidate
                self._pending = Gesture.NONE
                self._count = 0
                self._confidence = confidence

        return GestureResult(
            self._active,
            self._confidence if self._active != Gesture.NONE else 0.0,
            self._active != Gesture.NONE,
        )
