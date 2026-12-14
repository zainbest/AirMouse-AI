"""Hand landmark data types shared by all later phases (fingers, gestures, authentication)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum

import numpy as np

HAND_LANDMARK_COUNT = 21


class LandmarkId(IntEnum):
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm edge
)


class Handedness(str, Enum):
    LEFT = "Left"
    RIGHT = "Right"
    UNKNOWN = "Unknown"


@dataclass(frozen=True)
class HandLandmarks:
    """One detected hand.

    points: (21, 3) float32. x, y are normalized 0..1 in the (mirrored) frame; z is relative depth.
    world:  (21, 3) metric coordinates in metres centred on the hand, or None.
    handedness is the user's real hand because frames are mirrored before inference.
    """
    points: np.ndarray
    world: np.ndarray | None
    handedness: Handedness
    score: float  # handedness classification confidence 0..1

    def __post_init__(self) -> None:
        if self.points.shape != (HAND_LANDMARK_COUNT, 3):
            raise ValueError(f"expected (21, 3) landmarks, got {self.points.shape}")

    def to_pixels(self, width: int, height: int) -> np.ndarray:
        """Landmark x/y as integer pixel coordinates, shape (21, 2)."""
        xy = self.points[:, :2] * np.array([width, height], dtype=np.float32)
        return xy.astype(np.int32)


@dataclass(frozen=True)
class HandDetectionResult:
    hands: tuple[HandLandmarks, ...]
    timestamp_ms: int
    inference_ms: float

    @property
    def has_hands(self) -> bool:
        return bool(self.hands)
