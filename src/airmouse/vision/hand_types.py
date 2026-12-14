"""Enumerations shared by finger analysis, pose classification and (later) gesture recognition."""
from __future__ import annotations

from enum import Enum, IntEnum


class Finger(IntEnum):
    THUMB = 0
    INDEX = 1
    MIDDLE = 2
    RING = 3
    PINKY = 4


class FingerState(str, Enum):
    UP = "UP"
    DOWN = "DOWN"
    UNKNOWN = "UNKNOWN"  # only produced when the landmarks themselves are unusable


class HandPose(str, Enum):
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    POINTING = "POINTING"
    TWO_FINGERS = "TWO_FINGERS"
    UNKNOWN = "UNKNOWN"


class PalmFacing(str, Enum):
    """Which side of the hand the camera sees (assumes a mirrored/selfie frame)."""
    FRONT = "FRONT"      # palm toward the camera
    BACK = "BACK"        # back of the hand toward the camera
    SIDE = "SIDE"        # edge-on, cannot tell
    UNKNOWN = "UNKNOWN"  # handedness or landmarks unavailable


class HandDirection(str, Enum):
    """Where the fingers point in the image."""
    UP = "UP"
    RIGHT = "RIGHT"
    DOWN = "DOWN"
    LEFT = "LEFT"
    UNKNOWN = "UNKNOWN"
