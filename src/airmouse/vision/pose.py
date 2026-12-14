"""Rule-based hand pose classification from per-finger states. Pure logic, no landmarks needed."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .hand_types import Finger, FingerState, HandPose

_FOUR = (Finger.INDEX, Finger.MIDDLE, Finger.RING, Finger.PINKY)


@dataclass(frozen=True)
class PoseResult:
    pose: HandPose
    confidence: float  # 0..1, weakest finger decision that the rule depends on


def classify_pose(
    states: Mapping[Finger, FingerState],
    confidences: Mapping[Finger, float] | None = None,
    min_confidence: float = 0.15,
) -> PoseResult:
    """Classify a pose.

    Rules (the thumb is deliberately free in all but FIST, because it is used for pinch gestures):
      OPEN_PALM   index, middle, ring, pinky UP
      FIST        index, middle, ring, pinky DOWN and thumb DOWN (thumb out = thumbs-up -> UNKNOWN)
      POINTING    index UP; middle, ring, pinky DOWN
      TWO_FINGERS index and middle UP; ring, pinky DOWN
    Anything else, missing data, or a decision whose weakest finger is ambiguous -> UNKNOWN.
    """
    unknown = PoseResult(HandPose.UNKNOWN, 0.0)
    if any(states.get(f, FingerState.UNKNOWN) == FingerState.UNKNOWN for f in _FOUR):
        return unknown
    up = {f: states[f] == FingerState.UP for f in _FOUR}
    thumb_down = states.get(Finger.THUMB, FingerState.UNKNOWN) == FingerState.DOWN

    if all(up.values()):
        pose, needed = HandPose.OPEN_PALM, _FOUR
    elif not any(up.values()):
        if not thumb_down:
            return unknown
        pose, needed = HandPose.FIST, (Finger.THUMB, *_FOUR)
    elif up[Finger.INDEX] and not (up[Finger.MIDDLE] or up[Finger.RING] or up[Finger.PINKY]):
        pose, needed = HandPose.POINTING, _FOUR
    elif up[Finger.INDEX] and up[Finger.MIDDLE] and not (up[Finger.RING] or up[Finger.PINKY]):
        pose, needed = HandPose.TWO_FINGERS, _FOUR
    else:
        return unknown

    conf = 1.0 if confidences is None else min(float(confidences.get(f, 0.0)) for f in needed)
    if conf < min_confidence:
        return unknown
    return PoseResult(pose, conf)
