"""Finger-state analysis and hand-pose estimation from 21 MediaPipe landmarks.

Independent of the webcam and the GUI: it only needs landmark arrays.

Method (rotation-invariant, so the hand may point in any direction):
  * Fingers (index..pinky): a 0..1 *extension score* from three cues - the PIP joint angle, the
    straightness of the finger (|MCP-tip| / chain length) and the reach (|wrist-tip| / |wrist-MCP|).
  * Thumb: IP joint angle, tip distance from the index knuckle, and the signed sideways distance of the
    tip from the palm axis (positive = away from the palm on the thumb side). A thumb folded across the
    palm has a small or negative sideways distance. This is independent of the handedness label.
  * 3D metric ``world`` landmarks are preferred; image landmarks are corrected for the frame aspect ratio.
  * Handedness is used for palm facing (front/back of hand). Frames must be mirrored (selfie view).

Thresholds come from anatomical reasoning and synthetic test hands; they should be calibrated on real
recordings (see docs/PHASE3_FINGER_ANALYSIS.md).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Any, Mapping

import numpy as np

from ..core.config import FingerConfig
from .geometry import angle_at, clamp01, distance, ramp, unit
from .hand_types import Finger, FingerState, HandDirection, HandPose, PalmFacing
from .landmarks import HAND_LANDMARK_COUNT, HandLandmarks, Handedness, LandmarkId as L
from .pose import classify_pose

log = logging.getLogger(__name__)

# (mcp, pip, dip, tip) landmark indices for the four long fingers
_CHAINS: dict[Finger, tuple[int, int, int, int]] = {
    Finger.INDEX: (L.INDEX_MCP, L.INDEX_PIP, L.INDEX_DIP, L.INDEX_TIP),
    Finger.MIDDLE: (L.MIDDLE_MCP, L.MIDDLE_PIP, L.MIDDLE_DIP, L.MIDDLE_TIP),
    Finger.RING: (L.RING_MCP, L.RING_PIP, L.RING_DIP, L.RING_TIP),
    Finger.PINKY: (L.PINKY_MCP, L.PINKY_PIP, L.PINKY_DIP, L.PINKY_TIP),
}
_MAX_SPAN_RATIO = 3.0  # max wrist/fingertip distance / palm size; real hands reach ~2.3
# Allowed bone length / palm size. Real values: long-finger bones 0.2-0.55, thumb bones 0.3-0.5.
# The ranges are wide so foreshortening and noise are tolerated, but random landmarks fail.
_BONE_RATIO_RANGE = (0.06, 0.85)
_PALM_WIDTH_RANGE = (0.35, 1.30)  # index knuckle - pinky knuckle / palm size (real ~0.8)
_MIN_PALM_SIZE = 1e-3


@dataclass(frozen=True)
class FingerAnalysis:
    finger: Finger
    state: FingerState
    extension: float            # 0 curled .. 1 straight (NaN when invalid)
    confidence: float           # 0 (right at the threshold) .. 1 (clear-cut)
    joint_angles: tuple[float, ...]  # degrees, proximal->distal. Fingers: (MCP, PIP, DIP). Thumb: (MCP, IP)
    tip_to_wrist: float         # fingertip-wrist distance / palm size
    tip_to_base: float          # fingertip-knuckle distance / palm size

    @property
    def is_up(self) -> bool:
        return self.state == FingerState.UP


@dataclass(frozen=True)
class PalmOrientation:
    facing: PalmFacing
    rotation_deg: float         # in-image roll of the hand: 0 = fingers up, +90 = fingers point right
    direction: HandDirection
    normal: tuple[float, float, float] | None  # unit vector perpendicular to the palm plane (analysis frame)


@dataclass(frozen=True)
class HandAnalysis:
    valid: bool
    handedness: Handedness
    fingers: tuple[FingerAnalysis, ...]   # ordered THUMB..PINKY; empty when not valid
    palm: PalmOrientation
    palm_size: float                       # wrist -> middle knuckle length, in analysis units
    pinch_distance: float                  # thumb tip - index tip / palm size (NaN if invalid)
    thumb_middle_distance: float            # thumb tip - middle tip / palm size (NaN if invalid)
    index_middle_spread: float             # index tip - middle tip / palm size (NaN if invalid)
    pose: HandPose
    pose_confidence: float
    stale: bool = False                    # True when held over from an earlier frame (hand briefly lost)

    def finger(self, finger: Finger) -> FingerAnalysis | None:
        return self.fingers[int(finger)] if self.fingers else None

    @property
    def states(self) -> dict[Finger, FingerState]:
        if not self.fingers:
            return {f: FingerState.UNKNOWN for f in Finger}
        return {fa.finger: fa.state for fa in self.fingers}

    @property
    def confidences(self) -> dict[Finger, float]:
        return {fa.finger: fa.confidence for fa in self.fingers}

    @property
    def fingers_up(self) -> int:
        return sum(1 for fa in self.fingers if fa.is_up)


def _invalid(handedness: Handedness = Handedness.UNKNOWN) -> HandAnalysis:
    return HandAnalysis(
        valid=False, handedness=handedness, fingers=(),
        palm=PalmOrientation(PalmFacing.UNKNOWN, math.nan, HandDirection.UNKNOWN, None),
        palm_size=math.nan, pinch_distance=math.nan, thumb_middle_distance=math.nan,
        index_middle_spread=math.nan,
        pose=HandPose.UNKNOWN, pose_confidence=0.0,
    )


def _sanitize(arr: Any) -> np.ndarray | None:
    """Return a finite float64 (21, 3) array, or None if the input is unusable."""
    if arr is None:
        return None
    try:
        a = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if a.shape != (HAND_LANDMARK_COUNT, 3) or not np.all(np.isfinite(a)):
        return None
    return a


def _is_plausible_hand(p: np.ndarray, palm_size: float) -> bool:
    """Anatomical sanity check on bone lengths, palm width and overall span (all relative to palm size)."""
    lo, hi = _BONE_RATIO_RANGE
    bones = [(1, 2), (2, 3), (3, 4)]
    for mcp, *_rest in _CHAINS.values():
        bones += [(mcp, mcp + 1), (mcp + 1, mcp + 2), (mcp + 2, mcp + 3)]
    for a, b in bones:
        if not lo <= distance(p[a], p[b]) / palm_size <= hi:
            return False
    if not _PALM_WIDTH_RANGE[0] <= distance(p[L.INDEX_MCP], p[L.PINKY_MCP]) / palm_size <= _PALM_WIDTH_RANGE[1]:
        return False
    # Knuckles sit in a row: neighbouring spacing is bounded and all four lie close to one plane with the wrist.
    knuckles = [p[L.INDEX_MCP], p[L.MIDDLE_MCP], p[L.RING_MCP], p[L.PINKY_MCP]]
    for k0, k1 in zip(knuckles, knuckles[1:]):
        if not 0.10 <= distance(k0, k1) / palm_size <= 0.60:
            return False
    normal = unit(np.cross(knuckles[0] - p[L.WRIST], knuckles[3] - p[L.WRIST]))
    if normal is None:
        return False
    for k in (knuckles[1], knuckles[2]):
        if abs(float(np.dot(k - p[L.WRIST], normal))) / palm_size > 0.35:
            return False
    span = max(distance(p[i], p[j]) for i in range(HAND_LANDMARK_COUNT) for j in (0, 4, 8, 12, 16, 20))
    return span / palm_size <= _MAX_SPAN_RATIO


class FingerAnalyzer:
    """Stateless analyser: landmarks in, :class:`HandAnalysis` out. Never raises on bad landmark data."""

    def __init__(self, cfg: FingerConfig | None = None) -> None:
        self._cfg = cfg or FingerConfig()
        self._cfg.validate()

    def analyze(self, hand: HandLandmarks, aspect_ratio: float | None = None) -> HandAnalysis:
        """Analyse one detected hand. ``aspect_ratio`` is frame width/height (needed for image landmarks)."""
        return self.analyze_points(hand.points, hand.world, hand.handedness, aspect_ratio)

    def analyze_points(
        self,
        points: Any,
        world: Any = None,
        handedness: Handedness = Handedness.UNKNOWN,
        aspect_ratio: float | None = None,
    ) -> HandAnalysis:
        """Analyse raw landmark arrays. Malformed, non-finite or implausible input yields ``valid=False``."""
        try:
            return self._analyze(points, world, handedness, aspect_ratio)
        except Exception:  # last-resort safety net: analysis must never take the app down
            log.exception("unexpected finger-analysis failure")
            return _invalid(handedness)

    # ------------------------------------------------------------------ internals
    def _analyze(self, points: Any, world: Any, handedness: Handedness, aspect: float | None) -> HandAnalysis:
        img = _sanitize(points)
        wld = _sanitize(world)
        if img is None and wld is None:
            return _invalid(handedness)
        aspect = aspect if (aspect and aspect > 0 and math.isfinite(aspect)) else self._cfg.default_aspect_ratio

        # Image landmarks are normalised by width (x, z) and height (y): rescale to a common unit.
        img_scaled = None if img is None else img * np.array([aspect, 1.0, aspect])
        if self._cfg.prefer_world_landmarks and wld is not None:
            p = wld
        else:
            p = img_scaled if img_scaled is not None else wld
        plane = img_scaled if img_scaled is not None else p  # frame in which "up/left/right" are defined

        palm_size = distance(p[L.WRIST], p[L.MIDDLE_MCP])
        if not math.isfinite(palm_size) or palm_size < _MIN_PALM_SIZE:
            return _invalid(handedness)
        # Plausibility: scattered or non-anatomical landmarks mean a failed detection and must never
        # produce a confident gesture.
        if not _is_plausible_hand(p, palm_size):
            return _invalid(handedness)

        fingers = [self._thumb(p, palm_size)]
        for finger, chain in _CHAINS.items():
            fingers.append(self._long_finger(finger, p, chain, palm_size))
        if any(math.isnan(f.extension) for f in fingers):
            return _invalid(handedness)

        palm = self._palm(p, plane, handedness)
        states = {f.finger: f.state for f in fingers}
        confs = {f.finger: f.confidence for f in fingers}
        result = classify_pose(states, confs, self._cfg.min_pose_confidence)
        return HandAnalysis(
            valid=True, handedness=handedness, fingers=tuple(fingers), palm=palm, palm_size=palm_size,
            pinch_distance=distance(p[L.THUMB_TIP], p[L.INDEX_TIP]) / palm_size,
            thumb_middle_distance=distance(p[L.THUMB_TIP], p[L.MIDDLE_TIP]) / palm_size,
            index_middle_spread=distance(p[L.INDEX_TIP], p[L.MIDDLE_TIP]) / palm_size,
            pose=result.pose, pose_confidence=result.confidence,
        )

    def _decide(self, finger: Finger, extension: float, threshold: float, angles: tuple[float, ...],
                tip_wrist: float, tip_base: float) -> FingerAnalysis:
        state = FingerState.UP if extension >= threshold else FingerState.DOWN
        confidence = clamp01(abs(extension - threshold) / 0.25)
        return FingerAnalysis(finger, state, extension, confidence, angles, tip_wrist, tip_base)

    def _long_finger(self, finger: Finger, p: np.ndarray, chain: tuple[int, int, int, int],
                     palm_size: float) -> FingerAnalysis:
        mcp, pip, dip, tip = (p[i] for i in chain)
        wrist = p[L.WRIST]
        mcp_angle = angle_at(wrist, mcp, pip)
        pip_angle = angle_at(mcp, pip, dip)
        dip_angle = angle_at(pip, dip, tip)
        length = distance(mcp, pip) + distance(pip, dip) + distance(dip, tip)
        wrist_mcp = distance(wrist, mcp)
        if length < 1e-9 or wrist_mcp < 1e-9 or math.isnan(pip_angle):
            return FingerAnalysis(finger, FingerState.UNKNOWN, math.nan, 0.0, (), math.nan, math.nan)
        straight = distance(mcp, tip) / length
        reach = distance(wrist, tip) / wrist_mcp
        extension = (0.35 * ramp(pip_angle, 100.0, 165.0)
                     + 0.30 * ramp(straight, 0.50, 0.90)
                     + 0.35 * ramp(reach, 1.00, 1.60))
        return self._decide(finger, extension, self._cfg.finger_up_threshold,
                            (mcp_angle, pip_angle, dip_angle),
                            distance(wrist, tip) / palm_size, distance(mcp, tip) / palm_size)

    def _thumb(self, p: np.ndarray, palm_size: float) -> FingerAnalysis:
        wrist, tip = p[L.WRIST], p[L.THUMB_TIP]
        mcp_angle = angle_at(p[L.THUMB_CMC], p[L.THUMB_MCP], p[L.THUMB_IP])
        ip_angle = angle_at(p[L.THUMB_MCP], p[L.THUMB_IP], tip)
        axis = unit(p[L.MIDDLE_MCP] - wrist)
        if axis is None or math.isnan(ip_angle):
            return FingerAnalysis(Finger.THUMB, FingerState.UNKNOWN, math.nan, 0.0, (), math.nan, math.nan)
        # Sideways direction in the palm: from the palm axis toward the index knuckle (thumb side).
        to_index = p[L.INDEX_MCP] - wrist
        side = unit(to_index - np.dot(to_index, axis) * axis)
        if side is None:
            return FingerAnalysis(Finger.THUMB, FingerState.UNKNOWN, math.nan, 0.0, (), math.nan, math.nan)
        lateral = float(np.dot(tip - wrist, side)) / palm_size  # >0: away from palm on thumb side
        spread = distance(tip, p[L.INDEX_MCP]) / palm_size
        extension = (0.30 * ramp(ip_angle, 125.0, 165.0)
                     + 0.30 * ramp(spread, 0.55, 1.00)
                     + 0.40 * ramp(lateral, 0.45, 0.90))
        return self._decide(Finger.THUMB, extension, self._cfg.thumb_up_threshold,
                            (mcp_angle, ip_angle), distance(wrist, tip) / palm_size, spread)

    def _palm(self, p: np.ndarray, plane: np.ndarray, handedness: Handedness) -> PalmOrientation:
        # In-image roll from the wrist -> middle knuckle direction (x right, y down).
        d = plane[L.MIDDLE_MCP] - plane[L.WRIST]
        rotation = math.degrees(math.atan2(d[0], -d[1]))
        a = abs(rotation)
        direction = (HandDirection.UP if a <= 45 else HandDirection.DOWN if a >= 135
                     else HandDirection.RIGHT if rotation > 0 else HandDirection.LEFT)

        normal_vec = unit(np.cross(p[L.INDEX_MCP] - p[L.WRIST], p[L.PINKY_MCP] - p[L.WRIST]))
        normal = None if normal_vec is None else (float(normal_vec[0]), float(normal_vec[1]), float(normal_vec[2]))

        # Facing from the 2D winding of wrist -> index knuckle -> pinky knuckle (no depth needed).
        u = plane[L.INDEX_MCP, :2] - plane[L.WRIST, :2]
        v = plane[L.PINKY_MCP, :2] - plane[L.WRIST, :2]
        nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        if handedness == Handedness.UNKNOWN or nu < 1e-9 or nv < 1e-9:
            facing = PalmFacing.UNKNOWN
        else:
            sin = float(u[0] * v[1] - u[1] * v[0]) / (nu * nv)
            if abs(sin) < self._cfg.side_facing_sin:
                facing = PalmFacing.SIDE
            else:
                # Mirrored view, y down: a RIGHT palm toward the camera has the thumb side on the image left,
                # which gives a positive winding; a LEFT palm gives a negative one.
                front = sin > 0 if handedness == Handedness.RIGHT else sin < 0
                facing = PalmFacing.FRONT if front else PalmFacing.BACK
        return PalmOrientation(facing, rotation, direction, normal)


def with_stable(analysis: HandAnalysis, states: Mapping[Finger, FingerState], pose: HandPose) -> HandAnalysis:
    """Return ``analysis`` with temporally stabilised finger states and pose substituted in."""
    fingers = tuple(replace(fa, state=states.get(fa.finger, fa.state)) for fa in analysis.fingers)
    return replace(analysis, fingers=fingers, pose=pose)
