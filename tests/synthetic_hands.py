"""Synthetic 3D hand generator for tests (no camera needed).

Builds a right hand, palm toward the camera, fingers up, in a frame with x right, y down, z away from the
camera (the MediaPipe convention), then applies mirroring (left hand), turning (back of hand), roll,
pitch, noise, and converts to both metric 'world' and normalised 'image' landmarks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from airmouse.vision.landmarks import HandLandmarks, Handedness

ASPECT = 4 / 3
IMAGE_HEIGHT_M = 0.5   # metres spanned by the image height at hand depth

# MCP positions (metres, wrist at origin). Right hand, palm to camera: thumb/index on the image LEFT.
_MCP = {"index": (-0.028, -0.088), "middle": (-0.004, -0.092), "ring": (0.019, -0.087), "pinky": (0.040, -0.075)}
_SEG = {"index": (0.040, 0.025, 0.020), "middle": (0.044, 0.028, 0.021),
        "ring": (0.041, 0.026, 0.021), "pinky": (0.032, 0.018, 0.018)}
_FLEX_DEG = (85.0, 100.0, 65.0)  # fully curled MCP, PIP, DIP flexion

# thumb: unit directions of the CMC->MCP, MCP->IP, IP->TIP segments
_THUMB_BASE = np.array([-0.020, -0.012, 0.0])
_THUMB_LEN = (0.045, 0.032, 0.027)  # CMC->MCP, MCP->IP, IP->TIP
_THUMB_MODES = {
    "extended": [(-0.55, -0.80, 0.0), (-0.80, -0.60, 0.0), (-0.85, -0.52, 0.0)],   # 'L' shape, away from palm
    "side":     [(-0.30, -0.95, 0.0), (-0.20, -0.98, 0.0), (-0.15, -0.99, 0.0)],   # straight alongside the index
    "tucked":   [(-0.30, -0.90, -0.30), (0.45, -0.45, -0.77), (0.90, -0.10, -0.42)],  # folded across the palm
}
_ORDER = ("index", "middle", "ring", "pinky")


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def base_hand(curl: dict[str, float] | None = None, thumb: str = "tucked") -> np.ndarray:
    """(21, 3) metres. ``curl`` maps finger name -> 0 (straight) .. 1 (fully curled); default all straight."""
    curl = curl or {}
    pts = np.zeros((21, 3))
    # thumb chain 1..4
    pos = _THUMB_BASE.copy()
    pts[1] = pos
    for k, d in enumerate(_THUMB_MODES[thumb]):
        pos = pos + _unit(d) * _THUMB_LEN[k]
        pts[2 + k] = pos
    for n, name in enumerate(_ORDER):
        c = curl.get(name, 0.0)
        mcp = np.array([*_MCP[name], 0.0])
        base = 5 + 4 * n
        pts[base] = mcp
        pos, phi = mcp.copy(), 0.0
        for k in range(3):
            phi += math.radians(_FLEX_DEG[k] * c)
            direction = np.array([0.0, -math.cos(phi), -math.sin(phi)])  # curls toward the camera (the palm side)
            pos = pos + direction * _SEG[name][k]
            pts[base + 1 + k] = pos
    return pts


def transform(pts: np.ndarray, *, left: bool = False, back: bool = False, roll_deg: float = 0.0,
              pitch_deg: float = 0.0, yaw_deg: float = 0.0, scale: float = 1.0) -> np.ndarray:
    p = pts.copy() * scale
    if back:                       # turn the hand around its finger axis: back of hand to the camera
        p[:, 0] *= -1
        p[:, 2] *= -1
    if left:                       # mirror image of a right hand is a left hand
        p[:, 0] *= -1
    rx, rz, ry = (math.radians(a) for a in (pitch_deg, roll_deg, yaw_deg))
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    return p @ (Rz @ Ry @ Rx).T


@dataclass
class SyntheticHand:
    world: np.ndarray       # (21, 3) metres, wrist-origin
    image: np.ndarray       # (21, 3) normalised like MediaPipe image landmarks
    handedness: Handedness

    def landmarks(self, with_world: bool = True, score: float = 0.95) -> HandLandmarks:
        return HandLandmarks(self.image.astype(np.float32), self.world.astype(np.float32) if with_world else None,
                             self.handedness, score)


def to_image(world: np.ndarray, center=(0.5, 0.55), depth_offset: float = 0.0) -> np.ndarray:
    """Project metric points into normalised image landmarks for a frame with ASPECT."""
    img = np.empty_like(world)
    img[:, 0] = center[0] + world[:, 0] / (IMAGE_HEIGHT_M * ASPECT)
    img[:, 1] = center[1] + world[:, 1] / IMAGE_HEIGHT_M
    img[:, 2] = (world[:, 2] + depth_offset) / (IMAGE_HEIGHT_M * ASPECT)
    return img


def make_hand(curl=None, thumb="tucked", *, left=False, back=False, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0,
              scale=1.0, noise_m=0.0, seed=0, label: Handedness | None = None) -> SyntheticHand:
    world = transform(base_hand(curl, thumb), left=left, back=back, roll_deg=roll_deg,
                      pitch_deg=pitch_deg, yaw_deg=yaw_deg, scale=scale)
    if noise_m:
        world = world + np.random.default_rng(seed).normal(0.0, noise_m, world.shape)
    side = label if label is not None else (Handedness.LEFT if left else Handedness.RIGHT)
    return SyntheticHand(world=world, image=to_image(world), handedness=side)


# ---- named poses ----
ALL_CURLED = {n: 1.0 for n in _ORDER}


def open_palm(**kw):
    return make_hand({}, "extended", **kw)


def fist(**kw):
    return make_hand(ALL_CURLED, "tucked", **kw)


def pointing(thumb="tucked", **kw):
    return make_hand({"middle": 1, "ring": 1, "pinky": 1}, thumb, **kw)


def two_fingers(thumb="tucked", **kw):
    return make_hand({"ring": 1, "pinky": 1}, thumb, **kw)
