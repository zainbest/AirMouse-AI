"""Typed, validated configuration stored as JSON. Unknown keys are ignored, bad values rejected."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .errors import ConfigError


@dataclass
class CameraConfig:
    device_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    mirror: bool = True  # selfie view; also required for correct MediaPipe handedness labels
    max_consecutive_failures: int = 30  # dropped reads before the camera is declared failed

    def validate(self) -> None:
        if self.device_index < 0:
            raise ConfigError("camera.device_index must be >= 0")
        if not (160 <= self.width <= 3840 and 120 <= self.height <= 2160):
            raise ConfigError("camera width/height out of range")
        if not (1 <= self.fps <= 120):
            raise ConfigError("camera.fps must be 1..120")
        if self.max_consecutive_failures < 1:
            raise ConfigError("camera.max_consecutive_failures must be >= 1")


@dataclass
class HandConfig:
    max_hands: int = 2
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.6
    min_tracking_confidence: float = 0.5
    inference_width: int = 480  # frames are downscaled to this width before inference (0 = off)

    def validate(self) -> None:
        if not (1 <= self.max_hands <= 4):
            raise ConfigError("hand.max_hands must be 1..4")
        for name in ("min_detection_confidence", "min_presence_confidence", "min_tracking_confidence"):
            if not (0.0 <= getattr(self, name) <= 1.0):
                raise ConfigError(f"hand.{name} must be within 0..1")
        if self.inference_width < 0:
            raise ConfigError("hand.inference_width must be >= 0")


@dataclass
class FingerConfig:
    """Thresholds for finger-state analysis (Phase 3). Extension scores run 0 (curled) .. 1 (straight)."""
    finger_up_threshold: float = 0.60   # index/middle/ring/pinky are UP at or above this score
    thumb_up_threshold: float = 0.55
    min_pose_confidence: float = 0.15   # below this the pose is reported as UNKNOWN
    prefer_world_landmarks: bool = True  # metric 3D landmarks are more reliable than image landmarks
    default_aspect_ratio: float = 4 / 3  # width/height, used when image landmarks are analysed
    side_facing_sin: float = 0.30        # |sin| of palm tilt below this means the palm is edge-on
    smoothing_frames: int = 3            # frames a new state must persist before it is accepted
    max_missing_frames: int = 3          # frames a lost hand is held (marked stale) before reset

    def validate(self) -> None:
        for name in ("finger_up_threshold", "thumb_up_threshold"):
            if not (0.05 <= getattr(self, name) <= 0.95):
                raise ConfigError(f"finger.{name} must be within 0.05..0.95")
        if not (0.0 <= self.min_pose_confidence <= 1.0):
            raise ConfigError("finger.min_pose_confidence must be within 0..1")
        if not (0.2 <= self.default_aspect_ratio <= 5.0):
            raise ConfigError("finger.default_aspect_ratio out of range")
        if not (0.0 < self.side_facing_sin < 1.0):
            raise ConfigError("finger.side_facing_sin must be within 0..1")
        if self.smoothing_frames < 1 or self.max_missing_frames < 0:
            raise ConfigError("finger smoothing/missing frame counts invalid")


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    hand: HandConfig = field(default_factory=HandConfig)
    finger: FingerConfig = field(default_factory=FingerConfig)
    log_level: str = "INFO"

    def validate(self) -> None:
        self.camera.validate()
        self.hand.validate()
        self.finger.validate()
        if self.log_level.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise ConfigError("log_level invalid")

    # ---- persistence ----
    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def save(self, path: Path) -> None:
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.to_json(), encoding="utf-8")
        tmp.replace(path)  # atomic: never leaves a half-written config

    @classmethod
    def from_dict(cls, data: dict) -> "AppConfig":
        if not isinstance(data, dict):
            raise ConfigError("config root must be an object")
        cfg = cls()
        for f in fields(cls):
            if f.name not in data:
                continue
            value = data[f.name]
            current = getattr(cfg, f.name)
            if hasattr(current, "__dataclass_fields__"):
                if not isinstance(value, dict):
                    raise ConfigError(f"'{f.name}' must be an object")
                known = {x.name for x in fields(current)}
                for k, v in value.items():
                    if k in known:
                        setattr(current, k, _coerce(getattr(current, k), v, f"{f.name}.{k}"))
            else:
                setattr(cfg, f.name, _coerce(current, value, f.name))
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: Path) -> "AppConfig":
        """Load config; a missing file yields defaults, a corrupt file raises ConfigError."""
        if not path.exists():
            return cls()
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"config file is not valid JSON: {exc}") from exc


def _coerce(current, value, name: str):
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"'{name}' must be true/false")
        return value
    if isinstance(current, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"'{name}' must be an integer")
        return value
    if isinstance(current, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"'{name}' must be a number")
        return float(value)
    if isinstance(current, str):
        if not isinstance(value, str):
            raise ConfigError(f"'{name}' must be text")
        return value
    return value
