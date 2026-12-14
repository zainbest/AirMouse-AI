"""MediaPipe Hand Landmarker wrapper (Tasks API, VIDEO mode for temporal tracking)."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..core.config import HandConfig
from ..core.errors import ModelNotFoundError, VisionError
from .landmarks import HAND_LANDMARK_COUNT, HandDetectionResult, HandLandmarks, Handedness

log = logging.getLogger(__name__)

LandmarkerFactory = Callable[[Path, HandConfig], Any]


def _default_factory(model_path: Path, cfg: HandConfig) -> Any:
    # Imported lazily so the rest of the app (and unit tests) work without loading MediaPipe.
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=cfg.max_hands,
        min_hand_detection_confidence=cfg.min_detection_confidence,
        min_hand_presence_confidence=cfg.min_presence_confidence,
        min_tracking_confidence=cfg.min_tracking_confidence,
    )
    return vision.HandLandmarker.create_from_options(options)


class HandDetector:
    """Detects hands in BGR frames. Not thread-safe: use it from one worker thread."""

    def __init__(self, model_path: Path, cfg: HandConfig, landmarker_factory: LandmarkerFactory | None = None) -> None:
        if landmarker_factory is None and not Path(model_path).is_file():
            raise ModelNotFoundError(f"hand model not found: {model_path}")
        self._cfg = cfg
        try:
            self._landmarker = (landmarker_factory or _default_factory)(Path(model_path), cfg)
        except Exception as exc:
            raise VisionError(f"could not initialise hand landmarker: {exc}") from exc
        self._last_ts = -1

    def detect(self, bgr: np.ndarray, timestamp_ms: int) -> HandDetectionResult:
        if self._landmarker is None:
            raise VisionError("detector is closed")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise VisionError("expected a BGR image with 3 channels")
        ts = max(int(timestamp_ms), self._last_ts + 1)  # VIDEO mode requires strictly increasing
        self._last_ts = ts

        image = self._prepare(bgr)
        start = time.perf_counter()
        try:
            raw = self._landmarker.detect_for_video(self._to_mp_image(image), ts)
        except Exception as exc:
            raise VisionError(f"hand inference failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return HandDetectionResult(self._convert(raw), ts, elapsed_ms)

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                log.exception("error closing hand landmarker")
            self._landmarker = None

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- internals ----
    def _prepare(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        target = self._cfg.inference_width
        if target and w > target:
            bgr = cv2.resize(bgr, (target, max(1, int(h * target / w))), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _to_mp_image(rgb: np.ndarray) -> Any:
        import mediapipe as mp

        return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    @staticmethod
    def _convert(raw: Any) -> tuple[HandLandmarks, ...]:
        hands: list[HandLandmarks] = []
        world_all = getattr(raw, "hand_world_landmarks", None) or []
        for i, lms in enumerate(raw.hand_landmarks or []):
            if len(lms) != HAND_LANDMARK_COUNT:
                continue
            points = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            world = None
            if i < len(world_all) and len(world_all[i]) == HAND_LANDMARK_COUNT:
                world = np.array([[p.x, p.y, p.z] for p in world_all[i]], dtype=np.float32)
            side, score = Handedness.UNKNOWN, 0.0
            if raw.handedness and i < len(raw.handedness) and raw.handedness[i]:
                cat = raw.handedness[i][0]
                score = float(cat.score)
                label = cat.category_name.strip().upper()
                if label == "LEFT":
                    side = Handedness.RIGHT
                elif label == "RIGHT":
                    side = Handedness.LEFT
                else:
                    side = Handedness.UNKNOWN
            hands.append(HandLandmarks(points=points, world=world, handedness=side, score=score))
        return tuple(hands)
