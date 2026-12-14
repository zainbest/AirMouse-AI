"""Webcam acquisition on a background thread.

The worker always keeps only the NEWEST frame, so slow vision processing never builds up lag.
The OpenCV backend sits behind a small interface so tests can use a fake camera.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Protocol

import numpy as np

from ..core.config import CameraConfig
from ..core.errors import CameraError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # BGR, HxWx3, uint8
    timestamp_ms: int  # monotonic clock
    index: int         # running frame counter


class CameraState(str, Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    FAILED = "failed"


class CameraBackend(Protocol):
    def open(self) -> bool: ...
    def read(self) -> tuple[bool, Optional[np.ndarray]]: ...
    def release(self) -> None: ...


class OpenCVBackend:
    """cv2.VideoCapture wrapper. Uses DirectShow on Windows (faster start, fewer hangs)."""

    def __init__(self, cfg: CameraConfig) -> None:
        self._cfg = cfg
        self._cap = None

    def open(self) -> bool:
        import cv2

        api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self._cfg.device_index, api)
        if not cap.isOpened():
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self._cfg.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        return True

    def read(self):
        if self._cap is None:
            return False, None
        return self._cap.read()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def list_cameras(max_index: int = 5) -> list[int]:
    """Probe camera indices 0..max_index-1 and return the ones that open."""
    import cv2

    api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, api)
        try:
            if cap.isOpened():
                found.append(i)
        finally:
            cap.release()
    return found


class CameraWorker:
    """Runs the capture loop in a daemon thread. Thread-safe; start()/stop() are idempotent."""

    def __init__(
        self,
        cfg: CameraConfig,
        backend: CameraBackend | None = None,
        on_state_change: Callable[[CameraState], None] | None = None,
    ) -> None:
        self._cfg = cfg
        self._backend = backend or OpenCVBackend(cfg)
        self._on_state_change = on_state_change
        self._lock = threading.Lock()
        self._latest: Optional[Frame] = None
        self._state = CameraState.STOPPED
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._counter = 0
        self.last_error: Optional[str] = None

    # ---- public API ----
    @property
    def state(self) -> CameraState:
        return self._state

    def start(self, timeout_s: float = 5.0) -> None:
        """Open the camera and start capturing. Raises CameraError if it cannot be opened."""
        if self._thread and self._thread.is_alive():
            return
        self._set_state(CameraState.STARTING)
        self._stop_event.clear()
        self.last_error = None
        if not self._backend.open():
            self._fail(f"cannot open camera index {self._cfg.device_index}")
            raise CameraError(self.last_error)
        self._thread = threading.Thread(target=self._run, name="camera-worker", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._latest is not None:
                return
            if self._state == CameraState.FAILED:
                break
            time.sleep(0.01)
        self.stop()
        raise CameraError(self.last_error or "camera opened but delivered no frames")

    def stop(self) -> None:
        """Stop the thread and release the device. Always safe to call."""
        self._stop_event.set()
        thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None
        try:
            self._backend.release()
        except Exception:
            log.exception("error releasing camera")
        with self._lock:
            self._latest = None
        if self._state != CameraState.FAILED:
            self._set_state(CameraState.STOPPED)

    def latest_frame(self) -> Optional[Frame]:
        with self._lock:
            return self._latest

    # ---- internals ----
    def _run(self) -> None:
        failures = 0
        while not self._stop_event.is_set():
            try:
                ok, image = self._backend.read()
            except Exception as exc:
                ok, image = False, None
                log.warning("camera read raised: %s", exc)
            if not ok or image is None:
                failures += 1
                if failures >= self._cfg.max_consecutive_failures:
                    self._fail("camera stopped delivering frames")
                    return
                time.sleep(0.01)
                continue
            failures = 0
            if self._cfg.mirror:
                image = np.ascontiguousarray(image[:, ::-1])
            self._counter += 1
            frame = Frame(image=image, timestamp_ms=time.monotonic_ns() // 1_000_000, index=self._counter)
            with self._lock:
                self._latest = frame
            if self._state != CameraState.RUNNING:
                self._set_state(CameraState.RUNNING)

    def _fail(self, message: str) -> None:
        self.last_error = message
        log.error(message)
        try:
            self._backend.release()
        except Exception:
            log.exception("error releasing camera after failure")
        with self._lock:
            self._latest = None
        self._set_state(CameraState.FAILED)

    def _set_state(self, state: CameraState) -> None:
        if state == self._state:
            return
        self._state = state
        if self._on_state_change:
            try:
                self._on_state_change(state)
            except Exception:
                log.exception("camera state callback failed")
