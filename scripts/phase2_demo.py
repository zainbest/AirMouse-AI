"""Phase 2 demo: live webcam + hand landmarks. Press q (or Esc) in the window to quit.
This script ONLY draws; it never touches the mouse.
   python scripts\\phase2_demo.py [--camera 0]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2

from airmouse.camera.camera import CameraWorker
from airmouse.core.config import AppConfig
from airmouse.core.errors import AirMouseError
from airmouse.core.logging_setup import setup_logging
from airmouse.core.paths import hand_model_path, user_data_dir
from airmouse.vision.hand_detector import HandDetector
from airmouse.vision.overlay import draw_hands, draw_status


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=None, help="camera index (default from config)")
    args = parser.parse_args()

    cfg = AppConfig.load(user_data_dir() / "config.json")
    if args.camera is not None:
        cfg.camera.device_index = args.camera
    setup_logging(cfg.log_level, user_data_dir() / "logs")

    camera = CameraWorker(cfg.camera)
    detector = None
    try:
        detector = HandDetector(hand_model_path(), cfg.hand)
        camera.start()
    except AirMouseError as exc:
        print(f"ERROR: {exc}")
        if detector is not None:
            detector.close()   # release the model cleanly even when the camera failed to open
        return 1

    last_index, fps, last_t, infer_ms = 0, 0.0, time.perf_counter(), 0.0
    try:
        while True:
            frame = camera.latest_frame()
            if camera.state.value == "failed":
                print("ERROR: camera failed:", camera.last_error)
                return 1
            if frame is None or frame.index == last_index:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            last_index = frame.index
            result = detector.detect(frame.image, frame.timestamp_ms)
            infer_ms = 0.9 * infer_ms + 0.1 * result.inference_ms if infer_ms else result.inference_ms
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6) if fps else 1 / max(now - last_t, 1e-6)
            last_t = now
            view = frame.image.copy()
            draw_hands(view, result)
            draw_status(view, fps, infer_ms, len(result.hands))
            cv2.imshow("AirMouse AI - Phase 2", view)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        camera.stop()
        detector.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
