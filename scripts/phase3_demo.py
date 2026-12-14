"""Phase 3 demo: live webcam + hand landmarks + five finger states + pose.
Keys:  q / Esc = quit,  s = toggle temporal smoothing.
This script ONLY draws; it never touches the mouse.
   python scripts\\phase3_demo.py [--camera 0]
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
from airmouse.vision.fingers import FingerAnalyzer
from airmouse.vision.hand_detector import HandDetector
from airmouse.vision.overlay import draw_analysis, draw_hands, draw_status
from airmouse.vision.smoothing import HandAnalysisSmoother


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=None, help="camera index (default from config)")
    args = parser.parse_args()

    cfg = AppConfig.load(user_data_dir() / "config.json")
    if args.camera is not None:
        cfg.camera.device_index = args.camera
    setup_logging(cfg.log_level, user_data_dir() / "logs")

    analyzer = FingerAnalyzer(cfg.finger)
    smoothers: dict[str, HandAnalysisSmoother] = {}   # one per hand label
    smoothing = True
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
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                smoothing = not smoothing
                smoothers.clear()
            if camera.state.value == "failed":
                print("ERROR: camera failed:", camera.last_error)
                return 1
            frame = camera.latest_frame()
            if frame is None or frame.index == last_index:
                continue
            last_index = frame.index
            h, w = frame.image.shape[:2]
            result = detector.detect(frame.image, frame.timestamp_ms)

            panels, seen = [], set()
            for hand in result.hands:
                label = hand.handedness.value
                analysis = analyzer.analyze(hand, aspect_ratio=w / h)
                seen.add(label)
                if smoothing:
                    analysis = smoothers.setdefault(label, HandAnalysisSmoother(cfg.finger)).update(analysis)
                if analysis is not None:
                    panels.append((label, analysis))
            if smoothing:                       # hands that vanished: let their smoother run out its grace period
                for label in list(smoothers):
                    if label not in seen:
                        held = smoothers[label].update(None)
                        if held is not None:
                            panels.append((label, held))

            infer_ms = 0.9 * infer_ms + 0.1 * result.inference_ms if infer_ms else result.inference_ms
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6) if fps else 1 / max(now - last_t, 1e-6)
            last_t = now

            view = frame.image.copy()
            draw_hands(view, result)
            draw_status(view, fps, infer_ms, len(result.hands))
            draw_analysis(view, panels)
            cv2.putText(view, f"smoothing: {'ON' if smoothing else 'OFF'} (s)", (10, view.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("AirMouse AI - Phase 3", view)
    finally:
        camera.stop()
        detector.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
