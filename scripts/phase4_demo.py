"""Phase 4 demo: live webcam + stable hand gesture recognition.

Gestures: OPEN_PALM, FIST, POINTING, TWO_FINGERS, PINCH.
Keys: q / Esc = quit, s = toggle temporal smoothing.

This script ONLY displays gestures. It never controls the mouse.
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
from airmouse.vision.gestures import Gesture, GestureRecognizer
from airmouse.vision.hand_detector import HandDetector
from airmouse.vision.overlay import draw_analysis, draw_hands, draw_status
from airmouse.vision.smoothing import HandAnalysisSmoother


def main() -> int:
    parser = argparse.ArgumentParser(description="AirMouse AI Phase 4 gesture demo")
    parser.add_argument("--camera", type=int, default=None)
    args = parser.parse_args()

    cfg = AppConfig.load(user_data_dir() / "config.json")
    if args.camera is not None:
        cfg.camera.device_index = args.camera

    setup_logging(cfg.log_level, user_data_dir() / "logs")

    analyzer = FingerAnalyzer(cfg.finger)
    smoothers: dict[str, HandAnalysisSmoother] = {}
    recognizers: dict[str, GestureRecognizer] = {}
    smoothing = True

    def get_recognizer(label: str) -> GestureRecognizer:
        return recognizers.setdefault(
            label,
            GestureRecognizer(
                confirm_frames=cfg.finger.smoothing_frames,
                min_pose_confidence=cfg.finger.min_pose_confidence,
            ),
        )

    camera = CameraWorker(cfg.camera)
    detector = None

    try:
        detector = HandDetector(hand_model_path(), cfg.hand)
        camera.start()
    except AirMouseError as exc:
        print(f"ERROR: {exc}")
        if detector is not None:
            detector.close()
        return 1

    last_index = 0
    fps = 0.0
    last_t = time.perf_counter()
    infer_ms = 0.0

    try:
        while True:
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            if key == ord("s"):
                smoothing = not smoothing
                smoothers.clear()
                recognizers.clear()

            if camera.state.value == "failed":
                print("ERROR: camera failed:", camera.last_error)
                return 1

            frame = camera.latest_frame()
            if frame is None or frame.index == last_index:
                continue

            last_index = frame.index
            height, width = frame.image.shape[:2]

            result = detector.detect(frame.image, frame.timestamp_ms)

            panels = []
            gesture_rows = []
            seen = set()

            for hand in result.hands:
                label = hand.handedness.value
                seen.add(label)

                analysis = analyzer.analyze(
                    hand,
                    aspect_ratio=width / height,
                )

                if smoothing:
                    analysis = smoothers.setdefault(
                        label,
                        HandAnalysisSmoother(cfg.finger),
                    ).update(analysis)

                recognizer = get_recognizer(label)

                if analysis is None:
                    gesture_result = recognizer.update(None)
                    continue

                gesture_result = recognizer.update(analysis)
                panels.append((label, analysis))
                gesture_rows.append((label, gesture_result))

            # Process hands that temporarily disappeared.
            if smoothing:
                for label in list(smoothers):
                    if label not in seen:
                        held = smoothers[label].update(None)
                        gesture_result = get_recognizer(label).update(held)

                        if held is not None:
                            panels.append((label, held))

                        gesture_rows.append((label, gesture_result))

            infer_ms = (
                0.9 * infer_ms + 0.1 * result.inference_ms
                if infer_ms else result.inference_ms
            )

            now = time.perf_counter()
            elapsed = max(now - last_t, 1e-6)
            fps = 0.9 * fps + 0.1 / elapsed if fps else 1 / elapsed
            last_t = now

            view = frame.image.copy()

            draw_hands(view, result)
            draw_status(view, fps, infer_ms, len(result.hands))
            draw_analysis(view, panels)

            # Display each hand's independently recognized gesture.
            y = 32
            for label, gesture_result in gesture_rows:
                gesture_name = gesture_result.gesture.value
                status = "ACTIVE" if gesture_result.active else "WAITING"

                color = (
                    (0, 220, 0)
                    if gesture_result.active
                    else (0, 180, 255)
                )

                message = (
                    f"{label}: {gesture_name} | {status} | "
                    f"{gesture_result.confidence:.2f}"
                )

                cv2.putText(
                    view,
                    message,
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                y += 30

            cv2.putText(
                view,
                f"Phase 4 | Smoothing: {'ON' if smoothing else 'OFF'} (S)",
                (10, view.shape[0] - 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.putText(
                view,
                "Q / ESC: Quit | Mouse control: DISABLED",
                (10, view.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("AirMouse AI - Phase 4 Gesture Recognition", view)

    finally:
        camera.stop()
        detector.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())