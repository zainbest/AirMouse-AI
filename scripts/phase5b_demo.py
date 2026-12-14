"""Phase 5B: AirMouse cursor movement and pinch clicking.

POINTING = move cursor.
SPACE = emergency stop / resume.
Q or ESC = quit.

No mouse clicks or scrolling are performed.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import pyautogui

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
    parser = argparse.ArgumentParser(description="AirMouse AI Phase 5B cursor and click control")
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--hand", choices=["Left", "Right"], default="Right")
    args = parser.parse_args()

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0

    screen_w, screen_h = pyautogui.size()
    margin = 0.05
    cursor_alpha = 0.22
    cursor_x = None
    cursor_y = None

    cfg = AppConfig.load(user_data_dir() / "config.json")
    if args.camera is not None:
        cfg.camera.device_index = args.camera

    setup_logging(cfg.log_level, user_data_dir() / "logs")

    analyzer = FingerAnalyzer(cfg.finger)
    smoothers = {}
    recognizers = {}

    def get_recognizer(label):
        return recognizers.setdefault(
            label,
            GestureRecognizer(
                confirm_frames=cfg.finger.smoothing_frames,
                min_pose_confidence=cfg.finger.min_pose_confidence,
            ),
        )

    camera = CameraWorker(cfg.camera)
    detector = None
    enabled = True

    try:
        detector = HandDetector(hand_model_path(), cfg.hand)
        camera.start()
    except AirMouseError as exc:
        print(f"ERROR: {exc}")
        if detector is not None:
            detector.close()
        return 1

    last_index = 0
    pinch_latched = False
    pinch_release_frames = 0
    PINCH_RELEASE_REQUIRED = 20
    fps = 0.0
    last_t = time.perf_counter()
    infer_ms = 0.0

    print("\nAirMouse Phase 5B started.")
    print(f"Control hand: {args.hand}")
    print("POINTING = move | PINCH = left-click | SPACE = stop/resume | Q/ESC = quit")
    print("Pinch once to click. Return to POINTING for 20 frames before the next click.")

    try:
        while True:
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            if key == 32:
                enabled = not enabled
                cursor_x = cursor_y = None
                print("Cursor control:", "ENABLED" if enabled else "STOPPED")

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
            target_point = None
            pinch_active = False
            release_confirmed = False

            for hand in result.hands:
                label = hand.handedness.value
                seen.add(label)

                analysis = analyzer.analyze(
                    hand,
                    aspect_ratio=width / height,
                )

                analysis = smoothers.setdefault(
                    label, HandAnalysisSmoother(cfg.finger)
                ).update(analysis)

                if analysis is None:
                    gesture_result = get_recognizer(label).update(None)
                    gesture_rows.append((label, gesture_result))
                    continue

                gesture_result = get_recognizer(label).update(analysis)
                panels.append((label, analysis))
                gesture_rows.append((label, gesture_result))

                if (
                    enabled
                    and label == args.hand
                    and analysis.valid
                    and not analysis.stale
                    and gesture_result.active
                ):
                    if gesture_result.gesture == Gesture.PINCH:
                        pinch_active = True
                    elif gesture_result.gesture == Gesture.POINTING:
                        release_confirmed = True
                        point = hand.points[8]
                        target_point = (float(point[0]), float(point[1]))

            # Update recognizers for hands that disappeared.
            for label in list(smoothers):
                if label not in seen:
                    held = smoothers[label].update(None)
                    gesture_result = get_recognizer(label).update(held)
                    gesture_rows.append((label, gesture_result))

            # One click per pinch. Re-arm only after 20 confirmed POINTING frames.
            if pinch_active:
                pinch_release_frames = 0

                if enabled and not pinch_latched:
                    try:
                        pyautogui.click(button="left")
                        print("Left click!")
                        pinch_latched = True
                    except pyautogui.FailSafeException:
                        enabled = False
                        pinch_latched = True
                        print("FAILSAFE activated. Cursor control stopped.")

            elif pinch_latched and release_confirmed:
                pinch_release_frames += 1

                if pinch_release_frames >= PINCH_RELEASE_REQUIRED:
                    pinch_latched = False
                    pinch_release_frames = 0
                    print("Ready for next pinch.")

            elif pinch_latched:
                # Missing or uncertain gestures do not count as a release.
                pinch_release_frames = 0

            # Move only when the selected hand has a confirmed POINTING gesture.
            if target_point is not None:
                nx, ny = target_point

                nx = max(0.0, min(1.0, nx))
                ny = max(0.0, min(1.0, ny))

                target_x = int(
                    (margin + nx * (1 - 2 * margin)) * (screen_w - 1)
                )
                target_y = int(
                    (margin + ny * (1 - 2 * margin)) * (screen_h - 1)
                )

                if cursor_x is None:
                    cursor_x, cursor_y = target_x, target_y
                else:
                    cursor_x += cursor_alpha * (target_x - cursor_x)
                    cursor_y += cursor_alpha * (target_y - cursor_y)

                try:
                    pyautogui.moveTo(
                        int(cursor_x), int(cursor_y), duration=0
                    )
                except pyautogui.FailSafeException:
                    enabled = False
                    cursor_x = cursor_y = None
                    print("FAILSAFE activated. Cursor control stopped.")
            else:
                cursor_x = cursor_y = None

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

            y = 55
            for label, gesture_result in gesture_rows:
                status = "ACTIVE" if gesture_result.active else "WAITING"
                message = (
                    f"{label}: {gesture_result.gesture.value} | {status}"
                )
                color = (
                    (0, 220, 0)
                    if gesture_result.active
                    else (0, 180, 255)
                )
                cv2.putText(
                    view, message, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 2, cv2.LINE_AA,
                )
                y += 27

            control_status = (
                "STOPPED" if not enabled
                else "MOVING" if target_point is not None
                else "WAITING FOR POINTING"
            )

            cv2.putText(
                view,
                f"Phase 5B | {args.hand} hand | Cursor: {control_status} | Pinch: CLICK",
                (10, height - 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (0, 255, 255), 1, cv2.LINE_AA,
            )
            cv2.putText(
                view,
                "PINCH: Left-click | SPACE: Stop/Resume | Q/ESC: Quit",
                (10, height - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA,
            )

            cv2.imshow("AirMouse AI - Phase 5B Cursor and Click Control", view)

    except pyautogui.FailSafeException:
        print("\nEmergency fail-safe activated. Cursor stopped.")
    finally:
        camera.stop()
        detector.close()
        cv2.destroyAllWindows()

    print("Phase 5B stopped safely.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
