"""Phase 5E: AirMouse cursor movement, drag-and-drop, and right-click.

POINTING = move cursor.
SPACE = emergency stop / resume.
Q or ESC = quit.

Pinch and hold to drag; release to drop. Two-finger gestures scroll.
"""
from __future__ import annotations

import argparse
import getpass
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
from airmouse.security import AuthenticationError, OwnerAuthenticator
from airmouse.core.paths import hand_model_path, user_data_dir
from airmouse.vision.fingers import FingerAnalyzer
from airmouse.vision.hand_types import Finger, FingerState
from airmouse.vision.gestures import Gesture, GestureRecognizer
from airmouse.vision.hand_detector import HandDetector
from airmouse.vision.cursor import CursorSmoother
from airmouse.vision.drag import DragController
from airmouse.vision.advanced_clicks import AdvancedClickController
from airmouse.vision.overlay import draw_analysis, draw_hands, draw_status
from airmouse.vision.smoothing import HandAnalysisSmoother


def main() -> int:
    parser = argparse.ArgumentParser(description="AirMouse AI Phase 5D cursor and drag control")
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--hand", choices=["Left", "Right"], default="Right")
    args = parser.parse_args()

    # Phase 6A: owner authentication before camera startup.
    auth = OwnerAuthenticator()

    if not auth.is_configured:
        print("\n=== AIR MOUSE OWNER SETUP ===")
        new_pin = getpass.getpass("Create an 8-12 digit owner PIN: ")
        confirmation = getpass.getpass("Confirm owner PIN: ")
        try:
            auth.setup(new_pin, confirmation)
            print("Owner PIN configured successfully.")
        except AuthenticationError as exc:
            print(f"Authentication setup failed: {exc}")
            return 1

    print("\n=== AIR MOUSE OWNER LOGIN ===")
    owner_pin = getpass.getpass("Enter owner PIN: ")

    try:
        if not auth.verify(owner_pin):
            print("Access denied. Incorrect PIN or temporary lockout.")
            return 1
    except AuthenticationError as exc:
        print(f"Authentication error: {exc}")
        return 1

    print("Owner authenticated. Session expires after 15 minutes.")


    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0

    screen_w, screen_h = pyautogui.size()
    margin = 0.05
    cursor_smoother = CursorSmoother(
        alpha=0.22,
        fast_alpha=0.65,
        responsive_distance=80.0,
    )
    scroll_last_y = None
    scroll_accumulator = 0.0
    scroll_smooth_y = None
    scroll_missing_frames = 0
    SCROLL_THRESHOLD = 0.0025
    SCROLL_SMOOTHING = 0.35
    SCROLL_MISSING_TOLERANCE = 5
    scroll_frame_counter = 0
    scroll_previous_direction = 0
    SCROLL_EVERY_FRAMES = 3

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
    drag_controller = DragController()
    advanced_click_controller = AdvancedClickController()
    three_finger_stable = False
    three_finger_active_frames = 0
    three_finger_release_frames = 0
    fps = 0.0
    last_t = time.perf_counter()
    infer_ms = 0.0

    print("\nAirMouse Phase 5C started.")
    print(f"Control hand: {args.hand}")
    print("POINTING = move | INDEX PINCH = drag | THREE FINGERS UP = right-click | V UP/DOWN = scroll | SPACE = pause | Q = quit")
    print("Pinch and hold to drag. Release pinch to drop. Tracking loss releases automatically.")

    try:
        while True:
            if not auth.is_authenticated:
                print("\nOWNER SESSION EXPIRED. All mouse control stopped.")
                drag_controller.release()
                try:
                    pyautogui.mouseUp(button="left")
                except Exception:
                    pass
                break

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            if key == 32:
                enabled = not enabled
                cursor_smoother.reset()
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
            tracking_valid = False
            three_finger_active = False
            scroll_direction = None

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

                if (
                    label == args.hand
                    and analysis is not None
                    and analysis.valid
                    and not analysis.stale
                ):
                    tracking_valid = True
                    states = analysis.states
                    three_finger_active = (
                        states.get(Finger.THUMB) == FingerState.DOWN
                        and states.get(Finger.INDEX) == FingerState.UP
                        and states.get(Finger.MIDDLE) == FingerState.UP
                        and states.get(Finger.RING) == FingerState.UP
                        and states.get(Finger.PINKY) == FingerState.DOWN
                    )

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
                    and not three_finger_active
                ):
                    if gesture_result.gesture == Gesture.PINCH:
                        pinch_active = True
                        thumb = hand.points[4]
                        index_tip = hand.points[8]
                        target_point = (
                            (float(thumb[0]) + float(index_tip[0])) / 2.0,
                            (float(thumb[1]) + float(index_tip[1])) / 2.0,
                        )
                    elif gesture_result.gesture == Gesture.POINTING:
                        release_confirmed = True
                        point = hand.points[8]
                        target_point = (float(point[0]), float(point[1]))
                    elif gesture_result.gesture == Gesture.TWO_FINGERS:
                        finger_tips_y = (
                            float(hand.points[8][1]) +
                            float(hand.points[12][1])
                        ) / 2.0

                        finger_bases_y = (
                            float(hand.points[5][1]) +
                            float(hand.points[9][1])
                        ) / 2.0

                        if finger_tips_y < finger_bases_y - 0.03:
                            scroll_direction = 1
                        elif finger_tips_y > finger_bases_y + 0.03:
                            scroll_direction = -1

            # Update recognizers for hands that disappeared.
            for label in list(smoothers):
                if label not in seen:
                    held = smoothers[label].update(None)
                    gesture_result = get_recognizer(label).update(held)
                    gesture_rows.append((label, gesture_result))

            # Require a stable three-finger pose before accepting either transition.
            if three_finger_active:
                three_finger_active_frames += 1
                three_finger_release_frames = 0
                if three_finger_active_frames >= 6:
                    three_finger_stable = True
            else:
                three_finger_release_frames += 1
                three_finger_active_frames = 0
                if three_finger_release_frames >= 6:
                    three_finger_stable = False

            # Pinch starts a drag; releasing or losing tracking releases the mouse.
            drag_action = drag_controller.update(
                pinch_active,
                enabled=enabled,
                tracking_valid=tracking_valid,
            )
            try:
                if drag_action == "press":
                    pyautogui.mouseDown(button="left")
                    print("Drag started.")
                elif drag_action == "release":
                    pyautogui.mouseUp(button="left")
                    print("Drag released.")
            except pyautogui.FailSafeException:
                enabled = False
                drag_controller.release()
                try:
                    pyautogui.mouseUp(button="left")
                except Exception:
                    pass
                print("FAILSAFE activated. Mouse released; control stopped.")

            # Three raised fingers trigger one right-click per pose.
            advanced_action = advanced_click_controller.update(
                0.0 if three_finger_stable else 1.0,
                index_pinch_active=pinch_active,
                dragging=drag_controller.dragging,
                enabled=enabled,
            )

            if advanced_action == "right_click":
                try:
                    pyautogui.click(button="right")
                    print("Right-click.")
                except pyautogui.FailSafeException:
                    enabled = False
                    drag_controller.release()
                    try:
                        pyautogui.mouseUp(button="left")
                    except Exception:
                        pass
                    print("FAILSAFE activated. Mouse released; control stopped.")
            # Continuously scroll while the two-finger direction is held.
            if enabled and scroll_direction is not None:
                if scroll_direction != scroll_previous_direction:
                    scroll_frame_counter = 0
                    scroll_previous_direction = scroll_direction

                scroll_frame_counter += 1

                if scroll_frame_counter >= SCROLL_EVERY_FRAMES:
                    try:
                        pyautogui.scroll(scroll_direction * 100)
                        scroll_frame_counter = 0
                    except pyautogui.FailSafeException:
                        enabled = False
                        scroll_frame_counter = 0
                        scroll_previous_direction = 0
                        print("FAILSAFE activated. Cursor control stopped.")
            else:
                # Stop immediately when the gesture disappears.
                scroll_frame_counter = 0
                scroll_previous_direction = 0

            # Move during POINTING and PINCH so the cursor can drag objects.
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

                cursor_x, cursor_y = cursor_smoother.update(
                    target_x, target_y
                )

                try:
                    pyautogui.moveTo(
                        int(cursor_x), int(cursor_y), duration=0
                    )
                except pyautogui.FailSafeException:
                    enabled = False
                    cursor_smoother.reset()
                    print("FAILSAFE activated. Cursor control stopped.")
            else:
                cursor_smoother.reset()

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

            # ---------------------------------------------------------
            # Phase 6C: Professional AI dashboard
            current_gesture = "IDLE"
            if three_finger_stable:
                current_gesture = "THREE FINGER"
            else:
                for gesture_label, gesture_result in gesture_rows:
                    if gesture_label == args.hand and gesture_result.active:
                        current_gesture = gesture_result.gesture.value.upper()
                        break

            if not enabled:
                mouse_action = "PAUSED"
            elif advanced_action == "right_click":
                mouse_action = "RIGHT CLICK"
            elif drag_controller.dragging:
                mouse_action = "DRAGGING"
            elif scroll_direction == 1:
                mouse_action = "SCROLL UP"
            elif scroll_direction == -1:
                mouse_action = "SCROLL DOWN"
            elif pinch_active:
                mouse_action = "PINCH / DRAG"
            elif target_point is not None:
                mouse_action = "MOVE CURSOR"
            else:
                mouse_action = "WAITING"

            confidence = next(
                (item.pose_confidence for label, item in panels
                 if label == args.hand and item.valid),
                0.0,
            )

            panel_x = max(10, width - 365)
            panel_y = 42
            panel_w = min(350, width - panel_x - 10)
            panel_h = 252

            overlay = view.copy()
            cv2.rectangle(
                overlay, (panel_x, panel_y),
                (panel_x + panel_w, panel_y + panel_h),
                (18, 24, 36), -1
            )
            cv2.addWeighted(overlay, 0.88, view, 0.12, 0, view)

            cv2.rectangle(
                view, (panel_x, panel_y),
                (panel_x + panel_w, panel_y + panel_h),
                (255, 190, 40), 2
            )

            cv2.putText(
                view, "AIR MOUSE AI  /  PHASE 6",
                (panel_x + 14, panel_y + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (255, 220, 80), 2, cv2.LINE_AA
            )
            cv2.line(
                view, (panel_x + 12, panel_y + 40),
                (panel_x + panel_w - 12, panel_y + 40),
                (255, 190, 40), 1
            )

            rows = [
                ("OWNER", "AUTHENTICATED", (90, 240, 130)),
                ("GESTURE", current_gesture, (255, 230, 130)),
                ("MOUSE ACTION", mouse_action, (255, 190, 90)),
                ("HAND TRACKING", "LOCKED" if tracking_valid else "SEARCHING",
                 (90, 240, 130) if tracking_valid else (0, 160, 255)),
                ("CONFIDENCE", f"{confidence:.2f}", (240, 240, 240)),
                ("PERFORMANCE", f"{fps:.1f} FPS  |  {infer_ms:.1f} ms",
                 (240, 240, 240)),
                ("SYSTEM", "READY" if enabled and tracking_valid else
                 "PAUSED" if not enabled else "WAITING",
                 (90, 240, 130) if enabled and tracking_valid else (0, 180, 255)),
            ]

            row_y = panel_y + 66
            for label, value, color in rows:
                cv2.putText(
                    view, label, (panel_x + 14, row_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.39,
                    (170, 185, 205), 1, cv2.LINE_AA
                )
                cv2.putText(
                    view, value, (panel_x + 145, row_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                    color, 1, cv2.LINE_AA
                )
                row_y += 25

            cv2.line(
                view, (panel_x + 12, panel_y + 238),
                (panel_x + panel_w - 12, panel_y + 238),
                (100, 115, 140), 1
            )
            cv2.putText(
                view, "SECURE SESSION  |  LIVE VISION",
                (panel_x + 14, panel_y + 249),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                (180, 200, 220), 1, cv2.LINE_AA
            )

            cv2.putText(
                view,
                f"Phase 5D | {args.hand} hand | Cursor: {control_status} | Pinch: DRAG",
                (10, height - 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (0, 255, 255), 1, cv2.LINE_AA,
            )
            cv2.putText(
                view,
                "PINCH: Hold and drag | Release: Drop | SPACE: Stop/Resume | Q: Quit",
                (10, height - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA,
            )

            cv2.imshow("AirMouse AI - Phase 6C Professional Dashboard", view)

    except pyautogui.FailSafeException:
        print("\nEmergency fail-safe activated. Cursor stopped.")
    finally:
        try:
            pyautogui.mouseUp(button="left")
        except Exception:
            pass
        camera.stop()
        detector.close()
        cv2.destroyAllWindows()

    print("Phase 5C stopped safely.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
