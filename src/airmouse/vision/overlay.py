"""Drawing helpers for the live preview (landmarks + FPS). Draws in place on a BGR frame."""
from __future__ import annotations

import cv2
import numpy as np

from .landmarks import HAND_CONNECTIONS, HandDetectionResult


def draw_hands(frame: np.ndarray, result: HandDetectionResult) -> np.ndarray:
    h, w = frame.shape[:2]
    for hand in result.hands:
        px = hand.to_pixels(w, h)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, tuple(px[a]), tuple(px[b]), (0, 200, 0), 2, cv2.LINE_AA)
        for x, y in px:
            cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1, cv2.LINE_AA)
        label = f"{hand.handedness.value} {hand.score:.2f}"
        cv2.putText(frame, label, (int(px[0][0]) - 20, int(px[0][1]) + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
    return frame


def draw_status(frame: np.ndarray, fps: float, inference_ms: float, hands: int) -> np.ndarray:
    text = f"FPS {fps:5.1f} | inference {inference_ms:5.1f} ms | hands {hands} | q = quit"
    cv2.putText(frame, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------- Phase 3: finger-state panel
_STATE_COLOR = {"UP": (80, 200, 80), "DOWN": (60, 60, 220), "UNKNOWN": (150, 150, 150)}
_POSE_COLOR = {"UNKNOWN": (150, 150, 150)}


def draw_analysis(frame: np.ndarray, analyses: list, origin: tuple[int, int] = (10, 44)) -> np.ndarray:
    """Draw one info panel per analysed hand (finger states, pose, palm facing, roll). In place."""
    x0, y = origin
    for label, a in analyses:
        cv2.rectangle(frame, (x0 - 6, y - 18), (x0 + 330, y + 100), (30, 30, 30), -1)
        title = f"{label}  pose: {a.pose.value}" if a.valid else f"{label}  (no reliable hand)"
        color = _POSE_COLOR.get(a.pose.value, (0, 220, 255)) if a.valid else (150, 150, 150)
        cv2.putText(frame, title + (" (held)" if a.stale else ""), (x0, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2, cv2.LINE_AA)
        cx = x0
        for name in ("THUMB", "INDEX", "MIDDLE", "RING", "PINKY"):
            state = "UNKNOWN"
            ext = ""
            for fa in a.fingers:
                if fa.finger.name == name:
                    state, ext = fa.state.value, f"{fa.extension:.2f}"
            cv2.rectangle(frame, (cx, y + 10), (cx + 60, y + 48), _STATE_COLOR[state], -1)
            cv2.putText(frame, name[:3], (cx + 4, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, state if state != "UNKNOWN" else "?", (cx + 4, y + 42), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1, cv2.LINE_AA)
            if ext:
                cv2.putText(frame, ext, (cx + 4, y + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
            cx += 64
        if a.valid:
            info = f"palm {a.palm.facing.value} | fingers {a.palm.direction.value} {a.palm.rotation_deg:+.0f} deg | conf {a.pose_confidence:.2f}"
            cv2.putText(frame, info, (x0, y + 86), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        y += 124
    return frame
