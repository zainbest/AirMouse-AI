# Phase 3 - Finger states and hand pose

Code: `src/airmouse/vision/` - `fingers.py` (analyser), `pose.py` (pose rules), `smoothing.py` (stabiliser),
`geometry.py`, `hand_types.py`. Config: `AppConfig.finger` (`FingerConfig`). No webcam, GUI or mouse access.

## Data flow
`HandLandmarks` (Phase 2) -> `FingerAnalyzer.analyze()` -> `HandAnalysis` -> optional `HandAnalysisSmoother`.

```python
from airmouse.vision.fingers import FingerAnalyzer
analysis = FingerAnalyzer().analyze(hand, aspect_ratio=frame_w / frame_h)
analysis.pose            # HandPose.POINTING
analysis.states          # {Finger.THUMB: DOWN, Finger.INDEX: UP, ...}
analysis.palm.facing     # PalmFacing.FRONT / BACK / SIDE / UNKNOWN
analysis.pinch_distance  # thumb tip - index tip, divided by palm size (used by Phase 4 click gestures)
```

## How a finger is judged (rotation-invariant: the hand can point in any direction)
* **Index/middle/ring/pinky** - extension score 0..1 from the PIP joint angle (35 %), finger straightness
  `|knuckle-tip| / chain length` (30 %) and reach `|wrist-tip| / |wrist-knuckle|` (35 %). UP if >= 0.60.
* **Thumb** - IP joint angle (30 %), tip distance from the index knuckle (30 %), and the signed sideways
  distance of the tip from the palm axis (40 %): a thumb folded across the palm is near zero or negative.
  UP if >= 0.55. A thumb resting flat beside the hand counts as DOWN.
* Metric 3D `world` landmarks are preferred; image landmarks are corrected with the frame aspect ratio.
* `confidence` = distance of the score from the threshold. Scores near the threshold are ambiguous and make
  the pose `UNKNOWN` instead of a guess.

## Poses
| Pose | Rule (thumb is free except for FIST) |
|---|---|
| OPEN_PALM | index, middle, ring, pinky UP |
| FIST | four fingers DOWN and thumb DOWN (thumb out = thumbs-up -> UNKNOWN) |
| POINTING | index UP, other three DOWN |
| TWO_FINGERS | index + middle UP, ring + pinky DOWN |
| UNKNOWN | anything else, ambiguous fingers, or unreliable landmarks |

## Handedness and orientation
* Frames are mirrored (selfie view) before detection, so MediaPipe's Left/Right label is the user's real hand.
* Finger states do **not** depend on the label (geometry only), so a wrong label cannot corrupt them.
* `palm.facing` (FRONT = palm toward camera) **does** depend on the label and flips if it is wrong.
* `palm.rotation_deg` 0 = fingers up, +90 = fingers point right; `palm.direction` is UP/RIGHT/DOWN/LEFT.

## Safety behaviour
* `analyze_points()` never raises. Wrong shape, NaN/inf, collapsed or non-anatomical landmarks -> `valid=False`,
  every finger `UNKNOWN`, pose `UNKNOWN`. Plausibility checks: bone lengths, palm width, knuckle row spacing,
  planarity and total span relative to palm size.
* `HandAnalysisSmoother`: a new finger state/pose needs 3 consecutive frames (`smoothing_frames`); a lost hand
  is held for up to 3 frames flagged `stale=True`, then dropped. **Later phases must ignore stale results for
  triggering actions.**

## Validation status (be aware)
* Verified by automated tests on synthetic hands: all five fingers, left/right, front/back, in-plane roll
  (8 angles), pitch/yaw tilts, 3 hand sizes, 2 mm landmark noise, image-only mode, invalid input.
  Random garbage landmarks are accepted as a hand ~0.1 % of the time (28 / 20,000 in one measurement).
* **Not yet verified on real recordings.** Thresholds come from anatomy and synthetic hands. Use
  `scripts/phase3_demo.py` to check them on your own hand; tell me which poses misclassify and the thresholds
  in `FingerConfig` can be calibrated (Phase 12 adds proper calibration).
* Known limits: a finger pointing straight at the camera is foreshortened (3D world landmarks help but
  are noisy); a half-bent finger is intentionally ambiguous.
