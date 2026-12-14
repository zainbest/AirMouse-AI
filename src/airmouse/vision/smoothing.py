"""Temporal stabilisation: removes single-frame flicker from finger states and poses."""
from __future__ import annotations

from typing import Generic, Optional, TypeVar

from ..core.config import FingerConfig
from .fingers import HandAnalysis, with_stable
from .hand_types import Finger, FingerState, HandPose

T = TypeVar("T")


class StateStabilizer(Generic[T]):
    """Accepts a new value only after it was seen ``confirm_frames`` times in a row."""

    def __init__(self, confirm_frames: int = 3) -> None:
        if confirm_frames < 1:
            raise ValueError("confirm_frames must be >= 1")
        self._confirm = confirm_frames
        self.reset()

    def reset(self) -> None:
        self._stable: Optional[T] = None
        self._pending: Optional[T] = None
        self._count = 0

    @property
    def value(self) -> Optional[T]:
        return self._stable

    def update(self, value: T) -> T:
        if self._stable is None:          # first sample is adopted immediately
            self._stable = value
            return value
        if value == self._stable:
            self._pending, self._count = None, 0
        elif value == self._pending:
            self._count += 1
            if self._count >= self._confirm:
                self._stable, self._pending, self._count = value, None, 0
        else:
            self._pending, self._count = value, 1
            if self._confirm == 1:
                self._stable, self._pending, self._count = value, None, 0
        return self._stable


class HandAnalysisSmoother:
    """Stabilises the analysis of ONE hand over time and bridges brief detection dropouts.

    A dropout (None / invalid analysis) returns the last stable result flagged ``stale=True`` for up to
    ``max_missing_frames`` frames, then resets and returns None. Later phases must not treat stale
    results as a fresh gesture.
    """

    def __init__(self, cfg: FingerConfig | None = None) -> None:
        cfg = cfg or FingerConfig()
        self._max_missing = cfg.max_missing_frames
        self._finger_stab = {f: StateStabilizer[FingerState](cfg.smoothing_frames) for f in Finger}
        self._pose_stab = StateStabilizer[HandPose](cfg.smoothing_frames)
        self._missing = 0
        self._last: Optional[HandAnalysis] = None

    def reset(self) -> None:
        for s in self._finger_stab.values():
            s.reset()
        self._pose_stab.reset()
        self._missing, self._last = 0, None

    def update(self, analysis: Optional[HandAnalysis]) -> Optional[HandAnalysis]:
        if analysis is None or not analysis.valid:
            self._missing += 1
            if self._last is not None and self._missing <= self._max_missing:
                from dataclasses import replace
                return replace(self._last, stale=True)
            self.reset()
            return None
        self._missing = 0
        states = {f: self._finger_stab[f].update(s) for f, s in analysis.states.items()}
        pose = self._pose_stab.update(analysis.pose)
        self._last = with_stable(analysis, states, pose)
        return self._last
