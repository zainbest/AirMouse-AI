"""Adaptive 2D cursor smoothing for AirMouse."""

import math


class CursorSmoother:
    """Smooth small movements while responding quickly to large movements."""

    def __init__(
        self,
        alpha: float = 0.22,
        fast_alpha: float = 0.65,
        responsive_distance: float = 80.0,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be within (0, 1]")
        if not (alpha <= fast_alpha <= 1.0):
            raise ValueError("fast_alpha must be between alpha and 1")
        if not (responsive_distance > 0 and math.isfinite(responsive_distance)):
            raise ValueError("responsive_distance must be finite and positive")

        self.alpha = float(alpha)
        self.fast_alpha = float(fast_alpha)
        self.responsive_distance = float(responsive_distance)
        self._position: tuple[float, float] | None = None

    @property
    def position(self) -> tuple[float, float] | None:
        return self._position

    def reset(self) -> None:
        """Forget the previous position, for example after losing the hand."""
        self._position = None

    def update(self, x: float, y: float) -> tuple[float, float]:
        """Return a smoothed cursor position."""
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
            or not math.isfinite(x)
            or not math.isfinite(y)
        ):
            raise ValueError("cursor coordinates must be finite numbers")

        target = (float(x), float(y))

        if self._position is None:
            self._position = target
            return target

        old_x, old_y = self._position
        dx = target[0] - old_x
        dy = target[1] - old_y
        distance = math.hypot(dx, dy)

        responsiveness = min(distance / self.responsive_distance, 1.0)
        amount = self.alpha + (
            self.fast_alpha - self.alpha
        ) * responsiveness

        self._position = (
            old_x + amount * dx,
            old_y + amount * dy,
        )
        return self._position
