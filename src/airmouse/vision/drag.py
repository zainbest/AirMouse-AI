"""Safe mouse drag state management with release tolerance."""


class DragController:
    def __init__(self, release_frames_required: int = 8):
        if release_frames_required < 1:
            raise ValueError("release_frames_required must be at least 1")

        self.dragging = False
        self.release_frames_required = release_frames_required
        self.release_frames = 0

    def update(
        self,
        pinch_active: bool,
        enabled: bool = True,
        tracking_valid: bool = True,
    ) -> str:
        if not enabled or not tracking_valid:
            return self.release()

        if pinch_active:
            self.release_frames = 0

            if not self.dragging:
                self.dragging = True
                return "press"

            return "hold"

        if self.dragging:
            self.release_frames += 1

            if self.release_frames >= self.release_frames_required:
                return self.release()

            return "hold"

        return "idle"

    def release(self) -> str:
        was_dragging = self.dragging
        self.dragging = False
        self.release_frames = 0
        return "release" if was_dragging else "idle"
