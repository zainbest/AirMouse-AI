"""Application-specific exceptions (one base class so callers can catch them all)."""


class AirMouseError(Exception):
    """Base class for all AirMouse errors."""


class ConfigError(AirMouseError):
    """Configuration file is invalid."""


class CameraError(AirMouseError):
    """Camera could not be opened or stopped delivering frames."""


class ModelNotFoundError(AirMouseError):
    """A required model asset is missing."""


class VisionError(AirMouseError):
    """Computer-vision inference failed."""
