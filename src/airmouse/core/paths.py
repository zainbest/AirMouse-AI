"""Path resolution. No hardcoded user paths; works from source and from PyInstaller."""
from __future__ import annotations

import os
import sys
from pathlib import Path

HAND_MODEL_FILENAME = "hand_landmarker.task"
MODEL_ENV_VAR = "AIRMOUSE_HAND_MODEL"


def project_root() -> Path:
    """Root folder: PyInstaller bundle dir when frozen, otherwise the repository root."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[3]


def user_data_dir() -> Path:
    """Per-user writable folder (config, logs, database). %APPDATA%\\AirMouseAI on Windows."""
    base = os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    path = Path(base) / "AirMouseAI"
    path.mkdir(parents=True, exist_ok=True)
    return path


def hand_model_path() -> Path:
    """Locate the hand landmarker model. Env var override wins, then data/models/."""
    override = os.environ.get(MODEL_ENV_VAR)
    if override:
        return Path(override)
    return project_root() / "data" / "models" / HAND_MODEL_FILENAME
