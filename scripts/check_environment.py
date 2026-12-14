"""Phase 1 environment validator. Run:  python scripts\\check_environment.py [--camera]

Checks Python, packages, duplicate OpenCV installs, requirements.txt encoding, the hand model file,
and (if MediaPipe is installed) that the model really loads and runs on a blank image.
Exit code 0 = all required checks passed.
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import platform
import struct
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

results: list[tuple[str, str, str]] = []  # (status, name, detail)


def record(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))
    icon = {"PASS": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]"}[status]
    print(f"{icon} {name}" + (f" - {detail}" if detail else ""))


def version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def check_python() -> None:
    v = sys.version_info
    if v < (3, 10):
        record("FAIL", "Python version", f"{platform.python_version()} (need 3.10+)")
    elif v >= (3, 14):
        record("WARN", "Python version", f"{platform.python_version()} - some ML wheels may not exist yet")
    else:
        record("PASS", "Python version", platform.python_version())
    bits = struct.calcsize("P") * 8
    record("PASS" if bits == 64 else "FAIL", "Python architecture", f"{bits}-bit")
    record("PASS" if sys.platform == "win32" else "WARN", "Operating system", platform.platform())
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    record("PASS" if in_venv else "WARN", "Virtual environment", "active" if in_venv else "NOT active")


def check_packages() -> None:
    for pkg in ("numpy", "opencv-python", "mediapipe"):
        v = version(pkg)
        record("PASS" if v else "FAIL", f"package {pkg}", v or "not installed")
    cv_variants = [p for p in ("opencv-python", "opencv-contrib-python", "opencv-python-headless",
                               "opencv-contrib-python-headless") if version(p)]
    if len(cv_variants) > 1:
        record("WARN", "duplicate OpenCV packages",
               f"{', '.join(cv_variants)} - they overwrite each other's files; keep exactly one")
    for pkg in ("PySide6", "cryptography", "SQLAlchemy", "pyautogui", "ollama", "pytest"):
        v = version(pkg)
        record("PASS" if v else "WARN", f"package {pkg} (later phases)" if pkg != "pytest" else "package pytest",
               v or "not installed")
    heavy = [p for p in ("torch", "transformers", "sentence-transformers", "streamlit") if version(p)]
    if heavy:
        record("WARN", "heavy packages installed", f"{', '.join(heavy)} - make the installer huge; not used by Phases 1-2")


def check_requirements_file() -> None:
    req = ROOT / "requirements.txt"
    if not req.exists():
        record("WARN", "requirements.txt", "missing")
        return
    head = req.read_bytes()[:2]
    if head in (b"\xff\xfe", b"\xfe\xff"):
        record("WARN", "requirements.txt encoding", "UTF-16 (created by PowerShell '>'); convert to UTF-8")
    else:
        record("PASS", "requirements.txt encoding", "UTF-8/ASCII")


def check_model() -> None:
    from airmouse.core.paths import hand_model_path

    path = hand_model_path()
    if not path.is_file():
        record("FAIL", "hand model file", f"missing: {path}")
        return
    size = path.stat().st_size
    try:
        names = zipfile.ZipFile(path).namelist()
        ok = {"hand_detector.tflite", "hand_landmarks_detector.tflite"} <= set(names)
    except zipfile.BadZipFile:
        ok = False
    record("PASS" if ok else "FAIL", "hand model file", f"{path.name}, {size / 1e6:.1f} MB" if ok else "corrupt")


def check_model_loads() -> None:
    if not version("mediapipe") or not version("opencv-python"):
        return
    import numpy as np
    from airmouse.core.config import HandConfig
    from airmouse.core.paths import hand_model_path
    from airmouse.vision.hand_detector import HandDetector

    try:
        with HandDetector(hand_model_path(), HandConfig()) as det:
            res = det.detect(np.zeros((480, 640, 3), np.uint8), 1)
        record("PASS", "model loads and runs", f"blank frame inference {res.inference_ms:.1f} ms, hands={len(res.hands)}")
    except Exception as exc:
        record("FAIL", "model loads and runs", str(exc))


def check_camera() -> None:
    from airmouse.camera.camera import list_cameras

    cams = list_cameras()
    record("PASS" if cams else "FAIL", "webcam", f"indices found: {cams}" if cams else "no camera could be opened")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", action="store_true", help="also probe webcams")
    args = parser.parse_args()
    check_python()
    check_packages()
    check_requirements_file()
    check_model()
    check_model_loads()
    if args.camera:
        check_camera()
    fails = sum(1 for s, *_ in results if s == "FAIL")
    warns = sum(1 for s, *_ in results if s == "WARN")
    print(f"\nSummary: {len(results) - fails - warns} passed, {warns} warnings, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
