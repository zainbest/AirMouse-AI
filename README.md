# AirMouse AI

Secure hand-gesture mouse control for Windows (work in progress: Phases 1-3 complete).

## Quick start (PowerShell, inside the project folder, venv active)
```powershell
pip install -r requirements\base.txt -r requirements\dev.txt
python scripts\check_environment.py --camera
python -m pytest
python scripts\phase2_demo.py   # landmarks only
python scripts\phase3_demo.py   # landmarks + 5 finger states + pose
```
The demos only draw landmarks; it never moves your mouse. Press `q` to quit.

Model file expected at `data\models\hand_landmarker.task` (or set `AIRMOUSE_HAND_MODEL`).
See `docs/PHASE1_ASSESSMENT.md` and `docs/PROGRESS.md`.
