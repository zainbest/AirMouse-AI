# Phase 1 - Repository assessment (inspected 2026-12-14)

## What the uploaded project actually contains
| Item | Finding |
|---|---|
| Python source files | **None.** Only empty folders: `src/agent`, `src/assistant`, `src/control`, `src/rag`, `src/vision`, `data/chroma_db`, `data/documents` |
| Entry point | None |
| Camera / hand tracking code | None (only the model file exists) |
| Ollama integration | Packages listed (`ollama`, `langchain-ollama`, `langgraph`, `chromadb`) but **no code** |
| Tests | None |
| Virtual environment | Not in the zip (you have one locally; it was not inspected) |
| Model | `data/models/hand_landmarker.task` - 7.8 MB, valid MediaPipe bundle (contains `hand_detector.tflite` + `hand_landmarks_detector.tflite`) |
| `requirements.txt` | 6.4 KB, **UTF-16 encoded** (PowerShell `pip freeze > file`), 190 packages |

Nothing was overwritten or deleted. Existing folders are left alone; new code lives in `src/airmouse/`.

## Dependency findings
1. **Duplicate OpenCV:** `opencv-python` AND `opencv-contrib-python` are both pinned. They share files and overwrite each other. Keep one (`opencv-python`).
2. **Heavy, unused packages:** `torch`, `transformers`, `sentence-transformers`, `streamlit`, `matplotlib`, `pandas`, `scikit-learn`, `kubernetes`. They add gigabytes to a PyInstaller installer and are not needed for Phases 1-9. `sentence-transformers`/`torch` may be reconsidered for the optional RAG assistant (Phase 11) - prefer Ollama embeddings.
3. **Missing for later phases:** PySide6, cryptography, pywin32 (DPAPI), alembic, pytest, pyinstaller. Added when their phase starts.
4. **Face authentication:** `onnxruntime` is already present, which suits an ONNX face-embedding model (e.g. ArcFace/MobileFaceNet). Licensing of the model must be checked before choosing (Phase 6). Many popular face models (InsightFace pretrained) are **non-commercial**.
5. **Unverified pins:** many versions in the file (e.g. `numpy 2.5.5`, `opencv 5.1.0.95`, `mediapipe 1.4.0`) are newer than I can independently verify. Phase 2 code was tested here with mediapipe 0.10.33 / numpy 2.5.4 / opencv 5.0.0; it uses only the stable MediaPipe *Tasks* API. Run `scripts/check_environment.py` on your PC to confirm your exact versions.
6. **Encoding:** convert requirements to UTF-8 (tools like Dependabot/PyInstaller helpers expect it). The original is kept untouched.

## Recommended structure (matches the master prompt)
`src/airmouse/{core,camera,vision,authentication,gestures,control,security,ai,database,ui}`.
Phases 1-2 create `core`, `camera`, `vision`. Old empty folders `agent/assistant/rag` map to `ai/` in Phase 11.

## Modules still missing
authentication, gestures, control, security, database, ui, ai, installer, docs (security/privacy).
