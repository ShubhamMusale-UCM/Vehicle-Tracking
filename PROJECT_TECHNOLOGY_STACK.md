Project Technology Stack — Vehicle Tracking

Overview
- Purpose: Real-time vehicle detection, license-plate recognition (ANPR), tracking, authorization, and analytics dashboard.
- Primary runtime: Python 3.x in virtual environment on Windows (also runnable on Linux).
- Key components: Detection/Engine, OCR, Data persistence, Backend API, Frontend Dashboard, Insights/Analytics, Scripts/Utilities.

Architecture Summary
- Ingest: Video streams (file, RTSP, webcam) feed into `dashboard_engine.py` and `yolobd.py` variants.
- Detection: YOLO-based models (yolo11m.pt, yolo11s.pt, etc.) detect vehicles and plates.
- ANPR: ANPR model (`anpr_best.pt`) local detector + OCRManager (EasyOCR local or Groq cloud).
- Tracking: Per-frame ID tracking maintained in engine; events emitted to `dashboard_data` for persistence.
- API & UI: `dashboard_server.py` (FastAPI) exposes REST + WebSocket; `dashboard/index.html` + `dashboard/app.js` is the SPA frontend.
- Analytics: `insights_*` scripts and `generate_insights.py` produce reports in `vehicle_data/`.

Module-by-Module Role & Technologies

- `dashboard_engine.py`
  - Role: Core vehicle IO engine — ingests video, runs detector, ANPR, tracking, and emits events.
  - How it works: Captures frames, runs YOLO model for vehicle & plate boxes, passes plate crops to `OCRManager`, uses simple tracker to maintain IDs and line-crossing logic for IN/OUT, calls `_register()` for authorization checks.
  - Technologies: Python, OpenCV (`cv2`), PyTorch/Ultralytics YOLO, EasyOCR (optional), requests (for Groq), threading.
  - Key interactions: Reads config via `dashboard_data.DataManager`; writes events to `vehicle_data/*.csv` and via WebSocket to frontend.

- `dashboard_server.py`
  - Role: HTTP + WebSocket server for dashboard, settings, and insights control.
  - How it works: FastAPI app exposing endpoints `/api/config`, `/api/ocr/*`, `/api/insights/*`, streaming endpoints for MJPEG or WS messages; updates persisted config and triggers background jobs.
  - Technologies: FastAPI, Uvicorn, Starlette WebSockets, JSONResponse/HTMLResponse.
  - Key interactions: Talks to `dashboard_data` for persisted config and to engine via shared data files or live WebSocket updates.

- `dashboard_data.py`
  - Role: Central data manager — load/save config, persist vehicle events, manage approved vehicles and alerts.
  - How it works: Provides `DataManager` with JSON config (`dashboard_data/config.json`) and CSV/JSON output under `vehicle_data/`; thread-safe updates to avoid races.
  - Technologies: Python, `json`, `pandas` (for analytics), `openpyxl` (for Excel export), threading/locks.

- `OCRManager` (in `dashboard_engine.py`)
  - Role: Abstracts OCR — supports `local` EasyOCR and `groq` cloud API with fallback.
  - How it works: `recognize_plate(image)` selects method based on config; local uses EasyOCR model and post-process rules; Groq uses base64 payloads and HTTP requests with exponential backoff handling 429.
  - Technologies: EasyOCR (local), Groq HTTP API (requests), numpy, image encoding utilities.

- `yolobd.py` / `vehicle_detection_v*` (in root / TRASH)
  - Role: Legacy or variant detection scripts for experimentation; prototypes for detection tuning and training loops.
  - How it works: Standalone scripts to load models and run inference on single videos or datasets.
  - Technologies: Ultralytics YOLO, PyTorch, OpenCV.

- `dashboard/index.html` + `dashboard/app.js` + `dashboard/style.css`
  - Role: Single-page dashboard UI — live feed, logs, security, analytics, and settings.
  - How it works: `app.js` initializes WebSocket to `ws://host/ws/live`, polls status endpoints, renders charts with Chart.js, posts config changes to `/api/config`, and calls `/api/ocr/test`.
  - Technologies: HTML/CSS/JS, Chart.js, Fetch API, WebSockets.

- Insights scripts (`insights_peak_times.py`, `insights_vehicle_classification.py`, `generate_insights.py`)
  - Role: Offline/periodic analytics to compute peak hours, classification trends, and generate HTML/JSON/CSV reports.
  - How it works: Read `vehicle_data/*.csv` or `counts.csv`, aggregate with pandas, produce `vehicle_data/insights_*.json` and `insights_summary.html`.
  - Technologies: Python, pandas, numpy, Jinja2 (if HTML templating used), openpyxl for Excel.

- `run_dashboard.bat`
  - Role: Single entry-point to activate venv and start insight generation + FastAPI server.
  - How it works: Activates `.venv`, runs `generate_insights.py` then starts `uvicorn dashboard_server:app`.
  - Technologies: Windows batch scripting, Python interpreter.

- `PARKING/` module
  - Role: Parking-specific detection and interactive slot creation tools.
  - How it works: Separate `PARKING/main.py` accepts arguments to create parking slots from a video, runs a YOLO parking model for slot occupancy detection, outputs slot JSON.
  - Technologies: Ultralytics YOLO, OpenCV, Python.

- Data & Models
  - `vehicle_data/`: Stores runtime CSV/JSON reports, snapshots, plate logs.
  - Models: `yolo11*.pt`, `anpr_best.pt`, `yolov8*.pt` — used by detection and ANPR pipelines.
  - Formats: PyTorch / Ultralytics model files (.pt), JSON, CSV.

- Notebooks / Tests
  - `test_import.py`, small scripts used to validate environment and imports.

Dependencies (key)
- Python packages (see `requirements.txt` / `requirements_dashboard.txt`):
  - fastapi, uvicorn, starlette
  - ultralytics (YOLO), torch
  - opencv-python (cv2)
  - easyocr
  - pandas, numpy
  - openpyxl
  - requests
  - chart.js (frontend via CDN)

Runtime & Deployment Notes
- Environment: Use the provided `.venv` on Windows; prefer `python -m venv .venv` and `pip install -r requirements.txt`.
- Start sequence (recommended):
  1. Activate venv: `source .venv/Scripts/activate` (Windows: `\.venv\Scripts\Activate.ps1`)
  2. (Optional) `python generate_insights.py` to pre-generate reports
  3. `python -m uvicorn dashboard_server:app --host 0.0.0.0 --port 8765`
- OCR choice: Default config supports `ocr_method` in `dashboard_data/config.json`. Use dashboard Settings to toggle between `local` and `groq`.

Quick File Map (where to look)
- Server & API: `dashboard_server.py`
- Engine & OCR: `dashboard_engine.py`
- Config & persistence: `dashboard_data.py` and `dashboard_data/config.json`
- Frontend: `dashboard/index.html`, `dashboard/app.js`, `dashboard/style.css`
- Insights: `insights_peak_times.py`, `insights_vehicle_classification.py`, `generate_insights.py`
- Entrypoint: `run_dashboard.bat`

Contact Points (data flows)
- Detection → `dashboard_engine` → events written to `vehicle_data/` and pushed to frontend via WebSocket.
- Settings changes → `dashboard/app.js` POST → `/api/config` → `dashboard_data` updates → engine picks up changes on next operation or via live config hooks.
- OCR: `OCRManager` invoked from engine; method selected from config; results influence authorization logic in `_register()`.

Suggestions & Next Steps
- Add a small README section pointing to `dashboard/index.html` settings for OCR switching (already implemented).
- Consider containerizing with Docker for consistent deployment.

---

If you want, I can (choose one):
- Add this file to the repo (done), or
- Expand each module with sequence diagrams and code pointers, or
- Generate a simplified one-page architecture diagram in Mermaid.

Detailed File Map (expanded)
----------------------------
This section lists important files and exactly what each does, where to look for key functions, and any special notes.

- Root / workspace
  - `run_dashboard.bat` — Windows entrypoint. Activates the virtualenv and starts the dashboard server (and may kick off insights generation). Look at the top of the file for the activation command and the `uvicorn` invocation.
  - `requirements.txt` / `requirements_dashboard.txt` — Use these to install Python dependencies. `requirements_dashboard.txt` contains dashboard-specific extras.

- Backend / API
  - `dashboard_server.py`
    - Purpose: Primary HTTP + WebSocket server for the dashboard UI and control plane.
    - Key locations: API route definitions (look for `@app.get` / `@app.post` decorators near top/mid-file), WebSocket handler (`/ws/live`), and endpoints under `/api/insights`, `/api/config`, `/api/ocr`.
    - Notes: Implements `api_ocr_status` and `api_ocr_test` endpoints used by the Settings UI.

- Engine / Detection
  - `dashboard_engine.py`
    - Purpose: Ingests camera frames, runs detection and tracking, invokes OCR, and emits events.
    - Key classes/functions: `VehicleIOEngine` (engine lifecycle), `_process_frame()` (frame pipeline), `_register()` (authorization + event creation), `_ocr_task()` (OCR worker). Search for `OCRManager` class for OCR internals.
    - Notes: Uses Ultralytics YOLO model files from repository root (e.g., `yolo11m.pt`) and `anpr_best.pt` for plate region detection.

  - `yolobd.py` and `vehicle_detection_v*.py`
    - Purpose: Standalone detection scripts and historical versions. Useful for quick experiments and reproducing single-file inference.

- Data persistence & config
  - `dashboard_data.py`
    - Purpose: Central data manager for configuration, approved vehicles list, alerts, and persisting vehicle events.
    - Key methods: `load_config()`, `save_config()`, `append_event()`, `add_alert()`, `get_approved()`.
    - Config file: `dashboard_data/config.json` — default values and OCR keys (`ocr_method`, `groq_api_key`) live here.

  - `vehicle_data/` directory
    - Contains runtime CSV/JSON outputs and snapshots.
    - Typical files: `vehicle_events.csv`, `analytics_report.json`, `insights_combined_report.json`, `insights_summary.html`, `plate_detections.csv`.

- OCR / ANPR
  - `anpr_best.pt` — ANPR model used to locate plate regions; then OCR is applied to that crop.
  - `OCRManager` (in `dashboard_engine.py`) — abstraction with two concrete methods:
    - `local` (EasyOCR): Runs EasyOCR reader locally; check availability via `import easyocr`.
    - `groq` (Groq API): Sends base64 image payloads to Groq; code handles retries/429s.

- Frontend
  - `dashboard/index.html`
    - Purpose: Main SPA markup with tabs (Live, Analytics, Logs, Security, Settings).
    - Where to change UI: Settings tab contains controls bound to `app.js` IDs (e.g., `sel-ocr-method`, `cfg-groq-key`).

  - `dashboard/app.js`
    - Purpose: Client JS that manages WebSocket connections, API calls, UI binding, and charts.
    - Key functions: `connectWS()`, `loadConfig()`, `liveConfig()`, `loadLogs()`, `loadAnalytics()`; OCR handlers added: `changeOCRMethod()`, `saveOCRConfig()`, `testOCR()`, `showOCRStatus()`.

  - `dashboard/style.css` — dashboard styling and responsive layout.

- Analytics / Insights
  - `insights_peak_times.py` — reads `vehicle_data` events and computes hourly/daily peaks; outputs JSON + CSV.
  - `insights_vehicle_classification.py` — computes vehicle type distribution and authorization trends.
  - `generate_insights.py` — coordinator script that runs both analyses and writes combined HTML/JSON output.

- Parking tools
  - `PARKING/main.py` — interactive tool to create parking slot configurations from video and detect occupancy.
  - `PARKING/config/` — slot definitions and related JSON files.

- Utilities & tests
  - `test_import.py` — run to quickly validate installed packages and environment imports.
  - `get-pip.py` — helper script (legacy) to bootstrap pip if needed.

If you want I can now expand any single file into a short call-flow (3–6 steps) showing how data moves through it (for example: single-frame -> detection -> crop -> OCR -> authorization -> event persisted). Which file should I expand first?
