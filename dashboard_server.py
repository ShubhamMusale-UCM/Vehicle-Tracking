"""
Dashboard Server - FastAPI backend (Fixed)
"""
import asyncio, json, queue, cv2, numpy as np
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from dashboard_data   import DataManager
from dashboard_engine import SharedDataStore, VehicleIOEngine, ParkingEngine

app = FastAPI(title="VehicleIQ Dashboard")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

data_mgr = DataManager()
store    = SharedDataStore()
config   = data_mgr.load_config()
io_engine      = VehicleIOEngine(store, data_mgr, config.copy())
parking_engine = ParkingEngine(store, data_mgr, config.copy())

# ── WebSocket manager ─────────────────────────────────────────
class WSManager:
    def __init__(self): self.active: List[WebSocket] = []
    async def connect(self, ws: WebSocket):
        await ws.accept(); self.active.append(ws)
    def disconnect(self, ws: WebSocket):
        if ws in self.active: self.active.remove(ws)
    async def broadcast(self, msg: dict):
        dead = []
        for ws in self.active:
            try: await ws.send_json(msg)
            except: dead.append(ws)
        for ws in dead: self.disconnect(ws)

ws_manager = WSManager()

@app.on_event("startup")
async def startup():
    asyncio.create_task(_broadcast_loop())

async def _broadcast_loop():
    while True:
        try:
            ev = store.event_queue.get_nowait()
            await ws_manager.broadcast(ev)
        except queue.Empty: pass
        await asyncio.sleep(0.05)

# ── Static files ──────────────────────────────────────────────
DASH_DIR = Path(__file__).parent / "dashboard"
DASH_DIR.mkdir(exist_ok=True)
app.mount("/dashboard", StaticFiles(directory=str(DASH_DIR)), name="dashboard")

@app.get("/", response_class=HTMLResponse)
async def root():
    idx = DASH_DIR / "index.html"
    return idx.read_text(encoding="utf-8") if idx.exists() else "<h1>dashboard/index.html missing</h1>"

# ── Placeholder frame helper ──────────────────────────────────
def _make_placeholder(text="Engine stopped – click Start in Settings",
                      w=640, h=360) -> bytes:
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = (12, 18, 30)
    lines = text.split("–")
    for i, line in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(line.strip(), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.putText(frame, line.strip(), ((w-tw)//2, h//2 - 10 + i*28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (6, 182, 212), 1)
    _, buf = cv2.imencode('.jpg', frame)
    return buf.tobytes()

IO_PLACEHOLDER   = _make_placeholder("Entry/Exit Camera – Engine stopped – Start in Settings tab")
PARK_PLACEHOLDER = _make_placeholder("Parking Camera – Engine stopped – Start in Settings tab")

# ── MJPEG streams ─────────────────────────────────────────────
async def _stream_gen(get_fn, placeholder: bytes):
    while True:
        data = get_fn() or placeholder
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
        await asyncio.sleep(0.04)   # ~25 fps cap

@app.get("/stream/io")
async def stream_io():
    return StreamingResponse(_stream_gen(store.get_io_frame, IO_PLACEHOLDER),
                             media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/stream/parking")
async def stream_parking():
    return StreamingResponse(_stream_gen(store.get_parking_frame, PARK_PLACEHOLDER),
                             media_type="multipart/x-mixed-replace; boundary=frame")

# ── WebSocket ─────────────────────────────────────────────────
@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        await ws.send_json({"type": "snapshot", **store.get_summary()})
        while True:
            await asyncio.sleep(2)
            await ws.send_json({"type": "heartbeat", **store.get_summary()})
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)

# ── Pydantic ──────────────────────────────────────────────────
class SourcePayload(BaseModel):
    io_source:      Optional[str] = None
    parking_source: Optional[str] = None

class ConfigPayload(BaseModel):
    detection_conf:        Optional[float] = None
    plate_conf:            Optional[float] = None
    line_pos:              Optional[float] = None
    capture_zone:          Optional[int]   = None
    anpr_enabled:          Optional[bool]  = None
    iou_threshold:         Optional[float] = None
    alert_threshold:       Optional[int]   = None
    vehicle_model:         Optional[str]   = None
    anpr_model:            Optional[str]   = None
    region:                Optional[str]   = None
    parking_model:         Optional[str]   = None
    parking_slots_config:  Optional[str]   = None
    max_parking_slots:     Optional[int]   = None

class VehicleEntry(BaseModel):
    plate: str; owner: str; category: str
    valid_until: str = ""; notes: str = ""

# ── REST ──────────────────────────────────────────────────────
@app.get("/api/status")
async def api_status():
    return JSONResponse(store.get_summary())

@app.get("/api/config")
async def api_get_config():
    return JSONResponse(data_mgr.load_config())

@app.post("/api/config")
async def api_set_config(p: ConfigPayload):
    updates = {k: v for k, v in p.dict().items() if v is not None}
    if not updates: raise HTTPException(400, "No fields")
    data_mgr.save_config(updates)
    io_engine.update_config(updates)
    parking_engine.update_config(updates)
    return {"ok": True, "updated": list(updates.keys())}

@app.post("/api/engine/start")
async def api_start(p: SourcePayload):
    cfg = data_mgr.load_config()
    io_src   = p.io_source      or cfg.get("io_source", "")
    park_src = p.parking_source or cfg.get("parking_source", "")
    if p.io_source:      data_mgr.save_config({"io_source":      p.io_source})
    if p.parking_source: data_mgr.save_config({"parking_source": p.parking_source})
    if io_src:
        io_engine.update_config(data_mgr.load_config())
        io_engine.start(io_src)
    if park_src:
        parking_engine.update_config(data_mgr.load_config())
        parking_engine.start(park_src)
    return {"ok": True, "io_source": io_src, "parking_source": park_src,
            "io_running": store.io_running, "parking_running": store.parking_running}

@app.post("/api/engine/stop")
async def api_stop():
    io_engine.stop(); parking_engine.stop()
    return {"ok": True}

@app.get("/api/logs")
async def api_logs(limit: int = 300):
    return JSONResponse(data_mgr.get_vehicle_events(limit))

@app.get("/api/alerts")
async def api_alerts(limit: int = 100):
    return JSONResponse(data_mgr.get_alerts(limit))

@app.get("/api/analytics/hourly")
async def api_hourly(date: Optional[str] = None):
    return JSONResponse(data_mgr.get_hourly_counts(date))

@app.get("/api/analytics/daily")
async def api_daily(days: int = 7):
    return JSONResponse(data_mgr.get_daily_counts(days))

@app.get("/api/analytics/summary")
async def api_summary():
    return JSONResponse(data_mgr.get_today_summary())

@app.get("/api/vehicles/approved")
async def api_get_approved():
    return JSONResponse(data_mgr.get_approved_vehicles())

@app.post("/api/vehicles/approved")
async def api_add_approved(v: VehicleEntry):
    if not data_mgr.add_approved_vehicle(v.plate, v.owner, v.category, v.valid_until, v.notes):
        raise HTTPException(500, "Failed")
    return {"ok": True}

@app.delete("/api/vehicles/approved/{plate}")
async def api_del_approved(plate: str):
    if not data_mgr.remove_approved_vehicle(plate):
        raise HTTPException(500, "Failed")
    return {"ok": True}

# ── INSIGHTS API ──────────────────────────────────────────────
@app.post("/api/insights/generate")
async def api_generate_insights():
    """Generate peak times and vehicle classification reports."""
    import subprocess
    import sys
    try:
        # Run in background to not block dashboard
        subprocess.Popen(
            [sys.executable, "generate_insights.py"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        return {"ok": True, "message": "Insights generation started in background"}
    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.get("/api/insights/summary")
async def api_insights_summary():
    """Get combined insights report."""
    try:
        insights_file = Path("vehicle_data") / "insights_combined_report.json"
        if not insights_file.exists():
            return {"ok": False, "message": "Insights not yet generated. Call /api/insights/generate first."}
        with open(insights_file) as f:
            return JSONResponse(json.load(f))
    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.get("/api/insights/peak-times")
async def api_insights_peak_times():
    """Get peak times report."""
    try:
        report_file = Path("vehicle_data") / "peak_times_report.json"
        if not report_file.exists():
            return {"ok": False, "message": "Peak times report not found"}
        with open(report_file) as f:
            return JSONResponse(json.load(f))
    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.get("/api/insights/classification")
async def api_insights_classification():
    """Get vehicle classification report."""
    try:
        report_file = Path("vehicle_data") / "vehicle_classification_report.json"
        if not report_file.exists():
            return {"ok": False, "message": "Classification report not found"}
        with open(report_file) as f:
            return JSONResponse(json.load(f))
    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.get("/api/insights/dashboard.html", response_class=HTMLResponse)
async def api_insights_html():
    """Get insights HTML dashboard."""
    try:
        dashboard_file = Path("vehicle_data") / "insights_summary.html"
        if not dashboard_file.exists():
            return "<h1>Insights not yet generated</h1><p>Call /api/insights/generate first</p>"
        return dashboard_file.read_text(encoding="utf-8")
    except Exception as e:
        return f"<h1>Error</h1><p>{str(e)}</p>"

# ── OCR CONFIGURATION API ─────────────────────────────────────
@app.get("/api/ocr/status")
async def api_ocr_status():
    """Get current OCR method and status."""
    try:
        cfg = data_mgr.load_config()
        ocr_method = cfg.get('ocr_method', 'local')
        
        # Check if method is available
        if ocr_method == 'local':
            # Check if EasyOCR is available
            try:
                import easyocr
                available = True
            except ImportError:
                available = False
        else:
            # Check if Groq API key is configured
            available = bool(cfg.get('groq_api_key', ''))
        
        return {
            "ok": True,
            "method": ocr_method,
            "available": available,
            "status": "Ready" if available else "Not available",
            "groq_key_set": bool(cfg.get('groq_api_key', ''))
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.post("/api/ocr/test")
async def api_ocr_test():
    """Test current OCR configuration."""
    try:
        cfg = data_mgr.load_config()
        ocr_method = cfg.get('ocr_method', 'local')
        
        import numpy as np
        import cv2
        
        # Create a simple test image with text
        test_img = np.zeros((80, 200, 3), dtype=np.uint8)
        cv2.putText(test_img, "MH12AB1234", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        
        # Try to use OCRManager from dashboard_engine
        from dashboard_engine import OCRManager
        ocr_mgr = OCRManager(method=ocr_method, api_key=cfg.get('groq_api_key', ''))
        
        result = ocr_mgr.recognize_plate(test_img)
        
        if result:
            return {
                "ok": True,
                "method": ocr_method,
                "result": result,
                "status": "✅ OCR working"
            }
        else:
            return {
                "ok": False,
                "method": ocr_method,
                "error": "Failed to recognize test plate",
                "status": "❌ OCR failed"
            }
    except Exception as e:
        return {
            "ok": False,
            "error": str(e),
            "status": "❌ OCR test error"
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("dashboard_server:app", host="0.0.0.0", port=8765, reload=False)
