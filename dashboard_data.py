"""
Dashboard Data Manager
======================
Handles all persistence using Excel (.xlsx) files for logs
and JSON files for config and approved vehicles.
"""

import json
import threading
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Dict, List, Optional
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


DATA_DIR = Path("dashboard_data")


# ── colour palette for Excel sheets ──────────────────────────────────────────
HEADER_FILL = PatternFill("solid", fgColor="0D1B2A")
HEADER_FONT = Font(bold=True, color="00C9E4", name="Calibri")
IN_FILL     = PatternFill("solid", fgColor="0D2B1A")
OUT_FILL    = PatternFill("solid", fgColor="2B1A0D")
ALERT_FILL  = PatternFill("solid", fgColor="2B0D0D")


def _style_header(ws, row: int = 1):
    for cell in ws[row]:
        cell.fill   = HEADER_FILL
        cell.font   = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[row].height = 20


class DataManager:
    """Manages all data files: configs, logs, approved vehicles."""

    def __init__(self, base_dir: str = "dashboard_data"):
        self.base = Path(base_dir)
        self.base.mkdir(parents=True, exist_ok=True)

        self.config_file    = self.base / "config.json"
        self.vehicles_file  = self.base / "approved_vehicles.xlsx"
        self.events_file    = self.base / "vehicle_events.xlsx"
        self.parking_file   = self.base / "parking_events.xlsx"
        self.alerts_file    = self.base / "security_alerts.xlsx"
        self._lock          = threading.Lock()

        self._init_files()

    # ─────────────────────────────────────────────────────────────────────────
    # INITIALISATION
    # ─────────────────────────────────────────────────────────────────────────
    def _init_files(self):
        self._ensure_config()
        self._ensure_excel(
            self.vehicles_file,
            ["Plate", "Owner Name", "Category", "Valid Until", "Notes"],
            sample_rows=[
                ["MH12AB1234", "John Smith",  "Staff",    "2027-12-31", "Faculty"],
                ["MH14XY5678", "Alice Kumar", "Student",  "2027-06-30", ""],
                ["DL01CD9999", "Bob Singh",   "Visitor",  "2026-12-31", "Contract"],
            ],
        )
        self._ensure_excel(
            self.events_file,
              ["Timestamp","Date","Time","Plate","Vehicle Type",
               "Direction","Location","Authorized","Confidence","TID"],
        )
        self._ensure_excel(
            self.parking_file,
            ["Timestamp","Date","Time","Slot ID","Status","Duration (min)"],
        )
        self._ensure_excel(
            self.alerts_file,
            ["Timestamp","Date","Time","Alert Type","Plate","Details","Resolved"],
        )

    def _ensure_excel(self, path: Path, headers: list, sample_rows: list = None):
        if path.exists():
            return
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(headers)
        _style_header(ws)
        for col_idx, _ in enumerate(headers, 1):
            ws.column_dimensions[get_column_letter(col_idx)].width = 18
        if sample_rows:
            for row in sample_rows:
                ws.append(row)
        wb.save(path)

    def _ensure_config(self):
        if self.config_file.exists():
            return
        default = {
            "io_source":       "video.mp4",
            "parking_source":  "PARKING/video.mp4",
            "vehicle_model":   "yolo11m.pt",
            "anpr_model":      "anpr_best.pt",
            "detection_conf":  0.4,
            "plate_conf":      0.3,
            "line_pos":        0.5,
            "capture_zone":    200,
            "anpr_enabled":    True,
            "region":          "india",
            "iou_threshold":   0.3,
            "parking_slots_config": "PARKING/config/slots_config.json",
            "parking_model":   "PARKING/yolov8n.pt",
            "max_parking_slots": 100,
            "alert_threshold": 80,
            "ocr_method":      "local",  # "local" (EasyOCR) or "groq" (Groq API)
            "groq_api_key":    "",  # Your Groq API key (only if using Groq)
        }
        with open(self.config_file, "w") as f:
            json.dump(default, f, indent=2)

    # ─────────────────────────────────────────────────────────────────────────
    # CONFIG
    # ─────────────────────────────────────────────────────────────────────────
    def load_config(self) -> dict:
        try:
            with open(self.config_file) as f:
                return json.load(f)
        except Exception:
            self._ensure_config()
            with open(self.config_file) as f:
                return json.load(f)

    def save_config(self, cfg: dict):
        existing = self.load_config()
        existing.update(cfg)
        with open(self.config_file, "w") as f:
            json.dump(existing, f, indent=2)

    # ─────────────────────────────────────────────────────────────────────────
    # APPROVED VEHICLES
    # ─────────────────────────────────────────────────────────────────────────
    def get_approved_vehicles(self) -> Dict[str, dict]:
        """Return dict keyed by plate number."""
        try:
            df = pd.read_excel(self.vehicles_file, dtype=str).fillna("")
            result = {}
            for _, row in df.iterrows():
                plate = str(row.get("Plate", "")).strip().upper()
                if plate:
                    result[plate] = {
                        "owner":    row.get("Owner Name", ""),
                        "category": row.get("Category", ""),
                        "valid":    row.get("Valid Until", ""),
                        "notes":    row.get("Notes", ""),
                    }
            return result
        except Exception:
            return {}

    def add_approved_vehicle(self, plate: str, owner: str, category: str,
                              valid_until: str = "", notes: str = "") -> bool:
        try:
            with self._lock:
                wb = openpyxl.load_workbook(self.vehicles_file)
                ws = wb.active
                ws.append([plate.upper(), owner, category, valid_until, notes])
                wb.save(self.vehicles_file)
            return True
        except Exception as e:
            print(f"[Data] add_approved_vehicle error: {e}")
            return False

    def remove_approved_vehicle(self, plate: str) -> bool:
        try:
            with self._lock:
                df = pd.read_excel(self.vehicles_file, dtype=str).fillna("")
                df = df[df["Plate"].str.upper() != plate.upper()]
                with pd.ExcelWriter(self.vehicles_file, engine="openpyxl") as w:
                    df.to_excel(w, index=False)
                # re-style header
                wb = openpyxl.load_workbook(self.vehicles_file)
                _style_header(wb.active)
                wb.save(self.vehicles_file)
            return True
        except Exception as e:
            print(f"[Data] remove_approved_vehicle error: {e}")
            return False

    # ─────────────────────────────────────────────────────────────────────────
    # VEHICLE EVENTS LOG
    # ─────────────────────────────────────────────────────────────────────────
    def log_vehicle_event(self, plate: str, vehicle_type: str, direction: str,
                           location: str, authorized: bool, confidence: float, tid: str = ""):
        now = datetime.now()
        row = [
            now.isoformat(), now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"),
            plate, vehicle_type, direction, location,
            "Yes" if authorized else "No",
            f"{confidence:.2f}",
            str(tid) if tid is not None else ""
        ]
        try:
            with self._lock:
                wb = openpyxl.load_workbook(self.events_file)
                ws = wb.active
                ws.append(row)
                # colour-code the row
                last = ws.max_row
                fill = IN_FILL if direction == "IN" else OUT_FILL
                for cell in ws[last]:
                    cell.fill = fill
                wb.save(self.events_file)
        except Exception as e:
            print(f"[Data] log_vehicle_event error: {e}")

    def get_vehicle_events(self, limit: int = 200) -> List[dict]:
        try:
            df = pd.read_excel(self.events_file, dtype=str).fillna("")
            df = df.tail(limit)
            return df.to_dict("records")
        except Exception:
            return []

    def update_event_plate(self, tid: str, plate: str, authorized: bool) -> bool:
        """Update an existing logged event row matching TID with plate and authorization."""
        try:
            with self._lock:
                df = pd.read_excel(self.events_file, dtype=str).fillna("")
                if 'TID' in df.columns:
                    mask = df['TID'].astype(str) == str(tid)
                else:
                    # Older events file may not have TID header; try to find tid anywhere
                    mask = df.apply(lambda col: col.astype(str) == str(tid)).any(axis=1)
                if not mask.any():
                    return False
                df.loc[mask, 'Plate'] = plate
                df.loc[mask, 'Authorized'] = 'Yes' if authorized else 'No'
                with pd.ExcelWriter(self.events_file, engine="openpyxl") as w:
                    df.to_excel(w, index=False)
                # re-style header
                wb = openpyxl.load_workbook(self.events_file)
                _style_header(wb.active)
                wb.save(self.events_file)
            return True
        except Exception as e:
            print(f"[Data] update_event_plate error: {e}")
            return False

    # ─────────────────────────────────────────────────────────────────────────
    # PARKING EVENTS LOG
    # ─────────────────────────────────────────────────────────────────────────
    def log_parking_event(self, slot_id: str, status: str, duration_min: float = 0):
        now = datetime.now()
        row = [
            now.isoformat(), now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"),
            slot_id, status, round(duration_min, 2),
        ]
        try:
            with self._lock:
                wb = openpyxl.load_workbook(self.parking_file)
                ws = wb.active
                ws.append(row)
                wb.save(self.parking_file)
        except Exception as e:
            print(f"[Data] log_parking_event error: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # SECURITY ALERTS
    # ─────────────────────────────────────────────────────────────────────────
    def log_alert(self, alert_type: str, plate: str, details: str):
        now = datetime.now()
        row = [
            now.isoformat(), now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"),
            alert_type, plate, details, "No",
        ]
        try:
            with self._lock:
                wb = openpyxl.load_workbook(self.alerts_file)
                ws = wb.active
                ws.append(row)
                last = ws.max_row
                for cell in ws[last]:
                    cell.fill = ALERT_FILL
                wb.save(self.alerts_file)
        except Exception as e:
            print(f"[Data] log_alert error: {e}")

    def get_alerts(self, limit: int = 100) -> List[dict]:
        try:
            df = pd.read_excel(self.alerts_file, dtype=str).fillna("")
            return df.tail(limit).to_dict("records")
        except Exception:
            return []

    # ─────────────────────────────────────────────────────────────────────────
    # ANALYTICS
    # ─────────────────────────────────────────────────────────────────────────
    def get_hourly_counts(self, date_str: str = None) -> List[dict]:
        """Returns per-hour IN/OUT counts for a given date (default today)."""
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")
        try:
            df = pd.read_excel(self.events_file, dtype=str).fillna("")
            df = df[df["Date"] == date_str]
            counts = []
            for hour in range(24):
                h_str = f"{hour:02d}"
                subset = df[df["Time"].str.startswith(h_str)]
                counts.append({
                    "hour": hour,
                    "label": f"{hour:02d}:00",
                    "in":  int((subset["Direction"] == "IN").sum()),
                    "out": int((subset["Direction"] == "OUT").sum()),
                })
            return counts
        except Exception:
            return [{"hour": h, "label": f"{h:02d}:00", "in": 0, "out": 0}
                    for h in range(24)]

    def get_daily_counts(self, days: int = 7) -> List[dict]:
        """Returns per-day IN/OUT counts for last N days."""
        try:
            df = pd.read_excel(self.events_file, dtype=str).fillna("")
            result = []
            for i in range(days - 1, -1, -1):
                d = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
                sub = df[df["Date"] == d]
                result.append({
                    "date":  d,
                    "label": (datetime.now() - timedelta(days=i)).strftime("%b %d"),
                    "in":    int((sub["Direction"] == "IN").sum()),
                    "out":   int((sub["Direction"] == "OUT").sum()),
                    "total": len(sub),
                })
            return result
        except Exception:
            return []

    def get_today_summary(self) -> dict:
        today = datetime.now().strftime("%Y-%m-%d")
        try:
            df = pd.read_excel(self.events_file, dtype=str).fillna("")
            today_df = df[df["Date"] == today]
            hourly = today_df.groupby(today_df["Time"].str[:2]).size()
            peak_hour = int(hourly.idxmax()) if not hourly.empty else 0

            type_counts = {}
            if "Vehicle Type" in today_df.columns:
                type_counts = today_df["Vehicle Type"].value_counts().to_dict()

            unauth = 0
            if "Authorized" in today_df.columns:
                unauth = int((today_df["Authorized"] == "No").sum())

            return {
                "total_in":     int((today_df["Direction"] == "IN").sum()),
                "total_out":    int((today_df["Direction"] == "OUT").sum()),
                "peak_hour":    peak_hour,
                "vehicle_types": type_counts,
                "unauthorized_today": unauth,
            }
        except Exception:
            return {"total_in": 0, "total_out": 0, "peak_hour": 0,
                    "vehicle_types": {}, "unauthorized_today": 0}
