"""
Vehicle Counting System v12.2 - Pink Zone ANPR Capture
======================================================
Exact Requirements:
1. Capture vehicle snapshot ONLY when in pink zone (bottom 165px)
2. Run ANPR (anpr_best.pt) on captured snapshot in BACKGROUND
3. Save snapshot + plate crop + CSV data ONLY if plate detected
4. All background processing - ZERO impact on main detection FPS

Architecture:
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Main      │────▶│   Pink      ���────▶│   ANPR      │
│   Detection │     │   Zone      │     │   Queue     │
│   (30 FPS)  │     │   Capture   │     │   (Async)   │
└─────────────┘     └─────────────┘     └──────┬──────┘
                                               │
                                               ▼
                                        ┌─────────────┐
                                        │   ANPR      │
                                        │   Worker    │
                                        │   Thread    │
                                        └──────┬──────┘
                                               │
                              ┌────────────────┼────────────────┐
                              ▼                ▼                ▼
                        ┌──────────┐    ┌──────────┐    ┌──────────┐
                        │  Plate   │    │ Snapshot │    │   CSV    │
                        │  Found?  │───▶│  Save    │    │  Logger  │
                        └──────────┘    └──────────┘    └──────────┘

Usage:
    uv run vehicle_detection_v12_final.py --input video.mp4
    uv run vehicle_detection_v12_final.py --input video.mp4 --vehicle-model yolo11m.pt --anpr-model anpr_best.pt
"""

import cv2
import numpy as np
from ultralytics import YOLO
import argparse
from collections import defaultdict, deque
import time
import torch
from datetime import datetime
import json
import csv
from pathlib import Path
import threading
from queue import Queue, Empty
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor

# EasyOCR import
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("[WARNING] EasyOCR not installed. Run: pip install easyocr")

# ------------------------------------------------------------
# Arguments
# ------------------------------------------------------------
parser = argparse.ArgumentParser(description="Vehicle Counter v12.2 - Pink Zone ANPR")
parser.add_argument('--input', type=str, default='video.mp4')
parser.add_argument('--output', type=str, default='output_v12.mp4')
parser.add_argument('--model', type=str, default='yolo11m.pt')
parser.add_argument('--plate-model', type=str, default='anpr_best.pt')
parser.add_argument('--mode', type=str, default='auto', choices=['auto', 'closeup', 'wide'])
parser.add_argument('--line-pos', type=float, default=0.5)
parser.add_argument('--pink-zone', type=int, default=400, help='Pink zone height from bottom (px)')
parser.add_argument('--conf', type=float, default=0.4)
parser.add_argument('--plate-conf', type=float, default=0.1)
parser.add_argument('--no-show', action='store_true')
parser.add_argument('--output-dir', type=str, default='vehicle_data')
parser.add_argument('--debug', action='store_true')
args = parser.parse_args()

# Device setup
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
HALF = torch.cuda.is_available()
print(f"[System] Device: {DEVICE} | FP16: {HALF}")

# ------------------------------------------------------------
# Data Structures
# ------------------------------------------------------------
@dataclass
class CaptureData:
    """Data captured when vehicle enters pink zone."""
    track_id: int
    vehicle_crop: np.ndarray
    class_name: str
    confidence: float
    frame_number: int
    timestamp: float
    direction: Optional[str] = None

@dataclass
class ANPRResult:
    """Result from ANPR processing."""
    track_id: int
    plate_text: str
    plate_confidence: float
    plate_image: np.ndarray
    plate_bbox: Tuple[int, int, int, int]

@dataclass
class TrackState:
    """Tracking state for each vehicle."""
    positions: deque = field(default_factory=lambda: deque(maxlen=60))
    class_name: str = "Unknown"
    confidence: float = 0.0
    first_frame: int = 0
    first_y: Optional[float] = None
    
    # Counting
    counted: bool = False
    direction: Optional[str] = None
    
    # Pink zone capture (ONLY happens once when entering pink zone)
    in_pink_zone: bool = False
    captured_in_pink: bool = False  # Already captured in this zone entry
    
    # Plate info (filled by background worker)
    plate_text: Optional[str] = None
    plate_confidence: float = 0.0

# ------------------------------------------------------------
# ANPR System (Based on reference code)
# ------------------------------------------------------------
class ANPRSystem:
    """
    ANPR using YOLO plate detector + EasyOCR.
    Runs entirely in background thread.
    """
    
    def __init__(self, model_path: str):
        print(f"[ANPR] Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.model.fuse()
        if HALF:
            self.model = self.model.half()
        
        if EASYOCR_AVAILABLE:
            print("[ANPR] Initializing EasyOCR...")
            self.reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available(), verbose=False)
        else:
            self.reader = None
        
        print("[ANPR] Ready")
    
    def detect_plates(self, image: np.ndarray) -> List[Tuple[np.ndarray, Tuple, float]]:
        """Detect license plates in image."""
        if image is None or image.size == 0:
            return []
        
        results = self.model.predict(image, conf=args.plate_conf, verbose=False)
        
        plates = []
        if results and results[0].boxes is not None:
            h, w = image.shape[:2]
            for box, conf in zip(results[0].boxes.xyxy.cpu().numpy(),
                                results[0].boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                if x2 > x1 and y2 > y1:
                    plate_crop = image[y1:y2, x1:x2].copy()
                    plates.append((plate_crop, (x1, y1, x2, y2), float(conf)))
        
        return sorted(plates, key=lambda x: x[2], reverse=True)
    
    def read_plate_text(self, plate_img: np.ndarray) -> Tuple[Optional[str], float]:
        """Extract text from plate image using EasyOCR."""
        if self.reader is None or plate_img is None or plate_img.size == 0:
            return None, 0.0
        
        best_text, best_conf = None, 0.0
        
        # Preprocessing variants
        preprocessed = self._preprocess(plate_img)
        
        for img in preprocessed:
            try:
                results = self.reader.readtext(img, detail=1, paragraph=False)
                for (_, text, conf) in results:
                    cleaned = self._clean_text(text)
                    if cleaned and conf > best_conf:
                        best_text = cleaned
                        best_conf = conf
                
                if best_conf > 0.8:
                    break
            except:
                continue
        
        return best_text, best_conf
    
    def _preprocess(self, img: np.ndarray) -> List[np.ndarray]:
        """Generate preprocessed versions for OCR."""
        results = []
        
        # Resize if too small
        h, w = img.shape[:2]
        if w < 100:
            scale = 100 / w
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
        # Grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
        results.append(gray)
        
        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        results.append(clahe.apply(gray))
        
        # Adaptive threshold
        results.append(cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, 11, 2))
        
        # Otsu
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        results.append(otsu)
        
        # Original color
        if len(img.shape) == 3:
            results.append(img)
        
        return results
    
    def _clean_text(self, text: str) -> Optional[str]:
        """Clean and validate plate text."""
        if not text:
            return None
        
        cleaned = ''.join(c for c in text.upper() if c.isalnum())
        
        if len(cleaned) < 4 or len(cleaned) > 12:
            return None
        
        # Must have letters and numbers
        has_letter = any(c.isalpha() for c in cleaned)
        has_digit = any(c.isdigit() for c in cleaned)
        
        if not (has_letter and has_digit):
            return None
        
        return cleaned
    
    def process(self, image: np.ndarray) -> Optional[Tuple[str, float, np.ndarray, Tuple]]:
        """
        Full ANPR pipeline.
        Returns (plate_text, confidence, plate_image, bbox) or None.
        """
        plates = self.detect_plates(image)
        
        if not plates:
            return None
        
        for plate_img, bbox, det_conf in plates[:3]:
            text, ocr_conf = self.read_plate_text(plate_img)
            
            if text and ocr_conf > 0.3:
                return (text, ocr_conf, plate_img, bbox)
        
        return None

# ------------------------------------------------------------
# Background ANPR Worker
# ------------------------------------------------------------
class BackgroundANPRWorker:
    """
    Processes ANPR tasks entirely in background.
    Does NOT affect main thread FPS.
    """
    
    def __init__(self, output_dir: str, result_callback):
        self.output_dir = Path(output_dir)
        self.snapshots_dir = self.output_dir / "snapshots"
        self.plates_dir = self.output_dir / "plates"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.plates_dir.mkdir(parents=True, exist_ok=True)
        
        self.result_callback = result_callback
        self.task_queue = Queue(maxsize=200)
        self.running = True
        
        # Stats
        self.processed = 0
        self.plates_found = 0
        self.lock = threading.Lock()
        
        # CSV logger
        self.csv_file = self.output_dir / "plate_detections.csv"
        self._init_csv()
        
        # Start worker thread
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()
        
        # ANPR system (initialized in worker thread)
        self.anpr = None
    
    def _init_csv(self):
        if not self.csv_file.exists():
            with open(self.csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'Timestamp', 'Date', 'Time', 'Track_ID', 'Vehicle_Class',
                    'Plate_Number', 'Confidence', 'Direction', 'Frame',
                    'Snapshot_File', 'Plate_File'
                ])
    
    def _worker_loop(self):
        """Main worker loop - runs in background thread."""
        # Initialize ANPR in worker thread
        self.anpr = ANPRSystem(args.plate_model)
        
        print("[ANPRWorker] Started")
        
        while self.running:
            try:
                task: CaptureData = self.task_queue.get(timeout=0.5)
                if task is None:
                    break
                
                self._process_task(task)
                self.task_queue.task_done()
                
            except Empty:
                continue
            except Exception as e:
                if args.debug:
                    print(f"[ANPRWorker] Error: {e}")
    
    def _process_task(self, task: CaptureData):
        """Process a single capture task."""
        with self.lock:
            self.processed += 1
        
        # Run ANPR
        result = self.anpr.process(task.vehicle_crop)
        
        if result is None:
            # No plate found - don't save
            return
        
        plate_text, plate_conf, plate_img, plate_bbox = result
        
        with self.lock:
            self.plates_found += 1
        
        # Generate filenames
        ts = datetime.fromtimestamp(task.timestamp)
        ts_str = ts.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        direction = task.direction or "UNK"
        
        snapshot_filename = f"{ts_str}_{direction}_{task.class_name}_{plate_text}_ID{task.track_id}.jpg"
        plate_filename = f"{ts_str}_{plate_text}.jpg"
        
        # Save snapshot with info overlay
        self._save_snapshot(
            task, plate_text, plate_conf, plate_img,
            str(self.snapshots_dir / snapshot_filename)
        )
        
        # Save plate crop
        plate_path = self.plates_dir / plate_filename
        if len(plate_img.shape) == 2:
            plate_img = cv2.cvtColor(plate_img, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(plate_path), plate_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Log to CSV
        self._log_csv(task, plate_text, plate_conf, snapshot_filename, plate_filename)
        
        # Callback to main thread (for UI update)
        self.result_callback(task.track_id, plate_text, plate_conf)
        
        print(f"[PLATE SAVED] ID:{task.track_id} -> {plate_text} ({plate_conf:.0%})")
    
    def _save_snapshot(self, task: CaptureData, plate_text: str, plate_conf: float,
                       plate_img: np.ndarray, filepath: str):
        """Save vehicle snapshot with plate info overlay."""
        vehicle_img = task.vehicle_crop.copy()
        
        # Resize if needed
        max_w = 450
        vh, vw = vehicle_img.shape[:2]
        if vw > max_w:
            scale = max_w / vw
            vehicle_img = cv2.resize(vehicle_img, None, fx=scale, fy=scale)
            vh, vw = vehicle_img.shape[:2]
        
        # Create canvas
        info_h = 65
        plate_h = 85
        total_h = vh + info_h + plate_h
        
        canvas = np.zeros((total_h, vw, 3), dtype=np.uint8)
        canvas[:] = (35, 35, 35)
        
        # Info bar
        cv2.rectangle(canvas, (0, 0), (vw, info_h), (50, 50, 50), -1)
        
        ts = datetime.fromtimestamp(task.timestamp)
        cv2.putText(canvas, ts.strftime("%Y-%m-%d %H:%M:%S"), (10, 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        dir_color = (0, 255, 0) if task.direction == 'IN' else (0, 0, 255) if task.direction == 'OUT' else (255, 255, 0)
        cv2.putText(canvas, f"{task.direction or 'UNK'} | {task.class_name} | ID:{task.track_id}",
                   (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, dir_color, 1)
        
        cv2.putText(canvas, f"PLATE: {plate_text}", (10, 62),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(canvas, f"{plate_conf:.0%}", (vw - 60, 62),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        
        # Vehicle image
        canvas[info_h:info_h + vh, :vw] = vehicle_img
        
        # Plate section
        plate_y = info_h + vh
        cv2.rectangle(canvas, (0, plate_y), (vw, total_h), (45, 45, 45), -1)
        
        # Resize and center plate
        ph, pw = plate_img.shape[:2]
        max_plate_w = vw - 20
        max_plate_h = plate_h - 15
        scale = min(max_plate_w / pw, max_plate_h / ph, 2.5)
        
        new_pw, new_ph = int(pw * scale), int(ph * scale)
        plate_resized = cv2.resize(plate_img, (new_pw, new_ph))
        
        if len(plate_resized.shape) == 2:
            plate_resized = cv2.cvtColor(plate_resized, cv2.COLOR_GRAY2BGR)
        
        px = (vw - new_pw) // 2
        py = plate_y + (plate_h - new_ph) // 2
        
        canvas[py:py + new_ph, px:px + new_pw] = plate_resized
        cv2.rectangle(canvas, (px - 2, py - 2), (px + new_pw + 2, py + new_ph + 2), (0, 255, 0), 2)
        
        cv2.imwrite(filepath, canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    
    def _log_csv(self, task: CaptureData, plate_text: str, plate_conf: float,
                 snapshot_file: str, plate_file: str):
        """Log detection to CSV."""
        ts = datetime.fromtimestamp(task.timestamp)
        with open(self.csv_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                ts.isoformat(),
                ts.strftime("%Y-%m-%d"),
                ts.strftime("%H:%M:%S"),
                task.track_id,
                task.class_name,
                plate_text,
                f"{plate_conf:.2f}",
                task.direction or "",
                task.frame_number,
                snapshot_file,
                plate_file
            ])
    
    def submit(self, capture_data: CaptureData):
        """Submit capture task (non-blocking)."""
        try:
            self.task_queue.put_nowait(capture_data)
        except:
            pass  # Queue full, skip
    
    def get_stats(self) -> Tuple[int, int]:
        """Get (processed, plates_found) stats."""
        with self.lock:
            return self.processed, self.plates_found
    
    def stop(self):
        """Graceful shutdown."""
        self.running = False
        self.task_queue.put(None)
        self.worker_thread.join(timeout=5)

# ------------------------------------------------------------
# Event Logger
# ------------------------------------------------------------
class EventLogger:
    """Logs all crossing events."""
    
    def __init__(self, output_dir: str):
        self.file = Path(output_dir) / "vehicle_events.csv"
        self.lock = threading.Lock()
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        if not self.file.exists():
            with open(self.file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['Timestamp', 'Date', 'Time', 'Track_ID', 'Class',
                               'Direction', 'Plate', 'Frame'])
    
    def log(self, track_id, class_name, direction, plate, frame):
        with self.lock:
            now = datetime.now()
            with open(self.file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([now.isoformat(), now.strftime("%Y-%m-%d"),
                               now.strftime("%H:%M:%S"), track_id, class_name,
                               direction, plate or "", frame])

# ------------------------------------------------------------
# Main Tracker
# ------------------------------------------------------------
class VehicleTrackerANPR:
    """
    Main vehicle tracker with pink zone ANPR capture.
    All ANPR processing happens in background - ZERO FPS impact.
    """
    
    VEHICLE_CLASSES = {2: 'Car', 3: 'Motorcycle', 5: 'Bus', 7: 'Truck'}
    COLORS = {
        'Car': (255, 178, 102), 'Motorcycle': (102, 255, 255),
        'Bus': (102, 178, 255), 'Truck': (178, 255, 102),
        'IN': (0, 255, 0), 'OUT': (0, 0, 255)
    }
    
    def __init__(self, model: str, output_dir: str):
        # Load vehicle model
        print(f"[Tracker] Loading: {model}")
        self.model = YOLO(model)
        self.model.fuse()
        if HALF:
            self.model = self.model.half()
        
        # Geometry
        self.mode = args.mode
        self.detected_mode = None
        self.mode_samples = deque(maxlen=30)
        self.line_y = None
        self.pink_zone_y = None
        self.frame_height = None
        self.frame_width = None
        
        # Tracking
        self.tracks: Dict[int, TrackState] = {}
        self.counted_ids: Dict[int, str] = {}
        
        # Counters
        self.counts = {'IN': defaultdict(int), 'OUT': defaultdict(int)}
        
        # Plate cache (updated by background worker)
        self.plate_cache: Dict[int, Tuple[str, float]] = {}
        self.plate_lock = threading.Lock()
        
        # Background ANPR worker
        self.anpr_worker = BackgroundANPRWorker(output_dir, self._on_plate_found)
        
        # Event logger
        self.event_logger = EventLogger(output_dir)
        
        # Stats
        self.frame_count = 0
        self.fps = 0
        self.frame_times = deque(maxlen=30)
        self.recent_plates = deque(maxlen=6)
        self.output_dir = Path(output_dir)
        
        print(f"[Tracker] Pink zone: {args.pink_zone}px from bottom")
    
    def _on_plate_found(self, track_id: int, plate_text: str, plate_conf: float):
        """Callback from background worker when plate is found."""
        with self.plate_lock:
            self.plate_cache[track_id] = (plate_text, plate_conf)
        
        # Update track
        if track_id in self.tracks:
            self.tracks[track_id].plate_text = plate_text
            self.tracks[track_id].plate_confidence = plate_conf
        
        # Add to recent plates display
        self.recent_plates.append({
            'time': datetime.now().strftime("%H:%M:%S"),
            'plate': plate_text,
            'id': track_id
        })
    
    def _get_mode_params(self, mode: str) -> dict:
        if mode == 'closeup':
            return {'movement': 0.06, 'min_hist': 3, 'edge': 0.12}
        return {'movement': 0.04, 'min_hist': 5, 'edge': 0.05}
    
    def _detect_mode(self, bbox_area: float, frame_area: float) -> str:
        ratio = bbox_area / frame_area
        self.mode_samples.append(ratio)
        return 'closeup' if len(self.mode_samples) >= 5 and np.mean(list(self.mode_samples)) > 0.12 else 'wide'
    
    def _check_crossing(self, track_id: int, cy: float, bbox: Tuple) -> Optional[str]:
        track = self.tracks.get(track_id)
        if not track or len(track.positions) < 2:
            return None
        
        params = self._get_mode_params(self.detected_mode or 'wide')
        positions = list(track.positions)
        
        if len(positions) < params['min_hist']:
            return None
        
        prev_y = positions[-2][1]
        first_y = positions[0][1]
        displacement = (cy - first_y) / self.frame_height
        min_movement = params['movement']
        
        if self.detected_mode == 'closeup':
            y1, y2 = bbox[1], bbox[3]
            near_bottom = y2 > self.frame_height * (1 - params['edge'])
            near_top = y1 < self.frame_height * params['edge']
            
            recent = [p[1] for p in positions[-8:]]
            moving_down = sum(1 for i in range(1, len(recent)) if recent[i] > recent[i-1]) > len(recent) * 0.6
            
            if near_bottom and moving_down and displacement > min_movement:
                return 'IN'
            if near_top and not moving_down and displacement < -min_movement:
                return 'OUT'
        
        if self.line_y:
            if prev_y < self.line_y <= cy and displacement > min_movement * 0.5:
                return 'IN'
            if prev_y > self.line_y >= cy and displacement < -min_movement * 0.5:
                return 'OUT'
        
        return None
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        self.frame_count += 1
        t_start = time.time()
        
        self.frame_height, self.frame_width = frame.shape[:2]
        
        if self.line_y is None:
            self.line_y = int(self.frame_height * args.line_pos)
        if self.pink_zone_y is None:
            self.pink_zone_y = self.frame_height - args.pink_zone
        
        # Vehicle detection
        results = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml",
            conf=args.conf, classes=list(self.VEHICLE_CLASSES.keys()),
            verbose=False, device=DEVICE, half=HALF
        )
        
        annotated = frame.copy()
        
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            class_ids = results[0].boxes.cls.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().numpy()
            
            current_ids = set()
            
            for bbox, tid, cid, conf in zip(boxes, track_ids, class_ids, confs):
                x1, y1, x2, y2 = map(int, bbox)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                class_name = self.VEHICLE_CLASSES.get(cid, 'Unknown')
                current_ids.add(tid)
                
                # Mode detection
                if self.mode == 'auto':
                    self.detected_mode = self._detect_mode((x2-x1)*(y2-y1), 
                                                           self.frame_height * self.frame_width)
                else:
                    self.detected_mode = self.mode
                
                # Initialize track
                if tid not in self.tracks:
                    self.tracks[tid] = TrackState(class_name=class_name, confidence=conf,
                                                   first_frame=self.frame_count)
                
                track = self.tracks[tid]
                track.positions.append((cx, cy))
                track.class_name = class_name
                track.confidence = conf
                
                # ========== PINK ZONE CAPTURE ==========
                bottom_edge = y2
                in_pink = bottom_edge >= self.pink_zone_y
                
                if in_pink and not track.captured_in_pink:
                    # First time entering pink zone - capture!
                    track.captured_in_pink = True
                    track.in_pink_zone = True
                    
                    # Extract crop and submit to background worker
                    pad = 25
                    crop = frame[max(0, y1-pad):min(self.frame_height, y2+pad),
                                max(0, x1-pad):min(self.frame_width, x2+pad)].copy()
                    
                    capture_data = CaptureData(
                        track_id=tid,
                        vehicle_crop=crop,
                        class_name=class_name,
                        confidence=conf,
                        frame_number=self.frame_count,
                        timestamp=time.time(),
                        direction=track.direction
                    )
                    
                    self.anpr_worker.submit(capture_data)
                
                elif not in_pink:
                    track.in_pink_zone = False
                
                # ========== CROSSING DETECTION ==========
                if tid not in self.counted_ids:
                    direction = self._check_crossing(tid, cy, (x1, y1, x2, y2))
                    if direction:
                        self.counts[direction]['Total'] += 1
                        self.counts[direction][class_name] += 1
                        self.counted_ids[tid] = direction
                        track.counted = True
                        track.direction = direction
                        
                        # Update capture data direction if already captured
                        self.event_logger.log(tid, class_name, direction,
                                            track.plate_text, self.frame_count)
                        
                        print(f"[{self.frame_count}] CROSS {direction} | {class_name} | ID:{tid}")
                
                # Draw
                self._draw_vehicle(annotated, (x1, y1, x2, y2), tid, track)
            
            # Cleanup old tracks
            for old_id in set(self.tracks.keys()) - current_ids:
                if self.frame_count - self.tracks[old_id].first_frame > 90:
                    del self.tracks[old_id]
        
        # FPS
        self.frame_times.append(time.time() - t_start)
        self.fps = 1.0 / (sum(self.frame_times) / len(self.frame_times)) if self.frame_times else 0
        
        return self._draw_ui(annotated)
    
    def _draw_vehicle(self, frame, bbox, tid, track):
        x1, y1, x2, y2 = bbox
        color = self.COLORS.get(track.class_name, (200, 200, 200))
        
        # Highlight in pink zone
        if track.in_pink_zone:
            cv2.rectangle(frame, (x1-4, y1-4), (x2+4, y2+4), (255, 0, 255), 3)
        
        # Highlight counted
        if track.counted:
            border = self.COLORS.get(track.direction, (255, 255, 255))
            cv2.rectangle(frame, (x1-2, y1-2), (x2+2, y2+2), border, 2)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Label
        label = f"#{tid} {track.class_name}"
        if track.counted:
            label += f" [{track.direction}]"
        if track.plate_text:
            label += f" {track.plate_text}"
        
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1-th-8), (x1+tw+8, y1), color, -1)
        cv2.putText(frame, label, (x1+4, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
        
        # Trail
        if len(track.positions) > 1:
            pts = list(track.positions)[-12:]
            for i in range(1, len(pts)):
                cv2.line(frame, (int(pts[i-1][0]), int(pts[i-1][1])),
                        (int(pts[i][0]), int(pts[i][1])), color, max(1, i//4))
    
    def _draw_ui(self, frame):
        h, w = frame.shape[:2]
        
        # Pink zone
        cv2.rectangle(frame, (0, self.pink_zone_y), (w, h), (255, 0, 255), 2)
        cv2.putText(frame, f"CAPTURE ZONE ({args.pink_zone}px)", (w - 220, self.pink_zone_y - 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
        
        # Counting line
        if self.line_y:
            cv2.line(frame, (0, self.line_y), (w, self.line_y), (0, 255, 255), 2)
        
        # Mode
        cv2.putText(frame, f"MODE: {(self.detected_mode or 'auto').upper()}", (w-140, 22),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Stats panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (270, 175), (30, 30, 30), -1)
        frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
        
        cv2.rectangle(frame, (10, 10), (270, 38), (50, 50, 50), -1)
        cv2.putText(frame, "PINK ZONE ANPR v12.2", (18, 28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        
        # Counts
        in_t = self.counts['IN']['Total']
        out_t = self.counts['OUT']['Total']
        
        y = 52
        cv2.rectangle(frame, (18, y), (130, y+28), (0, 80, 0), -1)
        cv2.putText(frame, f"IN: {in_t}", (28, y+20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        
        cv2.rectangle(frame, (140, y), (252, y+28), (0, 0, 80), -1)
        cv2.putText(frame, f"OUT: {out_t}", (150, y+20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        
        # Vehicle types
        y = 90
        for vt in ['Car', 'Motorcycle', 'Bus', 'Truck']:
            ic = self.counts['IN'].get(vt, 0)
            oc = self.counts['OUT'].get(vt, 0)
            cv2.circle(frame, (22, y-2), 4, self.COLORS.get(vt, (200, 200, 200)), -1)
            cv2.putText(frame, f"{vt}: {ic}/{oc}", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
            y += 16
        
        # ANPR stats
        processed, plates = self.anpr_worker.get_stats()
        y = 165
        cv2.putText(frame, f"Captured: {processed}", (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1)
        cv2.putText(frame, f"Plates: {plates}", (120, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
        cv2.putText(frame, f"Q: {self.anpr_worker.task_queue.qsize()}", (210, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        
        # Recent plates
        if self.recent_plates:
            rp_y = h - 30 - len(self.recent_plates) * 18
            overlay2 = frame.copy()
            cv2.rectangle(overlay2, (10, rp_y - 20), (250, h - 30), (30, 30, 30), -1)
            frame = cv2.addWeighted(overlay2, 0.85, frame, 0.15, 0)
            
            cv2.putText(frame, "RECENT PLATES", (18, rp_y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            
            for evt in reversed(list(self.recent_plates)):
                cv2.putText(frame, evt['time'], (18, rp_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (120, 120, 120), 1)
                cv2.putText(frame, f"#{evt['id']}", (70, rp_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (150, 150, 150), 1)
                cv2.putText(frame, evt['plate'], (110, rp_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                rp_y += 18
        
        # Status bar
        cv2.rectangle(frame, (0, h - 25), (w, h), (40, 40, 40), -1)
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        cv2.putText(frame, f"Frame: {self.frame_count}", (90, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        
        net = in_t - out_t
        cv2.putText(frame, f"Net: {'+' if net >= 0 else ''}{net}", (w//2 - 30, h - 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0) if net >= 0 else (0, 0, 255), 1)
        cv2.putText(frame, datetime.now().strftime("%H:%M:%S"), (w - 80, h - 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        
        return frame
    
    def shutdown(self):
        print("\n[Shutdown] Stopping ANPR worker...")
        self.anpr_worker.stop()
        
        # Save report
        processed, plates = self.anpr_worker.get_stats()
        report = {
            'session': {
                'frames': self.frame_count,
                'mode': self.detected_mode,
                'timestamp': datetime.now().isoformat()
            },
            'counts': {
                'IN': dict(self.counts['IN']),
                'OUT': dict(self.counts['OUT'])
            },
            'anpr': {
                'captured': processed,
                'plates_found': plates,
                'rate': f"{(plates / max(processed, 1)) * 100:.1f}%"
            }
        }
        
        with open(self.output_dir / "session_report.json", 'w') as f:
            json.dump(report, f, indent=2)
        
        print("[Shutdown] Complete")
    
    def print_summary(self):
        processed, plates = self.anpr_worker.get_stats()
        
        print("\n" + "=" * 60)
        print("           PINK ZONE ANPR - SESSION SUMMARY")
        print("=" * 60)
        
        print(f"\n  {'Class':<12} {'IN':>8} {'OUT':>8} {'TOTAL':>8}")
        print("  " + "-" * 40)
        for vt in ['Car', 'Motorcycle', 'Bus', 'Truck']:
            ic = self.counts['IN'].get(vt, 0)
            oc = self.counts['OUT'].get(vt, 0)
            print(f"  {vt:<12} {ic:>8} {oc:>8} {ic + oc:>8}")
        print("  " + "-" * 40)
        in_t = self.counts['IN']['Total']
        out_t = self.counts['OUT']['Total']
        print(f"  {'TOTAL':<12} {in_t:>8} {out_t:>8} {in_t + out_t:>8}")
        
        print(f"\n  ANPR STATISTICS:")
        print(f"  - Vehicles Captured in Pink Zone: {processed}")
        print(f"  - Plates Successfully Read: {plates}")
        if processed > 0:
            print(f"  - Detection Rate: {(plates / processed) * 100:.1f}%")
        
        print(f"\n  OUTPUT FILES:")
        print(f"  - {self.output_dir}/snapshots/ (vehicle images with plates)")
        print(f"  - {self.output_dir}/plates/ (cropped plate images)")
        print(f"  - {self.output_dir}/plate_detections.csv")
        print(f"  - {self.output_dir}/vehicle_events.csv")
        print("=" * 60)

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    print("=" * 60)
    print("   VEHICLE COUNTER v12.2 - Pink Zone ANPR Capture")
    print("=" * 60)
    
    print(f"\n[CONFIG]")
    print(f"  Vehicle Model: {args.model}")
    print(f"  ANPR Model: {args.plate_model}")
    print(f"  Pink Zone: {args.pink_zone}px from bottom")
    print(f"  Input: {args.input}")
    
    source = int(args.input) if args.input.isdigit() else args.input
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        raise ValueError(f"Cannot open: {args.input}")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"  Video: {width}x{height} @ {fps:.1f} FPS ({total} frames)")
    
    tracker = VehicleTrackerANPR(args.model, args.output_dir)
    
    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    print(f"\n[INFO] Press 'q' to quit\n")
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            annotated = tracker.process_frame(frame)
            out.write(annotated)
            
            if not args.no_show:
                display = annotated
                if width > 1400:
                    display = cv2.resize(annotated, None, fx=1400/width, fy=1400/width)
                cv2.imshow("Pink Zone ANPR v12.2", display)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            if tracker.frame_count % 300 == 0 and total > 0:
                pct = tracker.frame_count / total * 100
                p, pl = tracker.anpr_worker.get_stats()
                print(f"[PROGRESS] {tracker.frame_count}/{total} ({pct:.1f}%) | FPS: {tracker.fps:.1f} | Plates: {pl}")
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted")
    
    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        tracker.shutdown()
        tracker.print_summary()
        print(f"\n[SAVED] Video: {args.output}")

if __name__ == "__main__":
    main()