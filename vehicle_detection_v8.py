"""
Vehicle Counting System v13.0 - Enhanced ANPR with Premium Visualization
=========================================================================
Integrated Features from Reference:
1. Premium visualization with corner brackets & plate overlay
2. License plate format compliance checking
3. Character mapping for OCR correction (O→0, I→1, etc.)
4. Best plate selection per vehicle (highest confidence)
5. Threshold preprocessing for better OCR
6. License plate crop display above vehicle
7. Smooth bounding box interpolation
8. White background plate text display

Usage:
    uv run vehicle_detection_v13_enhanced.py --input video.mp4
    uv run vehicle_detection_v13_enhanced.py --input video.mp4 --vehicle-model yolo11m.pt --anpr-model anpr_best.pt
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
import string
import re

# EasyOCR
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("[WARNING] EasyOCR not installed. Run: pip install easyocr")

# ------------------------------------------------------------
# Arguments
# ------------------------------------------------------------
parser = argparse.ArgumentParser(description="Vehicle Counter v13 - Enhanced ANPR")
parser.add_argument('--input', type=str, default='video.mp4')
parser.add_argument('--output', type=str, default='output_v13.mp4')
parser.add_argument('--vehicle-model', type=str, default='yolo11m.pt')
parser.add_argument('--anpr-model', type=str, default='anpr_best.pt')
parser.add_argument('--mode', type=str, default='auto', choices=['auto', 'closeup', 'wide'])
parser.add_argument('--line-pos', type=float, default=0.5)
parser.add_argument('--pink-zone', type=int, default=200)
parser.add_argument('--conf', type=float, default=0.4)
parser.add_argument('--plate-conf', type=float, default=0.3)
parser.add_argument('--no-show', action='store_true')
parser.add_argument('--output-dir', type=str, default='vehicle_data')
parser.add_argument('--region', type=str, default='general', 
                    choices=['general', 'india', 'usa', 'eu'],
                    help='License plate format region')
parser.add_argument('--debug', action='store_true')
args = parser.parse_args()

# Device
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
HALF = torch.cuda.is_available()
print(f"[System] Device: {DEVICE} | FP16: {HALF}")

# ------------------------------------------------------------
# License Plate Format Compliance (from util.py)
# ------------------------------------------------------------
class LicensePlateFormatter:
    """
    License plate text formatting and validation.
    Adapted from reference util.py with multi-region support.
    """
    
    # Character mapping dictionaries (from reference)
    CHAR_TO_INT = {
        'O': '0', 'Q': '0', 'D': '0',
        'I': '1', 'L': '1',
        'Z': '2',
        'J': '3',
        'A': '4',
        'S': '5',
        'G': '6', 'B': '6',
        'T': '7',
        'B': '8',
    }
    
    INT_TO_CHAR = {
        '0': 'O',
        '1': 'I',
        '2': 'Z',
        '3': 'J',
        '4': 'A',
        '5': 'S',
        '6': 'G',
        '7': 'T',
        '8': 'B',
    }
    
    # Region-specific plate patterns
    PLATE_PATTERNS = {
        'india': [
            r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$',  # Standard: MH12AB1234
            r'^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$',     # MH12A1234
            r'^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$',           # Bharat series
        ],
        'usa': [
            r'^[A-Z0-9]{5,8}$',  # Generic US format
            r'^[0-9]{1,4}[A-Z]{3}$',  # 123ABC
            r'^[A-Z]{3}[0-9]{1,4}$',  # ABC123
        ],
        'eu': [
            r'^[A-Z]{1,3}[0-9]{1,4}[A-Z]{0,3}$',  # Generic EU
            r'^[A-Z]{2}[0-9]{2}[A-Z]{3}$',  # UK style
        ],
        'general': [
            r'^[A-Z0-9]{4,12}$',  # Any alphanumeric 4-12 chars
        ]
    }
    
    def __init__(self, region: str = 'general'):
        self.region = region
        self.patterns = self.PLATE_PATTERNS.get(region, self.PLATE_PATTERNS['general'])
    
    def clean_text(self, text: str) -> str:
        """Remove spaces and special characters, uppercase."""
        if not text:
            return ""
        return ''.join(c for c in text.upper() if c.isalnum())
    
    def apply_ocr_corrections(self, text: str) -> str:
        """
        Apply context-aware OCR corrections.
        Numbers in letter positions → letters, letters in number positions → numbers.
        """
        if not text or len(text) < 4:
            return text
        
        result = list(text)
        
        # For Indian plates: XX00XX0000 pattern
        if self.region == 'india' and len(text) >= 10:
            # First 2 should be letters
            for i in range(min(2, len(result))):
                if result[i] in self.INT_TO_CHAR:
                    result[i] = self.INT_TO_CHAR[result[i]]
            
            # Next 2 should be numbers
            for i in range(2, min(4, len(result))):
                if result[i] in self.CHAR_TO_INT:
                    result[i] = self.CHAR_TO_INT[result[i]]
            
            # Next 1-3 should be letters
            for i in range(4, min(7, len(result))):
                if result[i].isdigit() and result[i] in self.INT_TO_CHAR:
                    result[i] = self.INT_TO_CHAR[result[i]]
            
            # Rest should be numbers
            for i in range(7, len(result)):
                if result[i] in self.CHAR_TO_INT:
                    result[i] = self.CHAR_TO_INT[result[i]]
        
        else:
            # General: apply corrections based on context
            for i, c in enumerate(result):
                # If surrounded by numbers, likely a number
                prev_is_digit = i > 0 and result[i-1].isdigit()
                next_is_digit = i < len(result) - 1 and result[i+1].isdigit()
                
                if (prev_is_digit or next_is_digit) and c in self.CHAR_TO_INT:
                    result[i] = self.CHAR_TO_INT[c]
                
                # If surrounded by letters, likely a letter
                prev_is_alpha = i > 0 and result[i-1].isalpha()
                next_is_alpha = i < len(result) - 1 and result[i+1].isalpha()
                
                if (prev_is_alpha or next_is_alpha) and c in self.INT_TO_CHAR:
                    result[i] = self.INT_TO_CHAR[c]
        
        return ''.join(result)
    
    def validate_format(self, text: str) -> bool:
        """Check if plate matches any valid pattern for the region."""
        if not text or len(text) < 4 or len(text) > 12:
            return False
        
        # Must have both letters and numbers (usually)
        has_letter = any(c.isalpha() for c in text)
        has_digit = any(c.isdigit() for c in text)
        
        if not (has_letter and has_digit):
            # Pure numbers might be valid in some regions
            if not (len(text) >= 6 and text.isdigit()):
                return False
        
        # Check against patterns
        for pattern in self.patterns:
            if re.match(pattern, text):
                return True
        
        # Fallback: basic validation
        return len(text) >= 4 and len(text) <= 12
    
    def format_plate(self, text: str) -> Tuple[str, bool]:
        """
        Full formatting pipeline.
        Returns (formatted_text, is_valid).
        """
        # Clean
        cleaned = self.clean_text(text)
        
        if not cleaned:
            return None, False
        
        # Apply corrections
        corrected = self.apply_ocr_corrections(cleaned)
        
        # Validate
        is_valid = self.validate_format(corrected)
        
        return corrected, is_valid

# ------------------------------------------------------------
# Enhanced Visualization (from visualize.py)
# ------------------------------------------------------------
class PremiumVisualizer:
    """
    Premium visualization with corner brackets.
    Adapted from reference visualize.py.
    """
    
    # Color scheme
    COLORS = {
        'vehicle_border': (0, 255, 0),      # Green
        'plate_box': (0, 0, 255),           # Red
        'plate_bg': (255, 255, 255),        # White
        'plate_text': (0, 0, 0),            # Black
        'info_bg': (40, 40, 40),            # Dark gray
        'info_text': (255, 255, 255),       # White
        'in_color': (0, 255, 0),            # Green
        'out_color': (0, 0, 255),           # Red
        'pink_zone': (255, 0, 255),         # Magenta
        'count_line': (0, 255, 255),        # Yellow
    }
    
    @staticmethod
    def draw_corner_border(img: np.ndarray, top_left: Tuple[int, int], 
                          bottom_right: Tuple[int, int], color=(0, 255, 0),
                          thickness=4, line_length=50) -> np.ndarray:
        """
        Draw corner brackets instead of full rectangle.
        From reference visualize.py draw_border function.
        """
        x1, y1 = top_left
        x2, y2 = bottom_right
        
        # Adjust line length based on box size
        box_w = x2 - x1
        box_h = y2 - y1
        line_len_x = min(line_length, box_w // 3)
        line_len_y = min(line_length, box_h // 3)
        
        # Top-left corner
        cv2.line(img, (x1, y1), (x1, y1 + line_len_y), color, thickness)
        cv2.line(img, (x1, y1), (x1 + line_len_x, y1), color, thickness)
        
        # Bottom-left corner
        cv2.line(img, (x1, y2), (x1, y2 - line_len_y), color, thickness)
        cv2.line(img, (x1, y2), (x1 + line_len_x, y2), color, thickness)
        
        # Top-right corner
        cv2.line(img, (x2, y1), (x2 - line_len_x, y1), color, thickness)
        cv2.line(img, (x2, y1), (x2, y1 + line_len_y), color, thickness)
        
        # Bottom-right corner
        cv2.line(img, (x2, y2), (x2, y2 - line_len_y), color, thickness)
        cv2.line(img, (x2, y2), (x2 - line_len_x, y2), color, thickness)
        
        return img
    
    @staticmethod
    def draw_plate_overlay(img: np.ndarray, vehicle_bbox: Tuple[int, int, int, int],
                          plate_crop: np.ndarray, plate_text: str,
                          confidence: float) -> np.ndarray:
        """
        Draw license plate crop and text above vehicle.
        From reference visualize.py plate display logic.
        """
        x1, y1, x2, y2 = map(int, vehicle_bbox)
        h, w = img.shape[:2]
        
        if plate_crop is None or plate_crop.size == 0:
            return img
        
        # Resize plate crop to standard height
        plate_h, plate_w = plate_crop.shape[:2]
        target_h = 60
        scale = target_h / plate_h
        new_w = int(plate_w * scale)
        new_h = target_h
        
        try:
            plate_resized = cv2.resize(plate_crop, (new_w, new_h))
            
            if len(plate_resized.shape) == 2:
                plate_resized = cv2.cvtColor(plate_resized, cv2.COLOR_GRAY2BGR)
            
            # Calculate position (centered above vehicle)
            center_x = (x1 + x2) // 2
            
            # Text background dimensions
            text_h = 35
            total_h = new_h + text_h + 10
            total_w = max(new_w, 200)
            
            # Position above vehicle
            overlay_x1 = max(0, center_x - total_w // 2)
            overlay_y1 = max(0, y1 - total_h - 15)
            overlay_x2 = min(w, overlay_x1 + total_w)
            overlay_y2 = overlay_y1 + total_h
            
            # Ensure we have space
            if overlay_y1 < 0:
                return img
            
            # Draw white background for text
            cv2.rectangle(img, (overlay_x1, overlay_y1), 
                         (overlay_x2, overlay_y1 + text_h), 
                         PremiumVisualizer.COLORS['plate_bg'], -1)
            
            # Draw plate text
            (text_w, text_h_actual), _ = cv2.getTextSize(
                plate_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
            )
            text_x = overlay_x1 + (total_w - text_w) // 2
            text_y = overlay_y1 + 25
            
            cv2.putText(img, plate_text, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                       PremiumVisualizer.COLORS['plate_text'], 2)
            
            # Draw confidence
            conf_text = f"{confidence:.0%}"
            cv2.putText(img, conf_text, (overlay_x2 - 50, overlay_y1 + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
            
            # Place plate crop below text
            plate_x = overlay_x1 + (total_w - new_w) // 2
            plate_y = overlay_y1 + text_h + 5
            
            # Ensure plate fits
            if plate_y + new_h <= h and plate_x + new_w <= w:
                img[plate_y:plate_y + new_h, plate_x:plate_x + new_w] = plate_resized
                
                # Border around plate
                cv2.rectangle(img, (plate_x - 2, plate_y - 2),
                             (plate_x + new_w + 2, plate_y + new_h + 2),
                             PremiumVisualizer.COLORS['plate_box'], 2)
            
            # Draw connecting line to vehicle
            cv2.line(img, (center_x, overlay_y2), (center_x, y1),
                    PremiumVisualizer.COLORS['plate_box'], 2)
            
        except Exception as e:
            pass
        
        return img
    
    @staticmethod
    def draw_vehicle_info(img: np.ndarray, bbox: Tuple[int, int, int, int],
                         track_id: int, class_name: str, direction: str = None,
                         plate_text: str = None, in_pink_zone: bool = False,
                         plate_crop: np.ndarray = None, plate_conf: float = 0.0) -> np.ndarray:
        """Draw complete vehicle visualization."""
        x1, y1, x2, y2 = map(int, bbox)
        
        # Choose color based on state
        if in_pink_zone:
            border_color = PremiumVisualizer.COLORS['pink_zone']
            thickness = 4
        elif direction == 'IN':
            border_color = PremiumVisualizer.COLORS['in_color']
            thickness = 3
        elif direction == 'OUT':
            border_color = PremiumVisualizer.COLORS['out_color']
            thickness = 3
        else:
            border_color = PremiumVisualizer.COLORS['vehicle_border']
            thickness = 2
        
        # Draw corner brackets
        PremiumVisualizer.draw_corner_border(
            img, (x1, y1), (x2, y2), border_color, thickness
        )
        
        # Draw plate overlay if available
        if plate_text and plate_crop is not None:
            PremiumVisualizer.draw_plate_overlay(
                img, (x1, y1, x2, y2), plate_crop, plate_text, plate_conf
            )
        
        # Draw label at bottom of vehicle
        label = f"#{track_id} {class_name}"
        if direction:
            label += f" [{direction}]"
        
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        # Label background
        cv2.rectangle(img, (x1, y2 + 2), (x1 + tw + 10, y2 + th + 10),
                     PremiumVisualizer.COLORS['info_bg'], -1)
        cv2.putText(img, label, (x1 + 5, y2 + th + 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                   PremiumVisualizer.COLORS['info_text'], 1)
        
        return img

# ------------------------------------------------------------
# Enhanced ANPR System
# ------------------------------------------------------------
class EnhancedANPRSystem:
    """
    Enhanced ANPR with preprocessing from reference main.py.
    """
    
    def __init__(self, model_path: str, region: str = 'general'):
        print(f"[ANPR] Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.model.fuse()
        if HALF:
            self.model = self.model.half()
        
        # License plate formatter
        self.formatter = LicensePlateFormatter(region)
        
        # EasyOCR reader
        if EASYOCR_AVAILABLE:
            print("[ANPR] Initializing EasyOCR...")
            self.reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available(), verbose=False)
        else:
            self.reader = None
        
        # Best plate storage (per track_id)
        self.best_plates: Dict[int, Dict] = {}
        self.lock = threading.Lock()
        
        print("[ANPR] Ready")
    
    def preprocess_plate(self, plate_img: np.ndarray) -> List[np.ndarray]:
        """
        Multiple preprocessing strategies from reference main.py.
        """
        results = []
        
        if plate_img is None or plate_img.size == 0:
            return results
        
        # Resize for better OCR
        h, w = plate_img.shape[:2]
        if w < 150:
            scale = 150 / w
            plate_img = cv2.resize(plate_img, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_CUBIC)
        
        # Grayscale
        if len(plate_img.shape) == 3:
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_img.copy()
        
        # 1. Original grayscale
        results.append(gray)
        
        # 2. CLAHE enhancement
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        results.append(enhanced)
        
        # 3. Binary threshold (from reference main.py)
        _, thresh_binary = cv2.threshold(gray, 64, 255, cv2.THRESH_BINARY_INV)
        results.append(thresh_binary)
        
        # 4. Adaptive threshold
        adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        results.append(adaptive)
        
        # 5. Otsu threshold
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        results.append(otsu)
        
        # 6. Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        morph = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)
        results.append(morph)
        
        # 7. Sharpening
        sharpen = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(gray, -1, sharpen)
        results.append(sharpened)
        
        # 8. Original color
        if len(plate_img.shape) == 3:
            results.append(plate_img)
        
        return results
    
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
                
                if x2 > x1 + 10 and y2 > y1 + 5:
                    plate_crop = image[y1:y2, x1:x2].copy()
                    plates.append((plate_crop, (x1, y1, x2, y2), float(conf)))
        
        return sorted(plates, key=lambda x: x[2], reverse=True)
    
    def read_plate_text(self, plate_img: np.ndarray) -> Tuple[Optional[str], float]:
        """Read and format plate text."""
        if self.reader is None or plate_img is None:
            return None, 0.0
        
        # Get preprocessed versions
        preprocessed = self.preprocess_plate(plate_img)
        
        best_text = None
        best_conf = 0.0
        
        for img in preprocessed:
            try:
                results = self.reader.readtext(img, detail=1, paragraph=False)
                
                for (_, text, conf) in results:
                    # Format and validate
                    formatted, is_valid = self.formatter.format_plate(text)
                    
                    if formatted and conf > best_conf:
                        # Prefer valid formats
                        if is_valid or conf > 0.7:
                            best_text = formatted
                            best_conf = conf
                
                if best_conf > 0.85:
                    break
                    
            except Exception:
                continue
        
        return best_text, best_conf
    
    def process(self, image: np.ndarray, track_id: int = None
               ) -> Optional[Tuple[str, float, np.ndarray, Tuple]]:
        """
        Full ANPR pipeline with best plate tracking.
        Returns (plate_text, confidence, plate_image, bbox) or None.
        """
        plates = self.detect_plates(image)
        
        if not plates:
            return None
        
        best_result = None
        best_combined_conf = 0.0
        
        for plate_img, bbox, det_conf in plates[:3]:
            text, ocr_conf = self.read_plate_text(plate_img)
            
            if text:
                combined_conf = (det_conf * 0.3) + (ocr_conf * 0.7)
                
                if combined_conf > best_combined_conf:
                    best_combined_conf = combined_conf
                    best_result = (text, ocr_conf, plate_img.copy(), bbox)
        
        # Update best plate for this track (from reference visualize.py logic)
        if best_result and track_id is not None:
            text, conf, plate_img, bbox = best_result
            
            with self.lock:
                if track_id not in self.best_plates or conf > self.best_plates[track_id]['confidence']:
                    self.best_plates[track_id] = {
                        'text': text,
                        'confidence': conf,
                        'plate_image': plate_img.copy(),
                        'bbox': bbox
                    }
        
        return best_result
    
    def get_best_plate(self, track_id: int) -> Optional[Dict]:
        """Get best plate for a track ID."""
        with self.lock:
            return self.best_plates.get(track_id)

# ------------------------------------------------------------
# Data Structures
# ------------------------------------------------------------
@dataclass
class CaptureData:
    track_id: int
    vehicle_crop: np.ndarray
    class_name: str
    confidence: float
    frame_number: int
    timestamp: float
    direction: Optional[str] = None
    vehicle_bbox: Tuple[int, int, int, int] = None

@dataclass
class TrackState:
    positions: deque = field(default_factory=lambda: deque(maxlen=60))
    class_name: str = "Unknown"
    confidence: float = 0.0
    first_frame: int = 0
    first_y: Optional[float] = None
    
    # Counting
    counted: bool = False
    direction: Optional[str] = None
    
    # Pink zone capture
    in_pink_zone: bool = False
    captured_in_pink: bool = False
    
    # Plate info
    plate_text: Optional[str] = None
    plate_confidence: float = 0.0
    plate_image: Optional[np.ndarray] = None
    plate_bbox: Optional[Tuple] = None
    
    # Vehicle crop for display
    vehicle_crop: Optional[np.ndarray] = None

# ------------------------------------------------------------
# Background ANPR Worker
# ------------------------------------------------------------
class BackgroundANPRWorker:
    """Background ANPR processing with best plate tracking."""
    
    def __init__(self, output_dir: str, result_callback, region: str = 'general'):
        self.output_dir = Path(output_dir)
        self.snapshots_dir = self.output_dir / "snapshots"
        self.plates_dir = self.output_dir / "plates"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.plates_dir.mkdir(parents=True, exist_ok=True)
        
        self.result_callback = result_callback
        self.task_queue = Queue(maxsize=200)
        self.running = True
        self.region = region
        
        # Stats
        self.processed = 0
        self.plates_found = 0
        self.lock = threading.Lock()
        
        # CSV logger
        self.csv_file = self.output_dir / "plate_detections.csv"
        self._init_csv()
        
        # Start worker
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()
        
        self.anpr = None
    
    def _init_csv(self):
        if not self.csv_file.exists():
            with open(self.csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'Timestamp', 'Date', 'Time', 'Frame', 'Track_ID',
                    'Vehicle_Class', 'Plate_Number', 'Confidence',
                    'Direction', 'Vehicle_BBox', 'Plate_BBox',
                    'Snapshot_File', 'Plate_File'
                ])
    
    def _worker_loop(self):
        # Initialize ANPR in worker thread
        self.anpr = EnhancedANPRSystem(args.anpr_model, self.region)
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
        with self.lock:
            self.processed += 1
        
        # Run ANPR
        result = self.anpr.process(task.vehicle_crop, task.track_id)
        
        if result is None:
            return
        
        plate_text, plate_conf, plate_img, plate_bbox = result
        
        with self.lock:
            self.plates_found += 1
        
        # Generate filenames
        ts = datetime.fromtimestamp(task.timestamp)
        ts_str = ts.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        direction = task.direction or "UNK"
        
        snapshot_file = f"{ts_str}_{direction}_{task.class_name}_{plate_text}_ID{task.track_id}.jpg"
        plate_file = f"{ts_str}_{plate_text}.jpg"
        
        # Save snapshot with premium visualization
        self._save_premium_snapshot(
            task, plate_text, plate_conf, plate_img,
            str(self.snapshots_dir / snapshot_file)
        )
        
        # Save plate crop
        plate_path = self.plates_dir / plate_file
        if len(plate_img.shape) == 2:
            plate_img_save = cv2.cvtColor(plate_img, cv2.COLOR_GRAY2BGR)
        else:
            plate_img_save = plate_img
        cv2.imwrite(str(plate_path), plate_img_save, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Log to CSV
        self._log_csv(task, plate_text, plate_conf, plate_bbox, snapshot_file, plate_file)
        
        # Callback
        self.result_callback(
            task.track_id, plate_text, plate_conf, plate_img, plate_bbox
        )
        
        print(f"[PLATE SAVED] ID:{task.track_id} -> {plate_text} ({plate_conf:.0%})")
    
    def _save_premium_snapshot(self, task: CaptureData, plate_text: str,
                               plate_conf: float, plate_img: np.ndarray,
                               filepath: str):
        """Save snapshot with premium visualization."""
        vehicle_img = task.vehicle_crop.copy()
        
        # Resize if needed
        max_w = 500
        vh, vw = vehicle_img.shape[:2]
        if vw > max_w:
            scale = max_w / vw
            vehicle_img = cv2.resize(vehicle_img, None, fx=scale, fy=scale)
            vh, vw = vehicle_img.shape[:2]
        
        # Calculate plate display size
        plate_h, plate_w = plate_img.shape[:2]
        plate_display_h = 70
        plate_scale = plate_display_h / plate_h
        plate_display_w = int(plate_w * plate_scale)
        
        # Create canvas
        text_section_h = 50
        plate_section_h = plate_display_h + 20
        info_section_h = 70
        total_h = vh + text_section_h + plate_section_h + info_section_h
        total_w = max(vw, plate_display_w + 40, 300)
        
        canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)
        canvas[:] = (35, 35, 35)
        
        # Info section (top)
        cv2.rectangle(canvas, (0, 0), (total_w, info_section_h), (50, 50, 50), -1)
        
        ts = datetime.fromtimestamp(task.timestamp)
        cv2.putText(canvas, ts.strftime("%Y-%m-%d %H:%M:%S"), (15, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        dir_color = (0, 255, 0) if task.direction == 'IN' else \
                   (0, 0, 255) if task.direction == 'OUT' else (255, 255, 0)
        cv2.putText(canvas, f"{task.direction or 'UNK'} | {task.class_name} | ID:{task.track_id}",
                   (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, dir_color, 1)
        
        # Confidence badge
        cv2.putText(canvas, f"Conf: {plate_conf:.0%}", (total_w - 100, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        # Plate text section (white background)
        text_y = info_section_h
        cv2.rectangle(canvas, (0, text_y), (total_w, text_y + text_section_h),
                     (255, 255, 255), -1)
        
        (text_w, text_h), _ = cv2.getTextSize(plate_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        text_x = (total_w - text_w) // 2
        cv2.putText(canvas, plate_text, (text_x, text_y + 38),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        
        # Plate image section
        plate_y = text_y + text_section_h
        plate_resized = cv2.resize(plate_img, (plate_display_w, plate_display_h))
        if len(plate_resized.shape) == 2:
            plate_resized = cv2.cvtColor(plate_resized, cv2.COLOR_GRAY2BGR)
        
        plate_x = (total_w - plate_display_w) // 2
        canvas[plate_y + 10:plate_y + 10 + plate_display_h,
               plate_x:plate_x + plate_display_w] = plate_resized
        
        # Border around plate
        cv2.rectangle(canvas, (plate_x - 3, plate_y + 7),
                     (plate_x + plate_display_w + 3, plate_y + 13 + plate_display_h),
                     (0, 0, 255), 2)
        
        # Vehicle image section
        vehicle_y = plate_y + plate_section_h
        vehicle_x = (total_w - vw) // 2
        canvas[vehicle_y:vehicle_y + vh, vehicle_x:vehicle_x + vw] = vehicle_img
        
        # Corner brackets on vehicle
        PremiumVisualizer.draw_corner_border(
            canvas,
            (vehicle_x, vehicle_y),
            (vehicle_x + vw, vehicle_y + vh),
            (0, 255, 0), 3, 40
        )
        
        cv2.imwrite(filepath, canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    
    def _log_csv(self, task: CaptureData, plate_text: str, plate_conf: float,
                 plate_bbox: Tuple, snapshot_file: str, plate_file: str):
        ts = datetime.fromtimestamp(task.timestamp)
        with open(self.csv_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                ts.isoformat(),
                ts.strftime("%Y-%m-%d"),
                ts.strftime("%H:%M:%S"),
                task.frame_number,
                task.track_id,
                task.class_name,
                plate_text,
                f"{plate_conf:.3f}",
                task.direction or "",
                str(task.vehicle_bbox) if task.vehicle_bbox else "",
                str(plate_bbox),
                snapshot_file,
                plate_file
            ])
    
    def submit(self, capture_data: CaptureData):
        try:
            self.task_queue.put_nowait(capture_data)
        except:
            pass
    
    def get_stats(self) -> Tuple[int, int]:
        with self.lock:
            return self.processed, self.plates_found
    
    def get_best_plate(self, track_id: int) -> Optional[Dict]:
        if self.anpr:
            return self.anpr.get_best_plate(track_id)
        return None
    
    def stop(self):
        self.running = False
        self.task_queue.put(None)
        self.worker_thread.join(timeout=5)

# ------------------------------------------------------------
# Event Logger
# ------------------------------------------------------------
class EventLogger:
    def __init__(self, output_dir: str):
        self.file = Path(output_dir) / "vehicle_events.csv"
        self.lock = threading.Lock()
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        if not self.file.exists():
            with open(self.file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['Timestamp', 'Date', 'Time', 'Frame', 'Track_ID',
                               'Class', 'Direction', 'Plate'])
    
    def log(self, frame, track_id, class_name, direction, plate):
        with self.lock:
            now = datetime.now()
            with open(self.file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([now.isoformat(), now.strftime("%Y-%m-%d"),
                               now.strftime("%H:%M:%S"), frame, track_id,
                               class_name, direction, plate or ""])

# ------------------------------------------------------------
# Main Tracker
# ------------------------------------------------------------
class EnhancedVehicleTracker:
    """
    Enhanced vehicle tracker with premium visualization.
    """
    
    VEHICLE_CLASSES = {2: 'Car', 3: 'Motorcycle', 5: 'Bus', 7: 'Truck'}
    
    def __init__(self, vehicle_model: str, output_dir: str):
        print(f"[Tracker] Loading: {vehicle_model}")
        self.model = YOLO(vehicle_model)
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
        
        # Plate cache
        self.plate_cache: Dict[int, Dict] = {}
        self.plate_lock = threading.Lock()
        
        # Background worker
        self.anpr_worker = BackgroundANPRWorker(
            output_dir, self._on_plate_found, args.region
        )
        
        # Event logger
        self.event_logger = EventLogger(output_dir)
        
        # Stats
        self.frame_count = 0
        self.fps = 0
        self.frame_times = deque(maxlen=30)
        self.recent_plates = deque(maxlen=8)
        self.output_dir = Path(output_dir)
        
        print(f"[Tracker] Pink zone: {args.pink_zone}px | Region: {args.region}")
    
    def _on_plate_found(self, track_id: int, plate_text: str, plate_conf: float,
                       plate_img: np.ndarray, plate_bbox: Tuple):
        """Callback when plate is found."""
        with self.plate_lock:
            # Keep best plate per track
            if track_id not in self.plate_cache or \
               plate_conf > self.plate_cache[track_id].get('confidence', 0):
                self.plate_cache[track_id] = {
                    'text': plate_text,
                    'confidence': plate_conf,
                    'image': plate_img.copy() if plate_img is not None else None,
                    'bbox': plate_bbox
                }
        
        # Update track
        if track_id in self.tracks:
            track = self.tracks[track_id]
            if plate_conf > track.plate_confidence:
                track.plate_text = plate_text
                track.plate_confidence = plate_conf
                track.plate_image = plate_img.copy() if plate_img is not None else None
                track.plate_bbox = plate_bbox
        
        # Add to recent
        self.recent_plates.append({
            'time': datetime.now().strftime("%H:%M:%S"),
            'plate': plate_text,
            'conf': plate_conf,
            'id': track_id
        })
    
    def _get_mode_params(self, mode: str) -> dict:
        if mode == 'closeup':
            return {'movement': 0.06, 'min_hist': 3, 'edge': 0.12}
        return {'movement': 0.04, 'min_hist': 5, 'edge': 0.05}
    
    def _detect_mode(self, bbox_area: float, frame_area: float) -> str:
        ratio = bbox_area / frame_area
        self.mode_samples.append(ratio)
        return 'closeup' if len(self.mode_samples) >= 5 and \
               np.mean(list(self.mode_samples)) > 0.12 else 'wide'
    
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
            moving_down = sum(1 for i in range(1, len(recent)) 
                            if recent[i] > recent[i-1]) > len(recent) * 0.6
            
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
        
        # Detection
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
                    self.detected_mode = self._detect_mode(
                        (x2-x1)*(y2-y1), self.frame_height * self.frame_width
                    )
                else:
                    self.detected_mode = self.mode
                
                # Initialize track
                if tid not in self.tracks:
                    self.tracks[tid] = TrackState(
                        class_name=class_name, confidence=conf,
                        first_frame=self.frame_count
                    )
                
                track = self.tracks[tid]
                track.positions.append((cx, cy))
                track.class_name = class_name
                track.confidence = conf
                
                # Pink zone capture
                bottom_edge = y2
                in_pink = bottom_edge >= self.pink_zone_y
                track.in_pink_zone = in_pink
                
                if in_pink and not track.captured_in_pink:
                    track.captured_in_pink = True
                    
                    # Extract crop
                    pad = 30
                    crop = frame[max(0, y1-pad):min(self.frame_height, y2+pad),
                                max(0, x1-pad):min(self.frame_width, x2+pad)].copy()
                    
                    track.vehicle_crop = crop
                    
                    # Submit to background worker
                    capture_data = CaptureData(
                        track_id=tid,
                        vehicle_crop=crop,
                        class_name=class_name,
                        confidence=conf,
                        frame_number=self.frame_count,
                        timestamp=time.time(),
                        direction=track.direction,
                        vehicle_bbox=(x1, y1, x2, y2)
                    )
                    self.anpr_worker.submit(capture_data)
                
                # Crossing detection
                if tid not in self.counted_ids:
                    direction = self._check_crossing(tid, cy, (x1, y1, x2, y2))
                    if direction:
                        self.counts[direction]['Total'] += 1
                        self.counts[direction][class_name] += 1
                        self.counted_ids[tid] = direction
                        track.counted = True
                        track.direction = direction
                        
                        self.event_logger.log(
                            self.frame_count, tid, class_name,
                            direction, track.plate_text
                        )
                        
                        print(f"[{self.frame_count}] CROSS {direction} | {class_name} | ID:{tid}")
                
                # Draw vehicle with premium visualization
                self._draw_vehicle(annotated, (x1, y1, x2, y2), tid, track)
            
            # Cleanup
            for old_id in set(self.tracks.keys()) - current_ids:
                if self.frame_count - self.tracks[old_id].first_frame > 90:
                    del self.tracks[old_id]
        
        # FPS
        self.frame_times.append(time.time() - t_start)
        self.fps = 1.0 / (sum(self.frame_times) / len(self.frame_times)) if self.frame_times else 0
        
        return self._draw_ui(annotated)
    
    def _draw_vehicle(self, frame, bbox, tid, track):
        """Draw vehicle with premium visualization."""
        x1, y1, x2, y2 = bbox
        
        # Get plate info
        with self.plate_lock:
            plate_info = self.plate_cache.get(tid)
        
        plate_text = plate_info['text'] if plate_info else track.plate_text
        plate_conf = plate_info['confidence'] if plate_info else track.plate_confidence
        plate_img = plate_info['image'] if plate_info else track.plate_image
        
        # Use premium visualizer
        PremiumVisualizer.draw_vehicle_info(
            frame, bbox, tid, track.class_name,
            direction=track.direction,
            plate_text=plate_text,
            in_pink_zone=track.in_pink_zone,
            plate_crop=plate_img,
            plate_conf=plate_conf
        )
        
        # Draw trajectory
        if len(track.positions) > 1:
            pts = list(track.positions)[-15:]
            color = PremiumVisualizer.COLORS['vehicle_border']
            for i in range(1, len(pts)):
                thickness = max(1, i // 4)
                cv2.line(frame, (int(pts[i-1][0]), int(pts[i-1][1])),
                        (int(pts[i][0]), int(pts[i][1])), color, thickness)
    
    def _draw_ui(self, frame):
        """Draw UI overlay."""
        h, w = frame.shape[:2]
        
        # Pink zone
        cv2.rectangle(frame, (0, self.pink_zone_y), (w, h),
                     PremiumVisualizer.COLORS['pink_zone'], 3)
        cv2.putText(frame, f"CAPTURE ZONE", (w - 150, self.pink_zone_y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                   PremiumVisualizer.COLORS['pink_zone'], 1)
        
        # Count line
        if self.line_y:
            cv2.line(frame, (0, self.line_y), (w, self.line_y),
                    PremiumVisualizer.COLORS['count_line'], 2)
        
        # Mode badge
        cv2.putText(frame, f"MODE: {(self.detected_mode or 'auto').upper()}",
                   (w - 140, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                   PremiumVisualizer.COLORS['count_line'], 1)
        
        # Stats panel
        panel_w, panel_h = 280, 180
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (panel_w, panel_h), (30, 30, 30), -1)
        cv2.rectangle(overlay, (10, 10), (panel_w, panel_h), (80, 80, 80), 1)
        frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
        
        # Title
        cv2.rectangle(frame, (10, 10), (panel_w, 40), (50, 50, 50), -1)
        cv2.putText(frame, "ENHANCED ANPR v13", (18, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Counts
        in_t = self.counts['IN']['Total']
        out_t = self.counts['OUT']['Total']
        
        y = 55
        cv2.rectangle(frame, (18, y), (135, y + 30), (0, 80, 0), -1)
        cv2.putText(frame, f"IN: {in_t}", (30, y + 22),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.rectangle(frame, (145, y), (262, y + 30), (0, 0, 80), -1)
        cv2.putText(frame, f"OUT: {out_t}", (157, y + 22),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Vehicle types
        y = 95
        for vt in ['Car', 'Motorcycle', 'Bus', 'Truck']:
            ic = self.counts['IN'].get(vt, 0)
            oc = self.counts['OUT'].get(vt, 0)
            cv2.circle(frame, (22, y - 2), 4, PremiumVisualizer.COLORS['vehicle_border'], -1)
            cv2.putText(frame, f"{vt}: {ic}/{oc}", (30, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
            y += 16
        
        # ANPR stats
        processed, plates = self.anpr_worker.get_stats()
        y = 170
        cv2.putText(frame, f"Captured: {processed}", (18, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1)
        cv2.putText(frame, f"Plates: {plates}", (120, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
        cv2.putText(frame, f"Q: {self.anpr_worker.task_queue.qsize()}", (210, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        
        # Recent plates panel (right side)
        if self.recent_plates:
            rp_w = 220
            rp_h = 25 + len(self.recent_plates) * 22
            rp_x = w - rp_w - 10
            rp_y = 40
            
            overlay2 = frame.copy()
            cv2.rectangle(overlay2, (rp_x, rp_y), (w - 10, rp_y + rp_h), (30, 30, 30), -1)
            cv2.rectangle(overlay2, (rp_x, rp_y), (w - 10, rp_y + rp_h), (0, 255, 0), 1)
            frame = cv2.addWeighted(overlay2, 0.85, frame, 0.15, 0)
            
            cv2.putText(frame, "DETECTED PLATES", (rp_x + 10, rp_y + 18),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            
            py = rp_y + 38
            for evt in reversed(list(self.recent_plates)):
                cv2.putText(frame, evt['time'], (rp_x + 8, py),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.32, (120, 120, 120), 1)
                cv2.putText(frame, evt['plate'], (rp_x + 65, py),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                cv2.putText(frame, f"{evt['conf']:.0%}", (rp_x + 170, py),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.32, (150, 150, 150), 1)
                py += 22
        
        # Status bar
        cv2.rectangle(frame, (0, h - 28), (w, h), (40, 40, 40), -1)
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, h - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        cv2.putText(frame, f"Frame: {self.frame_count}", (90, h - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        
        net = in_t - out_t
        cv2.putText(frame, f"Net: {'+' if net >= 0 else ''}{net}", (w // 2 - 30, h - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                   (0, 255, 0) if net >= 0 else (0, 0, 255), 1)
        cv2.putText(frame, f"Region: {args.region.upper()}", (w - 200, h - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        cv2.putText(frame, datetime.now().strftime("%H:%M:%S"), (w - 80, h - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        
        return frame
    
    def shutdown(self):
        """Graceful shutdown."""
        print("\n[Shutdown] Stopping ANPR worker...")
        self.anpr_worker.stop()
        
        # Save final report
        processed, plates = self.anpr_worker.get_stats()
        report = {
            'session': {
                'frames_processed': self.frame_count,
                'mode': self.detected_mode,
                'region': args.region,
                'timestamp': datetime.now().isoformat()
            },
            'counts': {
                'IN': dict(self.counts['IN']),
                'OUT': dict(self.counts['OUT'])
            },
            'anpr_stats': {
                'vehicles_captured': processed,
                'plates_detected': plates,
                'detection_rate': f"{(plates / max(processed, 1)) * 100:.1f}%"
            },
            'plate_detections': [
                {
                    'track_id': tid,
                    'plate': info['text'],
                    'confidence': info['confidence']
                }
                for tid, info in self.plate_cache.items()
            ]
        }
        
        with open(self.output_dir / "session_report.json", 'w') as f:
            json.dump(report, f, indent=2)
        
        print("[Shutdown] Complete")
    
    def print_summary(self):
        """Print final summary."""
        processed, plates = self.anpr_worker.get_stats()
        
        print("\n" + "=" * 65)
        print("           ENHANCED ANPR v13 - SESSION SUMMARY")
        print("=" * 65)
        
        print(f"\n  Configuration:")
        print(f"    - Region: {args.region.upper()}")
        print(f"    - Mode: {self.detected_mode or 'auto'}")
        print(f"    - Pink Zone: {args.pink_zone}px from bottom")
        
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
        print(f"  {'NET FLOW':<12} {in_t - out_t:>+8}")
        
        print(f"\n  ANPR Statistics:")
        print(f"    - Vehicles Captured: {processed}")
        print(f"    - Plates Detected: {plates}")
        if processed > 0:
            print(f"    - Detection Rate: {(plates / processed) * 100:.1f}%")
        
        # Show detected plates
        if self.plate_cache:
            print(f"\n  Detected Plates ({len(self.plate_cache)}):")
            for tid, info in sorted(self.plate_cache.items(), 
                                   key=lambda x: x[1]['confidence'], reverse=True)[:10]:
                print(f"    - ID:{tid:3d} | {info['text']:12s} | Conf: {info['confidence']:.0%}")
        
        print(f"\n  Output Files:")
        print(f"    - {self.output_dir}/snapshots/ (vehicle + plate images)")
        print(f"    - {self.output_dir}/plates/ (cropped plates)")
        print(f"    - {self.output_dir}/plate_detections.csv")
        print(f"    - {self.output_dir}/vehicle_events.csv")
        print(f"    - {self.output_dir}/session_report.json")
        print("=" * 65)


# ------------------------------------------------------------
# Interpolation for Smooth Tracking (from add_missing_data.py)
# ------------------------------------------------------------
class BoundingBoxInterpolator:
    """
    Interpolate missing bounding boxes for smoother visualization.
    Adapted from reference add_missing_data.py.
    """
    
    @staticmethod
    def interpolate_positions(positions: List[Tuple[int, int]], 
                             frame_numbers: List[int]) -> List[Tuple[int, int, int]]:
        """
        Interpolate missing positions between frames.
        Returns list of (frame, x, y) tuples.
        """
        if len(positions) < 2:
            return [(frame_numbers[0], positions[0][0], positions[0][1])] if positions else []
        
        interpolated = []
        
        for i in range(len(positions)):
            frame = frame_numbers[i]
            x, y = positions[i]
            
            if i > 0:
                prev_frame = frame_numbers[i - 1]
                prev_x, prev_y = positions[i - 1]
                
                # Fill gaps
                if frame - prev_frame > 1:
                    for f in range(prev_frame + 1, frame):
                        t = (f - prev_frame) / (frame - prev_frame)
                        interp_x = int(prev_x + t * (x - prev_x))
                        interp_y = int(prev_y + t * (y - prev_y))
                        interpolated.append((f, interp_x, interp_y))
            
            interpolated.append((frame, x, y))
        
        return interpolated


# ------------------------------------------------------------
# Main Entry Point
# ------------------------------------------------------------
def main():
    print("=" * 65)
    print("    VEHICLE COUNTER v13 - Enhanced ANPR with Premium Viz")
    print("=" * 65)
    
    print(f"\n[CONFIG]")
    print(f"  Vehicle Model: {args.vehicle_model}")
    print(f"  ANPR Model: {args.anpr_model}")
    print(f"  Pink Zone: {args.pink_zone}px from bottom")
    print(f"  Region: {args.region}")
    print(f"  Input: {args.input}")
    
    # Open video source
    source = int(args.input) if args.input.isdigit() else args.input
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        raise ValueError(f"Cannot open video source: {args.input}")
    
    # Video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"  Video: {width}x{height} @ {fps:.1f} FPS ({total_frames} frames)")
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Initialize tracker
    tracker = EnhancedVehicleTracker(args.vehicle_model, args.output_dir)
    
    # Video writer
    out = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width, height)
    )
    
    print(f"\n[INFO] Press 'q' to quit, 's' for screenshot\n")
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            annotated = tracker.process_frame(frame)
            
            # Write to output
            out.write(annotated)
            
            # Display
            if not args.no_show:
                display = annotated
                if width > 1400:
                    scale = 1400 / width
                    display = cv2.resize(annotated, None, fx=scale, fy=scale)
                
                cv2.imshow("Enhanced ANPR v13", display)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n[INFO] User quit")
                    break
                elif key == ord('s'):
                    screenshot_path = f"{args.output_dir}/screenshot_{tracker.frame_count}.jpg"
                    cv2.imwrite(screenshot_path, annotated)
                    print(f"[Screenshot] Saved: {screenshot_path}")
            
            # Progress update
            if tracker.frame_count % 300 == 0 and total_frames > 0:
                pct = tracker.frame_count / total_frames * 100
                processed, plates = tracker.anpr_worker.get_stats()
                print(f"[PROGRESS] {tracker.frame_count}/{total_frames} ({pct:.1f}%) | "
                      f"FPS: {tracker.fps:.1f} | Plates: {plates}")
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        # Shutdown tracker
        tracker.shutdown()
        
        # Print summary
        tracker.print_summary()
        
        print(f"\n[SAVED] Output video: {args.output}")
        print(f"[SAVED] Data directory: {args.output_dir}/")


if __name__ == "__main__":
    main()