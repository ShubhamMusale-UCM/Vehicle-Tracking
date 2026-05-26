# 🚗 Vehicle Tracking & Parking System - Complete Technology Guide

A comprehensive breakdown of all technologies, algorithms, and tactics used in both the Vehicle Tracking/Monitoring system and the Smart Parking Occupancy system.
 
---

## Table of Contents
1. [System Overview](#system-overview)
2. [Vehicle Tracking & Monitoring System](#vehicle-tracking--monitoring-system)
3. [Parking System](#parking-system)
4. [Core Technologies](#core-technologies)
5. [Algorithms in Detail](#algorithms-in-detail)
6. [Tactics & Strategies](#tactics--strategies)
7. [Data Flow Architecture](#data-flow-architecture)

---

## System Overview

This project consists of two interconnected systems:

```
PROJECT
├── Vehicle Tracking & Monitoring (vehicle_detection_v8.py)
│   ├── Real-time vehicle detection
│   ├── License plate recognition (ANPR)
│   ├── Directional counting (IN/OUT)
│   ├── Pink zone capture
│   └── Premium visualization
│
└── Parking System (PARKING/)
    ├── Parking slot monitoring
    ├── Occupancy detection
    ├── Duration tracking
    ├── Event logging
    └── Live dashboard
```

Both systems use **modular architecture** where functionality is separated into independent components for better maintainability, testability, and scalability.

---

# Vehicle Tracking & Monitoring System

## Architecture Overview

The vehicle tracking system is built with a **multi-threaded pipeline** that separates real-time video processing from computationally expensive ANPR operations.

```
Video Input
    ↓
Frame Capture
    ↓
Vehicle Detection (YOLOv11)
    ↓
Multi-Object Tracking (ByteTrack)
    ↓
Directional Analysis
    ↓
Vehicle Cropping
    ↓
Background ANPR Processing (Async)
    ↓
Visualization & Output
```

---

## 1. VEHICLE DETECTION PIPELINE

### Technology: YOLOv11 (You Only Look Once v11)

**What it does:** Detects vehicles and their bounding boxes in every frame.

**How it works:**
1. **Single forward pass**: Unlike older methods, YOLO processes the entire image in one neural network pass
2. **Grid-based prediction**: Divides image into grid cells, each cell predicts bounding boxes and class probabilities
3. **Multi-scale detection**: Uses feature pyramid to detect objects at different scales

**In our code:**
```python
results = self.model.predict(
    image, 
    conf=0.4,  # Confidence threshold - only keep boxes with >40% confidence
    classes=[2, 3, 5, 7],  # Car, Motorcycle, Bus, Truck
    verbose=False
)
```

**Why YOLOv11 for vehicles?**
- ✅ Excellent at detecting cars, buses, trucks, motorcycles
- ✅ Real-time capable (30+ FPS on GPU)
- ✅ Pre-trained on COCO dataset (1.2M images with vehicles)
- ✅ Multiple model sizes (nano, small, medium, large, xlarge)

**Model selection strategy:**
- **yolo11n.pt** (nano): Fast, <5ms inference, good for real-time with many frames
- **yolo11m.pt** (medium): Balanced speed/accuracy, ~10ms inference
- **yolo11l.pt** (large): High accuracy, ~20ms inference, better for detailed analysis

---

### Technology: PyTorch GPU Acceleration

**What it does:** Moves computation to GPU for faster inference.

**How it works:**
```python
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
HALF = torch.cuda.is_available()  # Use FP16 (half precision)

# Model is moved to GPU and converted to FP16
model.to(DEVICE)
if HALF:
    model.half()  # Converts float32 weights to float16
```

**Why this matters:**
- **CUDA**: NVIDIA's GPU computation framework
  - Parallel processing: GPUs have thousands of cores (vs CPU's ~8-16 cores)
  - ~10-50x faster inference than CPU for neural networks
  - Trade-off: Only works with NVIDIA GPUs
  
- **FP16 (Half Precision)**:
  - Uses 16-bit floats instead of 32-bit floats
  - Reduces memory by 50%, speeds up computation by ~2x
  - Minimal accuracy loss due to how neural networks work

---

## 2. MULTI-OBJECT TRACKING (ByteTrack)

### Why Tracking Matters

Without tracking, each frame is independent. We need tracking to:
- Count vehicles (track until they cross counting line)
- Maintain state (direction, entry time, plate data)
- Link detections across frames for ANPR

### Technology: ByteTrack Algorithm

**What it does:** Assigns unique IDs to detected vehicles across frames, maintaining consistency.

**How it works:**

#### Phase 1: High-confidence matches
```
Frame N+1 detected boxes → Match with Frame N tracked IDs
Matching criteria: IoU (Intersection over Union) > threshold
If high-score box + high-score track → MATCH
```

#### Phase 2: Low-confidence rescue
```
Unmatched boxes from previous frame (low confidence)
Try to match with new detections
This recovers tracks that were briefly lost
```

#### Phase 3: ID assignment
```
Remaining unmatched detections → NEW TRACK ID
Unmatched from previous frame → LOST (wait N frames for recovery)
```

**In our code:**
```python
results = self.model.track(
    frame,
    persist=True,  # Keep track IDs between frames
    tracker='bytetrack.yaml',  # Use ByteTrack algorithm
    conf=0.4
)

# Extract track ID
track_id = int(boxes.id[i].cpu().numpy())  # Unique ID for this vehicle
```

**Why ByteTrack?**
- ✅ Handles fast-moving objects better than traditional tracking
- ✅ Robust to occlusion (when vehicles overlap)
- ✅ Low false negatives (doesn't lose vehicles easily)
- ✅ Works in real-time with minimal overhead

**Real-world example:**
```
Frame 1: Car detected → ID=42 assigned
Frame 2: Car moved right → ID=42 (same car, same ID)
Frame 3: Car briefly hidden behind tree → ID=42 (ByteTrack keeps it)
Frame 4: Car reappears → ID=42 (recovery works)
Frame 5: Car exits → ID=42 removed
```

---

## 3. DIRECTIONAL COUNTING SYSTEM

### Algorithm: Position-based Direction Detection

**Core Logic:** Track Y-coordinate (vertical position) of vehicle to determine IN or OUT.

```
    COUNTING LINE (at y = 0.5 * frame_height)
           ↓
    ─────────────────────── (frame middle)
    
    
    ENTRY ZONE (above line)
           ↑
         Car moving down → ENTERING (crosses line going DOWN)
    
    ─────────────────────── COUNTING LINE
           ↓
    EXIT ZONE (below line)
       Car moving up → EXITING (crosses line going UP)
```

**Implementation:**

```python
def _check_crossing(self, track_id, cy, bbox):
    """
    cy = current Y coordinate of vehicle centroid
    """
    track = self.tracks[track_id]
    
    # First occurrence - just save position
    if track.first_y is None:
        track.first_y = cy
        return None
    
    # Vehicle crossed counting line?
    if not track.counted:
        if track.first_y <= line_pos < cy:
            # Was above, now below → ENTERING
            track.direction = "IN"
            track.counted = True
            return "IN"
        elif cy < line_pos <= track.first_y:
            # Was below, now above → EXITING
            track.direction = "OUT"
            track.counted = True
            return "OUT"
    
    return None
```

**Key aspects:**
1. **Line position**: Configurable `--line-pos` (default 0.5 = middle of frame)
2. **Hysteresis**: Only count once per vehicle (flag: `track.counted`)
3. **Centroid tracking**: Use vehicle center, not bounding box edges

**Example scenario:**
```
Time 0: Car at y=200, first_y=200
Time 1: Car at y=400 (line at 360)
→ 200 <= 360 < 400 → ENTERING ✓
```

---

## 4. PINK ZONE CAPTURE

### What is Pink Zone?

A region near the bottom of the frame where we want high-quality captures. Useful for:
- Speed enforcement (bottom of frame where speed is high)
- Toll collection
- Parking violation detection

### Implementation:

```python
pink_zone_top = frame_height - args.pink_zone  # 200px from bottom
pink_zone_bottom = frame_height

# Check if vehicle is in pink zone
y1, y2, x1, x2 = bbox
if y2 >= pink_zone_top:  # Vehicle touches pink zone
    in_pink_zone = True
    
    if not track.captured_in_pink:  # Capture once
        # Extract high-quality crop
        vehicle_crop = frame[y1:y2, x1:x2]
        
        # Submit to ANPR worker (high quality)
        worker.submit(vehicle_crop, track_id)
        
        track.captured_in_pink = True
```

**Visualization:**
```
Normal detection zone
│
├─ Regular quality captures
│
════════════════════════════ PINK ZONE START (200px from bottom)
│
├─ High-priority captures
│  (best for license plate reading)
│
════════════════════════════ PINK ZONE END (bottom of frame)
```

---

## 5. LICENSE PLATE RECOGNITION (ANPR)

### 5.1 Plate Detection: YOLOv8 / YOLOv11

**Why separate model?**
- General YOLO trained on COCO detects license plates poorly
- We use a specialized ANPR model (`anpr_best.pt`) trained specifically on license plate images
- Much smaller region to detect, so dedicated model is 10x more accurate

**Flow:**
```python
anpr_model.predict(
    vehicle_crop,
    conf=0.3  # Lower threshold since it's specialized
)
# Returns: plate bounding box within vehicle
```

---

### 5.2 Plate Text Recognition: EasyOCR

#### What EasyOCR Does:
Optical Character Recognition (OCR) for reading text from images.

**How OCR works:**
1. **Character segmentation**: Divide plate image into individual character regions
2. **Character recognition**: Neural network classifies each region (A-Z, 0-9)
3. **Confidence scoring**: Each character has confidence (0-1)
4. **Text assembly**: Combine characters into complete plate text

**In our code:**
```python
results = self.reader.readtext(
    plate_image,
    detail=1  # Return text + confidence + bbox
)
# Returns: [(text, confidence, bbox), ...]

# Example output:
# [('M', 0.95, [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]),
#  ('H', 0.92, [...]),
#  ('0', 0.88, [...])]
```

---

### 5.3 Preprocessing Pipeline: 8-Strategy Ensemble

**Why preprocessing?**
- Raw plate images often have:
  - Poor lighting
  - Shadows
  - Reflections
  - Worn characters
  - False positives from reflections

OCR struggles with these. We try multiple preprocessing approaches and pick the best result.

#### Strategy 1: Grayscale Conversion
```python
gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
```
- Reduces to 1 channel (easier to process)
- Removes color noise
- Baseline for other strategies

#### Strategy 2: CLAHE (Contrast Limited Adaptive Histogram Equalization)
```python
clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
enhanced = clahe.apply(gray)
```
- **What it does**: Enhances local contrast
- **How**: Divides image into tiles, equalizes histogram per tile
- **Why**: Prevents over-enhancement that washes out details
- **Result**: Better visibility of worn characters

Visual example:
```
Original:    DARK DARK VERY_DARK MEDIUM
CLAHE:       Medium Medium Medium-Light Medium
→ More uniform, easier to read
```

#### Strategy 3: Binary Threshold (Inverse)
```python
_, thresh_binary = cv2.threshold(gray, 64, 255, cv2.THRESH_BINARY_INV)
```
- Convert to pure black (0) and white (255)
- Inverse: Dark text becomes white (easier for OCR)
- Removes complex lighting variations

```
Gray:    50  100  200  150
Binary:  255 255  0    0     (inverted)
Result:  White text on black background
```

#### Strategy 4: Adaptive Thresholding
```python
adaptive = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY, 11, 2
)
```
- Different threshold for different regions
- Good for non-uniform lighting
- Preserves text even under shadows

```
Shadowed area:  threshold=100
Bright area:    threshold=200
→ Text visible in both
```

#### Strategy 5: Otsu's Thresholding
```python
_, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
```
- Automatically finds optimal threshold
- Minimizes within-class variance
- Works well when foreground/background have clear separation

#### Strategy 6: Morphological Operations
```python
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
morph = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)
```
- **MORPH_CLOSE**: Fills small holes in characters
- Useful for: `O` with hole, `8` integrity
- Result: Cleaner character shapes

```
Before:  O→ (O with hole)
After:   O  (O complete)
```

#### Strategy 7: Sharpening Filter
```python
sharpen_kernel = [[-1, -1, -1],
                  [-1,  9, -1],
                  [-1, -1, -1]]
sharpened = cv2.filter2D(gray, -1, sharpen_kernel)
```
- Emphasizes edges
- Makes character borders more distinct
- Helps OCR find character boundaries

```
Blurry:  M
Sharp:   M (clearer edges)
```

#### Strategy 8: Original Color (No preprocessing)
```python
if len(plate_img.shape) == 3:
    color_plate = plate_img
```
- Sometimes raw color image works best
- Preserves information from color channels
- Backup strategy if all preprocessing fails

#### Ensemble Strategy:
```python
preprocessed_images = [
    gray,
    clahe(gray),
    binary_threshold(gray),
    adaptive_threshold(gray),
    otsu_threshold(gray),
    morphological_close(otsu),
    sharpen(gray),
    original_color
]

best_text = None
best_conf = 0.0

for img in preprocessed_images:
    text, conf = ocr(img)
    if conf > best_conf:
        best_conf = conf
        best_text = text
```

---

### 5.4 OCR Correction: Character Mapping

**Problem:** OCR often misreads certain characters:
- `O` (letter O) → mistaken for `0` (zero)
- `I` (letter I) → mistaken for `1` (one)
- etc.

**Solution:** Context-aware correction based on character position.

#### Character Mapping Dictionary:
```python
CHAR_TO_INT = {
    'O': '0',   # O looks like 0
    'Q': '0',
    'I': '1',   # I looks like 1
    'L': '1',
    'Z': '2',   # Z looks like 2
    'J': '3', 
    'A': '4',
    'S': '5',
    'G': '6',   # G looks like 6
    'B': '6', # B sometimes looks like 6
    'T': '7',
    'B': '8'
}
```

#### Indian Plate Pattern (Example): `XX##XX####`
```
Position:  0  1  2  3  4  5  6  7  8  9
Format:    L  L  #  #  L  L  #  #  #  #
Example:   M  H  1  2  A  B  1  2  3  4

Positions 0,1,4,5 should be LETTERS
Positions 2,3,6,7,8,9 should be NUMBERS
```

**Correction logic:**
```python
if region == 'india' and len(text) >= 10:
    for pos in [0, 1, 4, 5]:  # Letter positions
        if text[pos].isdigit():
            # Convert digit to letter
            text[pos] = INT_TO_CHAR.get(text[pos], text[pos])
    
    for pos in [2, 3, 6, 7, 8, 9]:  # Number positions
        if text[pos].isalpha():
            # Convert letter to digit
            text[pos] = CHAR_TO_INT.get(text[pos], text[pos])
```

**Example correction:**
```
OCR read:     MH01AB1234
Expected:     MHXXABXXXX (XX = unknown)

Position 2: '0' but should be '#' → Keep as '0'
Position 3: '1' but should be '#' → Keep as '1'
Result:     MH01AB1234  ✓
```

---

### 5.5 License Plate Validation

**Goal:** Filter out false detections and invalid plates.

#### Pattern Matching:
```python
# India: MM00AB0000 format
INDIA_PATTERN = r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$'

# USA: ABC1234 format
USA_PATTERN = r'^[0-9]{1,4}[A-Z]{3}$'

# EU: AB12XYZ format
EU_PATTERN = r'^[A-Z]{2}[0-9]{2}[A-Z]{3}$'

def validate(text, region):
    for pattern in PLATE_PATTERNS[region]:
        if re.match(pattern, text):
            return True
    return False
```

#### Basic validation:
```python
def basic_validate(text):
    # Must have both letters and numbers
    has_letter = any(c.isalpha() for c in text)
    has_digit = any(c.isdigit() for c in text)
    
    # Length check
    is_valid_length = 4 <= len(text) <= 12
    
    return has_letter and has_digit and is_valid_length
```

---

### 5.6 Best Plate Selection Strategy

**Problem:** We might read the same vehicle's plate multiple times with different confidence levels.

**Solution:** Keep the plate with highest confidence per vehicle.

```python
class EnhancedANPRSystem:
    def __init__(self):
        self.best_plates: Dict[int, Dict] = {}  # track_id → best plate
        self.lock = threading.Lock()
    
    def process(self, image, track_id):
        # Detect multiple plates from this vehicle crop
        plates = self.detect_plates(image)  # Returns top 3 plates
        
        best_result = None
        best_combined_conf = 0.0
        
        # Try each detected plate
        for plate_img, bbox, det_conf in plates:
            text, ocr_conf = self.read_plate_text(plate_img)
            
            # Combined confidence
            combined_conf = det_conf * 0.3 + ocr_conf * 0.7
            
            if combined_conf > best_combined_conf:
                best_combined_conf = combined_conf
                best_result = (text, combined_conf, plate_img, bbox)
        
        # Update only if better than previous
        with self.lock:
            if track_id not in self.best_plates or \
               best_combined_conf > self.best_plates[track_id]['confidence']:
                self.best_plates[track_id] = {
                    'text': best_result[0],
                    'confidence': best_combined_conf,
                    'image': best_result[2],
                    'timestamp': time.time()
                }
        
        return best_result
```

**Confidence weighting:**
- Detection confidence (30%): How sure YOLO is about plate location
- OCR confidence (70%): How sure EasyOCR is about text

---

## 6. BACKGROUND ANPR WORKER (Threading)

### Why Background Processing?

**Problem:** ANPR is slow (~500ms per plate)
- Video at 30 FPS needs only 33ms per frame
- ANPR takes 15x longer than budget
- Running it in main thread → video stutters

**Solution:** Async processing
```python
Main Thread:           Background Worker Thread:
Frame 1 ─→ detect    
Frame 2 ─→ detect    ──→ Frame 1 ANPR (running)
Frame 3 ─→ detect    
Frame 4 ─→ detect    ──→ Done: Call callback with result
...
```

### Implementation:

```python
class BackgroundANPRWorker:
    def __init__(self):
        self.task_queue = Queue(maxsize=200)  # Thread-safe queue
        self.worker_thread = threading.Thread(
            target=self._worker_loop, 
            daemon=True
        )
        self.worker_thread.start()
    
    def submit(self, capture_data):
        """Main thread: Add task to queue"""
        try:
            self.task_queue.put_nowait(capture_data)
        except:
            pass  # Queue full, skip this frame
    
    def _worker_loop(self):
        """Worker thread: Continuously process from queue"""
        while self.running:
            try:
                task = self.task_queue.get(timeout=1)
                result = self._process_task(task)
                self.result_callback(result)  # Notify main thread
            except Empty:
                continue
```

**Key components:**

1. **Thread-safe Queue**
   - Producer (main thread) puts tasks
   - Consumer (worker thread) gets tasks
   - Automatic synchronization, no locks needed

2. **Daemon thread**
   - `daemon=True` means worker thread dies when main program exits
   - Prevents zombie threads

3. **Queue size limit**
   - `maxsize=200` prevents memory explosion
   - If queue fills, skip frame (drop lowest priority)

---

## 7. VISUALIZATION SYSTEM

### Premium Corner Border Drawing

```python
def draw_corner_border(img, top_left, bottom_right, color, thickness, line_length):
    """
    Instead of full rectangle, draw corners only
    
    ┌───────────────────────┐
    │                       │
    │    Vehicle is here    │
    │                       │
    └───────────────────────┘
    """
    x1, y1 = top_left
    x2, y2 = bottom_right
    
    # Top-left corner
    cv2.line(img, (x1, y1), (x1 + line_length, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + line_length), color, thickness)
    
    # Top-right corner
    cv2.line(img, (x2, y1), (x2 - line_length, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + line_length), color, thickness)
    
    # Bottom-left corner
    cv2.line(img, (x1, y2), (x1 + line_length, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - line_length), color, thickness)
    
    # Bottom-right corner
    cv2.line(img, (x2, y2), (x2 - line_length, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - line_length), color, thickness)
```

### Plate Overlay Display

```python
def draw_plate_overlay(img, vehicle_bbox, plate_crop, plate_text, confidence):
    """
    Display plate image above vehicle, with text below
    
         [M][H][1][2][A][B][1][2][3][4]  ← Plate crop
         MH12AB1234 (98%)                ← Text + confidence
         
         ┌────────────────────┐
         │  Vehicle bounding  │
         │  box with corner   │
         │  brackets drawn    │
         └────────────────────┘
    """
    x1, y1, x2, y2 = vehicle_bbox
    plate_h, plate_w = plate_crop.shape[:2]
    
    # Position plate above vehicle
    overlay_y = max(0, y1 - plate_h - 20)
    overlay_x = x1
    
    # Paste plate image
    img[overlay_y:overlay_y+plate_h, overlay_x:overlay_x+plate_w] = plate_crop
    
    # Add text label
    label = f"{plate_text} ({confidence:.0%})"
    cv2.putText(img, label, (overlay_x, overlay_y + plate_h + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
```

---

## 8. SMOOTHING & INTERPOLATION

### Bounding Box Interpolation

**Problem:** Detections are not always 100% reliable. A vehicle might be missed in a frame.

```
Frame 1: Vehicle detected at x=100
Frame 2: Vehicle missed (detector failed)
Frame 3: Vehicle detected at x=150

Without interpolation:  x=100, [missing], x=150
With interpolation:     x=100, x=125, x=150  ← Smooth motion
```

**Linear interpolation:**
```python
class BoundingBoxInterpolator:
    @staticmethod
    def interpolate_missing_boxes(positions, max_gap=3):
        """
        positions: list of (frame_id, bbox) tuples
        max_gap: max missing frames to interpolate across
        """
        result = []
        
        for i in range(len(positions) - 1):
            frame_i, bbox_i = positions[i]
            frame_j, bbox_j = positions[i + 1]
            
            result.append((frame_i, bbox_i))
            
            # Gap between detections
            gap = frame_j - frame_i
            
            if gap > 1 and gap <= max_gap:
                # Linearly interpolate
                for t in range(1, gap):
                    alpha = t / gap  # 0 to 1
                    
                    # Interpolate each coordinate
                    x1 = int(bbox_i[0] + (bbox_j[0] - bbox_i[0]) * alpha)
                    y1 = int(bbox_i[1] + (bbox_j[1] - bbox_i[1]) * alpha)
                    x2 = int(bbox_i[2] + (bbox_j[2] - bbox_i[2]) * alpha)
                    y2 = int(bbox_i[3] + (bbox_j[3] - bbox_i[3]) * alpha)
                    
                    result.append((frame_i + t, (x1, y1, x2, y2)))
        
        return result
```

**Why limit interpolation?**
- Can only interpolate short gaps (missing frames)
- Long gaps likely mean vehicle left/entered, not missing detection
- 3-frame limit: At 30 FPS, 3 frames = 100ms, reasonable missing time

---

## Data Storage

### CSV Format (Plate Detections)
```csv
Event_ID, Track_ID, Frame_Number, Timestamp, Plate_Text, Confidence, Bbox, Direction, Snapshot_File, Plate_File
1, 42, 150, 2026-03-06 10:30:15, MH12AB1234, 0.96, [100,100,200,200], IN, ./snapshots/event_1.jpg, ./plates/plate_1.jpg
2, 43, 200, 2026-03-06 10:30:20, KA01XY5678, 0.92, [150,120,250,210], OUT, ./snapshots/event_2.jpg, ./plates/plate_2.jpg
```

### JSON Report Structure
```json
{
  "session_start": "2026-03-06T10:30:00",
  "session_end": "2026-03-06T11:30:00",
  "total_vehicles": 245,
  "vehicles_entered": 120,
  "vehicles_exited": 125,
  "hourly_summary": {
    "10:00-11:00": {
      "vehicles": 245,
      "unique_plates": 198,
      "avg_plate_confidence": 0.94
    }
  }
}
```

---

---

# Parking System

## Architecture Overview

```
Video Input
    ↓
Frame Capture
    ↓
Vehicle Detection (YOLOv8n)
    ↓
Multi-Object Tracking (ByteTrack)
    ↓
Occupancy Analysis
    ↓
Duration Tracking
    ↓
Event Logging & GUI Rendering
```

---

## 1. SLOT DEFINITION SYSTEM

### Interactive Slot Editor

**Purpose:** Define parking slot boundaries using mouse clicks

```python
class SlotEditor:
    """
    Interactive tool to draw parking slots
    
    LEFT CLICK: Add corner point (4 points = 1 slot)
    RIGHT CLICK: Undo last point
    S: Save configuration
    """
    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_points.append((x, y))
            
            if len(self.current_points) == 4:
                # Quadrilateral polygon complete
                slot = {
                    'id': f'SLOT_01',
                    'points': self.current_points.copy(),
                    'type': 'regular'
                }
                self.slots.append(slot)
```

**Geometric representation:**
```
Slot polygon (4 corners):

    (x1, y1) ──────── (x2, y1)
       │                │
       │   PARKING     │
       │     SLOT      │
       │                │
    (x1, y2) ──────── (x2, y2)

JSON storage:
{
  "id": "SLOT_01",
  "points": [[100, 50], [250, 50], [250, 200], [100, 200]],
  "type": "regular"
}
```

### Configuration Persistence

```python
# Save to JSON
config = {
    'version': '1.0',
    'created': '2026-03-06T10:30:00',
    'slots': [...all slot data...]
}

with open('config/slots_config.json', 'w') as f:
    json.dump(config, f, indent=2)

# Load from JSON
with open('config/slots_config.json', 'r') as f:
    config = json.load(f)

for slot_data in config['slots']:
    slot = ParkingSlot.from_dict(slot_data)
    self.slots[slot.id] = slot
```

---

## 2. VEHICLE DETECTION FOR PARKING

Same as vehicle tracking system (YOLOv8n or YOLOv11), but:
- **Simpler**: Only need bounding boxes + tracking IDs
- **No ANPR needed**: Don't need to read plates
- **Faster**: Can skip license plate processing

```python
class VehicleDetector:
    VEHICLE_CLASSES = {
        2: 'car',
        3: 'motorcycle',
        5: 'bus',
        7: 'truck'
    }
    
    def detect(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            tracker='bytetrack.yaml',
            classes=list(self.VEHICLE_CLASSES.keys()),
            conf=0.4
        )
        
        # Extract: bbox, confidence, class, track_id
        return detections
```

---

## 3. OCCUPANCY DETECTION: IoU-based Approach

### Core Algorithm: Intersection over Union (IoU)

**What it does:** Measures overlap between vehicle bounding box and parking slot polygon.

**Formula:**
```
IoU = Area(Intersection) / Area(Union)

Where:
- Intersection: Overlapping area between vehicle box and slot
- Union: Combined area of vehicle box + slot (minus intersection)

Result: 0 to 1 (0 = no overlap, 1 = perfect overlap)
```

**Visualization:**
```
Vehicle bbox:        Slot polygon:        Overlap:
┌────────┐           ┌──────┐             ┌──┐
│Vehicle │           │Slot  │    IoU =   Overlap Area
│        │    +      │      │      ────────────────
└────────┘           └──────┘             Union Area

IoU = 0.6 means 60% of the slot is covered by vehicle
      (threshold usually 0.3, so this triggers occupancy)
```

**Implementation:**
```python
class OccupancyTracker:
    def __init__(self, iou_threshold=0.3):
        self.iou_threshold = iou_threshold
    
    def _calculate_occupancy(self, detections):
        """Check which slots are occupied by detected vehicles"""
        current_occupancy = {}
        
        for slot_id, slot in self.slots.items():
            is_occupied = False
            vehicle_id = None
            
            for detection in detections:
                # Calculate IoU between vehicle bbox and slot polygon
                intersection = self._get_intersection(
                    detection.bbox,
                    slot.polygon_points
                )
                union = self._get_union(
                    detection.bbox,
                    slot.polygon_points
                )
                
                iou = intersection / union if union > 0 else 0
                
                if iou > self.iou_threshold:
                    is_occupied = True
                    vehicle_id = detection.track_id
                    break  # Only one vehicle per slot
            
            current_occupancy[slot_id] = {
                'occupied': is_occupied,
                'vehicle_id': vehicle_id
            }
        
        return current_occupancy
```

**Why IoU instead of just centroid?**

```
Scenario: Vehicle in adjacent slot

Centroid method:           IoU method:
┌─────────┐               ┌─────────┐
│ Slot A  │•(centroid)    │ Slot A  │  
└─────────┘               └─────────┘
  ┌─────────┐               ┌─────────┐
  │Vehicle  │          Yes, overlaps│Vehicle  │  
  └─────────┘               └─────────┘

If centroid in Slot B → FALSE POSITIVE
With IoU → IoU(Slot B, Vehicle) ≈ 0.8 > threshold ✓
         → IoU(Slot A, Vehicle) ≈ 0.1 < threshold ✗
```

IoU is **more accurate** because it considers the entire area, not just a point.

---

## 4. TEMPORAL SMOOTHING: Debouncing

### Problem: Flickering

```
Frame 1: Empty
Frame 2: Occupied ← Noise spike (bird flies over?)
Frame 3: Empty
Frame 4: Occupied ← Actual vehicle
Frame 5: Occupied
Frame 6: Occupied

Without smoothing: 
  Log events: Enter, Exit, Enter, Enter, Enter (false events)

With smoothing:
  Wait for 3 consecutive occupied frames before logging enter
  Wait for 5 consecutive empty frames before logging exit
  Log events: Enter (only once, at frame 4)
```

### Implementation:

```python
@dataclass
class SlotState:
    slot_id: str
    occupied: bool = False
    consecutive_frames: int = 0  # Counter

class OccupancyTracker:
    def __init__(self, min_frames_occupied=3, min_frames_empty=5):
        self.min_frames_occupied = min_frames_occupied
        self.min_frames_empty = min_frames_empty
    
    def update(self, detections):
        """Update occupancy with temporal smoothing"""
        current_occupancy = self._calculate_occupancy(detections)
        updates = {}
        
        for slot_id, state in self.slot_states.items():
            is_occupied_now = current_occupancy[slot_id]['occupied']
            previous_occupied = state.occupied
            changed = False
            
            if is_occupied_now:
                if not state.occupied:
                    # Potentially occupied, count frames
                    state.consecutive_frames += 1
                    if state.consecutive_frames >= self.min_frames_occupied:
                        state.occupied = True  # Confirm entry
                        changed = True
                        state.consecutive_frames = 0  # Reset counter
                else:
                    # Already occupied, keep it
                    state.consecutive_frames = self.min_frames_occupied
            else:
                if state.occupied:
                    # Potentially empty, count frames
                    state.consecutive_frames -= 1
                    if state.consecutive_frames <= -self.min_frames_empty:
                        state.occupied = False  # Confirm exit
                        changed = True
                        state.consecutive_frames = 0
                else:
                    # Already empty
                    state.consecutive_frames = 0
            
            if changed:
                updates[slot_id] = {'changed': True, 'occupied': state.occupied}
        
        return updates
```

**State machine diagram:**
```
EMPTY (counter=0)
  ↑         ↓
  ├─ car detected → counter=1
  └─ counter=1,2 still detected → counter=2,3
  └─ counter reaches 3 → OCCUPIED

OCCUPIED (counter=3)
  ↑         ↓
  ├─ no car → counter=2,1
  └─ counter=2,1,0,-1 still empty → counter decrements
  └─ counter reaches -5 → EMPTY
```

**Asymmetric thresholds:**
- `min_frames_occupied=3` (fast entry detection)
- `min_frames_empty=5` (slower exit detection)

Why different?
- **Entry**: Want responsive entry detection (sensitive to early arrival)
- **Exit**: Want robust exit detection (some noise expected as car leaves)

---

## 5. DURATION TRACKING

### Data Structure: Parking Session

```python
@dataclass
class ParkingSession:
    slot_id: str
    vehicle_id: int
    entry_time: float  # Unix timestamp
    entry_datetime: str  # Formatted: "2026-03-06 10:30:15"
    exit_time: Optional[float] = None
    exit_datetime: Optional[str] = None
    duration_seconds: float = 0
```

### Tracking Logic

```python
class DurationTracker:
    def __init__(self):
        # Active sessions: slot_id → ParkingSession
        self.active_sessions: Dict[str, ParkingSession] = {}
        self.completed_sessions: list = []
    
    def vehicle_entered(self, slot_id, vehicle_id, timestamp=None):
        """Called when occupancy_tracker detects entry"""
        if timestamp is None:
            timestamp = time.time()
        
        session = ParkingSession(
            slot_id=slot_id,
            vehicle_id=vehicle_id,
            entry_time=timestamp,
            entry_datetime=datetime.fromtimestamp(timestamp)
                          .strftime('%Y-%m-%d %H:%M:%S')
        )
        
        self.active_sessions[slot_id] = session
        print(f"Vehicle entered {slot_id}")
    
    def vehicle_exited(self, slot_id, timestamp=None):
        """Called when occupancy_tracker detects exit"""
        if timestamp is None:
            timestamp = time.time()
        
        session = self.active_sessions.pop(slot_id, None)
        if session is None:
            return None  # No entry recorded
        
        # Calculate duration
        session.exit_time = timestamp
        session.exit_datetime = datetime.fromtimestamp(timestamp)\
                               .strftime('%Y-%m-%d %H:%M:%S')
        session.duration_seconds = timestamp - session.entry_time
        
        # Move to completed
        self.completed_sessions.append(session)
        
        return {
            'slot_id': session.slot_id,
            'vehicle_id': session.vehicle_id,
            'entry_time': session.entry_datetime,
            'exit_time': session.exit_datetime,
            'duration_seconds': session.duration_seconds
        }
    
    def get_current_durations(self):
        """Get active parking duration for display timer"""
        current_time = time.time()
        return {
            slot_id: current_time - session.entry_time
            for slot_id, session in self.active_sessions.items()
        }
```

### Timeline Example

```
Time: 10:30:00  Vehicle enters SLOT_05
      ↓
      active_sessions['SLOT_05'] = ParkingSession(
          entry_time=1678025400,
          entry_datetime='2026-03-06 10:30:00'
      )

Time: 10:30:15  (real-time)
      ↓
      get_current_durations()
      → {'SLOT_05': 15 seconds}

Time: 10:45:30  Vehicle exits SLOT_05
      ↓
      vehicle_exited('SLOT_05')
      ↓
      duration = 10:45:30 - 10:30:00 = 15.5 minutes
      ↓
      Log event to CSV
```

---

## 6. EVENT LOGGING: CSV Format

### CSV Structure

```csv
Event_ID,Slot_ID,Vehicle_ID,Entry_Time,Exit_Time,Duration_Seconds,Duration_Formatted
1,SLOT_01,42,2026-03-06 10:30:15,2026-03-06 10:45:30,915,15:15
2,SLOT_03,43,2026-03-06 10:31:00,2026-03-06 11:15:45,2745,45:45
```

### Thread-safe Logging

```python
class ParkingLogger:
    def __init__(self, log_dir):
        self.log_file = Path(log_dir) / f'parking_log_{timestamp}.csv'
        self.lock = threading.Lock()
        self.event_count = 0
        self._init_csv()
    
    def _init_csv(self):
        """Create CSV with headers"""
        with open(self.log_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Event_ID',
                'Slot_ID',
                'Vehicle_ID',
                'Entry_Time',
                'Exit_Time',
                'Duration_Seconds',
                'Duration_Formatted'
            ])
    
    def log_parking_event(self, event: Dict):
        """Thread-safe event logging"""
        with self.lock:  # Ensure only one thread writes at a time
            self.event_count += 1
            
            duration = event.get('duration_seconds', 0)
            duration_formatted = self._format_duration(duration)
            
            with open(self.log_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    self.event_count,
                    event.get('slot_id'),
                    event.get('vehicle_id'),
                    event.get('entry_time'),
                    event.get('exit_time'),
                    f"{duration:.1f}",
                    duration_formatted
                ])
    
    @staticmethod
    def _format_duration(seconds):
        """Convert seconds to HH:MM:SS"""
        minutes, secs = divmod(int(seconds), 60)
        hours, mins = divmod(minutes, 60)
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
```

**Thread safety explanation:**
- Multiple threads might try to log simultaneously
- Mutex lock ensures only one thread writes at a time
- File corruption prevented

---

## 7. GUI RENDERING: Real-time Dashboard

### Visualization Components

```python
class GUIRenderer:
    COLORS = {
        'available': (0, 255, 0),      # Green
        'occupied': (0, 0, 255),       # Red
        'text_white': (255, 255, 255),
        'dashboard_bg': (40, 40, 40),
    }
    
    def render(self, frame, slot_states, durations, detections, stats):
        """Render complete overlay"""
        annotated = frame.copy()
        
        # 1. Draw parking slots with color coding
        annotated = self._draw_slots(annotated, slot_states, durations)
        
        # 2. Draw vehicle bounding boxes
        annotated = self._draw_detections(annotated, detections)
        
        # 3. Draw statistics dashboard
        annotated = self._draw_dashboard(annotated, stats)
        
        # 4. Draw timestamp
        annotated = self._draw_timestamp(annotated)
        
        return annotated
```

### Slot Drawing with Alpha Blending

```python
def _draw_slots(self, frame, slot_states, durations):
    """
    Draw semi-transparent colored polygons for slots
    Green (available) or Red (occupied)
    """
    overlay = frame.copy()
    
    for slot_id, slot in self.slots.items():
        state = slot_states.get(slot_id, {})
        is_occupied = state.get('occupied', False)
        
        # Choose color
        color = self.COLORS['occupied'] if is_occupied else self.COLORS['available']
        
        # Draw filled polygon (semi-transparent via blending)
        cv2.fillPoly(overlay, [slot.points], color)
        
        # Draw border (fully opaque)
        cv2.polylines(frame, [slot.points], True, color, thickness=2)
        
        # Draw slot ID label
        cx, cy = slot.centroid
        cv2.putText(frame, slot_id, (cx - 30, cy - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLORS['text_white'], 2)
        
        # Draw duration timer if occupied
        if is_occupied and slot_id in durations:
            duration = durations[slot_id]
            duration_text = self._format_duration(duration)
            cv2.putText(frame, duration_text, (cx - 25, cy + 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLORS['accent'], 2)
    
    # Blend overlay with original (30% overlay, 70% original)
    frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
    
    return frame
```

**Alpha blending:**
```python
cv2.addWeighted(overlay, 0.3, original, 0.7, 0)
              ↓ ↓       ↓  ↓       ↓
          Result = 0.3 * overlay + 0.7 * original

Visual effect: Semi-transparent overlay allows seeing details beneath
```

### Dashboard Statistics

```python
def _draw_dashboard(self, frame, stats):
    """
    Draw info box with statistics
    
    ┌─────────────────────────┐
    │ PARKING DASHBOARD       │
    │ Occupied: 5/20 slots    │
    │ Available: 15/20 slots  │
    │ FPS: 28.5               │
    │ Frame: 1025             │
    └─────────────────────────┘
    """
    x, y = 10, 30
    line_height = 30
    
    # Semi-transparent background
    cv2.rectangle(frame, (x, y - 5), (x + 250, y + 150),
                  self.COLORS['dashboard_bg'], -1)
    
    # Dashboard text
    texts = [
        "=== PARKING DASHBOARD ===",
        f"Occupied: {stats['occupied']}/{stats['total_slots']}",
        f"Available: {stats['total_slots'] - stats['occupied']}/{stats['total_slots']}",
        f"FPS: {stats['fps']:.1f}",
        f"Frame: {stats['frame']}"
    ]
    
    for i, text in enumerate(texts):
        cv2.putText(frame, text, (x + 10, y + i * line_height),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLORS['text_white'], 1)
    
    return frame
```

---

## 8. MAIN SYSTEM CONTROLLER

### Orchestration Flow

```python
class ParkingSystem:
    def __init__(self, args):
        # Load components
        self.slot_manager = SlotManager(args.config)
        self.detector = VehicleDetector(args.model)
        self.occupancy_tracker = OccupancyTracker(args.iou_threshold)
        self.duration_tracker = DurationTracker()
        self.logger = ParkingLogger(args.log_dir)
        self.gui = GUIRenderer(self.slot_manager.slots)
    
    def process_frame(self, frame):
        """Pipeline for each frame"""
        
        # Step 1: Detect vehicles
        detections = self.detector.detect(frame)
        
        # Step 2: Update occupancy (IoU + temporal smoothing)
        occupancy_updates = self.occupancy_tracker.update(detections)
        
        # Step 3: Track durations and log events
        for slot_id, status in occupancy_updates.items():
            if status['changed']:
                if status['occupied']:
                    # Entry detected
                    self.duration_tracker.vehicle_entered(slot_id)
                else:
                    # Exit detected
                    duration_info = self.duration_tracker.vehicle_exited(slot_id)
                    if duration_info:
                        self.logger.log_parking_event(duration_info)
        
        # Step 4: Get current state
        slot_states = self.occupancy_tracker.get_slot_states()
        durations = self.duration_tracker.get_current_durations()
        
        # Step 5: Calculate FPS
        self.fps = ... # Running average
        
        # Step 6: Render visualization
        stats = {
            'total_slots': len(self.slot_manager.slots),
            'occupied': sum(1 for s in slot_states.values() if s['occupied']),
            'fps': self.fps
        }
        
        annotated = self.gui.render(frame, slot_states, durations, 
                                    detections, stats)
        
        return annotated
```

---

## Summary: Processing Pipeline

```
INPUT FRAME (640x480)
        ↓
[YOLOv8n Detection] ← Neural Network (20ms)
        ↓
[Bounding Box Extraction]
        ↓
[ByteTrack] ← Assign/maintain track IDs (5ms)
        ↓
[IoU Calculation] ← For each slot (15ms)
        ↓
[Temporal Smoothing] ← Debouncing (1ms)
        ↓
[Occupancy State Update] ← Detect entry/exit (5ms)
        ↓
[Duration Tracking] ← Update active sessions (2ms)
        ↓
[Event Logging] ← Thread-safe CSV write (10ms)
        ↓
[GUI Rendering] ← Draw overlays (30ms)
        ↓
OUTPUT FRAME WITH ANNOTATIONS (640x480)

Total per frame: ~90ms (11 FPS) single-threaded
With optimization: ~33ms (30 FPS)
```

---

# Core Technologies (Detailed)

## Deep Learning Frameworks

### PyTorch
- **Role**: Neural network computation engine
- **Why chosen**: Industry standard, excellent GPU support, large community
- **Key features used**:
  - `torch.cuda`: GPU acceleration
  - `model.half()`: FP16 precision for speed
  - Pre-trained model loading
  - Inference optimization

### Ultralytics YOLO
- **Role**: Object detection wrapper/API
- **Provides**:
  - Pre-trained YOLOv8, YOLOv11 models
  - Tracking integration (ByteTrack)
  - Model fusing and optimization
  - Simple Python API

```python
from ultralytics import YOLO

model = YOLO('yolo11m.pt')
results = model.predict(image, conf=0.4)
```

---

## OCR Technology

### EasyOCR
- **Role**: License plate character recognition
- **Architecture**: 
  - Detector: Locates characters using deep learning
  - Recognizer: Classifies each character
  - Post-processing: Confidence scoring
- **Why chosen**: 
  - Multi-language support
  - High accuracy for Latin characters
  - Easy to integrate

**Alternative technologies not used**:
- Tesseract: Older, lower accuracy, less preprocessing options
- PaddleOCR: Good but requires more setup
- AWS Rekognition: Cloud-based, latency issues for real-time

---

## Image Processing

### OpenCV (cv2)
- **Core library for vision tasks**

| Function | Purpose |
|----------|---------|
| `cv2.VideoCapture()` | Read video frames |
| `cv2.cvtColor()` | Color space conversion (BGR→Gray) |
| `cv2.threshold()` | Binary thresholding |
| `cv2.adaptiveThreshold()` | Adaptive thresholding |
| `cv2.createCLAHE()` | Contrast enhancement |
| `cv2.morphologyEx()` | Morphological operations |
| `cv2.filter2D()` | Custom filtering (sharpening) |
| `cv2.pointPolygonTest()` | Point-in-polygon test |
| `cv2.polylines()` | Draw polygon |
| `cv2.putText()` | Draw text |
| `cv2.circle()` | Draw circle |
| `cv2.addWeighted()` | Alpha blending |
| `cv2.VideoWriter()` | Write video output |

---

## Data Structures & Processing

### Python Threading
- **Purpose**: Parallel processing without blocking main thread
- **Used for**: ANPR processing in background
- **Key components**:
  - `threading.Thread`: Create worker thread
  - `queue.Queue`: Thread-safe communication
  - `threading.Lock`: Mutual exclusion for shared resources

### NumPy
- **Array operations**: Fast numerical computation
- **Used for**:
  - Bounding box arithmetic
  - Centroid calculation
  - Polygon operations
  - Image manipulation

### Dataclasses
- **Purpose**: Structured data with type hints
- **Benefits**: 
  - Automatic `__init__`, `__repr__`
  - Type safety
  - Cleaner code

```python
@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]
    confidence: float
    class_id: int
    track_id: int = None
```

---

# Algorithms in Detail

## 1. IoU (Intersection over Union)

**Mathematical definition:**
```
IoU = Area(A ∩ B) / Area(A ∪ B)

Where:
A ∩ B = intersection area (what overlaps)
A ∪ B = union area (total area covered)
```

**Calculation steps:**
```python
def calculate_iou(box1, polygon):
    # box1: (x1, y1, x2, y2) - vehicle bounding box
    # polygon: array of points - parking slot
    
    # Step 1: Find intersection area
    # Create mask of vehicle
    vehicle_mask = create_bbox_mask(box1)
    
    # Create mask of polygon
    polygon_mask = create_polygon_mask(polygon)
    
    # AND operation gives intersection
    intersection_mask = vehicle_mask & polygon_mask
    intersection_area = count_pixels(intersection_mask)
    
    # Step 2: Find union area
    # OR operation gives union
    union_mask = vehicle_mask | polygon_mask
    union_area = count_pixels(union_mask)
    
    # Step 3: Calculate ratio
    iou = intersection_area / union_area
    return iou
```

**Why IoU?**
- Translation invariant: Moving vehicle doesn't change computation
- Scale-aware: Larger overlaps properly weighted
- Intuitive: 0.5 means 50% overlap
- Standard in CV: Works across different detection methods

---

## 2. ByteTrack Algorithm

**Key insight**: Use both high and low confidence detections

```
HIGH CONFIDENCE PHASE:
┌──────┬──────┬──────┐
│ Box1 │ Box2 │ Box3 │  All high-score detections
└──────┴──────┴──────┘
  ↓      ↓      ↓
┌──────┬──────┬──────┐
│ ID1  │ ID2  │ ID3  │  Previous tracks
└──────┴──────┴──────┘

Match by IoU
  Box1-ID1: IoU=0.8 ✓
  Box2-ID2: IoU=0.75 ✓
  Box3-ID3: IoU=0.7 ✓

LOW CONFIDENCE PHASE:
┌──────┬──────┐
│ Box4 │ Box5 │  Low-score detections (not matched above)
└──────┴──────┘
  ↓      ↓
[ Check if prev frame had IDs that are now low-score ]

Box4 matches previous ID4 → RECOVERED
```

**State transitions:**
```
NEW TRACK
    ↓
ACTIVE    ← Being detected consistently
    ↓ ↓
LOST      ← Not detected but trying to recover
    ↓
DEAD      ← No recovery for N frames
```

---

## 3. Temporal Smoothing (State Machine)

```
     │ No car detected
     ↓
    EMPTY ────────────────┐
     ↑ ▲                  │
     │ │                  │ Car appears
     │ counter reset     │
     │                  ↓
     │              DETECTING_ENTRY
     │              (counter: 0→min_frames_occupied)
     │                  ↓
     │            counter >= 3
     │                  │
     │                  ↓
     └─└── OCCUPIED ←───┘
           ▲ │
           │ │ Car disappears
           │ │
           │ DETECTING_EXIT
           │ (counter: 3 → -min_frames_empty)
           │
           └─ counter <= -5
```

---

## 4. CLAHE Enhancement

**Contrast Limited Adaptive Histogram Equalization**

```python
# Step 1: Divide image into tiles (8x8 grid)
# Step 2: For each tile, compute histogram
# Step 3: Limit histogram growth (clipLimit=2.5)
# Step 4: Interpolate between tile boundaries

Before CLAHE:
[VERY DARK] [DARK] [LIGHT] [BRIGHT]
Histogram heavily skewed

After CLAHE:
[MEDIUM] [MEDIUM-LOW] [MEDIUM-HIGH] [MEDIUM]
More uniform distribution across all ranges
```

**Why it helps OCR:**
- Worn plate numbers have worn appearance (dark patches)
- CLAHE makes all characters equally visible
- No one character overshadows others

---

# Tactics & Strategies

## 1. Model Selection Strategy

| Use Case | Model | Reason |
|----------|-------|--------|
| Real-time webcam | yolo11n (nano) | Speed: 5ms/frame |
| Video file | yolo11m (medium) | Balance: 10ms, good accuracy |
| High-accuracy analysis | yolo11l (large) | Accuracy: 20ms acceptable |
| Parking lot (simpler) | yolo8n (nano) | Parking is simpler task |

---

## 2. Confidence Thresholding

```python
# Detection confidence: 0.4 (default)
# Allows more detections, may have false positives
# Temporal smoothing + tracking filters noise

# Plate confidence: 0.3 (lower)
# Specialized ANPR model, lower threshold works

# OCR confidence: 0.8 (high)
# Only accept highly confident text
```

---

## 3. Error Recovery Tactics

### For Vehicle Tracking

```python
# Tactic 1: Frame interpolation
# If vehicle missed 1-3 frames, interpolate position
# Reconstructs smooth trajectory

# Tactic 2: ByteTrack recovery
# Keep track ID alive for N frames without detection
# Re-assign ID if vehicle reappears nearby

# Tactic 3: Best plate selection
# Multiple ANPR attempts per vehicle
# Keep plate with highest combined confidence
```

### For Parking

```python
# Tactic 1: Temporal smoothing
# Require 3 frames for entry, 5 for exit
# Prevents chair/shadow false positives

# Tactic 2: IoU threshold
# 0.3 minimum overlap
# Vehicle must clearly be in slot
```

---

## 4. Performance Optimization

### Batch Processing
```python
# Instead of:
for frame in video:
    detect(frame)  # Serial

# Use:
frames_batch = [frame1, frame2, frame3, frame4]
results_batch = model(frames_batch)  # Parallel GPU
```

### Model Optimization
```python
# FP16 precision: 2x speed, minimal accuracy loss
model.half()

# Autoshape: Resize input automatically
model.autoshape()

# Model fusing: Merge conv+BN layers
model.fuse()
```

### Async ANPR
```python
# Main thread: 30 FPS video
# Worker thread: Process ANPR async
# Non-blocking for main pipeline
```

---

## 5. Data Validation Strategy

### Plate Format Validation
```python
# Check format matches region rules
# Contains both letters and numbers
# Length within reasonable bounds (4-12 chars)

# Three-level validation:
# Level 1: Basic (has letters + numbers)
# Level 2: Format (matches region pattern)
# Level 3: Context (consistency with previous frames)
```

---

## 6. Robustness Tactics

### Multi-strategy Preprocessing
- Problem: One method fails on difficult images
- Solution: Try 8 methods, use best result
- Cost: 8x slower, but OCR is already slow
- Benefit: Catches cases others miss

### Ensemble Confidence
```python
# Detection confidence (30%)
# OCR confidence (70%)
# Combined score more reliable than either alone
```

### Bidirectional Checking
```python
# Entry: crossing line downward
# Exit: crossing line upward
# Prevents miscount from jitter
```

---

## 7. Storage & Logging Strategy

### CSV for Events
- Simple, human-readable
- Easy to import into Excel/SQL
- Streaming write (append mode)
- Thread-safe with locks

### JSON for Configuration
- Structured, type-safe
- Version control friendly
- Easy to serialize/deserialize

### In-memory best_plates
- Fast lookup (dictionary)
- Thread-safe (Lock protected)
- Persistent per session

---

# Data Flow Architecture

## Vehicle Tracking System

```
INPUT
  ↓
[Frame 0-N] (30 FPS video)
  ↓
┌─────────────────────────────────┐
│ MAIN DETECTION PIPELINE         │
│ - YOLOv11 detection (conf=0.4)  │
│ - ByteTrack ID assignment       │
│ - Directional crossing          │
│ ~33ms per frame                 │
└─────────────────────────────────┘
  ↓
  ├─→ BACKGROUND WORKER (ASYNC)
  │   - ANPR detection
  │   - Plate crop extraction
  │   - EasyOCR reading (8 strategies)
  │   - Character correction
  │   - Plate validation
  │   - CSV/JSON logging
  │   - Snapshot saving
  │   (500ms per vehicle, non-blocking)
  │
  └─→ VISUALIZATION
      - Corner bracket drawing
      - Plate overlay display
      - Count line graphics
      - Pink zone highlight
      - Dashboard info
      - FPS counter
      - Output video writing

OUTPUT
  ├─ output.mp4 (annotated video)
  ├─ vehicle_data/
  │  ├─ snapshots/ (high-quality crops)
  │  ├─ plates/ (isolated plate images)
  │  ├─ plate_detections.csv
  │  └─ results.json
  └─ Console logging
```

## Parking System

```
INPUT
  ↓
[Video Frame] (any FPS)
  ↓
┌──────────────────────────────────────┐
│ DETECTION PIPELINE                   │
│ - YOLOv8n detection (conf=0.4)       │
│ - ByteTrack ID assignment            │
│ - Vehicle class filtering            │
│ ~20ms per frame                      │
└──────────────────────────────────────┘
  ↓
┌──────────────────────────────────────┐
│ OCCUPANCY ANALYSIS                   │
│ - IoU calculation per slot           │
│ - Temporal smoothing (debouncing)    │
│ - Entry/exit detection               │
│ ~30ms per frame                      │
└──────────────────────────────────────┘
  ↓
┌──────────────────────────────────────┐
│ DURATION TRACKING                    │
│ - Session creation on entry          │
│ - Session completion on exit         │
│ - Duration calculation               │
│ ~5ms per frame                       │
└──────────────────────────────────────┘
  ↓
  ├─→ EVENT LOGGING (thread-safe)
  │   - CSV append for each event
  │   - Event counting
  │   - Summary generation
  │
  └─→ VISUALIZATION & OUTPUT
      - Slot color coding (avail/occupied)
      - Duration timer display
      - Vehicle detection boxes
      - Dashboard statistics
      - Timestamp overlay
      - Video writer

OUTPUT
  ├─ parking_output.mp4 (annotated video)
  ├─ logs/
  │  ├─ parking_log_[timestamp].csv
  │  └─ parking_summary.json
  └─ Live display window
```

---

## Summary Table: Technology Stack

| Layer | Vehicle Tracking | Parking System |
|-------|-----------------|-----------------|
| **Detection** | YOLOv11 | YOLOv8n |
| **Tracking** | ByteTrack | ByteTrack |
| **OCR** | EasyOCR | None |
| **Image Proc** | OpenCV | OpenCV |
| **Neural Net** | PyTorch | PyTorch |
| **Threading** | queue.Queue | threading.Lock |
| **Storage** | CSV/JSON | CSV/JSON |
| **Specialization** | Plate reading | Slot occupancy |
| **Complexity** | High | Medium |
| **Speed** | 30 FPS (with GPU) | 20+ FPS |

---

This comprehensive guide covers the entire technology stack, algorithms, and tactical approaches used in both systems. Each technology choice was made to optimize for real-time performance, accuracy, and robustness.

