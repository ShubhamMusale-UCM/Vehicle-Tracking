"""Fixed Dashboard Engine - models load inside threads."""
import cv2, numpy as np, threading, time, queue, sys, json, requests, base64, os
from pathlib import Path
from datetime import datetime
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional, Dict

try:
    import torch
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    HALF   = torch.cuda.is_available()
except: DEVICE, HALF = 'cpu', False

try:
    from ultralytics import YOLO; YOLO_OK = True
except: YOLO_OK = False

try:
    import easyocr; OCR_OK = True
except: OCR_OK = False

sys.path.insert(0, str(Path(__file__).parent / "PARKING"))
try:
    from modules.slot_manager import SlotManager
    from modules.vehicle_detector import VehicleDetector
    from modules.occupancy_tracker import OccupancyTracker
    from modules.duration_tracker import DurationTracker
    PARK_OK = True
except: PARK_OK = False

VCLS = {2:'Car', 3:'Motorcycle', 5:'Bus', 7:'Truck'}

def _placeholder(msg, w=640, h=360):
    f = np.zeros((h,w,3), np.uint8); f[:] = (12,18,30)
    cv2.putText(f, msg, (20, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (6,182,212), 1)
    _, b = cv2.imencode('.jpg', f); return b.tobytes()

# ── OCR Manager (handles both local EasyOCR and Groq API) ────────────────────
class OCRManager:
    def __init__(self, method: str = "local", api_key: str = ""):
        self.method = method  # "local" or "groq"
        self.api_key = api_key or os.getenv('GROQ_API_KEY', '')
        if self.method == "groq" and not self.api_key:
            raise ValueError("GROQ_API_KEY environment variable not set")
        self.reader = None
        self._lock = threading.Lock()
        
        if self.method == "local" and OCR_OK:
            print(f"[OCR] Initializing EasyOCR (local)...")
            try:
                gpu_available = DEVICE == 'cuda'
                self.reader = easyocr.Reader(['en'], gpu=gpu_available, verbose=False)
                print(f"[OCR] EasyOCR ready (GPU: {gpu_available})")
            except Exception as e:
                print(f"[OCR] EasyOCR init failed: {e}. Falling back to Groq API.")
                self.method = "groq"
        elif self.method == "local" and not OCR_OK:
            print(f"[OCR] EasyOCR not available. Using Groq API.")
            self.method = "groq"
        else:
            print(f"[OCR] Using Groq API method")
    
    def recognize_plate(self, image: np.ndarray) -> Optional[str]:
        """Recognize license plate from image. Returns plate text or None."""
        if self.method == "local":
            return self._recognize_local(image)
        else:
            return self._recognize_groq(image)
    
    def _recognize_local(self, image: np.ndarray) -> Optional[str]:
        """Use local EasyOCR for plate recognition."""
        try:
            if self.reader is None:
                return None
            
            with self._lock:
                results = self.reader.readtext(image, detail=0)
            
            if results:
                # Combine all detected text and clean
                text = ' '.join(results)
                clean = ''.join(c for c in text.upper() if c.isalnum())
                if len(clean) >= 4:
                    return clean
            return None
        except Exception as e:
            print(f"[OCR] Local recognition error: {e}")
            return None
    
    def _recognize_groq(self, image: np.ndarray) -> Optional[str]:
        """Use Groq API for plate recognition."""
        try:
            ok, encoded_img = cv2.imencode('.jpg', image)
            if not ok:
                return None
            
            base64_image = base64.b64encode(encoded_img).decode('utf-8')
            
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            
            payload = {
                "model": "meta-llama/llama-4-scout-17b-16e-instruct",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Extract license plate text from image. Output ONLY alphanumeric characters, no spaces or special chars."},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                        ]
                    }
                ],
                "temperature": 0.1,
                "max_completion_tokens": 50,
            }
            
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=10
            )
            
            if resp.status_code == 200:
                data = resp.json()
                text = data['choices'][0]['message']['content']
                clean = ''.join(c for c in text.upper() if c.isalnum())
                if len(clean) >= 4:
                    return clean
            elif resp.status_code == 429:
                print("[OCR] Groq API rate limited (429). Consider using local OCR method.")
                return None
            else:
                print(f"[OCR] Groq API error {resp.status_code}: {resp.text}")
                return None
        except Exception as e:
            print(f"[OCR] Groq recognition error: {e}")
            return None

class SharedDataStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._fl   = threading.Lock()
        self.io_counts = {'IN':0,'OUT':0}
        self.vehicle_type_counts = {}
        self.recent_events = deque(maxlen=100)
        self.recent_plates  = deque(maxlen=10)
        self.io_fps = 0.0; self.io_running = False; self.io_source = ''
        self.parking_slots = {}; self.parking_total = 0; self.parking_occupied = 0
        self.parking_fps = 0.0; self.parking_running = False; self.parking_source = ''
        self.alerts = deque(maxlen=200)
        self.unauthorized_count = 0; self.authorized_count = 0
        self._io_frame: Optional[bytes] = None
        self._pk_frame: Optional[bytes] = None
        self.event_queue = queue.Queue(maxsize=500)

    def set_io_frame(self, f):
        ok, b = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self._fl: self._io_frame = b.tobytes()

    def get_io_frame(self):
        with self._fl: return self._io_frame

    def set_parking_frame(self, f):
        ok, b = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self._fl: self._pk_frame = b.tobytes()

    def get_parking_frame(self):
        with self._fl: return self._pk_frame

    def push_event(self, ev):
        try: self.event_queue.put_nowait(ev)
        except: pass

    def record_crossing(self, direction, cls, plate, authorized, conf, tid=None):
        with self._lock:
            self.io_counts[direction] = self.io_counts.get(direction,0)+1
            self.vehicle_type_counts[cls] = self.vehicle_type_counts.get(cls,0)+1
            ev = {'type':'crossing','direction':str(direction),'class':str(cls),
                  'plate':str(plate) if plate else '—','authorized':bool(authorized),
                  'conf':round(float(conf),2),'time':datetime.now().strftime('%H:%M:%S'), 'tid': tid}
            self.recent_events.appendleft(ev)
            if plate and plate != '—':
                self.recent_plates.appendleft({'plate':plate,'direction':direction,'time':ev['time']})
                if authorized: self.authorized_count+=1
                else:          self.unauthorized_count+=1
        self.push_event(ev)

    def update_event_plate(self, tid, plate, authorized):
        """Update plate for an existing event if found later."""
        with self._lock:
            found = False
            for ev in self.recent_events:
                if ev.get('type') == 'crossing' and ev.get('tid') == tid and (not ev['plate'] or ev['plate'] == '—'):
                    ev['plate'] = plate
                    ev['authorized'] = authorized
                    found = True
                    break
            if found:
                self.recent_plates.appendleft({'plate':plate,'direction':'UPD','time':datetime.now().strftime('%H:%M:%S')})
                if authorized: self.authorized_count += 1
                else: self.unauthorized_count += 1
                self.push_event({'type': 'plate_update', 'tid': tid, 'plate': plate, 'authorized': authorized})

    def record_alert(self, t, plate, detail):
        with self._lock:
            al = {'type':t,'plate':plate,'detail':detail,'time':datetime.now().strftime('%H:%M:%S')}
            self.alerts.appendleft(al)
        self.push_event({'type':'alert',**al})

    def get_summary(self):
        with self._lock:
            tot = max(int(self.parking_total), 1)
            return {
                'io':{'total_in':int(self.io_counts.get('IN',0)),'total_out':int(self.io_counts.get('OUT',0)),
                      'fps':round(float(self.io_fps),1),'running':bool(self.io_running),'source':str(self.io_source)},
                'parking':{'occupied':int(self.parking_occupied),'total':int(self.parking_total),
                           'percentage':round(float(self.parking_occupied)/tot*100.0,1),
                           'fps':round(float(self.parking_fps),1),'running':bool(self.parking_running),
                           'slots':{str(k): {'occupied': bool(v.get('occupied', False)), 'conf': float(v.get('conf', 0.0))} for k,v in self.parking_slots.items()}},
                'security':{'authorized':int(self.authorized_count),'unauthorized':int(self.unauthorized_count)},
                'vehicle_types':{str(k): int(v) for k,v in self.vehicle_type_counts.items()},
                'recent_events':list(self.recent_events)[:20],
                'recent_plates':list(self.recent_plates),
                'alerts':list(self.alerts)[:20],
                'timestamp':datetime.now().isoformat()}


@dataclass
class Track:
    positions: deque = field(default_factory=lambda: deque(maxlen=60))
    cls: str = 'Vehicle'; conf: float = 0.0; first_frame: int = 0
    counted: bool = False; direction: Optional[str] = None
    captured: bool = False; plate: Optional[str] = None; plate_conf: float = 0.0


class VehicleIOEngine:
    COL = {'Car':(255,178,102),'Motorcycle':(102,255,255),
           'Bus':(102,178,255),'Truck':(178,255,102),
           'IN':(0,230,80),'OUT':(60,60,255)}

    def __init__(self, store, data_mgr, cfg):
        self.store=store; self.data=data_mgr; self.cfg=cfg
        self.model=None; self.anpr=None; self.ocr_mgr=None
        self.tracks:Dict[int,Track]={}; self.counted:Dict[int,str]={}
        self._plock=threading.Lock(); self.running=False; self.thread=None
        self.fc=0; self.fps=0.0; self._ft=deque(maxlen=30)
        self.H=self.W=0; self.line_y=self.zone_y=None
        self._status_frame = None
        self.cap_dir = Path("dashboard_data/captures")
        self.cap_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize OCR Manager (local or Groq API)
        ocr_method = self.cfg.get('ocr_method', 'local')
        groq_key = self.cfg.get('groq_api_key', '')
        self.ocr_mgr = OCRManager(method=ocr_method, api_key=groq_key)

    def _load_models(self):
        if not YOLO_OK: return False
        vm = self.cfg.get('vehicle_model','yolo11s.pt')
        try:
            self.model = YOLO(vm); self.model.fuse()
            print(f'[IO] Model loaded: {vm}')
        except Exception as e:
            print(f'[IO] Model error: {e}'); return False
        if self.cfg.get('anpr_enabled', True):
            am = self.cfg.get('anpr_model','anpr_best.pt')
            if Path(am).exists():
                try:
                    self.anpr = YOLO(am); self.anpr.fuse()
                    print(f'[IO] ANPR Model loaded: {am}')
                except Exception as e:
                    print(f'[IO] ANPR load error: {e}')
            else:
                print(f'[IO] ANPR model not found: {am}')
        # OCR Manager initialized in __init__
        return True

    def start(self, src):
        if self.running: self.stop()
        self.running=True; self.store.io_running=True; self.store.io_source=str(src)
        self.tracks.clear(); self.counted.clear()
        self.thread = threading.Thread(target=self._run, args=(src,), daemon=True)
        self.thread.start()

    def stop(self):
        self.running=False; self.store.io_running=False
        if self.thread: self.thread.join(timeout=3)

    def update_config(self, cfg): self.cfg.update(cfg)

    def _send_msg(self, msg):
        f = np.zeros((360,640,3),np.uint8); f[:] = (12,18,30)
        for i,line in enumerate(msg.split('\n')):
            cv2.putText(f,line,(20,60+i*30),cv2.FONT_HERSHEY_SIMPLEX,0.55,(6,182,212),1)
        self.store.set_io_frame(f)

    def _run(self, src):
        self._send_msg('Loading YOLO model...\nPlease wait')
        if not self._load_models():
            self._send_msg('Model failed to load!\nCheck model file path in Settings')
            self.store.io_running=False; return
        source = int(src) if str(src).isdigit() else src
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self._send_msg(f'Cannot open video:\n{src}')
            self.store.io_running=False; return
        print(f'[IO] Started: {src}')
        while self.running:
            ret, frame = cap.read()
            if not ret:
                if str(src).isdigit(): break
                cap.set(cv2.CAP_PROP_POS_FRAMES,0); continue
            t0=time.time(); self.fc+=1; self.H,self.W=frame.shape[:2]
            # Always update these so sliders work in real-time
            self.line_y = int(self.H * self.cfg.get('line_pos', 0.5))
            self.zone_y = self.H - int(self.cfg.get('capture_zone', 300))
            
            ann = self._process(frame)
            self._ft.append(time.time()-t0)
            self.fps = 1.0/(sum(self._ft)/len(self._ft)) if self._ft else 0
            self.store.io_fps=self.fps; self.store.set_io_frame(ann)
        cap.release(); self.store.io_running=False

    def _process(self, frame):
        try:
            res = self.model.track(frame, persist=True,
                conf=self.cfg.get('detection_conf',0.4),
                classes=list(VCLS.keys()), verbose=False, device=DEVICE)
        except Exception as e:
            cv2.putText(frame,f'Track error: {e}',(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1)
            return frame

        ann = frame.copy()
        if res[0].boxes is not None and res[0].boxes.id is not None:
            boxes=res[0].boxes.xyxy.cpu().numpy()
            ids=res[0].boxes.id.int().cpu().tolist()
            clss=res[0].boxes.cls.int().cpu().tolist()
            confs=res[0].boxes.conf.cpu().numpy()
            cur=set()
            for bbox,tid,cid,cf in zip(boxes,ids,clss,confs):
                x1,y1,x2,y2=map(int,bbox); cx,cy=(x1+x2)//2,(y1+y2)//2
                cname=VCLS.get(cid,'Vehicle'); cur.add(tid)
                if tid not in self.tracks:
                    self.tracks[tid]=Track(cls=cname,conf=cf,first_frame=self.fc)
                tr=self.tracks[tid]; tr.positions.append((cx,cy))
                tr.cls=cname; tr.conf=cf
                # ANPR capture zone (run every 2 frames if enabled)
                if self.cfg.get('anpr_enabled', True) and self.fc % 2 == 0 and y2 >= self.zone_y:
                    self._try_anpr(frame,(x1,y1,x2,y2),tid)
                # Line crossing
                if tid not in self.counted and len(tr.positions)>=3:
                    py=tr.positions[-2][1]
                    if py<self.line_y<=cy: self._register('IN',tid,tr,cf)
                    elif py>self.line_y>=cy: self._register('OUT',tid,tr,cf)
                self._draw_vehicle(ann,(x1,y1,x2,y2),tid,tr)
            for old in set(self.tracks)-cur:
                if self.fc-self.tracks[old].first_frame>90: del self.tracks[old]
        self._draw_overlay(ann)
        return ann

    def _register(self, direction, tid, tr, cf):
        tr.counted=True; tr.direction=direction; self.counted[tid]=direction
        plate=tr.plate or ''
        appr=self.data.get_approved_vehicles()
        # CRITICAL FIX: If plate is empty, mark as UNAUTHORIZED (security requirement)
        # Do NOT default to authorized for unknown vehicles
        if plate:
            auth=(plate.upper() in appr)
        else:
            auth=False  # Empty plate = UNKNOWN/ALERT (not authorized)
        self.store.record_crossing(direction,tr.cls,plate,auth,cf,tid=tid)
        self.data.log_vehicle_event(plate,tr.cls,direction,
            'Entry Gate' if direction=='IN' else 'Exit Gate',auth,cf, tid=tid)
        if not auth:  # Alert on both empty plate AND unauthorized plate
            alert_type='Unknown Vehicle' if not plate else 'Unauthorized'
            alert_detail=f'{tr.cls} {direction}' + (' (Plate not readable)' if not plate else '')
            self.store.record_alert(alert_type,plate or 'UNKNOWN',alert_detail)
            self.data.log_alert(alert_type,plate or 'UNKNOWN',alert_detail)

    def _try_anpr(self, frame, bbox, tid):
        if not self.anpr: return
        if tid not in self.tracks: return
        tr = self.tracks[tid]
        if tr.captured: return
        
        x1,y1,x2,y2=bbox
        crop=frame[max(0,y1-10):min(self.H,y2+10), max(0,x1-10):min(self.W,x2+10)]
        if crop.size==0: return
        try:
            pr=self.anpr.predict(crop,conf=self.cfg.get('plate_conf',0.3),verbose=False)
            if pr and pr[0].boxes is not None and len(pr[0].boxes) > 0:
                # Take the first detected plate
                pb = pr[0].boxes.xyxy.cpu().numpy()[0]
                px1,py1,px2,py2=map(int,pb)
                pc=crop[max(0,py1):py2,max(0,px1):px2]
                if pc.size==0: return
                
                # Mark as captured immediately to avoid multiple thread spawns
                tr.captured = True
                
                # Run OCR in a separate thread (uses configured method: local or Groq)
                threading.Thread(target=self._ocr_task, args=(tid, pc, crop, tr), daemon=True).start()
        except: pass

    def _ocr_task(self, tid, pc, crop, tr):
        """OCR task that uses configured method (local or Groq API)."""
        try:
            # Use OCRManager to recognize plate (method determined by config)
            plate_text = self.ocr_mgr.recognize_plate(pc)
            
            if plate_text and len(plate_text) >= 4:
                tr.plate = plate_text
                tr.plate_conf = 0.99
                
                # Check authorization
                appr = self.data.get_approved_vehicles()
                auth = (plate_text.upper() in appr)
                # Update in-memory store and persisted events
                self.store.update_event_plate(tid, plate_text, auth)
                try:
                    # Persist update to events file so logs show the plate
                    self.data.update_event_plate(tid, plate_text, auth)
                except Exception:
                    pass
                
                if not auth:
                    self.store.record_alert('Unauthorized', plate_text, f'{tr.cls}')
                    self.data.log_alert('Unauthorized Vehicle', plate_text, f'{tr.cls}')
                
                # Save captures
                try:
                    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                    fname = f"{ts}_TID{tid}_{plate_text}"
                    gray = cv2.cvtColor(pc, cv2.COLOR_BGR2GRAY) if len(pc.shape) == 3 else pc
                    # Save Plate
                    cv2.imwrite(str(self.cap_dir / f"{fname}_plate.jpg"), gray)
                    # Save Vehicle Crop
                    cv2.imwrite(str(self.cap_dir / f"{fname}_vehicle.jpg"), crop)
                    # Save Metadata
                    with open(self.cap_dir / f"{fname}_data.json", 'w') as f:
                        json.dump({
                            'timestamp': ts,
                            'tid': tid,
                            'plate': plate_text,
                            'type': tr.cls,
                            'confidence': 0.99,
                            'authorized': auth,
                            'ocr_method': self.ocr_mgr.method
                        }, f, indent=2)
                except Exception as e:
                    print(f'[IO] Capture save error: {e}')
            else:
                # Failed to recognize plate, allow retry
                tr.captured = False
        except Exception as e:
            print(f"[IO] OCR task failed: {e}")
            tr.captured = False


    def _draw_vehicle(self, frame, bbox, tid, tr):
        x1,y1,x2,y2=bbox
        col=self.COL.get(tr.direction or tr.cls,(200,200,200))
        # Corner brackets (like original)
        lx,ly=min(30,(x2-x1)//3),min(30,(y2-y1)//3)
        for (px,py) in [(x1,y1),(x2,y1),(x1,y2),(x2,y2)]:
            sx,sy = (1 if px==x1 else -1),(1 if py==y1 else -1)
            cv2.line(frame,(px,py),(px+sx*lx,py),col,3)
            cv2.line(frame,(px,py),(px,py+sy*ly),col,3)
        # Label
        label=f'#{tid} {tr.cls}'
        if tr.direction: label+=f' [{tr.direction}]'
        if tr.plate:     label+=f' | {tr.plate}'
        (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.45,1)
        cv2.rectangle(frame,(x1,y1-th-8),(x1+tw+6,y1),col,-1)
        cv2.putText(frame,label,(x1+3,y1-3),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,0,0),1)
        # Trail
        pts=list(tr.positions)[-12:]
        for i in range(1,len(pts)):
            cv2.line(frame,(int(pts[i-1][0]),int(pts[i-1][1])),
                           (int(pts[i][0]),int(pts[i][1])),col,1)

    def _draw_overlay(self, frame):
        h,w=frame.shape[:2]
        # Counting line
        cv2.line(frame,(0,self.line_y),(w,self.line_y),(0,255,255),2)
        cv2.putText(frame,'◄ COUNT LINE ►',(w//2-70,self.line_y-6),
                    cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,255),1)
        # Pink capture zone
        ov=frame.copy()
        cv2.rectangle(ov,(0,self.zone_y),(w,h),(255,0,200),2)
        cv2.rectangle(ov,(0,self.zone_y),(w,h),(80,0,60),-1)
        frame[:]=cv2.addWeighted(ov,0.15,frame,0.85,0)
        cv2.rectangle(frame,(0,self.zone_y),(w,h),(255,0,200),2)
        cv2.putText(frame,f'ANPR ZONE',(8,self.zone_y+16),
                    cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,0,200),1)
        # Stats panel
        panel=frame.copy()
        cv2.rectangle(panel,(6,6),(220,110),(8,14,28),-1)
        frame[:]=cv2.addWeighted(panel,0.8,frame,0.2,0)
        cv2.rectangle(frame,(6,6),(220,110),(30,50,80),1)
        cv2.putText(frame,'VehicleIQ',(14,26),cv2.FONT_HERSHEY_SIMPLEX,0.5,(6,182,212),1)
        cv2.putText(frame,f'IN : {self.store.io_counts.get("IN",0)}',(14,52),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,230,80),2)
        cv2.putText(frame,f'OUT: {self.store.io_counts.get("OUT",0)}',(14,78),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(60,60,255),2)
        cv2.putText(frame,f'FPS:{self.fps:.1f}',(14,100),
                    cv2.FONT_HERSHEY_SIMPLEX,0.4,(150,150,150),1)


class ParkingEngine:
    def __init__(self, store, data_mgr, cfg):
        self.store=store; self.data=data_mgr; self.cfg=cfg
        self.running=False; self.thread=None; self.fps=0.0
        self._ft=deque(maxlen=30); self.fc=0
        self.slot_mgr=None; self.detector=None
        self.occ_tracker=None; self.dur_tracker=None
        self._entry_times={}

    def _load_modules(self):
        if not PARK_OK: return False
        sc=self.cfg.get('parking_slots_config','PARKING/config/slots_config.json')
        if not Path(sc).exists(): return False
        try:
            self.slot_mgr    = SlotManager(sc)
            self.detector    = VehicleDetector(
                model_path=self.cfg.get('parking_model','PARKING/yolov8n.pt'),
                conf_threshold=self.cfg.get('detection_conf',0.4))
            self.occ_tracker = OccupancyTracker(
                slots=self.slot_mgr.slots,
                iou_threshold=self.cfg.get('iou_threshold',0.3))
            self.dur_tracker = DurationTracker()
            self.store.parking_total=len(self.slot_mgr.slots)
            return True
        except Exception as e:
            print(f'[Parking] Load error: {e}'); return False

    def start(self, src):
        if self.running: self.stop()
        self.running=True; self.store.parking_running=True; self.store.parking_source=str(src)
        self.thread=threading.Thread(target=self._run,args=(src,),daemon=True)
        self.thread.start()

    def stop(self):
        self.running=False; self.store.parking_running=False
        if self.thread: self.thread.join(timeout=3)

    def update_config(self, cfg): self.cfg.update(cfg)

    def _msg_frame(self, msg):
        f=np.zeros((360,640,3),np.uint8); f[:] =(12,18,30)
        cv2.putText(f,msg,(20,180),cv2.FONT_HERSHEY_SIMPLEX,0.6,(6,182,212),1)
        self.store.set_parking_frame(f)

    def _run(self, src):
        self._msg_frame('Loading parking modules...')
        if not self._load_modules():
            self._msg_frame('Parking slots config not found!\nRun: python PARKING/main.py --create-slots')
            self.store.parking_running=False; return
        source=int(src) if str(src).isdigit() else src
        cap=cv2.VideoCapture(source)
        if not cap.isOpened():
            self._msg_frame(f'Cannot open: {src}')
            self.store.parking_running=False; return
        print(f'[Parking] Started: {src}')
        while self.running:
            ret,frame=cap.read()
            if not ret:
                if str(src).isdigit(): break
                cap.set(cv2.CAP_PROP_POS_FRAMES,0); continue
            t0=time.time(); self.fc+=1
            ann=self._process(frame)
            self._ft.append(time.time()-t0)
            self.fps=1.0/(sum(self._ft)/len(self._ft)) if self._ft else 0
            self.store.parking_fps=self.fps; self.store.set_parking_frame(ann)
        cap.release(); self.store.parking_running=False

    def _process(self, frame):
        ann=frame.copy()
        try:
            dets=self.detector.detect(frame)
            updates=self.occ_tracker.update(dets)
            states=self.occ_tracker.get_slot_states()
            occ=sum(1 for s in states.values() if s['occupied'])
            self.store.parking_occupied=occ
            self.store.parking_slots={
                str(sid):{'occupied':bool(s['occupied']),'conf':round(float(s.get('confidence',0)),2)}
                for sid,s in states.items()}
            # log events
            for sid,u in updates.items():
                if u.get('changed'):
                    if u['occupied']: self._entry_times[sid]=time.time()
                    else:
                        dur=(time.time()-self._entry_times.pop(sid,time.time()))/60
                        self.data.log_parking_event(sid,'Vacated',dur)
            # overcrowding alert
            total=max(self.store.parking_total,1)
            pct=occ/total*100
            if pct>=self.cfg.get('alert_threshold',80):
                self.store.push_event({'type':'parking_alert',
                    'percentage':round(pct,1),'occupied':occ,'total':total,
                    'time':datetime.now().strftime('%H:%M:%S')})
            # Draw slots
            if self.slot_mgr:
                for sid,slot in self.slot_mgr.slots.items():
                    pts=np.array(slot.points,dtype=np.int32)
                    is_occ=states.get(sid,{}).get('occupied',False)
                    col=(0,60,255) if is_occ else (0,220,80)
                    # Fill with transparency
                    ov=ann.copy()
                    cv2.fillPoly(ov,[pts],(0,30,100) if is_occ else (0,60,20))
                    ann=cv2.addWeighted(ov,0.3,ann,0.7,0)
                    cv2.polylines(ann,[pts],True,col,2)
                    cx,cy=pts.mean(axis=0).astype(int)
                    cv2.putText(ann,sid,(cx-20,cy+5),cv2.FONT_HERSHEY_SIMPLEX,0.4,col,1)
        except Exception as e:
            cv2.putText(ann,f'Err:{e}',(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,0,255),1)
        # Overlay panel
        h,w=ann.shape[:2]
        panel=ann.copy()
        cv2.rectangle(panel,(6,6),(250,100),(8,14,28),-1)
        ann[:]=cv2.addWeighted(panel,0.8,ann,0.2,0)
        cv2.rectangle(ann,(6,6),(250,100),(30,50,80),1)
        occ2=self.store.parking_occupied; tot=max(self.store.parking_total,1)
        pct2=round(occ2/tot*100,1)
        col2=(0,60,255) if pct2>=80 else (6,182,212)
        cv2.putText(ann,'VehicleIQ Parking',(14,26),cv2.FONT_HERSHEY_SIMPLEX,0.5,(6,182,212),1)
        cv2.putText(ann,f'{occ2}/{tot} Slots Occupied',(14,54),
                    cv2.FONT_HERSHEY_SIMPLEX,0.55,col2,2)
        cv2.putText(ann,f'{pct2}% Full | FPS:{self.fps:.1f}',(14,80),
                    cv2.FONT_HERSHEY_SIMPLEX,0.4,(180,180,180),1)
        # Progress bar
        bw=int((w-20)*occ2/tot)
        cv2.rectangle(ann,(10,h-16),(w-10,h-8),(30,30,30),-1)
        cv2.rectangle(ann,(10,h-16),(10+bw,h-8),col2,-1)
        return ann
