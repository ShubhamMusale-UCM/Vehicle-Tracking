import sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.resolve() / 'PARKING'))
try:
    from modules.slot_manager import SlotManager
    from modules.vehicle_detector import VehicleDetector
    from modules.occupancy_tracker import OccupancyTracker
    from modules.duration_tracker import DurationTracker
    print('OK')
except Exception as e:
    traceback.print_exc()
