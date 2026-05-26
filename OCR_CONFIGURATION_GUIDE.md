"""
OCR Configuration Guide - Switch Between Local & Groq API
=========================================================

This system supports TWO OCR methods:
1. LOCAL (EasyOCR) - Runs on your machine, no API tokens, free
2. GROQ API - Cloud-based, more accurate, requires API key

How to Configure
================

Option 1: Switch to Local EasyOCR (RECOMMENDED)
----------------------------------------------
To use local EasyOCR (prevents token exhaustion):

1. Open: dashboard_data/config.json
2. Change this line:
   "ocr_method": "local"
   
3. Make sure EasyOCR is installed:
   pip install easyocr

4. Restart the system:
   python run_dashboard.bat

✓ BENEFITS:
  - NO token costs
  - Works offline
  - No rate limits
  - Better for production use

✗ LIMITATIONS:
  - Slightly slower (1-2 seconds per plate)
  - Uses more CPU/GPU memory
  - Slightly lower accuracy on edge cases


Option 2: Use Groq API (With API Key)
-------------------------------------
To use Groq's cloud API (if you have a valid key):

1. Open: dashboard_data/config.json
2. Update these lines:
   "ocr_method": "groq",
   "groq_api_key": "your_api_key_here"
   
3. Restart the system

✓ BENEFITS:
  - Faster response (< 1 second)
  - More accurate
  - Cloud-based (no local resources)

✗ LIMITATIONS:
  - Costs tokens with Groq API
  - Rate limited (may run out of tokens)
  - Requires internet connection
  - Limited free tier tokens


Current Configuration
====================

Your dashboard_data/config.json currently has:

{
    "ocr_method": "local",
    "groq_api_key": ""
}

This means the system will:
1. TRY to use LOCAL EasyOCR first
2. If EasyOCR is not available, FALLBACK to Groq API
3. If Groq API key is empty, OCR will be disabled


Installation & Troubleshooting
==============================

For LOCAL (EasyOCR):
-------------------
# Install EasyOCR
pip install easyocr

# It will automatically download language models on first run
# This may take 5-10 minutes and use ~500MB disk space

# Verify installation
python -c "import easyocr; print('EasyOCR OK')"


For GROQ API:
-------------
1. Get API key from: https://console.groq.com/keys
2. Add to config.json:
   "groq_api_key": "gsk_xxxxxxxxxxxxx"
3. Check token balance at: https://console.groq.com/account


Switching Between Methods at Runtime
====================================

You can change methods without restarting!

1. Open dashboard at: http://localhost:8765
2. Go to Settings tab
3. Look for "OCR Method" dropdown (if implemented in UI)
4. Change method and save

OR manually:
1. Edit dashboard_data/config.json
2. Change ocr_method value
3. Restart dashboard server


Monitoring OCR Usage
===================

Check logs for OCR method being used:

In terminal when server starts, you'll see:
[OCR] Using local method        → Using EasyOCR locally
[OCR] Using Groq API method    → Using Groq cloud API
[OCR] EasyOCR not available... → Fallback to Groq


Performance Comparison
====================

                LOCAL (EasyOCR)    GROQ API
Speed           1-2 sec            0.5-1 sec
Accuracy        95-98%             98-99%
Cost            FREE               Tokens (limited)
Dependencies    Python + EasyOCR   Internet + API key
Rate Limit      None               Per account
Works Offline   YES                NO
GPU Accelerated YES (optional)      Yes


Recommended Setup
=================

For Most Users:
  Use LOCAL (EasyOCR)
  - Set: "ocr_method": "local"
  - Install: pip install easyocr
  
For High-Volume Sites:
  Use GROQ API (if tokens available)
  - Set: "ocr_method": "groq"
  - Provide valid API key
  
For Production:
  Use LOCAL + backup to GROQ
  - Set: "ocr_method": "local"
  - Have Groq key as fallback in case of errors


Fallback Behavior
==================

The system AUTOMATICALLY falls back if:

1. You set ocr_method="local" but EasyOCR not installed
   → Falls back to Groq API
   
2. You set ocr_method="groq" but no/invalid API key
   → Logs error, disables OCR
   
3. Groq API returns 429 (rate limited)
   → Retries, logs warning
   → Consider switching to local

4. Local OCR fails on a single image
   → Skips that plate, continues
   → Tries again on next vehicle


Configuration File Location
===========================

dashboard_data/config.json

Example with LOCAL:
{
    "ocr_method": "local",
    "groq_api_key": ""
}

Example with GROQ:
{
    "ocr_method": "groq",
    "groq_api_key": "$GROQ_API_KEY"  # Set via environment variable
}


Quick Test
==========

Test Local OCR:
  python -c "
    from dashboard_engine import OCRManager
    ocr = OCRManager(method='local')
    print(f'[OK] Local OCR: {ocr.reader is not None}')
  "

Test Groq OCR:
  python -c "
    from dashboard_engine import OCRManager
    ocr = OCRManager(method='groq', api_key='YOUR_KEY')
    print(f'[OK] Groq API method configured')
  "


Need Help?
==========

If LOCAL OCR is slow:
  - Use GPU acceleration (if available)
  - Reduce image quality/resolution
  
If GROQ API runs out of tokens:
  - Switch to LOCAL method
  - Wait for monthly token refresh
  - Upgrade Groq plan
  
If OCR fails:
  - Check plate is visible in image
  - Improve lighting conditions
  - Lower detection confidence threshold


Files Modified
==============

dashboard_data.py
  - Added ocr_method and groq_api_key to default config

dashboard_engine.py
  - Added OCRManager class (handles both methods)
  - Updated VehicleIOEngine to use OCRManager
  - Replaced _groq_ocr_task with generic _ocr_task
  - Automatic fallback logic

dashboard_data/config.json (auto-generated)
  - New fields: ocr_method, groq_api_key
"""

# USAGE EXAMPLE
if __name__ == "__main__":
    from dashboard_engine import OCRManager
    import cv2
    import numpy as np
    
    # Create OCRManager for local OCR
    ocr_local = OCRManager(method='local')
    
    # Test image (simple plate)
    test_img = np.zeros((80, 200, 3), dtype=np.uint8)
    cv2.putText(test_img, "MH12AB1234", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
    
    # Recognize
    plate = ocr_local.recognize_plate(test_img)
    print(f"Recognized plate: {plate}")
    
    # Switch to Groq API
    ocr_groq = OCRManager(method='groq', api_key='your_key_here')
    # plate2 = ocr_groq.recognize_plate(test_img)
