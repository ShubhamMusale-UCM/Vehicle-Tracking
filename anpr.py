

import cv2
import torch
import os
# import easyocr
import requests
import base64
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors


class ANPR:
    """Automatic Number Plate Recognition using Ultralytics YOLO and EasyOCR.

    This class handles license plate detection using a YOLO model and text extraction
    using EasyOCR. It supports both image and video streams for real-time inference.

    Attributes:
        model (YOLO): The YOLO model for license plate detection.
        reader (easyocr.Reader): The OCR reader instance for text recognition.
        device (torch.device): Computation device (CPU or CUDA).
    """

    def __init__(self, model_path: str = "yolo11n.pt"):
        """Initializes the ANPR system."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(model_path)
        # self.reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())

    def detect_plates(self, im0: np.ndarray):
        """Detects license plates in a image."""
        results = self.model.predict(im0, verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy() if results and results[0].boxes is not None else []
        return boxes

    def extract_text(self, im0: np.ndarray, bbox: np.ndarray):
        """Performs OCR on the cropped license plate region using Groq API."""
        x1, y1, x2, y2 = map(int, bbox)
        roi = im0[max(0, y1):y2, max(0, x1):x2]
        if roi.size == 0: return ""
        
        # gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # text = self.reader.readtext(gray, detail=0, paragraph=True)
        # return " ".join(text).strip() if text else ""
        
        ok, encoded_img = cv2.imencode('.jpg', roi)
        if not ok: return ""
        base64_image = base64.b64encode(encoded_img).decode('utf-8')
        
        api_key = os.getenv('GROQ_API_KEY', '')
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable not set")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        
        payload = {
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract the license plate text from this image. Only output the alphanumeric characters of the license plate without any extra text, spaces, or formatting."},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            "temperature": 0.1,
            "max_completion_tokens": 50,
        }
        
        try:
            resp = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                text = data['choices'][0]['message']['content']
                clean = ''.join(ch for ch in text.upper() if ch.isalnum())
                return clean
        except Exception as e:
            print(f"Groq API error: {e}")
            pass
        return ""

    def infer_video(self, source: str = 0, output_path: str = None, display: bool = True):
        """Performs real-time ANPR on a video stream."""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video source: {source}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print("🚀 Starting ANPR video inference... Press 'q' to quit.")

        while True:
            ret, im0 = cap.read()
            if not ret:
                break

            boxes = self.detect_plates(im0)
            ann = Annotator(im0, line_width=4)
            for bbox in boxes:
                text = self.extract_text(im0, bbox)
                ann.box_label(bbox, label=text, color=colors(17, True))

            if display:
                cv2.imshow("ANPR (Press 'q' to exit)", im0)
            if writer:
                writer.write(im0)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":

    anpr = ANPR(model_path="anpr_best.pt")  # Use trained YOLO license plate model
    anpr.infer_video(source="close.mp4", output_path="anpr_output.mp4", display=True)