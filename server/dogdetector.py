#!/opt/dogdetector/pyenv/bin/python3

import cv2
import numpy as np
from typing import List, Dict, Optional
import os
from datetime import datetime, timezone
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from io import BytesIO
import sys
import json
from transformers import DetrImageProcessor, DetrForObjectDetection
import torch
import base64

# Suppress warnings
if not sys.warnoptions:
    import warnings
    warnings.simplefilter("ignore")

# Load model and processor
detector_processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50", revision="no_timm")
detector_model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50", revision="no_timm")

class MotionDetector:
    def __init__(self, threshold: int = 100, min_area: int = 100, sensitivity: float = 0.1):
        self.threshold = threshold
        self.min_area = min_area
        self.sensitivity = sensitivity
        self.previous_frame = None
        self.is_initialized = False
        
    def initialize(self, frame: np.ndarray) -> None:
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.previous_frame = frame.copy()
        self.is_initialized = True
        
    def detect_motion(self, current_frame: np.ndarray) -> Dict:
        if not self.is_initialized:
            self.initialize(current_frame)
            return {'motion': False, 'confidence': 0.0}
        
        if len(current_frame.shape) == 3:
            current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        else:
            current_gray = current_frame.copy()
            
        # FIX: Check if frame sizes match before comparing to prevent OpenCV crash
        if self.previous_frame.shape != current_gray.shape:
            print(f"Frame size changed from {self.previous_frame.shape} to {current_gray.shape}. Re-initializing.")
            self.initialize(current_frame)
            return {'motion': False, 'confidence': 0.0}

        frame_diff = cv2.absdiff(self.previous_frame, current_gray)
        _, motion_mask = cv2.threshold(frame_diff, self.threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        total_motion_pixels = sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) >= self.min_area)
        total_pixels = current_gray.shape[0] * current_gray.shape[1]
        confidence = min(1.0, (total_motion_pixels / total_pixels) / self.sensitivity)
        
        self.previous_frame = current_gray.copy()
        
        return {
            'motion': total_motion_pixels > 0,
            'confidence': confidence
        }

def load_image_from_url(url, session):
    """Fetches image and validates that it is a real image."""
    response = session.get(url, timeout=(5, 30))
    response.raise_for_status()
    
    # Check if we got an HTML error page instead of an image
    ctype = response.headers.get('Content-Type', '').lower()
    if 'image' not in ctype:
        raise ValueError(f"Server returned {ctype} instead of an image. Check your proxy.")

    try:
        # Load and convert to RGB immediately to verify data integrity
        img = Image.open(BytesIO(response.content))
        img.load() # This forces the decompression to happen now
        return img.convert("RGB")
    except (UnidentifiedImageError, Exception) as e:
        raise ValueError(f"Corrupt or invalid image data: {e}")

def detect_objects(image):
    inputs = detector_processor(images=image, return_tensors="pt")
    outputs = detector_model(**inputs)
    target_sizes = [image.size[::-1]]
    results = detector_processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.5)[0]

    keep = []
    animal_labels = {'dog', 'cat', 'cow'}
    min_animal_box_area = 5000
    for i, (score, label, box) in enumerate(zip(results["scores"], results["labels"], results["boxes"])):
        label_name = detector_model.config.id2label[label.item()].lower()
        if label_name in animal_labels:
            xmin, ymin, xmax, ymax = box.tolist()
            if (xmax - xmin) * (ymax - ymin) < min_animal_box_area:
                continue
        keep.append(i)

    if not keep:
        return {"scores": torch.tensor([]), "labels": torch.tensor([]), "boxes": torch.tensor([])}

    keep_tensor = torch.tensor(keep, dtype=torch.long)
    return {k: v[keep_tensor] for k, v in results.items() if k in ["scores", "labels", "boxes"]}

def draw_bounding_boxes(image, results):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        xmin, ymin, xmax, ymax = box.tolist()
        label_text = f"{detector_model.config.id2label[label.item()]} ({score:.2f})"
        draw.rectangle(((xmin, ymin), (xmax, ymax)), outline="red", width=3)
        draw.text((xmin, ymin), label_text, fill="white", font=font)
    return image

def send_notification():
    url = "https://api.pushalert.co/rest/v1/send"
    headers = {'Authorization': 'api_key=2e7d09221a962677b4fa8f4d9b2ad38f'}
    data = {
        "title": "Movement detected in backyard",
        "message": "Dog detected moving in backyard",
        "icon": "https://saturn.jbirmingham.linkpc.net/dogdetector/dog.png",
        "url": "https://saturn.jbirmingham.linkpc.net/dogdetector"
    }
    try: requests.post(url, data=data, headers=headers, timeout=10)
    except: pass

def create_thumbnail(image, size=(128, 128)):
    thumb = image.copy()
    thumb.thumbnail(size)
    return thumb

def image_to_base64(image):
    buf = BytesIO()
    image.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

if __name__ == "__main__":
    image_url = 'http://saturn.jbirmingham.linkpc.net/dogdetector/still_proxy/'
    data_dir = "/opt/dogdetector/data"
    os.makedirs(data_dir, exist_ok=True)
    json_path = os.path.join(data_dir, "results.json")
    
    # Session with explicit 'read' retries and long backoff
    retry_strategy = Retry(
        total=5,
        read=5,
        connect=5,
        backoff_factor=1.5, # Wait 1.5s, 3s, 6s... between retries
        status_forcelist=[429, 500, 502, 503, 504],
    )
    http = requests.Session()
    http.mount("http://", HTTPAdapter(max_retries=retry_strategy))

    # Load existing results
    results_list = []
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r') as f:
                results_list = json.load(f)
        except: pass

    frame_buffer = []
    motion_detector = MotionDetector()
    last_notification_time = 0 

    print("Monitoring. Improved resilience active...")

    while True:
        try:
            # 1. Fetch image
            new_img = load_image_from_url(image_url, http)
            frame_buffer.append(new_img)
            
            if len(frame_buffer) > 3:
                frame_buffer.pop(0)

            # 2. Check for double-motion
            if len(frame_buffer) == 3:
                img1, img2, img3 = frame_buffer
                
                motion_detector.initialize(np.array(img1))
                m1 = motion_detector.detect_motion(np.array(img2))
                m2 = motion_detector.detect_motion(np.array(img3))

                if m1['motion'] and m2['motion']:
                    detect_res = detect_objects(img3)
                    
                    if len(detect_res['labels']) > 0:
                        processed_img = draw_bounding_boxes(img3.copy(), detect_res)
                        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                        img_filename = f"detect_{timestamp}.jpg"
                        processed_img.save(os.path.join(data_dir, img_filename))
                        
                        thumb_b64 = image_to_base64(create_thumbnail(processed_img))
                        
                        animal_list = {'dog', 'cat', 'cow'}
                        has_target = any(detector_model.config.id2label[l.item()].lower() in animal_list for l in detect_res['labels'])
                        
                        # Add to history
                        results_list.insert(0, {
                            "image_path": "data/" + img_filename,
                            "thumbnail_b64": thumb_b64,
                            "last_motion_detected": timestamp,
                            "contains_dog": has_target
                        })

                        # Notify
                        if has_target and (time.time() - last_notification_time > 60):
                            send_notification()
                            last_notification_time = time.time()

                        # Cleanup old files (Keep 50)
                        if len(results_list) > 50:
                            for old in results_list[50:]:
                                try:
                                    p = os.path.join("/opt/dogdetector/", old["image_path"])
                                    if os.path.exists(p): os.remove(p)
                                except: pass
                            results_list = results_list[:50]

                        # Persist JSON
                        with open(json_path, 'w') as f:
                            json.dump(results_list, f, indent=2)
                        
                        # Detection cooldown
                        frame_buffer = []
                        time.sleep(2)
                
            time.sleep(0.5)

        except Exception as e:
            # Catch all errors (Connection, UnidentifiedImage, HTML results)
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Service error: {e}")
            frame_buffer = [] # Reset on error to prevent stale motion detection
            time.sleep(5)    # Longer wait to let the camera/proxy recover
