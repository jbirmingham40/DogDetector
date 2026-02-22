#!/opt/dogdetector/pyenv/bin/python3

import cv2
import numpy as np
from typing import List, Dict, Optional
import os
from datetime import datetime, timezone
import time
import requests
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
import sys
import json
from transformers import DetrImageProcessor, DetrForObjectDetection
import torch
import base64


if not sys.warnoptions:
    import warnings
    warnings.simplefilter("ignore")

print("About to load motion model")

# Load model and processor
detector_processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
detector_model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

print("Motion model loaded")



class MotionDetector:
    """
    A motion detector that compares consecutive frames to identify moving objects.
    """
    
    def __init__(self, threshold: int = 60, min_area: int = 100, sensitivity: float = 0.1):
        """
        Initialize the motion detector.
        
        Args:
            threshold: Pixel difference threshold (0-255)
            min_area: Minimum area of motion to detect (in pixels)
            sensitivity: Motion sensitivity multiplier (0-1)
        """
        self.threshold = threshold
        self.min_area = min_area
        self.sensitivity = sensitivity
        self.previous_frame = None
        self.is_initialized = False
        
    def initialize(self, frame: np.ndarray) -> None:
        """
        Initialize the detector with a reference frame.
        
        Args:
            frame: The initial reference frame (grayscale)
        """
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.previous_frame = frame.copy()
        self.is_initialized = True
        
    def detect_motion(self, current_frame: np.ndarray) -> Dict:
        """
        Detect motion by comparing current frame with previous frame.
        
        Args:
            current_frame: Current frame to analyze
            
        Returns:
            Dictionary containing motion detection results
        """
        if not self.is_initialized:
            self.initialize(current_frame)
            return {
                'motion': False,
                'confidence': 0.0,
                'regions': [],
                'total_motion_pixels': 0,
                'frame_width': current_frame.shape[1],
                'frame_height': current_frame.shape[0]
            }
        
        # Convert to grayscale if needed
        if len(current_frame.shape) == 3:
            current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        else:
            current_gray = current_frame.copy()
            
        # Calculate frame difference
        assert self.previous_frame is not None
        frame_diff = cv2.absdiff(self.previous_frame, current_gray)
        
        # Apply threshold to create motion mask
        _, motion_mask = cv2.threshold(frame_diff, self.threshold, 255, cv2.THRESH_BINARY)
        
        # Find contours (connected regions)
        contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by minimum area
        significant_regions = []
        total_motion_pixels = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= self.min_area:
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                
                # Calculate center point
                center_x = x + w // 2
                center_y = y + h // 2
                
                region = {
                    'area': int(area),
                    'bounding_box': {
                        'x': x,
                        'y': y,
                        'width': w,
                        'height': h
                    },
                    'center': {
                        'x': center_x,
                        'y': center_y
                    },
                    'contour': contour
                }
                
                significant_regions.append(region)
                total_motion_pixels += area
        
        # Calculate motion confidence
        total_pixels = current_gray.shape[0] * current_gray.shape[1]
        confidence = min(1.0, (total_motion_pixels / total_pixels) / self.sensitivity)
        
        # Update previous frame
        self.previous_frame = current_gray.copy()
        
        return {
            'motion': len(significant_regions) > 0,
            'confidence': confidence,
            'regions': significant_regions,
            'total_motion_pixels': int(total_motion_pixels),
            'frame_width': current_gray.shape[1],
            'frame_height': current_gray.shape[0],
            'motion_mask': motion_mask
        }
    
    def reset(self) -> None:
        """Reset the detector (clear previous frame)."""
        self.previous_frame = None
        self.is_initialized = False
        
    def update_parameters(self, threshold: Optional[int] = None, 
                         min_area: Optional[int] = None, 
                         sensitivity: Optional[float] = None) -> None:
        """
        Update detection parameters.
        
        Args:
            threshold: New threshold value
            min_area: New minimum area value
            sensitivity: New sensitivity value
        """
        if threshold is not None:
            self.threshold = threshold
        if min_area is not None:
            self.min_area = min_area
        if sensitivity is not None:
            self.sensitivity = sensitivity



def compare_images(image1_path: str, image2_path: str, 
                  threshold: int = 60, min_area: int = 100, 
                  sensitivity: float = 0.1) -> Dict:
    """
    Compare two images and detect motion.
    
    Args:
        image1_path: Path to first image
        image2_path: Path to second image
        threshold: Pixel difference threshold
        min_area: Minimum area of motion to detect
        sensitivity: Motion sensitivity
        
    Returns:
        Motion detection result
    """
    # Load images
    frame1 = cv2.imread(image1_path)
    frame2 = cv2.imread(image2_path)
    
    if frame1 is None or frame2 is None:
        raise ValueError("Could not load one or both images")
    
    # Initialize detector
    detector = MotionDetector(threshold, min_area, sensitivity)
    detector.initialize(frame1)
    
    # Detect motion
    return detector.detect_motion(frame2)


def process_image_sequence(image_paths: List[str], 
                          threshold: int = 60, min_area: int = 100, 
                          sensitivity: float = 0.1) -> List[Dict]:
    """
    Process a sequence of images for motion detection.
    
    Args:
        image_paths: List of image file paths
        threshold: Pixel difference threshold
        min_area: Minimum area of motion to detect
        sensitivity: Motion sensitivity
        
    Returns:
        List of motion detection results
    """
    if not image_paths:
        return []
    
    detector = MotionDetector(threshold, min_area, sensitivity)
    results = []
    
    # Load and process first image
    first_frame = cv2.imread(image_paths[0])
    if first_frame is None:
        raise ValueError(f"Could not load image: {image_paths[0]}")
    
    detector.initialize(first_frame)
    
    # Process remaining images
    for i, image_path in enumerate(image_paths[1:], 1):
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Warning: Could not load image {image_path}")
            continue
            
        result = detector.detect_motion(frame)
        result['frame_index'] = i
        result['timestamp'] = datetime.now().isoformat()
        result['image_path'] = image_path
        results.append(result)
    
    return results


def visualize_motion(frame: np.ndarray, result: Dict, 
                    show_regions: bool = True, 
                    show_mask: bool = False) -> np.ndarray:
    """
    Visualize motion detection results on the frame.
    
    Args:
        frame: Input frame
        result: Motion detection result
        show_regions: Whether to draw bounding boxes around motion regions
        show_mask: Whether to overlay motion mask
        
    Returns:
        Frame with motion visualization
    """
    output_frame = frame.copy()
    
    if show_mask and 'motion_mask' in result:
        # Create colored motion mask
        mask_colored = cv2.cvtColor(result['motion_mask'], cv2.COLOR_GRAY2BGR)
        mask_colored[result['motion_mask'] > 0] = [0, 0, 255]  # Red for motion
        output_frame = cv2.addWeighted(output_frame, 0.7, mask_colored, 0.3, 0)
    
    if show_regions:
        for region in result['regions']:
            bbox = region['bounding_box']
            center = region['center']
            
            # Draw bounding box
            cv2.rectangle(output_frame, 
                         (bbox['x'], bbox['y']), 
                         (bbox['x'] + bbox['width'], bbox['y'] + bbox['height']), 
                         (0, 255, 0), 2)
            
            # Draw center point
            cv2.circle(output_frame, (center['x'], center['y']), 3, (255, 0, 0), -1)
            
            # Add area label
            cv2.putText(output_frame, f"{region['area']}", 
                       (bbox['x'], bbox['y'] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Add motion status
    status = "MOTION DETECTED" if result['motion'] else "NO MOTION"
    color = (0, 255, 0) if result['motion'] else (0, 0, 255)
    cv2.putText(output_frame, status, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    
    # Add confidence
    confidence_text = f"Confidence: {result['confidence']:.2f}"
    cv2.putText(output_frame, confidence_text, (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return output_frame



def load_image_from_url(url):
    response = requests.get(url)
    if response.status_code == 200:
        return Image.open(BytesIO(response.content)).convert("RGB")
    else:
        raise Exception(f"Failed to download image. Status code: {response.status_code}")

def detect_objects(image):
    inputs = detector_processor(images=image, return_tensors="pt")
    outputs = detector_model(**inputs)
    target_sizes = [image.size[::-1]]  # Convert to list of tuples
    results = detector_processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.7)[0]
    return results

def draw_bounding_boxes(image, results):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        xmin, ymin, xmax, ymax = box.tolist()
        label_text = f"{detector_model.config.id2label[label.item()]} ({score:.2f})"

        # Use textbbox if available, fallback to estimate
        try:
            text_bbox = draw.textbbox((xmin, ymin), label_text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
        except AttributeError:
            # Use font.getbbox() as fallback for older Pillow versions
            bbox = font.getbbox(label_text)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]

        # Draw bounding box
        draw.rectangle(((xmin, ymin), (xmax, ymax)), outline="red", width=3)

        # Draw label background
        draw.rectangle([(xmin, ymin - text_height), (xmin + text_width, ymin)], fill="red")
        draw.text((xmin, ymin - text_height), label_text, fill="white", font=font)
        print("label_text:" + label_text)

    return image


def send_notification():
    url = "https://api.pushalert.co/rest/v1/send"
    headers = {
        'Authorization': 'api_key=4a8bfe292977cb681c8fcd9f9d4f567d'
    }
    data = {
        "title": "Movement detected in backyard",
        "message": "Dog detected moving in backyard",
        "icon": "https://hubble.jbirmingham.linkpc.net/dogdetector/dog.png",
        "url": "https://hubble.jbirmingham.linkpc.net/dogdetector"
    }
    response = requests.post(url, data=data, headers=headers)
    print("Sending notification - " + str(response) + " " + str(response.content))


def create_thumbnail(image, size=(128, 128)):
    thumb = image.copy()
    thumb.thumbnail(size)
    return thumb

def image_to_base64(image, format="JPEG"):
    buf = BytesIO()
    image.save(buf, format=format)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

if __name__ == "__main__":
    print("In main")
    image_url = 'http://hubble.jbirmingham.linkpc.net/dogdetector/still_proxy/'
    data_dir = "/opt/dogdetector/data"
    os.makedirs(data_dir, exist_ok=True)
    json_path = os.path.join(data_dir, "results.json")
    results = []
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r') as f:
                results = json.load(f)
        except Exception:
            results = []
    motion_detector = MotionDetector()
    last_notification_time = 0  # epoch seconds
    while True:
        try:
            print("Fetching images")
            # Fetch three images with 0.1s intervals
            image1 = load_image_from_url(image_url)
            image2 = load_image_from_url(image_url)
            image3 = load_image_from_url(image_url)
            print("Images fetched")
            # Convert to numpy arrays for motion detection
            img1_array = np.array(image1)
            img2_array = np.array(image2)
            img3_array = np.array(image3)
            # Check for motion in both pairs
            motion_detector.initialize(img1_array)
            motion1 = motion_detector.detect_motion(img2_array)
            motion2 = motion_detector.detect_motion(img3_array)
            if motion1['motion'] and motion2['motion']:
                # Object detection on image2
                detection_results = detect_objects(image2)
                image_with_boxes = draw_bounding_boxes(image2.copy(), detection_results)
                # Save full image
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                img_filename = f"detect_{timestamp}.jpg"
                img_path = os.path.join("/opt/dogdetector/data", img_filename)
                image_with_boxes.save(img_path)
                # Create and encode thumbnail
                thumb = create_thumbnail(image_with_boxes)
                thumb_b64 = image_to_base64(thumb)
                # Check for dog or cat
                contains_dog = any(
                    ('dog' in detector_model.config.id2label[label.item()].lower() or
                     'cat' in detector_model.config.id2label[label.item()].lower())
                    for label in detection_results['labels']
                )
                # Insert at front
                entry = {
                    "image_path": "data/" + img_filename,
                    "thumbnail_b64": thumb_b64,
                    "last_motion_detected": timestamp,
                    "contains_dog": contains_dog
                }
                results.insert(0, entry)
                if contains_dog:
                    now = time.time()
                    if now - last_notification_time > 60:
                        send_notification()
                        last_notification_time = now
                # Remove entries beyond 50 and delete their images
                if len(results) > 50:
                    to_remove = results[50:]
                    for old_entry in to_remove:
                        try:
                            old_img_path = os.path.join("/opt/dogdetector/", old_entry["image_path"])
                            if os.path.exists(old_img_path):
                                os.remove(old_img_path)
                        except Exception as e:
                            print(f"Error deleting old image: {e}")
                    results = results[:50]
                # Write JSON
                with open(json_path, 'w') as f:
                    json.dump(results, f, indent=2)
                # Sleep a bit before next round
                time.sleep(1)
            else:
                time.sleep(0.25)
                print("No motion detected")
        except Exception as e:
            print(f"Error in service loop: {e}")
            time.sleep(1)
