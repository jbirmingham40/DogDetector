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

# Load model and processor
detector_processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50", revision="no_timm")
detector_model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50", revision="no_timm")
#detector_processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
#detector_model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

def load_image_from_url(filepath):
    with open(filepath, "rb") as fh:
        buf = BytesIO(fh.read())
        return Image.open(buf).convert("RGB")

    return

def detect_objects(image):
    inputs = detector_processor(images=image, return_tensors="pt")
    outputs = detector_model(**inputs)
    target_sizes = [image.size[::-1]]  # Convert to list of tuples
    results = detector_processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.4)[0]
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

def create_thumbnail(image, size=(128, 128)):
    thumb = image.copy()
    thumb.thumbnail(size)
    return thumb

def image_to_base64(image, format="JPEG"):
    buf = BytesIO()
    image.save(buf, format=format)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

if __name__ == "__main__":
    data_dir = "/opt/dogdetector/data"
    try:
        # Fetch three images with 0.1s intervals
        image2 = load_image_from_url(sys.argv[1]) #"/opt/dogdetector/data/detect_20250805T020243.jpg"
        # Object detection on image2
        detection_results = detect_objects(image2)
        image_with_boxes = draw_bounding_boxes(image2.copy(), detection_results)
        # Check for dog or cat
        contains_dog = any(
                ('dog' in detector_model.config.id2label[label.item()].lower() or
                'cat' in detector_model.config.id2label[label.item()].lower())
                for label in detection_results['labels']
        )
        for label in detection_results['labels']:
            print("Label: ")
            print(detector_model.config.id2label[label.item()])
        if contains_dog:
            print("Dog detected")
        else:
            print("No dog")
    except Exception as e:
        print(f"Error in service loop: {e}")
