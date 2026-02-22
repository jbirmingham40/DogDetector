#!/opt/dogdetector/pyenv/bin/python3

import requests
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
import torch
from transformers import DetrImageProcessor, DetrForObjectDetection
import sys
import datetime

if not sys.warnoptions:
    import warnings
    warnings.simplefilter("ignore")

# Load model and processor
processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

def load_image_from_url(url):
    response = requests.get(url)
    if response.status_code == 200:
        return Image.open(BytesIO(response.content)).convert("RGB")
    else:
        raise Exception(f"Failed to download image. Status code: {response.status_code}")

def detect_objects(image):
    inputs = processor(images=image, return_tensors="pt")
    outputs = model(**inputs)
    target_sizes = torch.tensor([image.size[::-1]])
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.9)[0]
    return results

def draw_bounding_boxes(image, results):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        xmin, ymin, xmax, ymax = box.tolist()
        label_text = f"{model.config.id2label[label.item()]} ({score:.2f})"

        # Use textbbox if available, fallback to estimate
        try:
            text_bbox = draw.textbbox((xmin, ymin), label_text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
        except AttributeError:
            text_width, text_height = font.getsize(label_text)

        # Draw bounding box
        draw.rectangle(((xmin, ymin), (xmax, ymax)), outline="red", width=3)

        # Draw label background
        draw.rectangle([(xmin, ymin - text_height), (xmin + text_width, ymin)], fill="red")
        draw.text((xmin, ymin - text_height), label_text, fill="white", font=font)
        print("label_text:" + label_text)

    return image

#image_url = 'http://192.168.0.68/cam-hi.jpg'
image_url = 'http://192.168.0.2/dogdetector/still_proxy/'

image = load_image_from_url(image_url)
results = detect_objects(image)
image_with_boxes = draw_bounding_boxes(image, results)
# Show image with bounding boxes
image_with_boxes.show()
# Optional: Save the image
# image_with_boxes.save("output.jpg")
