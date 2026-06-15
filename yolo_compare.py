import os
import cv2
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO
import json

OUTPUT_DIR = "outputs"

def run_yolo(image_path):
    """Run pretrained YOLO v11 on a construction site photo"""
    print("Loading YOLO v11 model...")
    
    # Load pretrained YOLO v11 nano model
    model = YOLO("yolo11n.pt")
    
    print(f"Running YOLO detection on: {image_path}")
    results = model(image_path, conf=0.25)
    
    detections = []
    result = results[0]
    
    # Get annotated image from YOLO
    annotated = result.plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    annotated_pil = Image.fromarray(annotated_rgb)
    
    # Save annotated image
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    yolo_output_path = os.path.join(OUTPUT_DIR, "yolo_" + os.path.basename(image_path))
    annotated_pil.save(yolo_output_path)
    
    # Extract detection info
    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = result.names[class_id]
        confidence = float(box.conf[0])
        detections.append({
            "label": class_name,
            "confidence": round(confidence * 100, 1)
        })
    
    print(f"YOLO detected {len(detections)} objects")
    for d in detections:
        print(f"  {d['label']} ({d['confidence']}%)")
    
    return {
        "detections": detections,
        "annotated_image": yolo_output_path,
        "total": len(detections)
    }

def get_yolo_limitations():
    """Return what YOLO cannot do vs Claude"""
    return [
        "Cannot read or analyze PDF incident reports",
        "Cannot search historical KOSHA accident database",
        "Cannot generate bilingual safety reports",
        "Cannot cite specific regulation codes",
        "Cannot provide prevention recommendations",
        "Cannot assess overall site risk level",
        "Cannot explain WHY something is dangerous",
        "Only detects objects — no contextual reasoning",
        "Requires thousands of labeled images to train",
        "Cannot be customized without retraining",
    ]

if __name__ == "__main__":
    # Test with your photo
    if os.path.exists("test.jpg"):
        result = run_yolo("test.jpg")
        print(f"\nYOLO Results:")
        print(f"Total detections: {result['total']}")
        print(f"Annotated image: {result['annotated_image']}")
    else:
        print("No test.jpg found. Please add a test image.")