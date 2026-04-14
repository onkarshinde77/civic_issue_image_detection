import torch
import cv2
import numpy as np
from ultralytics import YOLO
import timm
from torchvision import transforms
from PIL import Image
import os

# To avoid crashes, wrap model loading in try-except block
try:
    yolo = YOLO("runs/detect/civic_yolo/weights/best.pt")
except Exception as e:
    print(f"Warning: YOLO weights not found. {e}")
    yolo = None

device = "cuda" if torch.cuda.is_available() else "cpu"

try:
    model = timm.create_model("efficientnet_b4", pretrained=False, num_classes=6)
    model.load_state_dict(torch.load("models/efficientnet_b4.pth", map_location=device))
    model.to(device)
    model.eval()
except Exception as e:
    print(f"Warning: EfficientNet weights not found. {e}")
    model = None

classes = ["road", "electricity", "water", "sanitation", "health", "others"]

# Fixed Transform: Standard ImageNet Normalization is required for EfficientNet
transform = transforms.Compose([
    transforms.Resize((380, 380)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def route_issue(category):
    mapping = {
        "road": "Road Department",
        "electricity": "Electricity Board",
        "water": "Water Dept",
        "sanitation": "Sanitation Dept",
        "health": "Public Health Dept",
        "others": "General"
    }
    return mapping.get(category, "General")

def predict(image_path):
    if not os.path.exists(image_path):
        return {"error": "Image not found"}

    # 1. YOLO detection attempts first
    if yolo is not None:
        results = yolo(image_path)
        if len(results[0].boxes) > 0:
            detected_class = int(results[0].boxes.cls[0])
            yolo_names = yolo.names
            issue = yolo_names[detected_class]

            return {
                "issue_detected": True,
                "detected_object": issue,
                "model_used": "YOLO"
            }

    # 2. Fallback classification logic using EfficientNet
    if model is None:
        return {"error": "EfficientNet model not loaded"}

    img = Image.open(image_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_t)
        pred = torch.argmax(outputs, dim=1).item()

    category = classes[pred]

    return {
        "issue_detected": True,
        "category": category,
        "department": route_issue(category),
        "model_used": "EfficientNet"
    }

if __name__ == "__main__":
    # Test
    print(predict("test.jpg"))
