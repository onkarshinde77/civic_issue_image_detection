# src/gradcam.py
import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image
from torchvision import transforms

def generate_gradcam(model, image_path, save_path="cam.jpg"):
    model.eval()
    
    # Target the last convolutional layer of the EfficientNet
    target_layers = [model.conv_head]
    
    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((380, 380)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load and process image for PyTorch
    img_pil = Image.open(image_path).convert("RGB")
    input_tensor = transform(img_pil).unsqueeze(0).to(next(model.parameters()).device)
    
    # Prepare image for visualization (GradCAM expects float32 in [0, 1])
    img_cv = cv2.imread(image_path)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    img_cv = cv2.resize(img_cv, (380, 380))
    rgb_img = np.float32(img_cv) / 255.0

    # Initialize GradCAM
    cam = GradCAM(model=model, target_layers=target_layers)
    
    # Generate CAM
    grayscale_cam = cam(input_tensor=input_tensor)[0]
    
    # Overlay on original image
    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    
    # Convert back to BGR for OpenCV saving
    visualization = cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, visualization)
    print(f"Saved GradCAM visualization to: {save_path}")

if __name__ == "__main__":
    import timm
    # Example usage:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = timm.create_model("efficientnet_b4", pretrained=False, num_classes=6)
        model.load_state_dict(torch.load("../models/efficientnet_b4.pth", map_location=device))
        model.to(device)
        generate_gradcam(model, "test.jpg", "cam.jpg")
    except Exception as e:
        print(f"Could not load model for testing: {e}")