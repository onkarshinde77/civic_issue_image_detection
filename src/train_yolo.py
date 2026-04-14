import os
import yaml
from pathlib import Path
from ultralytics import YOLO

def setup_yaml_paths(data_dir):
    for folder in os.listdir(data_dir):
        folder_path = os.path.join(data_dir, folder)
        yaml_path = os.path.join(folder_path, "data.yaml")
        
        if os.path.isdir(folder_path) and os.path.exists(yaml_path):
            try:
                with open(yaml_path, 'r') as f:
                    data = yaml.safe_load(f)
                
                if data is None:
                    continue

                # Define absolute 'path' pointing to the dataset's root
                data['path'] = os.path.abspath(folder_path)
                
                # Strip leading '../' so it looks inside the dataset folder relative to 'path'
                for key in ['train', 'val', 'test']:
                    if key in data and isinstance(data[key], str) and data[key].startswith('../'):
                        data[key] = data[key].replace('../', '')

                with open(yaml_path, 'w') as f:
                    yaml.dump(data, f, default_flow_style=False)
                print(f"[INFO] Fixed paths in: {yaml_path}")
            except Exception as e:
                print(f"[ERROR] Could not process {yaml_path}: {e}")

def train_multiple_models(data_dir, base_model='yolov8n.pt', epochs=20, imgsz=640):
    # 1. Prepare YAML paths to prevent "Dataset Not Found" errors
    setup_yaml_paths(data_dir)
    
    # 2. Iterate and train
    for folder in os.listdir(data_dir):
        folder_path = os.path.join(data_dir, folder)
        yaml_path = os.path.join(folder_path, "data.yaml")
        
        if os.path.isdir(folder_path) and os.path.exists(yaml_path):
            print(f"\n{'='*50}")
            print(f"       STARTING TRAINING FOR: {folder}")
            print(f"{'='*50}\n")
            
            # Load fresh base model for each dataset
            model = YOLO(base_model)
            
            project_dir = os.path.abspath(r"models\yolo")
            # Create a simplified name for the run folder (e.g., "pothole" from "pothole.v17i.yolov8")
            run_name = folder.split('.')[0] + "_model"
            
            # Start training
            model.train(
                data=os.path.abspath(yaml_path),
                epochs=epochs,
                imgsz=imgsz,
                project=project_dir,
                name=run_name,
                exist_ok=True # Overwrite if run folder exists
            )
            print(f"\n[SUCCESS] Finished training {run_name}. Saved to {project_dir}\\{run_name}\n")

if __name__ == "__main__":
    # Construct path to 'data' relative to this script's location
    # Since script is in src/, project root is one level up
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIRECTORY = os.path.join(BASE_DIR, "data")
    
    # Modify epochs depending on your system capability (15-50 recommended for initial tests)
    train_multiple_models(
        data_dir=DATA_DIRECTORY,
        base_model='yolov8n.pt',  # Using YOLOv8 nano model (fastest) 
        epochs=1,               # Start with fewer epochs for testing
        imgsz=640
    )
