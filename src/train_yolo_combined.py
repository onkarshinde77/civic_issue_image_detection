import os
import yaml
import shutil
from pathlib import Path
from ultralytics import YOLO

def merge_datasets(data_dir, output_dir):
    """
    Merges all separate YOLO datasets in data_dir into a single dataset.
    Any dataset (folder) is treated as 1 class (using the folder name),
    all bounding boxes in its text files will be reassigned the new global ID.
    """
    if os.path.exists(output_dir):
        print(f"[INFO] Removing old combined dataset: {output_dir}")
        shutil.rmtree(output_dir)
        
    os.makedirs(output_dir, exist_ok=True)
    
    # Define our new global class names based on folder names
    global_classes = []
    
    # First, collect all folders and assign class IDs
    for folder in os.listdir(data_dir):
        folder_path = os.path.join(data_dir, folder)
        yaml_path = os.path.join(folder_path, "data.yaml")
        
        # We only merge folders that have a data.yaml, and exclude "combined" if it exists
        if os.path.isdir(folder_path) and os.path.exists(yaml_path) and folder != "combined_dataset":
            global_classes.append(folder)
            
    global_classes.sort() # Ensure consistent order
    class_name_to_id = {name: idx for idx, name in enumerate(global_classes)}
    
    print(f"[INFO] Global classes mapped: {class_name_to_id}")
    
    # Prepare the output directories for images and labels
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'labels'), exist_ok=True)
        
    # Process each dataset
    for folder_name in global_classes:
        global_id = class_name_to_id[folder_name]
        folder_path = os.path.join(data_dir, folder_name)
        
        print(f"[INFO] Merging dataset: {folder_name} -> mapped to ID {global_id}")
        
        # Look at the three splits: train, valid/val, test
        # We need to map them to the standard names (train, val, test)
        splits = {
            'train': ['train'],
            'val': ['valid', 'val'],
            'test': ['test']
        }
        
        for target_split, possible_names in splits.items():
            # Find which of the possible names actually exists in this dataset folder
            actual_split_folder = None
            for name in possible_names:
                if os.path.isdir(os.path.join(folder_path, name)):
                    actual_split_folder = os.path.join(folder_path, name)
                    break
                    
            if not actual_split_folder:
                continue
                
            img_dir = os.path.join(actual_split_folder, 'images')
            lbl_dir = os.path.join(actual_split_folder, 'labels')
            
            if not os.path.isdir(img_dir) or not os.path.isdir(lbl_dir):
                continue
                
            # Copy images and modify label paths
            for img_file in os.listdir(img_dir):
                if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                
                # Make file names unique to prevent collisions since multiple datasets could have "img_001.jpg"
                new_basename = f"{folder_name}_{img_file}"
                
                src_img = os.path.join(img_dir, img_file)
                dst_img = os.path.join(output_dir, target_split, 'images', new_basename)
                shutil.copy(src_img, dst_img)
                
                # Corresponding label file
                label_file = os.path.splitext(img_file)[0] + ".txt"
                src_lbl = os.path.join(lbl_dir, label_file)
                dst_lbl = os.path.join(output_dir, target_split, 'labels', os.path.splitext(new_basename)[0] + ".txt")
                
                if os.path.exists(src_lbl):
                    # Read the label, replace whatever the class index is with our global ID
                    with open(src_lbl, 'r') as sl:
                        lines = sl.readlines()
                    with open(dst_lbl, 'w') as dl:
                        for line in lines:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                # Replace the first token (class ID) with our global class ID
                                parts[0] = str(global_id)
                                dl.write(" ".join(parts) + "\n")
    
    # Finally, write the new data.yaml
    yaml_data = {
        'path': os.path.abspath(output_dir),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': len(global_classes),
        'names': global_classes
    }
    
    yaml_path = os.path.join(output_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_data, f, default_flow_style=False)
        
    print(f"\n[INFO] Merged dataset created at {output_dir}")
    print(f"[INFO] data.yaml path: {yaml_path}\n")
    return yaml_path

def train_combined_model(yaml_path, base_model='yolov8n.pt', epochs=15, imgsz=640):
    print(f"\n{'='*50}")
    print(f"       STARTING TRAINING FOR COMBINED DATASET")
    print(f"{'='*50}\n")
    
    model = YOLO(base_model)
    project_dir = os.path.abspath(r"models\yolo")
    run_name = "combined_civic_model"
    
    model.train(
        data=os.path.abspath(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        project=project_dir,
        name=run_name,
        exist_ok=True 
    )
    print(f"\n[SUCCESS] Finished training {run_name}. Saved to {project_dir}\\{run_name}\n")

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIRECTORY = os.path.join(BASE_DIR, "data")
    COMBINED_DIR = os.path.join(DATA_DIRECTORY, "combined_dataset")
    
    # 1. Merge all datasets into one
    yaml_path = merge_datasets(DATA_DIRECTORY, COMBINED_DIR)
    
    # 2. Train on the merged dataset
train_combined_model(
        yaml_path=yaml_path,
        base_model='yolov8n.pt', 
        epochs=1,               # Set to 20 or adjust as needed
        imgsz=640
    )
