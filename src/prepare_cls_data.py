import os
import shutil

def prepare_classification_data(source_dir, output_dir):
    """
    Converts YOLO dataset format to PyTorch ImageFolder classification format.
    Reads from 'data/' and copies to 'data2/'.
    """
    if os.path.exists(output_dir):
        print(f"[INFO] Removing old classification directory: {output_dir}")
        shutil.rmtree(output_dir)
        
    os.makedirs(output_dir, exist_ok=True)
    
    # We will look inside the main data directory for dataset folders
    for class_folder in os.listdir(source_dir):
        class_path = os.path.join(source_dir, class_folder)
        
        # Skip files, the combined_dataset we just made, or anything that's not a directory
        if not os.path.isdir(class_path) or class_folder == "combined_dataset":
            continue
            
        print(f"[INFO] Formatting images for class: {class_folder}...")
        
        # Look for the different splits YOLO uses
        splits = {
            'train': ['train'],
            'valid': ['valid', 'val'],
            'test': ['test']
        }
        
        for generic_split_name, possible_names in splits.items():
            # Find if this split exists in the YOLO folder
            split_dir = None
            for name in possible_names:
                potential_path = os.path.join(class_path, name)
                if os.path.isdir(potential_path):
                    split_dir = potential_path
                    break
                    
            if not split_dir:
                continue
                
            img_dir = os.path.join(split_dir, "images")
            if not os.path.isdir(img_dir):
                continue
                
            # Create target directory: e.g., data2/train/garbage/
            target_dir = os.path.join(output_dir, generic_split_name, class_folder)
            os.makedirs(target_dir, exist_ok=True)
            
            # Copy all images over (ignoring YOLO .txt files entirely!)
            count = 0
            for img_file in os.listdir(img_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    src_file = os.path.join(img_dir, img_file)
                    dst_file = os.path.join(target_dir, f"{class_folder}_{img_file}")
                    shutil.copy(src_file, dst_file)
                    count += 1
                    
            print(f"  -> Copied {count} images to {generic_split_name}/{class_folder}/")
                    
    print(f"\n[SUCCESS] Classification dataset successfully placed in {output_dir}")

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    DATA2_DIR = os.path.join(BASE_DIR, "data2")
    
    prepare_classification_data(DATA_DIR, DATA2_DIR)
