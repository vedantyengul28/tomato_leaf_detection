"""
Dataset Preparation Script
Reorganizes dataset from nested structure to flat structure required by ImageDataGenerator

Input structure:
dataset/
├── Tomato_leaf_disease/
│   ├── Bacterial_spot/
│   ├── Early_blight/
│   └── ...
└── Not_Tomato/
    ├── Leaves/
    ├── Fruits/
    └── Backgrounds/

Output structure:
dataset_organized/
├── Bacterial_spot/
├── Early_blight/
├── Not_Tomato/
└── ...
"""

import os
import shutil
from pathlib import Path

def prepare_dataset(source_dir="dataset", target_dir="dataset_organized"):
    """
    Reorganize dataset from nested to flat structure
    """
    source_path = Path(source_dir)
    target_path = Path(target_dir)
    
    if not source_path.exists():
        print(f"ERROR: Source directory '{source_dir}' not found!")
        return False
    
    # Create target directory
    target_path.mkdir(exist_ok=True)
    
    print(f"Reorganizing dataset from '{source_dir}' to '{target_dir}'...")
    print("=" * 60)
    
    # Process Tomato_leaf_disease folder
    tomato_path = source_path / "Tomato_leaf_disease"
    if tomato_path.exists():
        print(f"\nProcessing {tomato_path}...")
        for disease_folder in tomato_path.iterdir():
            if disease_folder.is_dir() and not disease_folder.name.startswith('.'):
                target_class_path = target_path / disease_folder.name
                target_class_path.mkdir(exist_ok=True)
                
                # Copy all images from disease folder
                image_count = 0
                for image_file in disease_folder.iterdir():
                    if image_file.is_file() and image_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.gif']:
                        shutil.copy2(image_file, target_class_path / image_file.name)
                        image_count += 1
                
                print(f"  {disease_folder.name}: {image_count} images")
    
    # Process Not_Tomato folder
    not_tomato_path = source_path / "Not_Tomato"
    if not_tomato_path.exists():
        print(f"\nProcessing {not_tomato_path}...")
        target_not_tomato_path = target_path / "Not_Tomato"
        target_not_tomato_path.mkdir(exist_ok=True)
        
        total_images = 0
        # Process all subdirectories (Leaves, Fruits, Backgrounds, etc.)
        for subfolder in not_tomato_path.iterdir():
            if subfolder.is_dir() and not subfolder.name.startswith('.'):
                # Copy images from subfolder to Not_Tomato
                for image_file in subfolder.iterdir():
                    if image_file.is_file() and image_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.gif']:
                        # Use subfolder name as prefix to avoid filename conflicts
                        new_name = f"{subfolder.name}_{image_file.name}"
                        shutil.copy2(image_file, target_not_tomato_path / new_name)
                        total_images += 1
        
        print(f"  Not_Tomato: {total_images} images")
    
    # Also check if source_dir already has flat structure (for direct use)
    print(f"\nChecking if '{source_dir}' already has flat structure...")
    flat_structure = True
    if (source_path / "Tomato_leaf_disease").exists():
        flat_structure = False
    
    if flat_structure:
        print(f"  '{source_dir}' already has flat structure - can be used directly!")
        print(f"  No need to reorganize. Use '{source_dir}' as DATASET_PATH in train.py")
    else:
        print(f"  '{source_dir}' has nested structure - reorganization needed")
        print(f"  Reorganized dataset saved to '{target_dir}'")
        print(f"  Use '{target_dir}' as DATASET_PATH in train.py")
    
    print("\n" + "=" * 60)
    print("Dataset preparation completed!")
    
    # Count classes
    classes = [d.name for d in target_path.iterdir() if d.is_dir() and not d.name.startswith('.')]
    print(f"\nTotal classes: {len(classes)}")
    for cls in sorted(classes):
        class_path = target_path / cls
        image_count = len([f for f in class_path.iterdir() if f.is_file()])
        print(f"  {cls}: {image_count} images")
    
    return True

if __name__ == "__main__":
    import sys
    
    source = sys.argv[1] if len(sys.argv) > 1 else "dataset"
    target = sys.argv[2] if len(sys.argv) > 2 else "dataset_organized"
    
    prepare_dataset(source, target)


