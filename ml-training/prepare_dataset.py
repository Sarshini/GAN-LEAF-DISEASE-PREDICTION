"""
Prepare the Apple Leaf Disease Dataset for training
This script organizes the dataset into train/validation/test splits and resizes images.
"""

import os
import shutil
from pathlib import Path
from PIL import Image
import random
from tqdm import tqdm

# Configuration
SOURCE_PATH = Path("ml-training/datasets/Apple/data")
OUTPUT_PATH = Path("ml-training/datasets/Apple/processed")
ORIGINAL_PATH = Path("ml-training/datasets/Apple/original")

CLASS_NAMES = ["scab", "rust", "healthy"]
IMAGE_SIZE = 224
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}

# Set random seed for reproducibility
random.seed(42)

def prepare_dataset():
    """Prepare the dataset with train/validation/test splits."""
    
    print("=" * 60)
    print("DATASET PREPARATION")
    print("=" * 60)
    
    # Create output directories
    for split in ["train", "validation", "test"]:
        for class_name in CLASS_NAMES:
            (OUTPUT_PATH / split / class_name).mkdir(parents=True, exist_ok=True)
    
    # Copy original dataset for reference
    if ORIGINAL_PATH.exists():
        shutil.rmtree(ORIGINAL_PATH)
    shutil.copytree(SOURCE_PATH, ORIGINAL_PATH)
    print(f"[INFO] Original dataset copied to: {ORIGINAL_PATH}")
    
    # Process each class
    total_stats = {
        "train": 0,
        "validation": 0,
        "test": 0
    }
    
    for class_name in CLASS_NAMES:
        print(f"\n[PROCESSING] Class: {class_name}")
        
        class_path = SOURCE_PATH / class_name
        
        # Get all image files (case-insensitive)
        image_files = []
        for ext in IMAGE_EXTENSIONS:
            image_files.extend(class_path.glob(f"*{ext}"))
            image_files.extend(class_path.glob(f"*{ext.upper()}"))
        
        # Remove duplicates (same file with different case)
        seen = set()
        unique_files = []
        for f in image_files:
            lower_name = f.name.lower()
            if lower_name not in seen:
                seen.add(lower_name)
                unique_files.append(f)
        
        print(f"   Unique images found: {len(unique_files)}")
        
        # Shuffle for random split
        random.shuffle(unique_files)
        
        # Calculate split sizes
        n_total = len(unique_files)
        n_train = int(n_total * TRAIN_SPLIT)
        n_val = int(n_total * VAL_SPLIT)
        n_test = n_total - n_train - n_val
        
        print(f"   Train: {n_train} ({TRAIN_SPLIT*100:.0f}%)")
        print(f"   Validation: {n_val} ({VAL_SPLIT*100:.0f}%)")
        print(f"   Test: {n_test} ({TEST_SPLIT*100:.0f}%)")
        
        # Split data
        train_files = unique_files[:n_train]
        val_files = unique_files[n_train:n_train + n_val]
        test_files = unique_files[n_train + n_val:]
        
        # Process and copy files
        for split, files in [("train", train_files), ("validation", val_files), ("test", test_files)]:
            print(f"   Processing {split} split...")
            
            for img_path in tqdm(files, desc=f"   {split}", leave=False):
                try:
                    # Open and resize image
                    with Image.open(img_path) as img:
                        # Convert to RGB if necessary
                        if img.mode != 'RGB':
                            img = img.convert('RGB')
                        
                        # Resize to 224x224
                        img_resized = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
                        
                        # Save to output
                        output_filename = f"{img_path.stem}.jpg"
                        output_path = OUTPUT_PATH / split / class_name / output_filename
                        img_resized.save(output_path, 'JPEG', quality=95)
                        total_stats[split] += 1
                        
                except Exception as e:
                    print(f"   [ERROR] Failed to process {img_path}: {e}")
    
    # Summary
    print("\n" + "=" * 60)
    print("PREPARATION SUMMARY")
    print("=" * 60)
    print(f"Total train images: {total_stats['train']}")
    print(f"Total validation images: {total_stats['validation']}")
    print(f"Total test images: {total_stats['test']}")
    print(f"Total processed: {sum(total_stats.values())}")
    print(f"\nOutput directory: {OUTPUT_PATH}")
    
    # Verify each split
    print("\n[VERIFICATION] Verifying split contents:")
    for split in ["train", "validation", "test"]:
        for class_name in CLASS_NAMES:
            count = len(list((OUTPUT_PATH / split / class_name).glob("*.jpg")))
            print(f"   {split}/{class_name}: {count} images")
    
    return OUTPUT_PATH

if __name__ == "__main__":
    prepare_dataset()
