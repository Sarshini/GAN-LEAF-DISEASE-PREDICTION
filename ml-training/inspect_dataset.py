"""
Inspect the Apple Leaf Disease Dataset
This script analyzes the dataset structure, counts images, and checks for corrupted files.
"""

import os
from pathlib import Path
from PIL import Image
import json

# Dataset configuration
DATASET_PATH = Path("ml-training/datasets/Apple/data")
CLASS_NAMES = ["scab", "rust", "healthy"]
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}

def inspect_dataset():
    """Inspect the dataset and gather statistics."""
    
    print("=" * 60)
    print("DATASET INSPECTION REPORT")
    print("=" * 60)
    
    dataset_info = {
        "source": "Kaggle Apple Leaf Disease Dataset (nirmalsankalana/apple-leaf-disease-dataset)",
        "total_images": 0,
        "classes": {},
        "corrupted_images": [],
        "image_formats": set(),
        "image_dimensions": set()
    }
    
    # Check each class directory
    for class_name in CLASS_NAMES:
        class_path = DATASET_PATH / class_name
        
        if not class_path.exists():
            print(f"[WARNING] Class directory not found: {class_name}")
            continue
        
        # Get all image files
        image_files = []
        for ext in IMAGE_EXTENSIONS:
            image_files.extend(class_path.glob(f"*{ext}"))
            image_files.extend(class_path.glob(f"*{ext.upper()}"))
        
        # Check for corrupted images
        valid_images = []
        corrupted_files = []
        
        for img_path in image_files:
            try:
                with Image.open(img_path) as img:
                    img.verify()
                    # Re-open to check dimensions
                    with Image.open(img_path) as img2:
                        dataset_info["image_dimensions"].add(img2.size)
                        dataset_info["image_formats"].add(img2.format)
                valid_images.append(img_path)
            except Exception as e:
                corrupted_files.append(str(img_path))
                dataset_info["corrupted_images"].append({
                    "path": str(img_path),
                    "error": str(e)
                })
        
        dataset_info["classes"][class_name] = {
            "total_files": len(image_files),
            "valid_images": len(valid_images),
            "corrupted_images": len(corrupted_files)
        }
        dataset_info["total_images"] += len(valid_images)
        
        print(f"\n[CLASS] {class_name}")
        print(f"   Total files found: {len(image_files)}")
        print(f"   Valid images: {len(valid_images)}")
        print(f"   Corrupted images: {len(corrupted_files)}")
        
        if corrupted_files:
            print(f"   [WARNING] Corrupted files:")
            for file in corrupted_files[:5]:  # Show first 5
                print(f"      - {file}")
            if len(corrupted_files) > 5:
                print(f"      ... and {len(corrupted_files) - 5} more")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total valid images: {dataset_info['total_images']}")
    print(f"Image formats found: {', '.join(dataset_info['image_formats'])}")
    print(f"Image dimensions found: {len(dataset_info['image_dimensions'])} unique size(s)")
    
    if dataset_info['image_dimensions']:
        print("Sample dimensions:")
        for dim in list(dataset_info['image_dimensions'])[:5]:
            print(f"  - {dim[0]}x{dim[1]}")
    
    print(f"Total corrupted images: {len(dataset_info['corrupted_images'])}")
    
    # Save report
    report_path = Path("ml-training/reports/dataset_inspection.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert sets to lists for JSON serialization
    dataset_info["image_formats"] = list(dataset_info["image_formats"])
    dataset_info["image_dimensions"] = [list(d) for d in dataset_info["image_dimensions"]]
    
    with open(report_path, 'w') as f:
        json.dump(dataset_info, f, indent=2)
    
    print(f"\n[REPORT] Report saved to: {report_path}")
    
    return dataset_info

if __name__ == "__main__":
    inspect_dataset()
