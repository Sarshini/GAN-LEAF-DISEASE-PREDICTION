"""
Simulation-Based Data Augmentation for Apple Leaf Disease Images
Uses OpenCV and NumPy to generate synthetic lesion variations.
"""

import numpy as np
import cv2
from pathlib import Path
from PIL import Image
import random
from tqdm import tqdm
import json

# Configuration
TRAIN_DIR = Path("ml-training/datasets/Apple/processed/train")
AUGMENTED_DIR = Path("ml-training/datasets/Apple/augmented")
CLASS_NAMES = ["scab", "rust", "healthy"]

# Augmentation settings
NUM_AUGMENTED_PER_IMAGE = 2
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def segment_leaf(image):
    """Simple leaf segmentation using color thresholding."""
    # Convert to HSV
    hsv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2HSV)
    
    # Define green range for leaves
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    
    # Create mask
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Apply morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    return mask


def generate_lesion_mask(image_size, num_lesions=5, max_lesion_size=30):
    """Generate random lesion masks."""
    mask = np.zeros(image_size, dtype=np.uint8)
    
    for _ in range(num_lesions):
        # Random position
        x = random.randint(0, image_size[1] - 1)
        y = random.randint(0, image_size[0] - 1)
        
        # Random size
        radius = random.randint(5, max_lesion_size)
        
        # Draw ellipse
        cv2.circle(mask, (x, y), radius, 255, -1)
    
    # Apply Gaussian blur for smooth edges
    mask = cv2.GaussianBlur(mask, (15, 15), 0)
    mask = (mask > 127).astype(np.uint8) * 255
    
    return mask


def apply_lesion_texture(image, lesion_mask, lesion_type="scab"):
    """Apply lesion texture to the image based on type."""
    img_array = np.array(image).copy()
    
    # Create lesion mask as boolean
    mask_bool = lesion_mask > 127
    
    if lesion_type == "scab":
        # Scab: dark brown/black spots
        lesion_color = [40, 30, 20]  # Dark brown
    elif lesion_type == "rust":
        # Rust: orange-brown spots
        lesion_color = [180, 100, 50]  # Orange-brown
    else:
        # Default
        lesion_color = [100, 100, 100]
    
    # Blend lesion color with original
    for c in range(3):
        img_array[:, :, c][mask_bool] = (
            img_array[:, :, c][mask_bool] * 0.5 + lesion_color[c] * 0.5
        ).astype(np.uint8)
    
    return Image.fromarray(img_array)


def apply_color_variation(image, strength=0.3):
    """Apply HSV color variation."""
    img_array = np.array(image)
    hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    
    # Random brightness adjustment
    brightness_delta = random.uniform(-strength, strength)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * (1 + brightness_delta), 0, 255)
    
    # Random saturation adjustment
    saturation_delta = random.uniform(-strength, strength)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1 + saturation_delta), 0, 255)
    
    # Convert back to RGB
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    
    return Image.fromarray(result)


def apply_augmentation(image, class_name):
    """Apply augmentation based on class."""
    augmented_images = []
    
    # Apply color variation (all classes)
    aug1 = apply_color_variation(image, strength=0.2)
    augmented_images.append(aug1)
    
    # For disease classes, add lesion variations
    if class_name in ["scab", "rust"]:
        leaf_mask = segment_leaf(image)
        
        # Only add lesions within leaf area
        if np.sum(leaf_mask) > 1000:  # Sufficient leaf area
            lesion_mask = generate_lesion_mask(image.size, num_lesions=random.randint(3, 8))
            
            # Restrict lesions to leaf area
            combined_mask = cv2.bitwise_and(lesion_mask, leaf_mask)
            
            aug2 = apply_lesion_texture(image, combined_mask, class_name)
            augmented_images.append(aug2)
        else:
            # Fallback to another color variation
            aug2 = apply_color_variation(image, strength=0.4)
            augmented_images.append(aug2)
    else:
        # For healthy, apply another variation
        aug2 = apply_color_variation(image, strength=0.4)
        augmented_images.append(aug2)
    
    return augmented_images


def generate_augmented_dataset():
    """Generate augmented dataset."""
    
    # Create output directories
    for class_name in CLASS_NAMES:
        (AUGMENTED_DIR / class_name).mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("SIMULATION-BASED DATA AUGMENTATION")
    print("=" * 60)
    
    augmentation_stats = {
        "original_images": 0,
        "augmented_images": 0,
        "per_class": {}
    }
    
    # Process each class
    for class_name in CLASS_NAMES:
        print(f"\n[PROCESSING] Class: {class_name}")
        
        class_dir = TRAIN_DIR / class_name
        output_dir = AUGMENTED_DIR / class_name
        
        if not class_dir.exists():
            print(f"   [WARNING] Class directory not found: {class_dir}")
            continue
        
        image_files = list(class_dir.glob("*.jpg"))
        augmentation_stats["per_class"][class_name] = {
            "original": len(image_files),
            "augmented": 0
        }
        augmentation_stats["original_images"] += len(image_files)
        
        # Copy original images
        for img_path in tqdm(image_files, desc=f"   Copying {class_name}"):
            image = Image.open(img_path)
            output_path = output_dir / f"orig_{img_path.name}"
            image.save(output_path, "JPEG", quality=95)
        
        # Generate augmented images
        aug_count = 0
        for img_path in tqdm(image_files, desc=f"   Augmenting {class_name}"):
            image = Image.open(img_path)
            
            # Generate augmentations
            augmented = apply_augmentation(image, class_name)
            
            for i, aug_img in enumerate(augmented):
                aug_count += 1
                output_path = output_dir / f"aug_{img_path.stem}_{i}.jpg"
                aug_img.save(output_path, "JPEG", quality=95)
        
        augmentation_stats["per_class"][class_name]["augmented"] = aug_count
        augmentation_stats["augmented_images"] += aug_count
        
        print(f"   Original: {len(image_files)}")
        print(f"   Augmented: {aug_count}")
        print(f"   Total: {len(image_files) + aug_count}")
    
    # Save statistics
    stats_path = Path("ml-training/reports/augmentation_stats.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(stats_path, "w") as f:
        json.dump(augmentation_stats, f, indent=2)
    
    print("\n" + "=" * 60)
    print("AUGMENTATION SUMMARY")
    print("=" * 60)
    print(f"Total original images: {augmentation_stats['original_images']}")
    print(f"Total augmented images: {augmentation_stats['augmented_images']}")
    print(f"Total images after augmentation: {augmentation_stats['original_images'] + augmentation_stats['augmented_images']}")
    print(f"\nAugmented dataset saved to: {AUGMENTED_DIR}")
    print(f"Statistics saved to: {stats_path}")
    
    return augmentation_stats


if __name__ == "__main__":
    generate_augmented_dataset()
