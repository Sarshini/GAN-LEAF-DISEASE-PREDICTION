"""
PyTorch Dataset and DataLoader for Apple Leaf Disease Classification
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from PIL import Image
import numpy as np

# Configuration
CLASS_NAMES = ["scab", "rust", "healthy"]
NUM_CLASSES = 3
IMAGE_SIZE = 224
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


class AppleLeafDataset(Dataset):
    """Custom PyTorch Dataset for Apple Leaf Disease images."""
    
    def __init__(self, root_dir, split="train", transform=None):
        """
        Args:
            root_dir (str): Root directory containing train/validation/test splits
            split (str): One of 'train', 'validation', or 'test'
            transform (callable, optional): Optional transform to be applied
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        
        # Load image paths and labels
        self.samples = []
        self._load_dataset()
        
    def _load_dataset(self):
        """Load all image paths and their corresponding labels."""
        split_dir = self.root_dir / self.split
        
        if not split_dir.exists():
            raise ValueError(f"Split directory not found: {split_dir}")
        
        for class_name in CLASS_NAMES:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                continue
            
            # Get all JPG images
            image_files = list(class_dir.glob("*.jpg"))
            
            for img_path in image_files:
                self.samples.append({
                    "path": str(img_path),
                    "label": CLASS_TO_IDX[class_name],
                    "class_name": class_name
                })
        
        print(f"[INFO] Loaded {len(self.samples)} images for {self.split} split")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """Get a single sample from the dataset."""
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample["path"]).convert("RGB")
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return {
            "image": image,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "class_name": sample["class_name"]
        }


def get_train_transforms():
    """Get training-only data augmentation transforms."""
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet means
            std=[0.229, 0.224, 0.225]    # ImageNet stds
        )
    ])


def get_val_test_transforms():
    """Get validation and test transforms (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def get_dataloaders(data_dir, batch_size=32, num_workers=4):
    """
    Create train, validation, and test dataloaders.
    
    Args:
        data_dir (str): Path to the processed dataset directory
        batch_size (int): Batch size for training
        num_workers (int): Number of worker processes for data loading
    
    Returns:
        dict: Dictionary containing train, val, and test dataloaders
    """
    dataloaders = {}
    
    # Train dataset with augmentation
    train_dataset = AppleLeafDataset(
        data_dir,
        split="train",
        transform=get_train_transforms()
    )
    dataloaders["train"] = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Validation dataset without augmentation
    val_dataset = AppleLeafDataset(
        data_dir,
        split="validation",
        transform=get_val_test_transforms()
    )
    dataloaders["validation"] = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Test dataset without augmentation
    test_dataset = AppleLeafDataset(
        data_dir,
        split="test",
        transform=get_val_test_transforms()
    )
    dataloaders["test"] = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloaders


if __name__ == "__main__":
    # Test the dataset
    data_dir = "ml-training/datasets/Apple/processed"
    
    train_loader = get_dataloaders(data_dir, batch_size=16, num_workers=0)["train"]
    
    print("[TEST] Testing dataset...")
    for batch in train_loader:
        print(f"   Batch images shape: {batch['image'].shape}")
        print(f"   Batch labels: {batch['label']}")
        print(f"   Batch class names: {batch['class_name']}")
        break
