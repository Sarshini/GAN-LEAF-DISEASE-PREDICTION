"""
Scikit-learn based ML model for Apple Leaf Disease Classification
Uses traditional image features as an alternative to Deep Learning
due to system Application Control policy restrictions on PyTorch/TensorFlow.
"""

import numpy as np
import cv2
from pathlib import Path
from PIL import Image
import pickle
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# NOTE: sklearn imports are deferred to train_classifier() because some
# compiled sklearn extensions are blocked by the system Application
# Control policy. Feature-extraction helpers below are pure
# NumPy/OpenCV/Pillow and work without sklearn.

# Configuration
DATA_DIR = Path("ml-training/datasets/Apple/processed")
CHECKPOINT_DIR = Path("ml-training/checkpoints")
REPORTS_DIR = Path("ml-training/reports")

CLASS_NAMES = ["scab", "rust", "healthy"]
NUM_CLASSES = 3
IMAGE_SIZE = 224


def extract_color_histogram(image, bins=32):
    """Extract color histogram features from an image."""
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    img_array = np.array(image)
    
    # Calculate histograms for each channel
    hist_r = cv2.calcHist([img_array], [0], None, [bins], [0, 256])
    hist_g = cv2.calcHist([img_array], [1], None, [bins], [0, 256])
    hist_b = cv2.calcHist([img_array], [2], None, [bins], [0, 256])
    
    # Normalize histograms
    hist_r = hist_r.flatten() / (hist_r.sum() + 1e-7)
    hist_g = hist_g.flatten() / (hist_g.sum() + 1e-7)
    hist_b = hist_b.flatten() / (hist_b.sum() + 1e-7)
    
    # Concatenate histograms
    features = np.concatenate([hist_r, hist_g, hist_b])
    
    return features


def extract_texture_features(image):
    """Extract texture features using Local Binary Pattern approximation."""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    img_array = np.array(image)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # Simple texture features: variance and standard deviation
    texture_features = [
        np.var(gray),
        np.std(gray),
        np.mean(gray),
        np.median(gray)
    ]
    
    return np.array(texture_features)


def extract_edge_features(image):
    """Extract edge density features."""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    img_array = np.array(image)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # Canny edge detection
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
    
    return np.array([edge_density])


def extract_statistical_features(image):
    """Extract statistical features from image channels."""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    img_array = np.array(image)
    
    features = []
    for channel in range(3):
        channel_data = img_array[:, :, channel].flatten()
        features.extend([
            np.mean(channel_data),
            np.std(channel_data),
            np.median(channel_data),
            np.percentile(channel_data, 25),
            np.percentile(channel_data, 75)
        ])
    
    return np.array(features)


def extract_all_features(image):
    """Extract all features and combine them."""
    color_hist = extract_color_histogram(image, bins=16)
    texture = extract_texture_features(image)
    edges = extract_edge_features(image)
    stats = extract_statistical_features(image)
    
    return np.concatenate([color_hist, texture, edges, stats])


def load_dataset(split="train"):
    """Load images and labels for a given split."""
    images = []
    labels = []
    
    split_dir = DATA_DIR / split
    
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = split_dir / class_name
        if not class_dir.exists():
            continue
        
        image_files = list(class_dir.glob("*.jpg"))
        
        for img_path in tqdm(image_files, desc=f"Loading {split}/{class_name}"):
            try:
                image = Image.open(img_path)
                features = extract_all_features(image)
                images.append(features)
                labels.append(class_idx)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
    
    return np.array(images), np.array(labels)


def train_classifier():
    """Train a scikit-learn classifier."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

    # Create directories
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("TRAINING SCIKIT-LEARN CLASSIFIER")
    print("=" * 60)
    print("\nNote: Using scikit-learn as alternative to PyTorch due to")
    print("system Application Control policy restrictions on deep learning DLLs.\n")
    
    # Load training data
    print("[INFO] Loading training data...")
    X_train, y_train = load_dataset("train")
    print(f"[INFO] Training samples: {len(X_train)}")
    
    # Load validation data
    print("[INFO] Loading validation data...")
    X_val, y_val = load_dataset("validation")
    print(f"[INFO] Validation samples: {len(X_val)}")
    
    # Load test data
    print("[INFO] Loading test data...")
    X_test, y_test = load_dataset("test")
    print(f"[INFO] Test samples: {len(X_test)}")
    
    # Standardize features
    print("[INFO] Standardizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest classifier
    print("[INFO] Training Random Forest classifier...")
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train_scaled, y_train)
    
    # Evaluate on validation set
    print("[INFO] Evaluating on validation set...")
    val_pred = clf.predict(X_val_scaled)
    val_acc = accuracy_score(y_val, val_pred)
    print(f"Validation Accuracy: {val_acc:.4f}")
    
    # Evaluate on test set
    print("[INFO] Evaluating on test set...")
    test_pred = clf.predict(X_test_scaled)
    test_acc = accuracy_score(y_test, test_pred)
    print(f"Test Accuracy: {test_acc:.4f}")
    
    # Classification report
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT (TEST SET)")
    print("=" * 60)
    report = classification_report(y_test, test_pred, target_names=CLASS_NAMES)
    print(report)
    
    # Save classification report
    report_path = REPORTS_DIR / "classification_report.txt"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\n[INFO] Classification report saved to: {report_path}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, test_pred)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    cm_path = REPORTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Confusion matrix saved to: {cm_path}")
    
    # Save model and scaler
    model_data = {
        "classifier": clf,
        "scaler": scaler,
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "feature_dim": X_train.shape[1],
        "test_accuracy": float(test_acc),
        "validation_accuracy": float(val_acc)
    }
    
    checkpoint_path = CHECKPOINT_DIR / "sklearn_classifier.pkl"
    with open(checkpoint_path, "wb") as f:
        pickle.dump(model_data, f)
    print(f"[INFO] Model saved to: {checkpoint_path}")
    
    # Save metrics
    metrics = {
        "test_accuracy": float(test_acc),
        "validation_accuracy": float(val_acc),
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "num_train_samples": len(X_train),
        "num_val_samples": len(X_val),
        "num_test_samples": len(X_test),
        "feature_dim": int(X_train.shape[1])
    }
    
    metrics_path = REPORTS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] Metrics saved to: {metrics_path}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)
    
    return model_data


if __name__ == "__main__":
    train_classifier()
