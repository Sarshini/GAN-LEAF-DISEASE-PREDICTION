"""
Explainable AI Module - Simplified Feature Importance Visualization
Since Grad-CAM requires PyTorch (blocked by system policy), this module
provides feature importance visualization using the scikit-learn model.
"""

import numpy as np
import cv2
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))
try:
    from _sklearn_compat import load_pickle_compat, to_pure_predictor
except ImportError:
    from evaluation._sklearn_compat import load_pickle_compat, to_pure_predictor
from classification.sklearn_model import (
    extract_color_histogram,
    extract_texture_features,
    extract_edge_features,
    extract_statistical_features,
    extract_all_features
)

# Configuration
CHECKPOINT_DIR = Path("ml-training/checkpoints")
REPORTS_DIR = Path("ml-training/reports")
CLASS_NAMES = ["scab", "rust", "healthy"]


def load_model():
    """Load the trained scikit-learn model."""
    checkpoint_path = CHECKPOINT_DIR / "sklearn_classifier.pkl"
    
    model_data = load_pickle_compat(checkpoint_path)
    return to_pure_predictor(model_data)


def create_feature_importance_heatmap(image, model_data):
    """
    Create a visualization showing which features contributed most to the prediction.
    This is a simplified alternative to Grad-CAM.
    """
    # Extract features
    features = extract_all_features(image)
    features_scaled = model_data["scaler"].transform([features])
    
    # Get feature importances from Random Forest
    classifier = model_data["classifier"]
    importances = classifier.feature_importances_
    
    # Get prediction
    prediction = classifier.predict(features_scaled)[0]
    probabilities = classifier.predict_proba(features_scaled)[0]
    
    # Create a visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    
    # Feature importance bar chart (top 20 features)
    top_indices = np.argsort(importances)[-20:][::-1]
    top_importances = importances[top_indices]
    top_feature_names = [f"Feature {i}" for i in top_indices]
    
    axes[1].barh(range(len(top_importances)), top_importances)
    axes[1].set_yticks(range(len(top_importances)))
    axes[1].set_yticklabels(top_feature_names)
    axes[1].set_xlabel("Importance")
    axes[1].set_title("Top 20 Feature Importances")
    axes[1].invert_yaxis()
    
    # Prediction probabilities
    axes[2].bar(CLASS_NAMES, probabilities, color=['red', 'orange', 'green'])
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("Probability")
    axes[2].set_title(f"Prediction: {CLASS_NAMES[prediction]}")
    axes[2].set_xlabel("Class")
    
    plt.tight_layout()
    
    return fig, prediction, probabilities


def create_saliency_map(image, model_data):
    """
    Create a simple saliency map showing regions of high edge density
    which often correspond to disease lesions.
    """
    # Convert to grayscale
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    img_array = np.array(image)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # Edge detection
    edges = cv2.Canny(gray, 100, 200)
    
    # Create heatmap
    heatmap = cv2.applyColorMap(edges, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Blend with original
    alpha = 0.4
    blended = cv2.addWeighted(img_array, 1-alpha, heatmap, alpha, 0)
    
    return Image.fromarray(blended)


def explain_prediction(image_path, model_data):
    """
    Generate explanation for a prediction.
    """
    # Load image
    image = Image.open(image_path)
    
    # Get prediction
    features = extract_all_features(image)
    features_scaled = model_data["scaler"].transform([features])
    classifier = model_data["classifier"]
    prediction = classifier.predict(features_scaled)[0]
    probabilities = classifier.predict_proba(features_scaled)[0]
    
    # Create saliency map
    saliency = create_saliency_map(image, model_data)
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    
    # Saliency map (edge-based)
    axes[1].imshow(saliency)
    axes[1].set_title("Edge Saliency Map")
    axes[1].axis("off")
    
    # Prediction probabilities
    colors = ['red', 'orange', 'green']
    bars = axes[2].bar(CLASS_NAMES, probabilities, color=colors)
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("Probability")
    axes[2].set_title(f"Prediction: {CLASS_NAMES[prediction]}")
    axes[2].set_xlabel("Class")
    
    # Add probability values on bars
    for bar, prob in zip(bars, probabilities):
        height = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2., height,
                    f'{prob:.2f}',
                    ha='center', va='bottom')
    
    plt.tight_layout()
    
    return fig, prediction, probabilities


def test_explainability():
    """Test the explainability module on sample images."""
    print("=" * 60)
    print("EXPLAINABLE AI - TESTING")
    print("=" * 60)
    
    # Load model
    print("[INFO] Loading model...")
    model_data = load_model()
    print(f"[INFO] Model loaded. Classes: {model_data['class_names']}")
    
    # Test on a sample image from each class
    test_dir = Path("ml-training/datasets/Apple/processed/test")
    
    for class_name in CLASS_NAMES:
        class_dir = test_dir / class_name
        if not class_dir.exists():
            continue
        
        # Get first image
        image_files = list(class_dir.glob("*.jpg"))
        if not image_files:
            continue
        
        image_path = image_files[0]
        print(f"\n[TEST] Processing {class_name}: {image_path.name}")
        
        # Generate explanation
        fig, prediction, probabilities = explain_prediction(image_path, model_data)
        
        # Save visualization
        output_path = REPORTS_DIR / f"explanation_{class_name}.png"
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        print(f"   Predicted: {CLASS_NAMES[prediction]}")
        print(f"   Probabilities: {probabilities}")
        print(f"   Visualization saved to: {output_path}")
    
    print("\n" + "=" * 60)
    print("EXPLAINABILITY TESTING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    test_explainability()
