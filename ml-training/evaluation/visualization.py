"""
Visualization helpers for explainability outputs.

Builds side-by-side figures: original image | saliency/Grad-CAM overlay |
class probability bars. Used by run_explainability.py and available for
the backend's /api/predict Grad-CAM response.
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
from PIL import Image

CLASS_NAMES = ["scab", "rust", "healthy"]
BAR_COLORS = ["#d9534f", "#f0ad4e", "#5cb85c"]


def plot_explanation(image, overlay, probabilities, predicted_idx,
                     title="Prediction Explanation", figsize=(15, 5),
                     save_path=None):
    """
    Create a 3-panel explanation figure.

    Args:
        image: PIL Image or (H, W, 3) uint8 array (original)
        overlay: (H, W, 3) uint8 array (heatmap blended on image)
        probabilities: (num_classes,) array of class probabilities
        predicted_idx: int index of predicted class
        title: figure suptitle
        save_path: optional path to save the figure

    Returns:
        matplotlib Figure
    """
    if isinstance(image, Image.Image):
        img_arr = np.asarray(image.convert("RGB"))
    else:
        img_arr = image

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    axes[0].imshow(img_arr)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title("Saliency / Grad-CAM Overlay")
    axes[1].axis("off")

    bars = axes[2].bar(CLASS_NAMES, probabilities, color=BAR_COLORS)
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("Probability")
    axes[2].set_title(f"Prediction: {CLASS_NAMES[predicted_idx]}")
    axes[2].set_xlabel("Class")
    for bar, prob in zip(bars, probabilities):
        axes[2].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(),
                     f"{prob:.2f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig


def collect_test_samples(test_dir, per_class=2):
    """
    Collect sample image paths from a processed test directory.

    Args:
        test_dir: path to .../processed/test containing class subfolders
        per_class: number of images per class

    Returns:
        list of Path objects
    """
    test_dir = Path(test_dir)
    samples = []
    for cls in CLASS_NAMES:
        cls_dir = test_dir / cls
        if cls_dir.exists():
            samples.extend(sorted(cls_dir.glob("*.jpg"))[:per_class])
    return samples


def save_overlay_png(overlay, path):
    """Save an overlay array as a PNG."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(path)
