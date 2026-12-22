"""
Occlusion-sensitivity saliency maps for the scikit-learn classifier.

PyTorch/Grad-CAM is blocked by the system Application Control policy in
this environment, so this module provides a model-agnostic explanation:
a grey patch is slid over the image and the drop in predicted-class
probability is recorded at each location. Regions whose occlusion most
reduces the class probability are highlighted.

This is an *occlusion sensitivity* map, not a true Grad-CAM heatmap. It
answers the same question -- "which pixels drove this prediction?" --
for a model that exposes only predict_proba().

It is a visualization aid only, not a medical or scientific proof of
disease location.
"""

import sys
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

sys.path.append(str(Path(__file__).parent.parent))
from classification.sklearn_model import extract_all_features

try:
    from evaluation._sklearn_compat import load_pickle_compat, to_pure_predictor
except ImportError:  # when run as a script from inside evaluation/
    sys.path.insert(0, str(Path(__file__).parent))
    from _sklearn_compat import load_pickle_compat, to_pure_predictor

CLASS_NAMES = ["scab", "rust", "healthy"]
IMAGE_SIZE = 224

# Occlusion grid parameters
PATCH_SIZE = 28      # side length of the occluding patch (pixels)
STRIDE = 14          # step between patch positions


def load_model(checkpoint_path=None):
    """
    Load the trained scikit-learn model bundle.

    Uses the compatibility unpickler because sklearn's compiled tree
    extension is blocked by the system Application Control policy; the
    returned classifier/scaler are pure-NumPy predictors with the same
    predict_proba/transform interface.
    """
    if checkpoint_path is None:
        checkpoint_path = Path("ml-training/checkpoints/sklearn_classifier.pkl")
    model_data = load_pickle_compat(checkpoint_path)
    return to_pure_predictor(model_data)


def _predict_proba(model_data, pil_image):
    """Return class probabilities for a PIL image."""
    features = extract_all_features(pil_image)
    scaled = model_data["scaler"].transform([features])
    return model_data["classifier"].predict_proba(scaled)[0]


def occlusion_sensitivity(model_data, image, class_idx=None,
                          patch_size=PATCH_SIZE, stride=STRIDE):
    """
    Compute an occlusion-sensitivity saliency map.

    Args:
        model_data: dict loaded by load_model()
        image: PIL Image (any size; resized internally to IMAGE_SIZE)
        class_idx: class to explain; defaults to the model's prediction
        patch_size: occluder side length in pixels
        stride: step between occluder positions

    Returns:
        saliency: (IMAGE_SIZE, IMAGE_SIZE) float32 in [0, 1]
        probabilities: (num_classes,) float array
        predicted_idx: int
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    img_arr = np.asarray(image).copy()

    base_probs = _predict_proba(model_data, image)
    predicted_idx = int(np.argmax(base_probs)) if class_idx is None else class_idx
    baseline = base_probs[predicted_idx]

    h, w = IMAGE_SIZE, IMAGE_SIZE
    grid_h = max(1, (h - patch_size) // stride + 1)
    grid_w = max(1, (w - patch_size) // stride + 1)
    saliency = np.zeros((grid_h, grid_w), dtype=np.float32)

    # Occluder: neutral gray matching the dataset's typical background
    occluder = np.full((patch_size, patch_size, 3), 128, dtype=np.uint8)

    for gy in range(grid_h):
        for gx in range(grid_w):
            y0 = gy * stride
            x0 = gx * stride
            occluded = img_arr.copy()
            occluded[y0:y0 + patch_size, x0:x0 + patch_size] = occluder
            probs = _predict_proba(model_data, Image.fromarray(occluded))
            # Importance = how much occluding this patch hurts the target class
            saliency[gy, gx] = baseline - probs[predicted_idx]

    # Upsample grid to full resolution
    saliency = cv2.resize(saliency, (w, h), interpolation=cv2.INTER_CUBIC)
    saliency = np.clip(saliency, 0, None)
    if saliency.max() > 0:
        saliency = saliency / saliency.max()
    else:
        saliency = np.zeros_like(saliency)

    return saliency.astype(np.float32), base_probs, predicted_idx


def apply_colormap(saliency, alpha=0.45):
    """
    Convert a saliency map to a colorized overlay on a neutral background.

    Returns (H, W, 3) uint8 RGB array (heatmap only, no base image).
    Use overlay_on_image() to blend with an actual image.
    """
    heat = np.uint8(255 * saliency)
    colored = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return colored


def overlay_on_image(image, saliency, alpha=0.45):
    """Blend a saliency heatmap over the image. Returns uint8 RGB array."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    img_arr = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE)))
    heat = apply_colormap(saliency)
    return cv2.addWeighted(img_arr, 1 - alpha, heat, alpha, 0)


def explain_image(model_data, image_path, output_path=None, alpha=0.45):
    """
    Full pipeline: load image -> saliency map -> overlay -> optional save.

    Returns dict with saliency, probabilities, predicted class, overlay array.
    """
    image = Image.open(image_path).convert("RGB")
    saliency, probs, pred_idx = occlusion_sensitivity(model_data, image)
    overlay = overlay_on_image(image, saliency, alpha=alpha)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(output_path)

    return {
        "saliency": saliency,
        "probabilities": probs,
        "predicted_idx": pred_idx,
        "predicted": CLASS_NAMES[pred_idx],
        "overlay": overlay,
    }


if __name__ == "__main__":
    model_data = load_model()
    test_dir = Path("ml-training/datasets/Apple/processed/test")
    out_dir = Path("ml-training/reports/occlusion_examples")
    out_dir.mkdir(parents=True, exist_ok=True)

    for cls in CLASS_NAMES:
        cls_dir = test_dir / cls
        if not cls_dir.exists():
            continue
        img = sorted(cls_dir.glob("*.jpg"))[0]
        res = explain_image(model_data, img, out_dir / f"occlusion_{cls}.png")
        print(f"{cls}: predicted={res['predicted']} "
              f"probs={np.round(res['probabilities'], 3)}")
