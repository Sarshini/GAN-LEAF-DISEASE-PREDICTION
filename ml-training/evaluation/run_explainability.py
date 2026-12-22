"""
Phase 6 runner: Explainable AI outputs for the trained classifier.

Produces, for sample test images:
  - Original | overlay | probabilities figures  -> reports/explanations/
  - Raw overlay PNGs                             -> reports/explanations/overlays/
  - An explainability_results.json summary

Method selection:
  1. If a trained DenseNet121 checkpoint exists AND torch imports,
     true Grad-CAM (evaluation/gradcam.py) is used.
  2. Otherwise, occlusion-sensitivity saliency maps
     (evaluation/occlusion_cam.py) are generated for the
     scikit-learn model that is actually deployed in this environment.

Run from the project root:
    python ml-training/evaluation/run_explainability.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).parent.parent))

from evaluation.visualization import (
    plot_explanation, collect_test_samples, save_overlay_png, CLASS_NAMES,
)

REPORTS_DIR = Path("ml-training/reports/explanations")
TEST_DIR = Path("ml-training/datasets/Apple/processed/test")
DENSE_NET_CHECKPOINT = Path("ml-training/checkpoints/best_classifier.pth")
SKLEARN_CHECKPOINT = Path("ml-training/checkpoints/sklearn_classifier.pkl")
PER_CLASS = 2


def torch_gradcam_available():
    """True if a DenseNet checkpoint exists and torch can be imported."""
    if not DENSE_NET_CHECKPOINT.exists():
        return False
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return True
    except Exception:
        return False


def run_with_gradcam(samples):
    """Generate true Grad-CAM explanations using the DenseNet model."""
    from evaluation.gradcam import generate_gradcam_examples, preprocess_image, load_torch_model, find_target_layer, GradCAM, overlay_heatmap
    import torch

    model, device = load_torch_model(DENSE_NET_CHECKPOINT)
    explainer = GradCAM(model, find_target_layer(model))

    results = []
    for image_path in samples:
        try:
            image = Image.open(image_path).convert("RGB")
            tensor = preprocess_image(image, torch).to(device)
            heatmap, probs, pred_idx = explainer.explain(tensor)
            overlay = overlay_heatmap(image, heatmap)

            fig_path = REPORTS_DIR / f"explanation_{image_path.stem}.png"
            plot_explanation(image, overlay, probs, pred_idx,
                             title=f"Grad-CAM Explanation - {image_path.name}",
                             save_path=fig_path)
            overlay_path = REPORTS_DIR / "overlays" / f"{image_path.stem}.png"
            save_overlay_png(overlay, overlay_path)

            results.append({
                "image": str(image_path),
                "method": "gradcam",
                "predicted": CLASS_NAMES[pred_idx],
                "probabilities": [float(p) for p in probs],
                "figure": str(fig_path),
                "overlay": str(overlay_path),
            })
            print(f"[Grad-CAM] {image_path.name} -> {CLASS_NAMES[pred_idx]}")
        except Exception as e:
            print(f"[Grad-CAM] failed on {image_path}: {e}")
            results.append({"image": str(image_path), "method": "gradcam",
                            "error": str(e)})
    return results


def run_with_occlusion(samples):
    """Generate occlusion-sensitivity explanations for the sklearn model."""
    from evaluation.occlusion_cam import load_model, occlusion_sensitivity, overlay_on_image

    if not SKLEARN_CHECKPOINT.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {SKLEARN_CHECKPOINT}")

    model_data = load_model(SKLEARN_CHECKPOINT)
    results = []
    for image_path in samples:
        try:
            image = Image.open(image_path).convert("RGB")
            saliency, probs, pred_idx = occlusion_sensitivity(model_data, image)
            overlay = overlay_on_image(image, saliency)

            fig_path = REPORTS_DIR / f"explanation_{image_path.stem}.png"
            plot_explanation(image, overlay, probs, pred_idx,
                             title=f"Occlusion Sensitivity - {image_path.name}",
                             save_path=fig_path)
            overlay_path = REPORTS_DIR / "overlays" / f"{image_path.stem}.png"
            save_overlay_png(overlay, overlay_path)

            results.append({
                "image": str(image_path),
                "method": "occlusion_sensitivity",
                "predicted": CLASS_NAMES[pred_idx],
                "probabilities": [float(p) for p in probs],
                "figure": str(fig_path),
                "overlay": str(overlay_path),
            })
            print(f"[Occlusion] {image_path.name} -> {CLASS_NAMES[pred_idx]} "
                  f"(conf {probs[pred_idx]:.3f})")
        except Exception as e:
            print(f"[Occlusion] failed on {image_path}: {e}")
            results.append({"image": str(image_path),
                            "method": "occlusion_sensitivity",
                            "error": str(e)})
    return results


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    samples = collect_test_samples(TEST_DIR, per_class=PER_CLASS)
    if not samples:
        print(f"[ERROR] No test images found under {TEST_DIR}")
        sys.exit(1)
    print(f"[INFO] Explaining {len(samples)} sample images")

    if torch_gradcam_available():
        print("[INFO] Using Grad-CAM (DenseNet121 + PyTorch)")
        results = run_with_gradcam(samples)
        method = "gradcam"
    else:
        print("[INFO] PyTorch unavailable or DenseNet checkpoint missing; "
              "falling back to occlusion-sensitivity maps (sklearn model)")
        results = run_with_occlusion(samples)
        method = "occlusion_sensitivity"

    summary = {
        "method": method,
        "num_images": len(results),
        "results": results,
        "note": ("Occlusion sensitivity is a model-agnostic explanation, "
                 "not a true Grad-CAM heatmap." if method != "gradcam" else
                 "Grad-CAM heatmaps highlight regions that activated the "
                 "predicted class."),
    }
    summary_path = REPORTS_DIR / "explainability_results.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[INFO] Results saved to {summary_path}")
    print(f"[INFO] Figures saved under {REPORTS_DIR}")


if __name__ == "__main__":
    main()
