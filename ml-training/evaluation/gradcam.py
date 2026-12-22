"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for DenseNet121.

Generates visual explanations showing which regions of an input image
influenced the model's prediction for a given class.

NOTE: This module requires PyTorch/Torchvision. On systems where the
Application Control policy blocks torch DLLs, use
``evaluation/occlusion_cam.py`` instead, which produces an equivalent
occlusion-sensitivity saliency map for the scikit-learn model.

Grad-CAM is a visualization aid only. It is NOT a medical or scientific
proof of disease location.
"""

import numpy as np
import cv2
from pathlib import Path
from PIL import Image

CLASS_NAMES = ["scab", "rust", "healthy"]
IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _import_torch():
    """Import torch/torchvision, raising a clear error if unavailable."""
    try:
        import torch
        import torchvision
        return torch, torchvision
    except Exception as e:
        raise RuntimeError(
            "PyTorch is not usable in this environment "
            f"({e}). Use occlusion_cam.py for the scikit-learn model."
        ) from e


def preprocess_image(image, torch):
    """
    Preprocess a PIL image into a normalized torch tensor.

    Matches the validation/test transforms in classification/dataset.py.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    return tensor


def load_torch_model(checkpoint_path, num_classes=3, device=None):
    """
    Load a trained DenseNet121Classifier checkpoint.

    Expects checkpoint dict with 'model_state_dict' (as saved by
    classification/train_classifier.py) or a raw state dict.
    """
    torch, _ = _import_torch()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    import sys
    sys.path.append(str(Path(__file__).parent.parent))
    from classification.model import create_model

    model = create_model(num_classes=num_classes, pretrained=False, device=device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


def find_target_layer(model):
    """
    Locate the last convolutional layer of DenseNet121.

    For torchvision DenseNet121, ``model.model.features.norm5`` is the
    final normalization layer applied to the last dense block's feature
    maps -- the standard Grad-CAM target for this architecture.
    """
    densenet = model.model if hasattr(model, "model") else model
    features = densenet.features
    # Walk backwards to the last normalization layer on the final feature maps
    for module in reversed(list(features.children())):
        if "Norm" in module.__class__.__name__ or "norm" in module._get_name().lower():
            return module
    return features[-1]


class GradCAM:
    """
    Grad-CAM explainer for a PyTorch classifier.

    Usage:
        cam = GradCAM(model, target_layer)
        heatmap, probs, pred_idx = cam.explain(image_tensor, class_idx=None)
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def explain(self, image_tensor, class_idx=None):
        """
        Compute the Grad-CAM heatmap for an input tensor.

        Args:
            image_tensor: (1, 3, H, W) normalized torch tensor on model device.
            class_idx: class index to explain; defaults to the argmax prediction.

        Returns:
            heatmap: (H, W) float32 array in [0, 1]
            probabilities: (num_classes,) numpy array
            predicted_idx: int
        """
        torch, _ = _import_torch()
        self.model.zero_grad()
        self.activations = None
        self.gradients = None

        # Enable gradients for input
        image_tensor.requires_grad_(True)
        logits = self.model(image_tensor)
        probs = torch.softmax(logits, dim=1)
        predicted_idx = int(torch.argmax(logits, dim=1).item()) if class_idx is None else class_idx

        # Backpropagate the score for the target class
        one_hot = torch.zeros_like(logits)
        one_hot[0, predicted_idx] = 1.0
        logits.backward(gradient=one_hot)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        # Global-average-pool gradients over spatial dims -> neuron weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1)  # (1, H', W')
        cam = torch.relu(cam)

        # Normalize to [0, 1]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        heatmap = cam.squeeze().cpu().numpy()

        # Resize to input resolution
        heatmap = cv2.resize(heatmap, (IMAGE_SIZE, IMAGE_SIZE))
        heatmap = np.clip(heatmap, 0, 1)

        return heatmap, probs.squeeze().detach().cpu().numpy(), predicted_idx


def overlay_heatmap(image, heatmap, alpha=0.45):
    """
    Overlay a Grad-CAM heatmap on an image.

    Args:
        image: PIL Image or (H, W, 3) uint8 RGB array
        heatmap: (H, W) float array in [0, 1]
        alpha: blending factor

    Returns:
        blended: (H, W, 3) uint8 RGB array
    """
    if isinstance(image, Image.Image):
        img = np.asarray(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)))
    else:
        img = image

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)
    return blended


def generate_gradcam_examples(image_paths, checkpoint_path, output_dir, max_images=None):
    """
    Generate Grad-CAM visualizations for a list of image paths.

    Returns a list of dicts with per-image results. Skips images that fail.
    """
    torch, _ = _import_torch()
    model, device = load_torch_model(checkpoint_path)
    target_layer = find_target_layer(model)
    explainer = GradCAM(model, target_layer)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i, image_path in enumerate(image_paths):
        if max_images is not None and i >= max_images:
            break
        try:
            image = Image.open(image_path).convert("RGB")
            tensor = preprocess_image(image, torch).to(device)
            heatmap, probs, pred_idx = explainer.explain(tensor)

            blended = overlay_heatmap(image, heatmap)
            out_path = output_dir / f"gradcam_{Path(image_path).stem}.png"
            Image.fromarray(blended).save(out_path)

            results.append({
                "image": str(image_path),
                "predicted": CLASS_NAMES[pred_idx],
                "probabilities": probs.tolist(),
                "output": str(out_path),
            })
            print(f"[Grad-CAM] {Path(image_path).name} -> {CLASS_NAMES[pred_idx]} "
                  f"(conf {probs[pred_idx]:.3f}) saved to {out_path}")
        except Exception as e:
            print(f"[Grad-CAM] Failed on {image_path}: {e}")
            results.append({"image": str(image_path), "error": str(e)})

    return results


if __name__ == "__main__":
    checkpoint = Path("ml-training/checkpoints/best_classifier.pth")
    if not checkpoint.exists():
        print(f"[Grad-CAM] Checkpoint not found: {checkpoint}")
        print("[Grad-CAM] Train the DenseNet121 model first "
              "(classification/train_classifier.py).")
    else:
        test_dir = Path("ml-training/datasets/Apple/processed/test")
        sample_images = []
        for cls in CLASS_NAMES:
            cls_dir = test_dir / cls
            if cls_dir.exists():
                sample_images.extend(sorted(cls_dir.glob("*.jpg"))[:2])
        generate_gradcam_examples(sample_images, checkpoint,
                                  "ml-training/reports/gradcam_examples")
