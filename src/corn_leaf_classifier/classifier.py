"""Run inference with the original evaluation architecture and preprocessing."""
from pathlib import Path

from .checkpoint import CLASS_NAMES, resolve_checkpoint


def build_model():
    from torch import nn
    from torchvision import models

    # All parameters come from the trained checkpoint, not a network download.
    model = models.efficientnet_b0(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASS_NAMES))
    return model


def preprocess_image(path: Path):
    from PIL import Image, ImageOps
    from torchvision import models
    from torchvision.transforms import InterpolationMode

    transform = models.EfficientNet_B0_Weights.IMAGENET1K_V1.transforms(
        resize_size=256, crop_size=224, interpolation=InterpolationMode.BILINEAR
    )
    with Image.open(path) as raw:
        photo = ImageOps.exif_transpose(raw).convert("RGB")
        return transform(photo).unsqueeze(0)


class CornLeafClassifier:
    """Load the verified original model once and classify one or more local images."""

    def __init__(self, checkpoint: Path | None = None, device: str = "cpu"):
        path = resolve_checkpoint(checkpoint)
        import torch

        self.device = torch.device(device)
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use --device cpu.")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable; use --device cpu.")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (
            saved.get("architecture") != "efficientnet_b0"
            or tuple(saved.get("class_names", ())) != CLASS_NAMES
            or saved.get("epoch") != 16
        ):
            raise ValueError("Checkpoint metadata does not describe the evaluated model.")
        self.model = build_model()
        self.model.load_state_dict(saved["model_state"], strict=True)
        self.model.to(self.device).eval()

    def predict(self, image: Path) -> dict:
        import torch

        inputs = preprocess_image(image).to(self.device)
        with torch.inference_mode():
            scores = self.model(inputs).softmax(dim=1)[0].cpu().tolist()
        if not all(0 <= score <= 1 for score in scores):
            raise ValueError("Model returned invalid scores.")
        ranked = sorted(zip(CLASS_NAMES, scores), key=lambda pair: pair[1], reverse=True)
        return {
            "prediction": ranked[0][0],
            "model_scores": {label: score for label, score in ranked},
        }
