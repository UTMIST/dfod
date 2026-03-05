from __future__ import annotations

from typing import List
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.models as models
from torch import nn
from typing import Optional

_EMBEDDER_CACHE: dict[str, "Embedder"] = {}


def _normalize_device(device: str) -> str:
    d = (device or "cpu").lower().strip()
    if d == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return d


def _build_default_backbone() -> torch.nn.Module:
    """Default frozen feature backbone for Phase 1.

    We use ResNet-50 pretrained on ImageNet and remove the final classifier
    so the forward pass returns a (N, 2048) feature vector.
    """
    try:
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    except Exception:
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    backbone.fc = nn.Identity()
    return backbone


def _get_embedder(device: str, image_size: int = 224) -> "Embedder":
    d = _normalize_device(device)
    key = f"{d}:{image_size}"
    if key not in _EMBEDDER_CACHE:
        backbone = _build_default_backbone()
        _EMBEDDER_CACHE[key] = Embedder(backbone=backbone, image_size=image_size, device=d)
    return _EMBEDDER_CACHE[key]


def extract_embeddings(crops: List[np.ndarray], device: str) -> np.ndarray:
    """
    Extract frozen-backbone embeddings from crops.

    Parameters
    ----------
    crops : List[np.ndarray]
        List of RGB uint8 crops, variable size.
    device : str
        "cpu" or "cuda".

    Returns
    -------
    embeddings : np.ndarray
        Shape (N, D), dtype float32.
        Each row must be L2-normalized.

    Notes
    -----
    - This function owns resizing and normalization for the backbone.
    - Use eval mode, no gradients.
    - Embeddings must be deterministic for same crop input.
    """
    # Empty input is valid: return an empty (0, D) array.
    if len(crops) == 0:
        # For the default backbone, D = 2048
        return np.zeros((0, 2048), dtype=np.float32)

    # Basic input hygiene: ensure each crop is HxWx3 uint8.
    clean_crops: List[np.ndarray] = []
    for idx, c in enumerate(crops):
        if not isinstance(c, np.ndarray):
            raise TypeError(f"crop[{idx}] must be a numpy array")
        if c.ndim != 3 or c.shape[2] != 3:
            raise ValueError(f"crop[{idx}] must have shape (H, W, 3), got {c.shape}")
        if c.dtype != np.uint8:
            c = c.astype(np.uint8, copy=False)
        clean_crops.append(c)

    emb = _get_embedder(device=device, image_size=224)
    out = emb.embed(clean_crops)

    # Ensure float32 and 2D.
    out = np.asarray(out, dtype=np.float32)
    if out.ndim != 2:
        raise ValueError(f"embeddings must be 2D (N, D), got shape={out.shape}")

    # Safety: renormalize in numpy (should already be normalized in torch).
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    out = out / norms

    return out.astype(np.float32, copy=False)

# IMPLEMENTED EMBEDDER
class Embedder:
    def __init__(self, backbone, image_size=224, device="cuda"):
        self.backbone = backbone.to(device)
        self.backbone.eval()

        # Freeze the weights
        for param in self.backbone.parameters():
            param.requires_grad_(False)

        self.device = device
        self.image_size = image_size

        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)

    def _preprocess(self, crops):
        process_crops = []
        for crop in crops:
            p_crop = torch.from_numpy(crop.copy()).to(self.device)
            # Arrange to dimensions (3,H,W), type float32
            p_crop = p_crop.permute(2,0,1).float() / 255.0
            # Resize to chosen image_size
            p_crop = F.interpolate(p_crop.unsqueeze(0), size=(self.image_size, self.image_size),
                                   mode="bilinear", align_corners=False)[0]
            p_crop = p_crop.contiguous()

            # Normalize using ImageNet mean and std
            p_crop = (p_crop - self.mean[0]) / self.std[0]

            process_crops.append(p_crop)

        # Compile the processed batch, dimensions (N,3,H,W)
        batch = torch.stack(process_crops, dim=0)
        return batch

    def embed(self, crops):
        batch = self._preprocess(crops)

        # Forward pass through frozen Backbone
        with torch.no_grad():
            embeddings = self.backbone(batch)
            if embeddings.ndim == 4:
                # Global average pool if a conv feature map accidentally comes out.
                embeddings = embeddings.mean(dim=(2, 3))

        # L2 Normalization (along embedding row)
        embeddings = embeddings / (embeddings.norm(dim=1, keepdim=True) + 1e-8)

        # For CPU use
        np_embeddings = embeddings.cpu().numpy().astype(np.float32)
        return np_embeddings
