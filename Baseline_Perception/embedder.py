from __future__ import annotations

from typing import List
import numpy as np
import torch
import torch.nn.functional as F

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
    raise NotImplementedError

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
            p_crop = torch.from_numpy(crop).to(self.device)
            # Arrange to dimensions (3,H,W), type float32
            p_crop = p_crop.permute(2,0,1).float() / 255.0
            # Resize to chosen image_size
            p_crop = F.interpolate(p_crop.unsqueeze(0), size=(self.image_size, self.image_size),
                                   mode="bilinear", align_corners=False)[0]

            # Normalize using ImageNet mean and std
            p_crop = (p_crop - self.mean) / self.std

            process_crops.append(p_crop)

        # Compile the processed batch, dimensions (N,3,H,W)
        batch = torch.stack(process_crops, dim=0)
        return batch

    def embed(self, crops):
        batch = self._preprocess(crops)

        # Forward pass through frozen Backbone
        with torch.no_grad():
            embeddings = self.backbone(batch)

        # L2 Normalization (along embedding row)
        embeddings = embeddings / (embeddings.norm(dim=1, keepdim=True) + 1e-8)

        # For CPU use
        np_embeddings = embeddings.cpu().numpy().astype(np.float32)
        return np_embeddings