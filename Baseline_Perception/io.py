from __future__ import annotations
from typing import Tuple
import numpy as np
from PIL import Image

def load_image(image_path: str) -> np.ndarray:
    """
    Load an image from disk and return as RGB uint8.

    Parameters
    ----------
    image_path : str
        Path to image on disk.

    Returns
    -------
    image : np.ndarray
        Shape (H, W, 3)
        dtype uint8
        RGB channel order

    Notes
    -----
    This function must be deterministic.
    No resizing here. Keep original resolution.
    """
    img = Image.open(image_path).convert('RGB')
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr