from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
from PIL import Image


def load_image(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr


def make_crop_reference(
    image_path: str,
    box: List[int],
    origin: str,
    label: str | None = None,
) -> str:
    payload: Dict[str, object] = {
        "image_path": str(image_path),
        "box": [int(v) for v in box],
        "origin": str(origin),
    }
    if label is not None:
        payload["label"] = str(label)
    return json.dumps(payload, sort_keys=True)


def load_crop_from_reference(reference: str | Dict[str, object]) -> np.ndarray:
    ref = json.loads(reference) if isinstance(reference, str) else dict(reference)
    image = load_image(str(ref["image_path"]))
    x1, y1, x2, y2 = [int(v) for v in ref["box"]]
    x1 = max(0, min(x1, image.shape[1]))
    x2 = max(0, min(x2, image.shape[1]))
    y1 = max(0, min(y1, image.shape[0]))
    y2 = max(0, min(y2, image.shape[0]))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Degenerate crop reference: {ref}")
    return image[y1:y2, x1:x2, :]

