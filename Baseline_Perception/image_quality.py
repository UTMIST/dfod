import cv2
import numpy as np
import torch

# Approach 1: Classicial Image Quality Heuristics

# Overall image quality
# ---------------------
def blur_score(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def exposure_score(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    overexposure = np.mean(gray > 240)
    underexposure = np.mean(gray < 15)
    return overexposure, underexposure

def contrast_score(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray.std()

def noise_score(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.var(gray - cv2.GaussianBlur(gray, (3,3), 0))

# Detection quality
# -----------------
# Bounding box
def bbox_size_score(bbox, img_shape):
    h, w = img_shape[:2]
    x1, y1, x2, y2 = bbox
    bbox_size = (x2 - x1) * (y2 - y1)
    return bbox_size / (h * w)
# Centering of image taken
def centering_score(bbox, img_shape):
    h, w = img_shape[:2]
    cx = ((bbox[0] + bbox[2])/2) / w
    cy = ((bbox[1] + bbox[3])/2) / h
    return 1 - np.sqrt((cx - 0.5)**2 + (cy - 0.5)**2)


# Run pipeline
# ------------
def quality_heuristic_pipeline(img, bbox=None):
    bbox_score = 0
    # Compute 'Detection quality'
    if bbox is not None:
        bbox_score += bbox_size_score(bbox, img.shape)
        bbox_score += centering_score(bbox, img.shape)

    # Compute 'Overall image quality'
    blur = blur_score(img)
    contrast = contrast_score(img)
    overexposure, underexposure = exposure_score(img)

    # NOTE: I have initially set uniform weights, not reflective of final product
    internal_score_weighting = (
        + 1 * normalize(blur)
        + 1 * normalize(contrast)
        - 1 * overexposure
        - 1 * underexposure
        + 1 * bbox_score
    )

    return internal_score_weighting

def get_weights(prototype_imgs, T):
    scores = torch.tensor([quality_heuristic_pipeline(img) for img in prototype_imgs])
    weights = torch.softmax(scores / T, dim=0)
    return weights