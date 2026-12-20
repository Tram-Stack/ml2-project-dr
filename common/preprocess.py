"""Board preprocessing (identical input for every method).

Pipeline, in this order (matches the group's reference
ProjectDR2026/src/training/preprocessing.py + albumentations ``A.Resize`` used at evaluation):
  1. read PNG with OpenCV and convert BGR -> RGB (uint8)
  2. crop the black border: gray = cvtColor(RGB2GRAY); keep rows/cols with any gray > 7
     (if no pixel passes the threshold the image is returned unchanged)
  3. CLAHE on the L channel of LAB (clipLimit 2.0, tileGridSize 8x8), back to RGB
  4. resize to 600x600 with bilinear interpolation (cv2.INTER_LINEAR, the A.Resize default)
Output: RGB uint8 array of shape (600, 600, 3). One view, no TTA.

Status: reference implementation pending Phong's T-02 review.
"""
from __future__ import annotations

import cv2
import numpy as np

TOL = 7
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
SIZE = 600
INTERPOLATION = cv2.INTER_LINEAR


def read_rgb(path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop_black_border(img: np.ndarray, tol: int = TOL) -> np.ndarray:
    if img.ndim == 2:
        mask = img > tol
        return img[np.ix_(mask.any(1), mask.any(0))]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    rows, cols = mask.any(1), mask.any(0)
    if not rows.any():
        return img
    return np.ascontiguousarray(img[np.ix_(rows, cols)])


def clahe_lab_l(img: np.ndarray, clip: float = CLAHE_CLIP, tile=CLAHE_TILE) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def resize(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=INTERPOLATION)


def preprocess(img_rgb: np.ndarray, size: int = SIZE) -> np.ndarray:
    """RGB uint8 original -> RGB uint8 (size, size, 3)."""
    if img_rgb.dtype != np.uint8 or img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("expected an RGB uint8 image")
    return resize(clahe_lab_l(crop_black_border(img_rgb)), size)


def preprocess_path(path, size: int = SIZE) -> np.ndarray:
    return preprocess(read_rgb(path), size)
