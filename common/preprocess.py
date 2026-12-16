"""Tiền xử lý chung cho mọi nhánh (T-02).

Giống hệt pipeline của B7 + CBAM (ProjectDR2026/src/training/preprocessing.py):
    1. Cắt viền đen: crop_image_from_gray(tol=7)
    2. CLAHE trên kênh L của LAB, clipLimit=2.0, tileGridSize=(8, 8)
    3. Resize về 600x600 (nội suy tuyến tính, như albumentations.Resize)

Chuẩn hoá theo mean/std của ImageNet KHÔNG nằm ở đây: đó là việc của code model.
Mọi người chỉ gọi file này, không tự viết lại.
"""
import cv2
import numpy as np

from .paths import image_path

IMG_SIZE = 600
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_image_from_gray(img: np.ndarray, tol: int = 7) -> np.ndarray:
    """Cắt phần viền đen quanh ảnh đáy mắt (ảnh RGB hoặc ảnh xám)."""
    if img.ndim == 2:
        mask = img > tol
        return img[np.ix_(mask.any(1), mask.any(0))]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if img[:, :, 0][np.ix_(mask.any(1), mask.any(0))].shape[0] == 0:
        return img  # ảnh quá tối: giữ nguyên như code gốc
    return np.stack([img[:, :, c][np.ix_(mask.any(1), mask.any(0))] for c in range(3)], axis=-1)


def apply_clahe(img: np.ndarray) -> np.ndarray:
    """CLAHE trên kênh L (độ sáng) của không gian LAB, giữ nguyên màu."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def load_rgb(image_id: str, test: bool = False) -> np.ndarray:
    """Đọc ảnh gốc dạng RGB uint8."""
    path = image_path(image_id, test)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Cắt viền -> CLAHE -> resize. Trả về RGB uint8 (size x size x 3)."""
    img = crop_image_from_gray(img)
    img = apply_clahe(img)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)


def load_preprocessed(image_id: str, size: int = IMG_SIZE, test: bool = False) -> np.ndarray:
    """Đọc ảnh và tiền xử lý luôn. Hàm mọi người nên dùng."""
    return preprocess(load_rgb(image_id, test), size)
