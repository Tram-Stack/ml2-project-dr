"""Đường dẫn dùng chung, tự nhận ra đang chạy trên Kaggle hay trên máy riêng.

Trên Kaggle:
    - Ảnh APTOS: thêm dữ liệu cuộc thi "aptos2019-blindness-detection" vào notebook.
    - File của nhóm: thêm dataset riêng "ml2-dr-shared" vào notebook.
Trên máy riêng / server:
    - Đặt biến môi trường ML2_APTOS_DIR (thư mục có train_images/, train.csv)
      và ML2_REPO_DIR (thư mục gốc của repo này), hoặc để mặc định.
"""
import os
from pathlib import Path

ON_KAGGLE = Path("/kaggle/input").exists()

if ON_KAGGLE:
    APTOS_DIR = Path("/kaggle/input/aptos2019-blindness-detection")
    REPO_DIR = Path("/kaggle/input/ml2-dr-shared")
    WORK_DIR = Path("/kaggle/working")          # nơi ghi file đầu ra trên Kaggle
else:
    REPO_DIR = Path(os.environ.get("ML2_REPO_DIR", Path(__file__).resolve().parents[1]))
    APTOS_DIR = Path(os.environ.get("ML2_APTOS_DIR", REPO_DIR / "data" / "aptos"))
    WORK_DIR = REPO_DIR

SPLITS_DIR = REPO_DIR / "splits"
FEATURES_DIR = REPO_DIR / "features"
PREDS_DIR = REPO_DIR / "preds"
MANIFESTS_DIR = REPO_DIR / "manifests"

# Ghi đầu ra: trên Kaggle ghi vào /kaggle/working, trên máy riêng ghi thẳng vào repo
OUT_FEATURES_DIR = WORK_DIR / "features"
OUT_PREDS_DIR = WORK_DIR / "preds"


def image_path(image_id: str, test: bool = False) -> Path:
    """Đường dẫn ảnh gốc. test=True cho ảnh của tập test Kaggle (không có nhãn)."""
    folder = "test_images" if test else "train_images"
    return APTOS_DIR / folder / f"{image_id}.png"
