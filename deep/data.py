"""Data access for the ML2G deep branch (T-08 fine-tune, T-09 features).

Rows and labels come from agent A's split (splits/all_ids.csv, labels joined at
runtime); images come from the shared 600x600 cache produced by
common/preprocess.py (cache/pre600/<id>.png). Nothing here reads test metrics.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
ML2G = HERE.parent
if str(ML2G) not in sys.path:
    sys.path.insert(0, str(ML2G))

IMG_SIZE = 600
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_table():
    """Agent A's split table [image_id, grade, group, split, touches_eyepacs] in all_ids.csv order."""
    from common.io import load_ids
    df = load_ids()
    assert df['image_id'].is_unique and df['grade'].between(0, 4).all()
    return df


def read_rgb600(image_id):
    """Cached 600x600 RGB (common.build_cache); identical recomputation if not cached yet."""
    from common.io import cached_path, image_path, read_cached_rgb
    if cached_path(image_id).exists():
        img = read_cached_rgb(image_id)
    else:
        from common.preprocess import preprocess_path
        img = preprocess_path(image_path(image_id))
    assert img.shape == (IMG_SIZE, IMG_SIZE, 3), (image_id, img.shape)
    return img


def train_transforms():
    """Stage-2 train augmentation, verbatim from ProjectDR2026 train_stage2.py."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    return A.Compose([
        A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.8, 1.0), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


def eval_transforms():
    """1 view, no TTA: resize (no-op at 600) + ImageNet normalisation."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    return A.Compose([
        A.Resize(height=IMG_SIZE, width=IMG_SIZE),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


class FundusDS(Dataset):
    def __init__(self, ids, grades, tf):
        self.ids = list(ids)
        self.grades = np.asarray(grades, dtype=np.float32)
        self.tf = tf

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = self.tf(image=read_rgb600(self.ids[i]))['image']
        return img, torch.tensor(self.grades[i], dtype=torch.float32), i


def worker_init(_):
    """Deterministic per-worker seeds derived from the DataLoader generator."""
    import random
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)
    info = torch.utils.data.get_worker_info()
    tf = getattr(info.dataset, 'tf', None)
    if tf is not None and hasattr(tf, 'set_random_seed'):
        tf.set_random_seed(s)


def smoke_table(n=32):
    """SMOKE ONLY: first n train ids of the real split, relabelled train/val/test (no real val/test image used)."""
    t = load_table()
    lab = t[t.split == 'train'].head(n).copy()
    lab['split'] = (['train'] * (n // 2) + ['val'] * (n // 4) + ['test'] * (n - n // 2 - n // 4))
    return lab.reset_index(drop=True)
