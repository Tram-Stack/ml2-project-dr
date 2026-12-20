"""Data access for ML2G.

Paths are never hard-coded in tracked files. Each path is resolved, in order, from
  1. an environment variable (ML2G_<KEY upper-case>, e.g. ML2G_APTOS_IMAGE_DIR), or
  2. the untracked file ``<repo>/local_paths.json`` (see ``local_paths.example.json``).

Labels are never stored in tracked files: ``load_ids()`` reads the split assignment and
joins the grades at runtime from the competition ``train.csv``.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SPLITS_DIR = REPO / "splits"
ALL_IDS_CSV = SPLITS_DIR / "all_ids.csv"        # board convention, contains grade -> untracked
SPLIT_IDS_CSV = SPLITS_DIR / "split_ids.csv"    # tracked, label-free
ALL_IDS_COLUMNS = ["image_id", "grade", "group", "split", "touches_eyepacs"]
SPLITS = ("train", "val", "test")
CACHE_DIR_DEFAULT = REPO / "cache" / "pre600"


@lru_cache(maxsize=1)
def _local_config() -> dict:
    p = Path(os.environ.get("ML2G_LOCAL_PATHS", REPO / "local_paths.json"))
    if p.is_file():
        with open(p) as f:
            return json.load(f)
    return {}


def get_path(key: str, required: bool = True) -> Path | None:
    """Resolve a configured path by key (env var ML2G_<KEY> first, then local_paths.json)."""
    env = os.environ.get("ML2G_" + key.upper())
    val = env if env else _local_config().get(key)
    if not val:
        if required:
            raise KeyError(
                f"path '{key}' not configured: set ML2G_{key.upper()} or add it to local_paths.json"
            )
        return None
    return Path(val).expanduser()


def load_labels() -> pd.DataFrame:
    """Competition labels as columns image_id, grade (int)."""
    df = pd.read_csv(get_path("aptos_labels_csv"))
    df = df.rename(columns={"id_code": "image_id", "diagnosis": "grade"})
    df["grade"] = df["grade"].astype(int)
    if df["image_id"].duplicated().any():
        raise ValueError("duplicate image ids in labels file")
    return df[["image_id", "grade"]]


def load_ids(path: str | Path | None = None) -> pd.DataFrame:
    """Split table in all_ids.csv row order with grades joined from train.csv.

    Reads ``splits/all_ids.csv`` (falls back to the tracked label-free
    ``splits/split_ids.csv`` on a fresh clone). If the file carries a grade column it must
    agree with train.csv exactly; the returned grade always comes from train.csv.
    Columns: image_id, grade, group, split, touches_eyepacs.
    """
    if path is None:
        path = ALL_IDS_CSV if ALL_IDS_CSV.is_file() else SPLIT_IDS_CSV
    ids = pd.read_csv(path, dtype={"image_id": str, "group": str})
    labels = load_labels()
    merged = ids.merge(labels, on="image_id", how="left", suffixes=("_file", ""), validate="1:1")
    if merged["grade"].isna().any():
        raise ValueError(f"{int(merged['grade'].isna().sum())} split ids missing from labels file")
    if "grade_file" in merged:
        if not (merged["grade_file"].astype(int) == merged["grade"].astype(int)).all():
            raise ValueError("grade column in split file disagrees with train.csv")
        merged = merged.drop(columns="grade_file")
    merged["grade"] = merged["grade"].astype(int)
    merged["touches_eyepacs"] = merged["touches_eyepacs"].astype(str).str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    if merged["touches_eyepacs"].isna().any():
        raise ValueError("touches_eyepacs must be boolean")
    if not set(merged["split"]).issubset(SPLITS):
        raise ValueError("unknown split name in split file")
    return merged[ALL_IDS_COLUMNS].reset_index(drop=True)


def image_path(image_id: str) -> Path:
    """Original APTOS image path."""
    return get_path("aptos_image_dir") / f"{image_id}.png"


def cache_dir() -> Path:
    d = get_path("cache_dir", required=False)
    return d if d is not None else CACHE_DIR_DEFAULT


def cached_path(image_id: str) -> Path:
    """Preprocessed 600x600 PNG written by ``python -m common.build_cache``."""
    return cache_dir() / f"{image_id}.png"


def read_cached_rgb(image_id: str):
    """Read the cached preprocessed image as RGB uint8 (600, 600, 3)."""
    import cv2

    p = cached_path(image_id)
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(p)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def cpu_workers(default: int = 4) -> int:
    """Process-pool size: ML2G_CPU_WORKERS, else the shared CPU_MAX_WORKERS file, else default."""
    env = os.environ.get("ML2G_CPU_WORKERS")
    if env:
        return max(1, int(env))
    p = get_path("cpu_max_workers_file", required=False)
    if p is not None and p.is_file():
        try:
            return max(1, int(p.read_text().strip()))
        except ValueError:
            pass
    return default


def vn_now() -> str:
    """Current Vietnam time as 'YYYY-MM-DD HH:MM'."""
    from datetime import datetime, timedelta, timezone

    return datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M")
