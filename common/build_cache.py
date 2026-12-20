"""Build the preprocessed 600x600 PNG cache for all images in the split file.

    python -m common.build_cache [--workers N] [--verify]

Writes <cache_dir>/<image_id>.png (RGB stored as standard PNG, lossless) and
<cache_dir>/MANIFEST.csv (image_id, orig_h, orig_w, crop_h, crop_w, png_sha256).
Resumable: existing PNGs are kept (atomic write via a temporary file).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import pandas as pd  # noqa: E402

from common import io  # noqa: E402


def _init_worker():
    import cv2

    cv2.setNumThreads(1)


def _one(args):
    import cv2

    from common import preprocess as pp

    image_id, src, dst = args
    rgb = pp.read_rgb(src)
    crop = pp.crop_black_border(rgb)
    out = pp.resize(pp.clahe_lab_l(crop))
    if not os.path.exists(dst):
        tmp = dst + f".tmp{os.getpid()}.png"
        if not cv2.imwrite(tmp, cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise IOError(f"write failed: {tmp}")
        os.replace(tmp, dst)
    with open(dst, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return image_id, rgb.shape[0], rgb.shape[1], crop.shape[0], crop.shape[1], digest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--verify", action="store_true", help="re-read every PNG and compare with fresh preprocessing")
    a = ap.parse_args(argv)
    ids = pd.read_csv(io.ALL_IDS_CSV if io.ALL_IDS_CSV.is_file() else io.SPLIT_IDS_CSV, dtype=str)["image_id"]
    out_dir = io.cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(i, str(io.image_path(i)), str(out_dir / f"{i}.png")) for i in ids]
    n = a.workers or io.cpu_workers()
    t0 = time.time()
    with ProcessPoolExecutor(n, initializer=_init_worker) as ex:
        rows = list(ex.map(_one, jobs, chunksize=8))
    man = pd.DataFrame(rows, columns=["image_id", "orig_h", "orig_w", "crop_h", "crop_w", "png_sha256"])
    man.to_csv(out_dir / "MANIFEST.csv", index=False)
    print(f"cached {len(man)} images with {n} workers in {time.time() - t0:.1f}s -> {out_dir}")
    if a.verify:
        with ProcessPoolExecutor(n, initializer=_init_worker) as ex:
            bad = [r for r in ex.map(_verify, ids, chunksize=8) if r]
        print(f"verify: {len(ids) - len(bad)}/{len(ids)} identical")
        if bad:
            print("mismatch:", bad[:10])
            sys.exit(1)


def _verify(image_id):
    import numpy as np

    from common import preprocess as pp

    fresh = pp.preprocess_path(io.image_path(image_id))
    return None if np.array_equal(fresh, io.read_cached_rgb(image_id)) else image_id


if __name__ == "__main__":
    main()
