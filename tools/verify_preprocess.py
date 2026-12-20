"""Check common.preprocess against the group's reference pipeline on 20 images.

Reference = reference_preprocessing_py (crop_image_from_gray + apply_clahe), then
albumentations A.Resize(600, 600) as in the reference evaluation transforms.
Sample: 4 images per grade drawn with numpy RandomState(42) from splits/all_ids.csv.
Writes common/PREPROCESS_VERIFY.json (no paths). Exit code 1 on any pixel difference.
"""
from __future__ import annotations

import importlib.util
import json
import sys

import albumentations as A
import cv2
import numpy as np

from common import io
from common import preprocess as pp


def main():
    spec = importlib.util.spec_from_file_location("ref_preprocessing", io.get_path("reference_preprocessing_py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    resize = A.Compose([A.Resize(height=600, width=600)])
    ids = io.load_ids()
    rng = np.random.RandomState(42)
    sample = []
    for g in range(5):
        pool = ids[ids.grade == g].image_id.tolist()
        sample += list(rng.choice(pool, 4, replace=False))
    rows = []
    for i in sample:
        img = cv2.cvtColor(cv2.imread(str(io.image_path(i))), cv2.COLOR_BGR2RGB)
        r = resize(image=ref.apply_clahe(ref.crop_image_from_gray(img)))["image"]
        o = pp.preprocess(img)
        same = bool(r.shape == o.shape and r.dtype == o.dtype and np.array_equal(r, o))
        rows.append({"image_id": i, "orig_shape": list(img.shape), "out_shape": list(o.shape),
                     "identical": same, "max_abs_diff": int(np.abs(r.astype(int) - o.astype(int)).max()) if r.shape == o.shape else None})
    rows.sort(key=lambda r: r["image_id"])  # do not reveal the per-grade sampling order (labels)
    res = {"created_vn": io.vn_now(), "n": len(rows), "n_identical": sum(r["identical"] for r in rows),
           "albumentations": A.__version__, "opencv": cv2.__version__, "numpy": np.__version__, "images": rows}
    (io.REPO / "common" / "PREPROCESS_VERIFY.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"{res['n_identical']}/{res['n']} pixel-identical")
    sys.exit(0 if res["n_identical"] == res["n"] else 1)


if __name__ == "__main__":
    main()
