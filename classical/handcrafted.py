"""T-29: hand-crafted (no CNN) features, 59 numbers per APTOS image.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import skimage
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # for common/

from common.io import SPLIT_IDS_CSV, image_path
from common.preprocess import preprocess_path

GRAY_MIN = 10          # fundus = pixels with gray > 10
EDGE = 5               # pixels removed at the fundus border for sharpness and LBP
GLCM_LEVELS = 64
GLCM_DISTANCES = [1, 3]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_PROPS = ["contrast", "homogeneity", "energy", "correlation"]


def fundus_masks(rgb):
    """Fundus mask, and the same mask shrunk by EDGE pixels."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > GRAY_MIN
    # Pad with background so that the image border also counts as an edge
    padded = np.pad(mask.astype(np.uint8), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE + 1, 2 * EDGE + 1))
    inner = cv2.erode(padded, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return gray, mask, inner[1:-1, 1:-1].astype(bool)


def color_features(rgb, mask):
    """Mean, std, skewness of R, G, B, H, S, V (18) + green histogram (16)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Hue is a circle (0 and 179 are both red) and the retina is red: shift by half a turn
    # so that similar reds do not end up at the two ends of the scale.
    hsv[..., 0] = (hsv[..., 0].astype(np.int16) + 90) % 180

    out = {}
    for image, names in ((rgb, "RGB"), (hsv, "HSV")):
        for channel, name in enumerate(names):
            values = image[..., channel][mask].astype(np.float64)
            std = values.std()
            out[f"{name}_mean"] = values.mean()
            out[f"{name}_std"] = std
            out[f"{name}_skew"] = skew(values) if std > 0 else 0.0

    hist, _ = np.histogram(rgb[..., 1][mask], bins=16, range=(0, 256))
    for i, share in enumerate(hist / hist.sum()):
        out[f"G_hist_{i:02d}"] = share
    return out


def brightness_features(rgb, mask):
    """L channel of LAB: mean, std, percentiles 5 / 50 / 95 (5)."""
    values = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0][mask].astype(np.float64)
    p5, p50, p95 = np.percentile(values, [5, 50, 95])
    return {"L_mean": values.mean(), "L_std": values.std(),
            "L_p05": p5, "L_p50": p50, "L_p95": p95}


def sharpness_features(gray, inner):
    """Variance of the Laplacian, mean Sobel gradient magnitude (2)."""
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    return {"laplacian_var": laplacian[inner].var(),
            "sobel_mean": np.hypot(gx, gy)[inner].mean()}


def texture_features(green, mask, inner):
    """GLCM properties (8) + uniform LBP histogram (10), green channel."""
    out = {}

    # Background gets its own extra level, which is then dropped: only pixel pairs with
    # both pixels inside the fundus are counted.
    quantized = (green // (256 // GLCM_LEVELS)).astype(np.uint8)
    quantized[~mask] = GLCM_LEVELS
    glcm = graycomatrix(quantized, GLCM_DISTANCES, GLCM_ANGLES,
                        levels=GLCM_LEVELS + 1, symmetric=True)
    glcm = glcm[:GLCM_LEVELS, :GLCM_LEVELS].astype(np.float64)
    glcm /= glcm.sum(axis=(0, 1), keepdims=True)
    for prop in GLCM_PROPS:
        per_distance = graycoprops(glcm, prop).mean(axis=1)  # mean over the 4 angles
        for distance, value in zip(GLCM_DISTANCES, per_distance):
            out[f"glcm_{prop}_d{distance}"] = value

    lbp = local_binary_pattern(green, P=8, R=1, method="uniform")
    hist = np.bincount(lbp[inner].astype(int), minlength=10)
    for i, share in enumerate(hist / hist.sum()):
        out[f"lbp_{i}"] = share
    return out


def extract(rgb):
    """RGB uint8 image after common/preprocess.py -> dict of 59 named features."""
    gray, mask, inner = fundus_masks(rgb)
    if not inner.any():
        raise ValueError("no fundus found in the image")
    return {**color_features(rgb, mask),
            **brightness_features(rgb, mask),
            **sharpness_features(gray, inner),
            **texture_features(rgb[..., 1], mask, inner)}


def process_one(image_id):
    start = time.perf_counter()
    try:
        features = extract(preprocess_path(image_path(image_id)))
    except Exception as error:
        raise RuntimeError(f"image {image_id}: {error}") from error
    return features, time.perf_counter() - start


def init_worker():
    cv2.setNumThreads(1)  # one thread per process, the Pool does the parallel work


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=".")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--limit", type=int, help="only the first N images, saves nothing")
    args = parser.parse_args()

    # Row order = splits/split_ids.csv, like features/cnn_eyepacs.npy
    image_ids = pd.read_csv(SPLIT_IDS_CSV, dtype=str)["image_id"].tolist()[:args.limit]

    rows, seconds = [], []
    start = time.perf_counter()
    with Pool(args.workers, initializer=init_worker) as pool:
        # imap keeps the input order
        for features, elapsed in pool.imap(process_one, image_ids, chunksize=4):
            rows.append(features)
            seconds.append(elapsed)
            if len(rows) % 200 == 0:
                print(f"{len(rows)}/{len(image_ids)} images, "
                      f"{time.perf_counter() - start:.0f}s", flush=True)
    wall_seconds = time.perf_counter() - start

    table = pd.DataFrame(rows)
    X = table.to_numpy(dtype=np.float32)
    assert X.shape == (len(image_ids), 59), X.shape
    assert np.isfinite(X).all(), "NaN or infinite values"
    print(f"Features: {X.shape}, {wall_seconds:.0f}s in total, "
          f"{1000 * np.mean(seconds):.0f} ms per image on one core")

    if args.limit:
        print(table.iloc[:, :6].round(2).to_string())
        print("Test run: nothing saved.")
        return

    out_dir = Path(args.out) / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "handcrafted.npy", X)
    pd.DataFrame({"row": range(len(image_ids)), "image_id": image_ids}).to_csv(
        out_dir / "handcrafted_ids.csv", index=False)
    (out_dir / "handcrafted_names.txt").write_text("\n".join(table.columns) + "\n")
    (out_dir / "handcrafted_meta.json").write_text(json.dumps({
        "n_images": len(image_ids),
        "n_features": X.shape[1],
        "ms_per_image_one_core": round(1000 * float(np.mean(seconds)), 1),
        "wall_seconds": round(wall_seconds, 1),
        "workers": args.workers,
        "timing_includes": "read PNG + common/preprocess.py + features",
        "versions": {"opencv": cv2.__version__, "skimage": skimage.__version__,
                     "numpy": np.__version__},
    }, indent=2))
    print("Saved 4 files in", out_dir.resolve())


if __name__ == "__main__":
    main()
