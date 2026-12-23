"""Generate exploratory morphology features B in fixed split order (no scoring)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

COLUMNS = [
    "vessel_density", "vessel_component_count", "vessel_skeleton_density",
    "dark_candidate_count", "dark_candidate_area_fraction",
    "dark_candidate_mean_area_px", "dark_candidate_max_area_px",
    "bright_candidate_count", "bright_candidate_area_fraction",
    "bright_candidate_mean_area_px", "bright_candidate_max_area_px",
]


def ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def components(mask, min_area, max_area=None):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = areas >= min_area
    if max_area is not None:
        keep &= areas <= max_area
    accepted = np.r_[False, keep]
    return accepted[labels], areas[keep]


def threshold_response(response, roi):
    samples = response[roi].reshape(-1, 1)
    if not len(samples) or np.max(samples) == 0:
        return np.zeros_like(roi)
    level, _ = cv2.threshold(samples, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return roi & (response > max(level, 0))


def skeleton_density(mask, denominator):
    work = mask.astype(np.uint8)
    skeleton = np.zeros_like(work)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while work.any():
        opened = cv2.morphologyEx(work, cv2.MORPH_OPEN, kernel)
        skeleton |= work & (1 - opened)
        work = cv2.erode(work, kernel)
    return float(skeleton.sum()) / denominator


def extract(img):
    """RGB 600 x 600 from common preprocessing -> masks and feature vector."""
    if img.shape != (600, 600, 3) or img.dtype != np.uint8:
        raise ValueError("Expected common preprocessed RGB uint8 image, 600x600.")
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    roi = cv2.morphologyEx((gray > 7).astype(np.uint8), cv2.MORPH_CLOSE, ellipse(15))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
    if n <= 1:
        raise ValueError("No retinal field")
    roi = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    roi = cv2.erode(roi, ellipse(13), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    denominator = int(roi.sum())
    if denominator < 1000:
        raise ValueError("Retinal field too small")
    green = cv2.GaussianBlur(img[:, :, 1], (3, 3), 0)
    # Vessel-like dark structures: maximum black-hat response to oriented line elements.
    vessel_response = np.zeros_like(green)
    for angle in range(0, 180, 15):
        kernel = np.zeros((17, 17), np.uint8)
        theta = np.deg2rad(angle)
        dx, dy = int(round(7*np.cos(theta))), int(round(7*np.sin(theta)))
        cv2.line(kernel, (8-dx, 8-dy), (8+dx, 8+dy), 1, 1)
        vessel_response = np.maximum(vessel_response,
            cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, kernel))
    vessels, va = components(threshold_response(vessel_response, roi), 12)
    # Morphological candidate regions only; exclude vessel pixels and large components.
    non_vessel = roi & ~cv2.dilate(vessels.astype(np.uint8), ellipse(3)).astype(bool)
    dark, da = components(threshold_response(cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, ellipse(15)), non_vessel), 3, 350)
    bright, ba = components(threshold_response(cv2.morphologyEx(green, cv2.MORPH_TOPHAT, ellipse(19)), roi), 4, 800)

    def region_stats(areas):
        return [len(areas), float(areas.sum())/denominator,
                float(areas.mean()) if len(areas) else 0.0,
                float(areas.max()) if len(areas) else 0.0]
    features = [float(vessels.sum())/denominator, len(va),
                skeleton_density(vessels, denominator), *region_stats(da), *region_stats(ba)]
    return np.asarray(features, dtype=np.float32), (vessels, dark, bright, roi)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", type=Path, help="Label-free split file, default tracked split_ids.csv")
    ap.add_argument("--qc-train", type=int, default=12)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    sys.path.insert(0, str(args.repo.resolve()))
    from common.io import cached_path, read_cached_rgb, image_path
    from common.preprocess import preprocess_path
    ids = pd.read_csv(args.split or args.repo/"splits/split_ids.csv", dtype={"image_id":str})
    if ids.image_id.duplicated().any() or not set(ids.split).issubset({"train","val","test"}):
        raise ValueError("Invalid split IDs.")
    qc_ids = set(ids.loc[ids.split.eq("train"),"image_id"].sample(
        n=min(args.qc_train, ids.split.eq("train").sum()),random_state=42))
    features=[]
    args.out.mkdir(parents=True)
    qc_dir=args.out/"qc_train"
    qc_dir.mkdir()
    for i,row in enumerate(ids.itertuples(index=False)):
        img=read_cached_rgb(row.image_id) if cached_path(row.image_id).is_file() else preprocess_path(image_path(row.image_id))
        try:
            f,masks=extract(img)
        except ValueError as exc:
            raise ValueError(f"Image row {i}: {exc}") from exc
        features.append(f)
        if row.image_id in qc_ids:
            panels=[img]
            for mask,color in zip(masks[:3], ((0,255,255),(255,80,80),(255,240,0))):
                overlay=img.copy()
                overlay[mask]=(0.45*img[mask]+0.55*np.array(color)).astype(np.uint8)
                panels.append(overlay)
            cv2.imwrite(str(qc_dir/f"row_{i:04d}.png"),
                cv2.cvtColor(np.concatenate(panels,axis=1),cv2.COLOR_RGB2BGR))
        if (i+1)%100==0:
            print(f"Extracted {i+1}/{len(ids)}",flush=True)
    data=np.stack(features)
    if data.shape != (len(ids),len(COLUMNS)) or not np.isfinite(data).all():
        raise ValueError("Unexpected feature matrix.")
    np.save(args.out/"B.npy",data)
    pd.DataFrame({"row":np.arange(len(ids)),"image_id":ids.image_id}).to_csv(args.out/"B_ids.csv",index=False)
    (args.out/"B_columns.json").write_text(json.dumps(COLUMNS,indent=2)+"\n")
    print("B shape:",data.shape,"QC overlays: original, vessel, dark candidate, bright candidate")


if __name__ == "__main__":
    main()
