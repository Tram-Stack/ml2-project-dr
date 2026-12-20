"""T-05 descriptive statistics. Run after splits/make_split.py and common/build_cache.py:

    python -m stats.make_stats [--workers N]

Tracked aggregate tables -> stats/tables/*.csv
Untracked per-image table and figures (figures may contain dataset images) -> stats/out/
  grade_distribution.png, resolution_top.png, brightness_contrast.png, examples_per_grade.png
Brightness = mean gray level (OpenCV RGB->GRAY) inside the fundus mask (gray > 7);
contrast = standard deviation of gray inside the same mask. 'original' = the PNG as
distributed; 'preprocessed' = cache/pre600 (crop + CLAHE + 600x600).
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import io  # noqa: E402
from stats import style  # noqa: E402

TABLES = io.REPO / "stats" / "tables"
OUT = io.REPO / "stats" / "out"
SPLITS = ["train", "val", "test"]


def _bc(rgb):
    import cv2

    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m = g > 7
    v = g[m].astype(np.float64)
    return float(v.mean()), float(v.std()), float(m.mean())


def _one(image_id):
    import cv2

    cv2.setNumThreads(1)
    from common import preprocess as pp

    o = pp.read_rgb(io.image_path(image_id))
    p = io.read_cached_rgb(image_id)
    ob, oc, of = _bc(o)
    pb, pc, pf = _bc(p)
    return image_id, ob, oc, of, pb, pc, pf


def grade_tables(ids):
    rows = []
    for s in SPLITS + ["all"]:
        d = ids if s == "all" else ids[ids.split == s]
        for g in range(5):
            n = int((d.grade == g).sum())
            rows.append({"split": s, "grade": g, "n": n, "pct": round(100 * n / len(d), 2)})
    t = pd.DataFrame(rows)
    t.to_csv(TABLES / "grade_distribution.csv", index=False)
    wide = t.pivot(index="split", columns="grade", values="n").loc[SPLITS + ["all"]]
    wide["total"] = wide.sum(axis=1)
    wide.columns = [f"grade_{c}" if c != "total" else c for c in wide.columns]
    wide.reset_index().to_csv(TABLES / "grade_distribution_wide.csv", index=False)
    return t


def fig_grades(t):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    w = 0.26
    x = np.arange(5)
    for k, s in enumerate(SPLITS):
        d = t[t.split == s].sort_values("grade")
        n = int(d.n.sum())
        ax.bar(x + (k - 1) * w, d.pct, width=w - 0.02, color=style.SPLIT_COLORS[s], label=f"{s} (n={n})")
    ax.set_xticks(x, [f"grade {g}" for g in range(5)])
    ax.set_ylabel("% of images in split")
    ax.set_title("Grade distribution per split (70/15/15 by near-duplicate group, seed 42)", loc="left")
    ax.legend(ncol=3, loc="upper right")
    style.save(fig, OUT / "grade_distribution.png")


def resolution_tables(man, ids):
    m = man.merge(ids[["image_id", "split"]], on="image_id")
    m["resolution"] = m.orig_w.astype(str) + "x" + m.orig_h.astype(str)
    rows = []
    for res, d in m.groupby("resolution"):
        r = {"resolution": res, "width": int(d.orig_w.iloc[0]), "height": int(d.orig_h.iloc[0]), "n": len(d)}
        for s in SPLITS:
            r[s] = int((d.split == s).sum())
        rows.append(r)
    t = pd.DataFrame(rows).sort_values(["n", "width"], ascending=[False, False])
    t["pct"] = (100 * t.n / len(m)).round(2)
    t.to_csv(TABLES / "resolution_distribution.csv", index=False)
    summ = pd.DataFrame([{
        "n_images": len(m), "n_unique_resolutions": len(t),
        "width_min": int(m.orig_w.min()), "width_median": float(m.orig_w.median()), "width_max": int(m.orig_w.max()),
        "height_min": int(m.orig_h.min()), "height_median": float(m.orig_h.median()), "height_max": int(m.orig_h.max()),
        "crop_aspect_median": float((m.crop_w / m.crop_h).median()),
        "pct_cropped_width_lt_orig": round(100 * float((m.crop_w < m.orig_w).mean()), 2),
        "pct_cropped_height_lt_orig": round(100 * float((m.crop_h < m.orig_h).mean()), 2),
    }])
    summ.to_csv(TABLES / "resolution_summary.csv", index=False)
    return t


def fig_resolution(t, top=10):
    import matplotlib.pyplot as plt

    head = t.head(top)
    other = int(t.n.iloc[top:].sum())
    labels = head.resolution.tolist() + ([f"other ({len(t) - top} sizes)"] if other else [])
    vals = head.n.tolist() + ([other] if other else [])
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=style.SINGLE, height=0.7)
    ax.set_yticks(y, labels)
    for yy, v in zip(y, vals):
        ax.text(v, yy, f" {v}", va="center", fontsize=7, color=style.INK2)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("number of images (width x height, pixels)")
    ax.set_title(f"Original image resolution: top {top} of {len(t)} sizes", loc="left")
    style.save(fig, OUT / "resolution_top.png")


def bc_tables(per, ids):
    m = per.merge(ids[["image_id", "split", "grade"]], on="image_id")
    rows = []
    for key, grp in [("split", s) for s in SPLITS + ["all"]] + [("grade", g) for g in range(5)]:
        d = m if grp == "all" else m[m[key] == grp]
        for stage in ("original", "preprocessed"):
            for q in ("brightness", "contrast"):
                v = d[f"{stage}_{q}"]
                rows.append({"by": key, "level": grp, "stage": stage, "quantity": q, "n": len(v),
                             "mean": round(v.mean(), 2), "std": round(v.std(), 2), "p05": round(v.quantile(.05), 2),
                             "median": round(v.median(), 2), "p95": round(v.quantile(.95), 2)})
    pd.DataFrame(rows).to_csv(TABLES / "brightness_contrast.csv", index=False)
    return m


def fig_bc(m):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for ax, q, lab in [(axes[0], "brightness", "mean gray in fundus mask"), (axes[1], "contrast", "std of gray in fundus mask")]:
        lo = min(m[f"original_{q}"].min(), m[f"preprocessed_{q}"].min())
        hi = max(m[f"original_{q}"].max(), m[f"preprocessed_{q}"].max())
        bins = np.linspace(lo, hi, 50)
        for stage in ("original", "preprocessed"):
            ax.hist(m[f"{stage}_{q}"], bins=bins, histtype="step", linewidth=2,
                    color=style.STAGE_COLORS[stage], label=stage)
        ax.set_xlabel(lab)
        ax.set_title(q.capitalize(), loc="left")
    axes[0].set_ylabel("number of images")
    axes[1].legend(loc="upper right")
    fig.suptitle(f"Brightness and contrast before/after preprocessing (n={len(m)})", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    style.save(fig, OUT / "brightness_contrast.png")


def fig_examples(ids):
    import matplotlib.pyplot as plt

    from common import preprocess as pp

    rng = np.random.RandomState(42)
    tr = ids[ids.split == "train"]
    chosen = [rng.choice(sorted(tr[tr.grade == g].image_id)) for g in range(5)]
    pd.DataFrame({"grade": range(5), "image_id": chosen}).to_csv(OUT / "example_images.csv", index=False)  # labels: untracked
    fig, axes = plt.subplots(2, 5, figsize=(7.5, 3.4))
    for g, i in enumerate(chosen):
        o = pp.read_rgb(io.image_path(i))
        axes[0, g].imshow(o)
        axes[0, g].set_title(f"grade {g}\n{o.shape[1]}x{o.shape[0]}", fontsize=8)
        axes[1, g].imshow(io.read_cached_rgb(i))
        for ax in axes[:, g]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
    axes[0, 0].set_ylabel("original", fontsize=8)
    axes[1, 0].set_ylabel("preprocessed\n600x600", fontsize=8)
    fig.suptitle("One training image per grade (seed 42): original vs crop + CLAHE + resize", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    style.save(fig, OUT / "examples_per_grade.png")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int)
    a = ap.parse_args(argv)
    TABLES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    style.apply()
    ids = io.load_ids()
    t = grade_tables(ids)
    fig_grades(t)
    man = pd.read_csv(io.cache_dir() / "MANIFEST.csv", dtype={"image_id": str})
    fig_resolution(resolution_tables(man, ids))
    with ProcessPoolExecutor(a.workers or io.cpu_workers()) as ex:
        rows = list(ex.map(_one, ids.image_id, chunksize=8))
    per = pd.DataFrame(rows, columns=["image_id", "original_brightness", "original_contrast", "original_mask_frac",
                                      "preprocessed_brightness", "preprocessed_contrast", "preprocessed_mask_frac"])
    per.to_csv(OUT / "per_image_stats.csv", index=False)
    fig_bc(bc_tables(per, ids))
    fig_examples(ids)
    print("tables:", sorted(p.name for p in TABLES.glob("*.csv")))
    print("figures:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
