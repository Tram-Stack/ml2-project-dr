"""T-03 / T-04: near-duplicate groups, touches_eyepacs flag and the 70/15/15 group split.

    python -m splits.make_split            # build, check, write files and READY

Grouping (T-03) is copied from the existing KAG manifests (pHash<=6 AND dHash<=8 on the same
frozen FIX2 view, transitive union; see splits/source/split_report.json). It is verified, not
recomputed: the partition in groups.csv / aptos5.csv must equal the connected components of
duplicate_edges.csv, and the manifest SHA-256 values must match the KAG split_report.json.
touches_eyepacs = the image appears as aptos_id in aptos_eyepacs_edges.csv.

Split (T-04): weighted StratifiedGroupKFold-style greedy assignment, seed 42.
  * fractions f = train 0.70, val 0.15, test 0.15; classes = grades 0..4.
  * per group g: class histogram h_g (conflicting-label groups keep all members together).
  * order: groups sorted by id, permuted with numpy RandomState(42).permutation, then stably
    sorted by descending std of h_g (exactly sklearn StratifiedGroupKFold's shuffle=True order).
  * each group goes to the split s minimising mean_c std_s( (C[s,c] + h_g[c]·[s chosen]) / (f_s·n_c) ),
    i.e. the per-class spread of fill ratios relative to the targets (with equal fractions this is
    sklearn's criterion); ties -> smallest relative fill sum_c C[s,c]/(f_s·N), then order train, val, test.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from common import io

SEED = 42
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
BOARD_TARGET = {"train": 2524, "val": 569, "test": 569}
BOARD_POOL_TARGET = {"train": 342, "val": 99, "test": 101}
SOURCE_FILES = ["groups.csv", "duplicate_edges.csv", "aptos_eyepacs_edges.csv", "split_report.json", "aptos5.csv"]
OUT = io.SPLITS_DIR


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def copy_sources() -> dict:
    src = io.get_path("kag_manifest_dir")
    dst = OUT / "source"
    dst.mkdir(parents=True, exist_ok=True)
    for f in SOURCE_FILES:
        shutil.copy2(src / f, dst / f)
    rep = json.loads((dst / "split_report.json").read_text())
    shas = {f: sha256(dst / f) for f in SOURCE_FILES}
    for f, want in rep["manifests_sha256"].items():
        if f in shas and shas[f] != want:
            raise RuntimeError(f"{f}: sha256 differs from KAG split_report.json")
    return {"files_sha256": shas, "kag_report": {k: rep[k] for k in
            ("images", "groups", "duplicate_groups", "conflicting_groups", "edge_records",
             "cross_source_edges", "seed", "algorithm", "hash_definition", "limitation")}}


def components(ids, edges) -> dict:
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in ids}


def build_groups(labels: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    src = OUT / "source"
    a5 = pd.read_csv(src / "aptos5.csv", dtype={"id": str, "duplicate_group": str})
    groups = pd.read_csv(src / "groups.csv", dtype=str)
    edges = pd.read_csv(src / "duplicate_edges.csv", dtype=str)
    ee = pd.read_csv(src / "aptos_eyepacs_edges.csv", dtype=str)
    checks = {}
    m = labels.merge(a5[["id", "grade", "duplicate_group", "conflicting_labels"]],
                     left_on="image_id", right_on="id", how="left", validate="1:1")
    checks["aptos5_covers_all_ids"] = bool(m["id"].notna().all() and len(a5) == len(labels))
    checks["aptos5_grades_equal_train_csv"] = bool((m["grade_x"] == m["grade_y"]).all())
    member_map = {mem: row.duplicate_group for row in groups.itertuples() for mem in row.members.split(";")}
    checks["groups_csv_equals_aptos5"] = bool(all(member_map.get(i) == g for i, g in zip(m.image_id, m.duplicate_group)))
    comp = components(list(labels.image_id), list(zip(edges.id_a, edges.id_b)))
    cs = pd.Series(comp)
    part_edges = set(cs.groupby(cs.values).apply(lambda x: frozenset(x.index)).values)
    part_kag = set(m.groupby("duplicate_group")["image_id"].apply(frozenset).values)
    checks["groups_equal_edge_components"] = part_edges == part_kag
    df = pd.DataFrame({
        "image_id": m.image_id,
        "grade": m.grade_x.astype(int),
        "group": m.duplicate_group,
        "touches_eyepacs": m.image_id.isin(set(ee.aptos_id)),
    })
    gstat = df.groupby("group")["grade"].nunique()
    conflicting = set(gstat[gstat > 1].index)
    checks["conflicting_flag_matches_aptos5"] = bool(
        (m.duplicate_group.isin(conflicting) == m.conflicting_labels.astype(str).eq("True")).all())
    info = {
        "n_images": len(df), "n_groups": int(df.group.nunique()),
        "n_multi_image_groups": int((df.group.value_counts() > 1).sum()),
        "largest_group_sizes": [int(x) for x in df.group.value_counts().head(5)],
        "n_conflicting_groups": len(conflicting),
        "n_images_in_conflicting_groups": int(df.group.isin(conflicting).sum()),
        "n_duplicate_edges": len(edges), "n_aptos_eyepacs_edges": len(ee),
        "n_touches_eyepacs_images": int(df.touches_eyepacs.sum()),
        "n_groups_with_any_touches_eyepacs": int(df[df.touches_eyepacs].group.nunique()),
    }
    return df, {"checks": checks, "groups": info, "conflicting": conflicting}


def assign(df: pd.DataFrame, seed: int = SEED, fractions=FRACTIONS) -> pd.Series:
    names = list(fractions)
    f = np.array([fractions[s] for s in names])
    classes = np.arange(5)
    gids = np.array(sorted(df.group.unique()))
    gidx = {g: k for k, g in enumerate(gids)}
    H = np.zeros((len(gids), len(classes)))
    np.add.at(H, (df.group.map(gidx).values, df.grade.values), 1)
    n_c = H.sum(0)
    N = n_c.sum()
    perm = np.random.RandomState(seed).permutation(len(gids))
    order = perm[np.argsort(-np.std(H[perm], axis=1), kind="mergesort")]
    C = np.zeros((len(names), len(classes)))
    target = f[:, None] * n_c[None, :]
    out = {}
    for k in order:
        best, best_key = None, None
        for s in range(len(names)):
            C[s] += H[k]
            ev = np.mean(np.std(C / target, axis=0))
            C[s] -= H[k]
            fill = C[s].sum() / (f[s] * N)
            key = (ev, fill, s)
            if best_key is None or key < best_key:
                best, best_key = s, key
        C[best] += H[k]
        out[gids[k]] = names[best]
    return df.group.map(out)


def summarize(df: pd.DataFrame, conflicting: set) -> pd.DataFrame:
    rows = []
    for s in ["train", "val", "test", "all"]:
        d = df if s == "all" else df[df.split == s]
        r = {"split": s, "n_images": len(d), "pct_images": round(100 * len(d) / len(df), 2),
             "n_groups": d.group.nunique()}
        for c in range(5):
            r[f"grade_{c}"] = int((d.grade == c).sum())
        for c in range(5):
            r[f"pct_grade_{c}"] = round(100 * (d.grade == c).mean(), 2)
        r["touches_eyepacs"] = int(d.touches_eyepacs.sum())
        r["conflicting_groups"] = int(d[d.group.isin(conflicting)].group.nunique())
        r["images_in_conflicting_groups"] = int(d.group.isin(conflicting).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    provenance = copy_sources()
    labels = io.load_labels()
    df, g = build_groups(labels)
    df["split"] = assign(df)
    df = df[io.ALL_IDS_COLUMNS]
    summ = summarize(df, g["conflicting"])
    checks = dict(g["checks"])
    checks["ids_unique_and_complete"] = bool(df.image_id.is_unique and len(df) == len(labels)
                                             and set(df.image_id) == set(labels.image_id))
    checks["no_group_spans_two_splits"] = bool((df.groupby("group").split.nunique() == 1).all())
    checks["every_split_has_all_grades"] = bool(all(df[df.split == s].grade.nunique() == 5 for s in FRACTIONS))
    n = len(df)
    checks["split_sizes_within_1pct_of_70_15_15"] = bool(all(
        abs((df.split == s).sum() / n - f) < 0.01 for s, f in FRACTIONS.items()))
    max_dev = max(abs(summ.loc[summ.split == s, f"pct_grade_{c}"].item()
                      - summ.loc[summ.split == "all", f"pct_grade_{c}"].item())
                  for s in FRACTIONS for c in range(5))
    checks["grade_pct_within_1pt_of_overall"] = bool(max_dev < 1.0)
    # deterministic: a second run gives the identical assignment
    checks["deterministic_rerun"] = bool((assign(df.drop(columns="split")) == df.split).all())

    pool_counts = None
    pool_path = io.get_path("dr_pool_csv", required=False)
    if pool_path is not None and pool_path.is_file():
        pool_ids = set(pd.read_csv(pool_path, usecols=["id"], dtype=str)["id"])
        d = df[df.image_id.isin(pool_ids)]
        pool_counts = {"n_pool_ids": len(pool_ids), "n_in_aptos_train_csv": int(len(d)),
                       **{s: int((d.split == s).sum()) for s in FRACTIONS},
                       "board_expected": BOARD_POOL_TARGET,
                       "pool_sha256_of_sorted_ids": hashlib.sha256("\n".join(sorted(pool_ids)).encode()).hexdigest()}
        (OUT / "source").mkdir(exist_ok=True)
        pd.Series(sorted(pool_ids), name="image_id").to_csv(OUT / "source" / "dr_pool_542_ids.csv", index=False)

    df.to_csv(io.ALL_IDS_CSV, index=False)
    df.drop(columns="grade").to_csv(io.SPLIT_IDS_CSV, index=False)
    summ.to_csv(OUT / "split_summary.csv", index=False)
    counts = {s: int((df.split == s).sum()) for s in FRACTIONS}
    report = {
        "created_vn": io.vn_now(),
        "seed": SEED, "fractions": FRACTIONS,
        "algorithm": (__doc__ or "").split("Split (T-04):")[1].strip(),
        "counts": counts,
        "board_target": BOARD_TARGET,
        "board_target_reproduced": counts == BOARD_TARGET,
        "difference_vs_board": {s: counts[s] - BOARD_TARGET[s] for s in FRACTIONS},
        "groups": g["groups"],
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "max_grade_pct_deviation_points": round(max_dev, 3),
        "dr_pool": pool_counts,
        "outputs_sha256": {"split_ids.csv": sha256(io.SPLIT_IDS_CSV), "all_ids.csv": sha256(io.ALL_IDS_CSV)},
        "source_provenance": provenance,
    }
    (OUT / "split_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(summ.to_string(index=False))
    print(json.dumps({k: report[k] for k in ("counts", "difference_vs_board", "checks", "dr_pool")}, indent=2))
    if not report["all_checks_pass"]:
        raise SystemExit("split checks FAILED; READY not written")
    return report


if __name__ == "__main__":
    main()
