"""T-03, T-04: gom ảnh gần trùng thành nhóm và chia train / val / test theo nhóm.

Chạy từ thư mục gốc repo:  python splits/make_splits.py --train-csv <đường dẫn train.csv của APTOS>
Đầu ra: splits/all_ids.csv, splits/train_ids.csv, splits/val_ids.csv, splits/test_ids.csv

Quy tắc (xem splits/README.md):
  1. Nhóm = thành phần liên thông của mọi cặp trong manifests/near_duplicate_edges.csv và duplicate_edges.csv.
  2. Một ảnh chỉ được vào val/test nếu nhóm của nó:
       - không chạm ảnh train của EyePACS (manifests/aptos_eyepacs_edges.csv),
       - không có nhãn mâu thuẫn bên trong nhóm,
       - có tối đa 50 ảnh.
  3. Trong các ảnh đủ điều kiện: StratifiedGroupKFold(5, seed 42) theo độ DR; fold 0 = test, fold 1 = val.
  4. Mọi ảnh còn lại vào train.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
MAX_GROUP_FOR_EVAL = 50
SEED = 42


def build_groups(ids, edge_frames):
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for edges in edge_frames:
        for a, b in edges[["id_a", "id_b"]].itertuples(index=False):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    return pd.Series({i: find(i) for i in ids})


def main(train_csv: Path):
    df = pd.read_csv(train_csv).rename(columns={"id_code": "image_id", "diagnosis": "grade"})
    near = pd.read_csv(ROOT / "manifests" / "near_duplicate_edges.csv")
    dup = pd.read_csv(ROOT / "manifests" / "duplicate_edges.csv")
    eyepacs = pd.read_csv(ROOT / "manifests" / "aptos_eyepacs_edges.csv")

    root = df.image_id.map(build_groups(list(df.image_id), [near, dup]))
    df["group"] = root.map(df.groupby(root).image_id.min())          # tên nhóm = image_id nhỏ nhất trong nhóm
    stats = df.groupby("group").agg(size=("image_id", "size"), n_labels=("grade", "nunique"))
    df["group_size"] = df.group.map(stats["size"])
    df["touches_eyepacs"] = df.image_id.isin(set(eyepacs.aptos_id))
    df["group_touches_eyepacs"] = df.group.map(df.groupby("group").touches_eyepacs.any())
    df["conflicting_labels"] = df.group.map(stats.n_labels > 1)
    df["eligible_eval"] = ~df.group_touches_eyepacs & ~df.conflicting_labels & (df.group_size <= MAX_GROUP_FOR_EVAL)

    df["split"] = "train"
    el = df[df.eligible_eval]
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(el, el.grade, el.group))
    df.loc[el.index[folds[0][1]], "split"] = "test"
    df.loc[el.index[folds[1][1]], "split"] = "val"

    assert df.groupby("group").split.nunique().max() == 1, "một nhóm nằm ở hai phía"
    assert not (df.split.ne("train") & df.group_touches_eyepacs).any(), "ảnh chạm EyePACS lọt vào val/test"

    cols = ["image_id", "grade", "split", "group", "group_size", "touches_eyepacs",
            "group_touches_eyepacs", "conflicting_labels", "eligible_eval"]
    out = ROOT / "splits"
    df[cols].to_csv(out / "all_ids.csv", index=False)
    for s in ["train", "val", "test"]:
        df.loc[df.split == s, ["image_id", "grade"]].to_csv(out / f"{s}_ids.csv", index=False)
    print(pd.crosstab(df.split, df.grade, margins=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train-csv", type=Path, required=True)
    main(p.parse_args().train_csv)
