"""Đọc / ghi file bàn giao giữa các nhóm, có kiểm tra đúng định dạng.

- features/cnn_eyepacs.npy: (3662, 2560), CÙNG THỨ TỰ DÒNG với splits/all_ids.csv.
  Vector sau CBAM + global average pooling của B7 + CBAM checkpoint Stage 1 (pretrain EyePACS),
  đóng băng, 1 view (T-09). Đây là đầu vào duy nhất của SVM và RF.
- preds/<model>.csv với model là svm, rf hoặc b7_finetune:
  image_id, split, true_grade, score, pred_grade (đủ val và test). score là điểm hồi quy trước khi cắt ngưỡng.
Xem docs/comparison.md.
"""
import numpy as np
import pandas as pd

from .paths import APTOS_DIR, SPLITS_DIR, FEATURES_DIR, PREDS_DIR, OUT_FEATURES_DIR, OUT_PREDS_DIR

PRED_COLUMNS = ["image_id", "split", "true_grade", "score", "pred_grade"]
FEATURE_SETS = ["cnn_eyepacs"]
MODELS = ["svm", "rf", "b7_finetune"]


def load_ids(with_labels: bool = True) -> pd.DataFrame:
    """Bảng gốc: image_id, split, group, ... (3662 dòng). Thứ tự dòng này là thứ tự chuẩn.

    Repo không chứa nhãn (luật cuộc thi Kaggle). with_labels=True ghép cột grade từ train.csv của APTOS
    (APTOS_DIR/train.csv: dữ liệu cuộc thi trên Kaggle, hoặc ML2_APTOS_DIR trên server).
    """
    ids = pd.read_csv(SPLITS_DIR / "all_ids.csv")
    if not with_labels:
        return ids
    labels = pd.read_csv(APTOS_DIR / "train.csv").rename(columns={"id_code": "image_id", "diagnosis": "grade"})
    out = ids.merge(labels[["image_id", "grade"]], on="image_id", how="left", validate="one_to_one")
    assert out.grade.notna().all() and len(out) == len(ids), "train.csv của APTOS không khớp splits/all_ids.csv"
    return out


def save_features(name: str, X: np.ndarray, columns=None) -> None:
    """Ví dụ: save_features("cnn_eyepacs", X)."""
    assert name in FEATURE_SETS, f"tên bộ phải là một trong {FEATURE_SETS}"
    ids = load_ids(with_labels=False)
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 2 and len(X) == len(ids), f"cần {len(ids)} dòng theo thứ tự all_ids.csv, đang có {X.shape}"
    OUT_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_FEATURES_DIR / f"{name}.npy", X)
    if columns is not None:
        assert len(columns) == X.shape[1], "số tên cột phải bằng số chiều"
        (OUT_FEATURES_DIR / f"{name}_names.txt").write_text("\n".join(map(str, columns)), encoding="utf-8")


def load_features(name: str):
    X = np.load(FEATURES_DIR / f"{name}.npy")
    names_file = FEATURES_DIR / f"{name}_names.txt"
    names = names_file.read_text(encoding="utf-8").splitlines() if names_file.exists() else None
    assert len(X) == len(load_ids(with_labels=False)), "file đặc trưng không khớp số dòng của all_ids.csv"
    return X, names


def check_preds(df: pd.DataFrame) -> None:
    """Kiểm tra file dự đoán (T-15): đủ cột, đủ ảnh val và test, nhãn khớp all_ids."""
    assert list(df.columns[:5]) == PRED_COLUMNS, f"cột phải là {PRED_COLUMNS}"
    ids = load_ids()
    need = ids[ids.split.isin(["val", "test"])]
    merged = need.merge(df, on="image_id", how="left", suffixes=("", "_p"))
    assert merged.score.notna().all(), "thiếu dự đoán cho một số ảnh val/test"
    assert (merged.grade == merged.true_grade).all(), "true_grade không khớp all_ids.csv"
    assert (merged.split == merged.split_p).all(), "cột split không khớp all_ids.csv"
    assert df.pred_grade.between(0, 4).all(), "pred_grade phải trong 0-4"


def save_preds(name: str, df: pd.DataFrame) -> None:
    """Ví dụ: save_preds("svm", df)."""
    assert name in MODELS, f"tên model phải là một trong {MODELS}"
    check_preds(df)
    OUT_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    df[PRED_COLUMNS].to_csv(OUT_PREDS_DIR / f"{name}.csv", index=False)


def load_preds(name: str) -> pd.DataFrame:
    return pd.read_csv(PREDS_DIR / f"{name}.csv")
