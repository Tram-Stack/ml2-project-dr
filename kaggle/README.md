# Kaggle dataset `ml2-dr-shared` (private)

Kaggle holds what cannot go to GitHub (features, predictions) and gives every notebook the same copy of the code and split. APTOS images and labels are never uploaded: add the competition `aptos2019-blindness-detection` to the notebook instead.

## Contents

| Folder | Files | Added by |
|---|---|---|
| `common/`, `eval/`, `gate/`, `review/`, `splits/`, `docs/` | code, `splits/split_ids.csv`, protocol | copy of this repo |
| `features/` | `cnn_eyepacs.npy` (3,662 × 2560, row order = `splits/split_ids.csv`), `cnn_eyepacs_ids.csv`, `cnn_eyepacs_meta.json`, `cnn_eyepacs.npy.sha256` | group 1 (T-09) |
| `preds/` | `b7_finetune.csv` + `.thresholds.json` | group 1 (T-08), from the server |
| `preds/` | `svm.csv`, `rf.csv` + `.thresholds.json`, grid logs | group 2 (T-11, T-12) |

## Update

- Web: open the dataset → **New Version** → upload the new files into the right folder → version note (for example "T-11: preds/svm.csv").
- From a notebook: Output → **Create new dataset version**.
- Upload a new version whenever the code or the split changes on GitHub.
- Write the version number in the task's note in the assignment doc, so everybody knows which version they use.

## Sharing

Settings → Sharing: add the other five members as collaborators (Can edit). Keep the dataset **Private**: `preds/*.csv` contain competition labels.

CLI alternative: set `id` in `dataset-metadata.json` to `<username>/ml2-dr-shared`, put it in the upload folder, then `kaggle datasets version -p <folder> --dir-mode zip -m "<note>"`.
