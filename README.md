# ML2 project — DR grading on APTOS 2019: SVM vs Random Forest vs EfficientNet-B7 + CBAM

Course project of *Machine Learning and Data Mining II* (USTH), group 2.
Three models are compared under one protocol: an SVM and a Random Forest trained on frozen CNN features, and the CNN itself fine-tuned end to end.

| Model | Input | Trained on APTOS |
|---|---|---|
| SVM (SVR, RBF kernel) | 2560-d features of the frozen Stage-1 B7 + CBAM (pretrained on EyePACS) | the regressor only |
| Random Forest (500 trees) | same features | the regressor only |
| B7 + CBAM fine-tune | 600×600 image | the whole network, starting from the same Stage-1 checkpoint |

All three use the same split, the same preprocessing, a regression score cut into grades 0–4 by Nelder–Mead thresholds fitted on val, selection on val only (RMSE), and a test set that stays sealed until the gate (T-16). Details: [`docs/comparison.md`](docs/comparison.md).

## Where things live

| What | GitHub (this private repo) | Kaggle dataset `ml2-dr-shared` (private) | DGX server only |
|---|---|---|---|
| Code (`common/`, `eval/`, `gate/`, `review/`, `splits/`, `stats/`, `tools/`, `tests/`) | yes | yes (copy, for notebooks) | clone |
| Split `splits/split_ids.csv` (no labels) | yes | yes | yes |
| APTOS labels and images | **never** | **never** (add the competition `aptos2019-blindness-detection` to the notebook) | yes |
| CNN features `features/cnn_eyepacs.npy` (37.5 MB) | no | **yes** | yes |
| Predictions `preds/*.csv` (contain `true_grade`) | no | **yes** | yes |
| Checkpoints `*.pth` | no | no | yes |
| Reports, cost, training history, feature metadata (`reports/`) | yes | no | yes |
| Statistics tables `stats/tables/` | yes | no | yes |
| Statistics figures `stats/out/` (contain APTOS images) | no | no | yes |

Rule of thumb: anything with labels, images, features, predictions or weights stays off GitHub. Server paths go in the untracked `local_paths.json`, never in tracked files.

## Status (20/12/2026)

| Task | State | Output |
|---|---|---|
| T-03/T-04 split | done | `splits/split_ids.csv`: train 2,565 / val 549 / test 548, grouped by near-duplicates |
| T-05 statistics | done | `stats/tables/`, figures on the server |
| T-07 evaluation, T-13/T-16/T-17 gate tools | done, gate **not opened** | `eval/`, `gate/`, `review/`, 122 tests |
| T-09 features | done (review: Phong) | `features/cnn_eyepacs.npy` on Kaggle; metadata in `reports/T09_cnn_eyepacs_meta.json` |
| T-08 B7 fine-tune | done (review: Phong) | val QWK 0.918; `preds/b7_finetune.csv` on Kaggle; `reports/B_deep_results.md` |
| T-10–T-12 SVM, RF | to do (group 2) | `preds/svm.csv`, `preds/rf.csv` |
| T-13 review → T-16 gate → T-17 final table | waiting for SVM and RF | `results/final/` |

The deep-learning code is in [`deep/`](deep/README.md) (runs on the DGX only).

### Thresholds are machine-independent
QWK is a step function of the thresholds, so `scipy.optimize.minimize(method="Nelder-Mead")` can stop on a different plateau on another machine (on 20/12 the B7 thresholds differed between the DGX and a laptop by one val image). `eval/thresholds.py` now runs the same Nelder–Mead algorithm with scipy's default parameters in plain Python floats, with a stable sort and an exact integer QWK, so the same scores give bit-identical thresholds everywhere (for B7 it lands on the same thresholds as the DGX run, to within 1e-15, with identical grades). `check_preds --strict` can therefore be run on Kaggle or on the DGX with the same result.

## Group 2: SVM and RF on Kaggle

1. Open a Kaggle notebook and add two inputs: the competition `aptos2019-blindness-detection` and the dataset `ml2-dr-shared`.
2. Run [`notebooks/00_kaggle_start.ipynb`](notebooks/00_kaggle_start.ipynb): it loads the labels, the split and the features and checks that they line up.
3. Follow the steps in [`docs/comparison.md`](docs/comparison.md) and the checklist [`review/classical_checklist.md`](review/classical_checklist.md): scaler fitted on train only, configuration chosen by val RMSE, thresholds with `eval.thresholds`, no metric on test.
4. Save `preds/svm.csv` or `preds/rf.csv` (+ `.thresholds.json`), the grid log and the scaler to the notebook output, then add them to a new version of `ml2-dr-shared`.

```python
import os, sys
sys.path.insert(0, "/kaggle/input/ml2-dr-shared")
os.environ["ML2G_APTOS_LABELS_CSV"] = "/kaggle/input/aptos2019-blindness-detection/train.csv"
from common.io import load_ids          # image_id, grade, group, split, touches_eyepacs
```

## Setup on a machine with the data

Paths are never hard-coded. Copy `local_paths.example.json` to `local_paths.json` (untracked) or set `ML2G_<KEY>` environment variables (for example `ML2G_APTOS_LABELS_CSV`). Requirements: `pip install -r requirements.txt`.

## Pipeline (run from the repository root)

| Step | Command | Output |
|---|---|---|
| T-03/T-04 split | `python -m splits.make_split` | `splits/all_ids.csv` (untracked, has grades), `splits/split_ids.csv`, `split_report.json`, `split_summary.csv` |
| Preprocessing check | `python -m tools.verify_preprocess` | `common/PREPROCESS_VERIFY.json` (pixel-identical to the original ProjectDR2026 pipeline) |
| Preprocessed cache | `python -m common.build_cache --verify` | `cache/pre600/<id>.png` (untracked) |
| T-05 statistics | `python -m stats.make_stats` | `stats/tables/*.csv`, figures in `stats/out/` (untracked) |
| T-07 tests | `python -m pytest -q tests` | 122 tests |
| Thresholds | `python -m eval.thresholds preds/<m>.csv --write --apply` | `preds/<m>.thresholds.json` |
| Prediction check | `python -m eval.check_preds --strict preds/*.csv` | PASS / FAIL |
| Val metrics | `python -m eval.metrics preds/<m>.csv --split val`; `python -m eval.bootstrap preds/a.csv --vs preds/b.csv --split val` | JSON |
| T-13 review | `python -m review.check_classical --method svm ...` | see `review/classical_checklist.md` |
| T-16 gate | `python -m gate.open_gate --dry-run`, then `--confirm "OPEN TEST ONCE"` | `gate/OPENED.json` |
| T-17 results | `python -m eval.final_table` | `results/final/` |
| Gate rehearsal | `python -m tools.rehearse_gate` | synthetic labels only |

## Repository layout

```
common/      data access (labels joined at run time), preprocessing, cache
deep/        B7 + CBAM fine-tune (T-08) and feature extraction (T-09), DGX only
eval/        metrics, bootstrap CIs, thresholds, prediction checks, test seal, final table
gate/        protocol.json and the one-time gate opener (T-16)
review/      T-13 cross-review of the classical branch
splits/      split_ids.csv (no labels), make_split.py, split report
stats/       T-05 descriptive statistics
tools/       preprocessing check, gate rehearsal
tests/       unit tests of eval/ and review/
docs/        comparison protocol
reports/     handoff and review notes, B7 val results, cost, feature metadata
manifests/   near-duplicate and APTOS–EyePACS edge lists, ids of the DR project's 542-image pool
reference/   aggregated report of the old B7 run (description only, not comparable)
kaggle/      how to update the Kaggle dataset
notebooks/   Kaggle notebooks
features/ preds/ results/   untracked (Kaggle / server)
```

## Boundary with the DR project

The 542-image evaluation pool of the DR project (`manifests/dr_pool542_ids.csv`) falls inside this split: 381 train, 74 val, 87 test. The B7 fine-tuned here (T-08) has seen 381 of those images, so it must not be evaluated on that pool, and results on that pool do not go into this project.

## Rules

Never commit images, labels, checkpoints, features, predictions or server paths. Seed 42 everywhere. Numbers in the report come from generated files. Do not compute any metric on test before the gate.
