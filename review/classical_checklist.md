# T-13 cross-review checklist: classical branch (SVR, RandomForest)

Reviewer fills one copy per method. Automatic part:
`python -m review.check_classical --method svm|rf --preds preds/<m>.csv --features features/cnn_eyepacs.npy --scaler <scaler file> --grid <grid log> --source <training scripts>`
(PASS/WARN/FAIL per item; every FAIL blocks the gate, every WARN needs a written reason below).

## A. Inputs
- [ ] Features = frozen Stage-1 B7+CBAM (EyePACS-pretrained), 2560-d, `features/cnn_eyepacs.npy`, 3,662 rows in `splits/all_ids.csv` order (R5).
- [ ] Features were extracted with `common/preprocess.py` (or the `cache/pre600` PNGs), one view, no TTA, model in eval mode.
- [ ] Extraction time is logged and counted in the classical cost (board: SVM/RF cost includes B7 feature extraction).
- [ ] Labels come from `common.io.load_ids()` only (joined at runtime, never copied into tracked files).

## B. Fitting uses train only
- [ ] StandardScaler fitted on train rows only; val/test only `transform` (R2, S1).
- [ ] SVR / RF fitted on train rows only (no refit on train+val unless agreed by the group before the gate and documented).
- [ ] No cross-validation, GridSearchCV or KFold used to pick configs (S2); selection uses the fixed val split.
- [ ] Seed 42 for everything random (RF `random_state=42`).

## C. Selection uses val only
- [ ] Grid = board grid: SVR RBF, gamma="scale", C in {0.1, 1, 10, 100}, epsilon in {0.1, 0.5}; RF 500 trees, max_features in {"sqrt", 0.1, 0.3}, min_samples_leaf in {1, 5, 10} (R3).
- [ ] Every grid row logged with its val RMSE of the continuous score; selected row = minimum val RMSE (R3, R4).
- [ ] No test column, test score or test metric anywhere in logs, notebooks or printed output (R3, S3).

## D. Thresholds and predictions
- [ ] Nelder–Mead thresholds fitted on val only with `eval.thresholds` (init 0.5/1.5/2.5/3.5); sidecar `preds/<m>.thresholds.json` written (R1).
- [ ] `preds/<m>.csv` has columns `image_id, split, true_grade, score, pred_grade`, val+test in all_ids order; `python -m eval.check_preds --strict preds/<m>.csv` passes (R1).
- [ ] Test predictions were written but never scored (no `--split test` call, no metric on test rows).

## E. Cost
- [ ] Train time and per-image prediction time measured on the DGX with the same protocol as the deep branch; feature-extraction time added for SVM/RF.

## Reviewer notes
| item | status | reason / evidence |
|---|---|---|
| | | |
