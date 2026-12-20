# deep/ — B7 + CBAM branch (T-08 fine-tune, T-09 features), DGX only

| File | Role |
|---|---|
| `cbam_model.py` | byte-identical copy of ProjectDR2026 `src/training/model.py` (B7 + CBAM + Linear head) |
| `models.py` | builds the model from a checkpoint; Stage-1 path = key `stage1_checkpoint` (env `ML2G_STAGE1_CHECKPOINT` or `local_paths.json`), SHA-256 checked |
| `data.py` | datasets on the shared split and `common/preprocess.py` (or the `cache/pre600` PNGs); augmentation on train only |
| `train.py` | T-08: fine-tune from Stage 1, AdamW 2e-5, cosine 20 epochs, SmoothL1, batch 16 (= micro-batch × accumulation), epoch chosen by val RMSE |
| `predict.py` | best checkpoint → `preds/b7_finetune.csv` (val + test, 1 view) + val-fitted thresholds (`eval.thresholds`) |
| `features.py` | T-09: frozen Stage-1 features (CBAM → GAP → 2560-d) → `features/cnn_eyepacs.npy` |
| `val_metrics.py`, `cost.py`, `summarize.py` | val metrics with bootstrap CIs, cost measurements, `reports/B_deep_results.md` |
| `rounder.py` | verbatim copy of the original OptimizedRounder, only to record its thresholds next to the shared ones |
| `pipeline.sh` | detached driver on the lab's GPU scheduler (`workers_dgx/gpu_run.sh`): `pipeline.sh t08` or `pipeline.sh t09` |
| `smoke.sh` | 32-image smoke test of all stages |
| `resources.env` | memory caps and micro-batch read by `pipeline.sh` |

Server layout: `pipeline.sh` and `smoke.sh` use `ML2G_DGX_ROOT` (default `$HOME/Projects/USTH/2027_DR`, the folder with `workers_dgx/` and `.venv_A/`). Outputs go to `deep/runs/` (untracked) and `preds/`, `features/` (Kaggle only).
