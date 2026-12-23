# T-13 — RF handoff checklist (self-review)

Status: PASS = checked; PENDING = DGX measurement or independent approval.

| Item | Status | Evidence |
|---|---|---|
| A1 Frozen Stage-1 features and row order | PASS | T-09 metadata, 3662 x 2560, finite, feature IDs match split IDs |
| A2 Shared preprocessing, one view, eval mode | PASS (documentation) | deep/features.py and T09_cnn_eyepacs_meta.json describe pre600, no augmentation, fp16, eval |
| A3 Count CNN extraction cost | PASS (historical) / PENDING (remeasure) | T-09 656.9 s across 3662 images, batch 16 wall 179.38 ms/image; historical B7 cost 182.92 ms/image feature end-to-end at batch 1 |
| A4 Labels from common.io.load_ids | PASS | Kaggle runner and strict check; independent label file is not local |
| B1 Scaler fit train only | PASS | mean/scale independently match 2565 training rows |
| B2 RF fit train only | PASS | classical/run.py grid and selected refit use X_train/y_train |
| B3 Fixed val selection, no CV | PASS | ParameterGrid with validation RMSE |
| B4 Seed 42 | PASS | RF random_state=42 and shared deterministic thresholds |
| C1 Board grid | PASS | 500 trees, 3 max_features x 3 min_samples_leaf = 9 |
| C2 Min validation RMSE | PASS | sqrt/1, 0.532909; saved predictions reproduce it |
| C3 No test evaluation | PASS | No test metric column or scoring in runner; export and structural checks only |
| D1 Val-only thresholds | PASS | sidecar fitted_on=val, n_val=549; refit agrees |
| D2 Strict predictions | PASS | Kaggle strict OK; local file IDs/order/split agree, 1097 rows |
| D3 Gate | PASS | No test scoring performed; gate not opened |
| E Common DGX measurement | PENDING | Script prepared, execute on DGX with SVM and B7 |

## Cost handoff

Run from the repo root on the DGX with the usual environment and GPU scheduling arrangement:

    bash tools/run_classical_cost_dgx.sh /path/to/version5/ml2-dr-shared /path/to/deep/runs/t08 /path/to/private/results/classical_cost_dgx.json

Set the normal common.io paths for APTOS labels, Stage-1 checkpoint and pre600 cache. The script verifies feature SHA-256 and row order, uses the frozen checkpoint, fits the selected RF and SVM on train only, and measures both and fine-tuned B7 on the same first 220 validation images. The first 20 are warm-up; latency records mean, median, p90 on 200 images, FP16 autocast and batch 1. It records concurrent GPU processes before/after each model. The classical end-to-end timing includes cached PNG decode, normalization, GPU transfer, CNN forward, transfer back to CPU, scaling and regressor prediction. B7 uses the existing deep/cost.py timing function. No scoring or threshold selection is performed.

For training cost report scaler + chosen regressor fit on cached training features separately from the shared T-09 feature generation (656.9 seconds for all 3662 images). This historical batch extraction includes the full feature set and must not be interpreted as train-only extraction or added to per-image inference again. The previously recorded validation-only RF Kaggle timing is 13.97 s fit and 0.2329 ms/image batch prediction, excluding CNN; it is not a DGX measurement. Historical B7 latency 191.60 ms/image and frozen feature extraction 182.92 ms/image are context only until the new common-machine run completes. For B7 training cost use the original DGX history (7.14 hours train+validation).

Independent T-13 reviewer sign-off: pending. The team should resolve E before the final cost table. Keep result JSON on the private storage.

The launcher uses the group GPU scheduler and DGX Python environment, with memory limits from deep/resources.env. It checks required input files and refuses to overwrite an existing benchmark output.

## Bổ sung bàn giao trước gate

- PASS: cả 10 tệp RF/SVM trong ZIP upload Version 5 khớp từng byte với bản local đã giải nén.
- PASS: 549 ID và nhãn validation giống nhau giữa RF, SVM và B7; ngưỡng validation của cả ba khớp khi fit lại.
- Tham khảo kết quả validation trong pre_gate_validation_comparison.md và JSON tương ứng. Khoảng tin cậy nhóm không thay thế đánh giá cuối trên test.
- Gói gửi Phong: T12_DGX_Phong_code_only.zip. Chờ kết quả DGX thật và reviewer ký xác nhận độc lập.
