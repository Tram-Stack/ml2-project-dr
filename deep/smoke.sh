#!/bin/bash
# SMOKE ONLY: 32 real-train images relabelled train/val/test; 2 optimizer steps; all stages.
set -e
L=$(cd "$(dirname "$0")" && pwd)
PY=${ML2G_DGX_ROOT:-$HOME/Projects/USTH/2027_DR}/.venv_A/bin/python
S=$L/runs/smoke
rm -rf "$S"; mkdir -p "$S"
cd "$L"
$PY -u train.py --out "$S" --smoke 32 --max-steps 2 --micro ${MICRO:-8} --mem-cap-gb ${CAP:-30}
$PY -u predict.py --run "$S" --out-csv "$S/preds_smoke.csv" --smoke 32 --mem-cap-gb 10
$PY -u val_metrics.py --preds "$S/preds_smoke.csv" --out "$S/val_metrics.json" --B 50
$PY -u cost.py --run "$S" --smoke 32 --mem-cap-gb 10
$PY -u features.py --out-dir "$S/features" --smoke 32 --mem-cap-gb 10
echo SMOKE_OK
