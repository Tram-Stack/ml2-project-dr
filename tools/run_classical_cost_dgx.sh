#!/usr/bin/env bash
# Run the RF/SVM/B7 common-machine benchmark via the group's GPU scheduler.
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 <version5/ml2-dr-shared> <t08-run-dir> <output.json>" >&2
    exit 2
fi

repo=$(cd "$(dirname "$0")/.." && pwd)
dgx_root=${ML2G_DGX_ROOT:-$HOME/Projects/USTH/2027_DR}
python="$dgx_root/.venv_A/bin/python"
scheduler="$dgx_root/workers_dgx/gpu_run.sh"
shared=$1
b7_run=$2
output=$3

source "$repo/deep/resources.env"

[[ -x "$python" ]] || { echo "Missing DGX Python: $python" >&2; exit 1; }
[[ -x "$scheduler" ]] || { echo "Missing GPU scheduler: $scheduler" >&2; exit 1; }
[[ -f "$b7_run/best.pt" ]] || { echo "Missing fine-tuned B7 checkpoint" >&2; exit 1; }
for file in features/cnn_eyepacs.npy features/cnn_eyepacs_ids.csv features/cnn_eyepacs_meta.json results/rf_grid.csv results/svm_grid.csv; do
    [[ -f "$shared/$file" ]] || { echo "Missing $shared/$file" >&2; exit 1; }
done
[[ ! -e "$output" ]] || { echo "Output already exists: $output" >&2; exit 1; }
mkdir -p "$(dirname "$output")"
# Resolve all arguments before the scheduler starts the command.
shared=$(realpath "$shared")
b7_run=$(realpath "$b7_run")
output=$(realpath -m "$output")
cd "$repo"

DR_JOB_GB="$POST_JOB_GB" DR_HOST_CAP="$POST_HOST_CAP" \
    "$scheduler" "${POST_CLASS:-light}" ml2g-classical-cost \
    "$python" -u "$repo/tools/measure_classical_cost.py" \
    --shared "$shared" --b7-run "$b7_run" --out "$output" \
    --mem-cap-gb "$POST_CAP_GB"
[[ -s "$output" ]] || { echo "Benchmark did not produce $output" >&2; exit 1; }
echo "DONE: $output"
