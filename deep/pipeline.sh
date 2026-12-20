#!/bin/bash
# ML2G deep-branch driver (detached). usage: pipeline.sh t08|t09
#   t08: train (heavy) -> predict (light) -> val metrics (CPU) -> cost (light)
#   t09: frozen Stage-1 feature extraction (light; heavy fallback if no light slot frees up)
# Writes runs/<job>/log (heartbeat every 5 min), runs/<job>/DONE or runs/<job>/BLOCKED.
# One automatic retry after a memory kill, resuming from the last checkpoint/chunk.
# Resource numbers are read from deep/resources.env at every attempt.
set -u
L=$(cd "$(dirname "$0")" && pwd)
ML2G=$(dirname "$L")
P=${ML2G_DGX_ROOT:-$HOME/Projects/USTH/2027_DR}   # folder with workers_dgx/ and .venv_A/
W=$P/workers_dgx
PY=$P/.venv_A/bin/python
JOB=$1
D=$L/runs/$JOB
mkdir -p "$D"
LOG=$D/log
vn() { TZ=Asia/Ho_Chi_Minh date '+%F %H:%M:%S'; }
say() { echo "[$(vn) VN] PIPE $*" >> "$LOG"; }
num() { local v; v=$(cat "$W/$1" 2>/dev/null); [[ "$v" =~ ^[0-9]+$ ]] && echo "$v" || echo "$2"; }
res() { source "$L/resources.env"; }

exec 7>"$D/.pipeline.lock"
flock -n 7 || { echo "[$(vn) VN] another pipeline for $JOB is running" >> "$LOG"; exit 0; }
rm -f "$D/BLOCKED"
echo $$ > "$D/pipeline.pid"
say "pipeline start pid=$$ job=$JOB"

( while kill -0 $$ 2>/dev/null; do
    h=""; [ -f "$D/history.csv" ] && h="last_epoch_row=$(tail -n 1 "$D/history.csv" | cut -d, -f1,4,7)"
    echo "[$(vn) VN] HEARTBEAT stage=$(cat "$D/STAGE" 2>/dev/null) $h lastlog=$(grep -v HEARTBEAT "$LOG" | tail -n 1 | cut -c1-140)" >> "$LOG"
    sleep 300
  done ) &
HB=$!
trap 'kill $HB 2>/dev/null' EXIT

memkill() {
  local rc=$1
  case $rc in 137|143|9|15) return 0;; esac
  tail -n 40 "$LOG" | grep -qE "OutOfMemoryError|CUDA out of memory|out of memory|Killed"
}

blocked() { { echo "job=$JOB stage=$1 rc=$2 time=$(vn) VN"; echo "--- log tail"; grep -v HEARTBEAT "$LOG" | tail -n 80; } > "$D/BLOCKED"; say "BLOCKED stage=$1 rc=$2"; exit 1; }

run_stage() {
  local st=$1 done_file=$2; shift 2
  if [ -e "$done_file" ]; then say "$st already done"; return 0; fi
  echo "$st" > "$D/STAGE"
  local try=0 rc
  while :; do
    say "$st attempt $((try + 1))"
    "$@"; rc=$?
    if [ $rc -eq 0 ] && [ -e "$done_file" ]; then say "$st ok"; return 0; fi
    if [ $rc -eq 3 ] && [ "$st" = train ] && [ ! -e "$D/FP32" ]; then
      say "train rc=3 (fp16 unstable): moving fp16 checkpoints to $D/fp16_unstable and restarting in fp32"
      mkdir -p "$D/fp16_unstable"; mv "$D"/last.pt "$D"/best.pt "$D"/best.json "$D"/history.csv "$D/fp16_unstable/" 2>/dev/null
      touch "$D/FP32"; continue
    fi
    if [ $try -lt 1 ] && memkill $rc; then
      try=$((try + 1)); local s; s=$(num RETRY_SECONDS 300)
      say "$st rc=$rc looks like a memory kill; single retry in ${s}s (resumes from last checkpoint)"
      sleep "$s"; continue
    fi
    blocked "$st" "$rc"
  done
}

gpu() {  # gpu <class> <name> <JOB_GB> <HOST_CAP> cmd...
  local cls=$1 name=$2 gb=$3 host=$4; shift 4
  DR_JOB_GB=$gb DR_HOST_CAP=$host "$W/gpu_run.sh" "$cls" "$name" "$@" >> "$LOG" 2>&1
}

t08_train() { res; local x=""; [ -e "$D/FP32" ] && x="--no-amp"
  gpu heavy ml2g-b7-t08 "$T08_JOB_GB" "$T08_HOST_CAP" "$PY" -u "$L/train.py" --out "$D" --micro "$T08_MICRO" --mem-cap-gb "$T08_CAP_GB" $x; }
t08_predict() { res; gpu "${POST_CLASS:-light}" ml2g-b7-t08-pred "$POST_JOB_GB" "$POST_HOST_CAP" "$PY" -u "$L/predict.py" --run "$D" --out-csv "$ML2G/preds/b7_finetune.csv" --mem-cap-gb "$POST_CAP_GB"; }
t08_valm() { "$PY" -u "$L/val_metrics.py" --preds "$ML2G/preds/b7_finetune.csv" --out "$D/val_metrics.json" >> "$LOG" 2>&1; }
t08_cost() { res; gpu "${POST_CLASS:-light}" ml2g-b7-t08-cost "$POST_JOB_GB" "$POST_HOST_CAP" "$PY" -u "$L/cost.py" --run "$D" --mem-cap-gb "$POST_CAP_GB"; }

t09_extract() {
  res
  local wait_min=${T09_LIGHT_WAIT_MIN:-60} cmd=("$PY" -u "$L/features.py" --out-dir "$ML2G/features" --mem-cap-gb "$POST_CAP_GB")
  DR_JOB_GB=$POST_JOB_GB DR_HOST_CAP=$POST_HOST_CAP "$W/gpu_run.sh" light ml2g-t09 "${cmd[@]}" >> "$LOG" 2>&1 &
  local gp=$! t0; t0=$(date +%s)
  while kill -0 "$gp" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -gt $((wait_min * 60)) ] && ! pgrep -P "$gp" -x systemd-run >/dev/null; then
      say "no light slot after ${wait_min} min (all light slots held); cancelling own waiting wrapper pid=$gp, using a heavy slot"
      kill "$gp" 2>/dev/null; wait "$gp" 2>/dev/null
      gpu heavy ml2g-t09 "$POST_JOB_GB" "$POST_HOST_CAP" "${cmd[@]}"; return $?
    fi
    sleep 30
  done
  wait "$gp"
}

case $JOB in
  t08)
    run_stage train "$D/train_done.json" t08_train
    run_stage predict "$ML2G/preds/b7_finetune.csv" t08_predict
    run_stage val_metrics "$D/val_metrics.json" t08_valm
    run_stage cost "$D/cost.json" t08_cost
    ;;
  t09)
    run_stage extract "$ML2G/features/cnn_eyepacs.npy.sha256" t09_extract
    ;;
  *) echo "usage: $0 t08|t09"; exit 2;;
esac
echo "done" > "$D/STAGE"
date '+%F %H:%M:%S' > "$D/DONE"
say "DONE"
echo "$(TZ=Asia/Ho_Chi_Minh date '+%F %H:%M') VN B(deep): $JOB pipeline DONE ($D)" >> "$ML2G/STATUS.md"
