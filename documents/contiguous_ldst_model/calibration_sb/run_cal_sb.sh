#!/usr/bin/env bash
set -eo pipefail
MODE="${1:-dry}"
DEV="${2:-1}"
PASSES="${3:-3}"

source ~/env_ascend.sh >/dev/null 2>&1
source /data/miniconda3/etc/profile.d/conda.sh
conda activate wj_autoscope
export ASCEND_RT_VISIBLE_DEVICES="$DEV"
cd /home/c00946898/cal_f1_1128

if [ "$MODE" = "dry" ]; then
  for s in sb01_single_equiv sb02_loop_equiv; do
    echo "================ DRY: $s ================"
    python "calibration_sb/${s}.py" --quick --dry-run --out-dir "runs/dry_${s}" || echo "[DRY_FAILED] $s"
  done
elif [ "$MODE" = "all" ]; then
  TS=$(date +%Y%m%d_%H%M)
  for s in sb01_single_equiv sb02_loop_equiv; do
    OUT="runs/${s}_${TS}"
    mkdir -p "$OUT"
    echo "================ RUN: $s -> $OUT (passes=$PASSES) ================"
    npu-smi info | grep -E "Ascend950PR|0000:" || true
    python "calibration_sb/${s}.py" --passes "$PASSES" --out-dir "$OUT" 2>&1 | tee "$OUT/run.log"
  done
else
  TS=$(date +%Y%m%d_%H%M)
  OUT="runs/${MODE}_${TS}"
  mkdir -p "$OUT"
  python "calibration_sb/${MODE}.py" --passes "$PASSES" --out-dir "$OUT" 2>&1 | tee "$OUT/run.log"
fi
