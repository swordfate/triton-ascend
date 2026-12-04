#!/usr/bin/env bash
set -eo pipefail
SUITE="${1:-dry}"
DEV="${2:-1}"
PASSES="${3:-3}"

source ~/env_ascend.sh >/dev/null 2>&1
source /data/miniconda3/etc/profile.d/conda.sh
conda activate wj_autoscope
export ASCEND_RT_VISIBLE_DEVICES="$DEV"
cd /home/c00946898/cal_f1_1128

ALL_SUITES=(
  suite_a1_simd_single
  suite_a2_simt_load
  suite_a3_simt_store
  suite_b_multi_access
  suite_c_loop
  suite_d_grid_bw
)

if [ "$SUITE" = "dry" ]; then
  for s in "${ALL_SUITES[@]}"; do
    echo "================ DRY: $s ================"
    python "calibration_f1/${s}.py" --quick --dry-run --out-dir "runs/dry_${s}" || echo "[DRY_FAILED] $s"
  done
elif [ "$SUITE" = "all" ]; then
  TS=$(date +%Y%m%d_%H%M)
  for s in "${ALL_SUITES[@]}"; do
    OUT="runs/${s}_${TS}"
    mkdir -p "$OUT"
    echo "================ RUN: $s -> $OUT (passes=$PASSES) ================"
    npu-smi info | grep -E "Ascend950PR|0000:" || true
    python "calibration_f1/${s}.py" --passes "$PASSES" --out-dir "$OUT" 2>&1 | tee "$OUT/run.log"
  done
else
  TS=$(date +%Y%m%d_%H%M)
  OUT="runs/${SUITE}_${TS}"
  mkdir -p "$OUT"
  echo "================ RUN: $SUITE -> $OUT (passes=$PASSES) ================"
  npu-smi info | grep -E "Ascend950PR|0000:" || true
  python "calibration_f1/${SUITE}.py" --passes "$PASSES" --out-dir "$OUT" 2>&1 | tee "$OUT/run.log"
fi
