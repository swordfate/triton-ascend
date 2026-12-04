#!/usr/bin/env bash
set -eo pipefail
MODE="${1:-dry}"
DEV="${2:-1}"
source ~/env_ascend.sh >/dev/null 2>&1
source /data/miniconda3/etc/profile.d/conda.sh
conda activate wj_autoscope
export ASCEND_RT_VISIBLE_DEVICES="$DEV"
cd /home/c00946898/e_audit_1128

SCRIPTS=(
  e01_loop_bw
  e02_loop_reduction
  e03_multi_store_alias
  e04_mask_ir
  e05_simt_highw_w1store
  e06_autoblockify_and_2d
)

if [ "$MODE" = "dry" ]; then
  for s in "${SCRIPTS[@]}"; do
    echo "================ DRY: $s ================"
    python "e_audit/${s}.py" --quick --dry-run --out-dir "runs/dry_${s}" || echo "[DRY_FAILED] $s"
  done
elif [ "$MODE" = "full" ]; then
  TS=$(date +%Y%m%d_%H%M)
  for s in "${SCRIPTS[@]}"; do
    OUT="runs/${s}_${TS}"
    mkdir -p "$OUT"
    EXTRA=""
    if [ "$s" = "e02_loop_reduction" ] || [ "$s" = "e03_multi_store_alias" ] || [ "$s" = "e04_mask_ir" ]; then
      EXTRA="--dump-ir"
    fi
    echo "================ FULL: $s -> $OUT ================"
    python "e_audit/${s}.py" --passes 3 $EXTRA --out-dir "$OUT" 2>&1 | tee "$OUT/run.log"
  done
else
  OUT="runs/${MODE}_$(date +%Y%m%d_%H%M)"
  mkdir -p "$OUT"
  EXTRA=""
  if [ "$MODE" = "e02_loop_reduction" ] || [ "$MODE" = "e03_multi_store_alias" ] || [ "$MODE" = "e04_mask_ir" ]; then
    EXTRA="--dump-ir"
  fi
  python "e_audit/${MODE}.py" --passes 3 $EXTRA --out-dir "$OUT" 2>&1 | tee "$OUT/run.log"
fi
