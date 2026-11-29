#!/usr/bin/env bash
set -eo pipefail

DEV="${1:-1}"
MODE="${2:-predict}"
OUT_DIR="${3:-/home/c00946898/cal_f1_1128/guard_f1/runs/run_1128}"
CASES="${4:-}"

source ~/env_ascend.sh >/dev/null 2>&1 || true
source /data/miniconda3/etc/profile.d/conda.sh
conda activate wj_autoscope

export ASCEND_RT_VISIBLE_DEVICES="${DEV}"
cd /home/c00946898/cal_f1_1128/guard_f1

EXTRA=()
if [ -n "${CASES}" ]; then
  EXTRA+=(--cases "${CASES}")
fi

python3 -u guard_contig_f1.py \
  --mode "${MODE}" \
  --model-json /home/c00946898/cal_f1_1128/calibration_f1/fitted_f1_model.json \
  --out-dir "${OUT_DIR}" \
  "${EXTRA[@]}"
