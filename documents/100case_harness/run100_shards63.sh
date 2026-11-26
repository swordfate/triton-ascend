#!/bin/bash
# run100_shards63.sh <DEVICE> <SHARD> <OUTROOT>
set -u
DEV=$1; SHARDS=$2; OUTROOT=$3
export ASCEND_RT_VISIBLE_DEVICES=$DEV
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
export PATH=/home/c00946898/bishengir-install/bin:$PATH
export LD_LIBRARY_PATH=/home/c00946898/bishengir-install/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/home/c00946898/guard_wheels/loopv2:/usr/local/Ascend/ascend-toolkit/python/site-packages:${PYTHONPATH:-}
ulimit -n 1048576
cd /home/c00946898/cc-harness
mkdir -p "$OUTROOT"
export TRITON_CACHE_DIR="$OUTROOT/cache_s$SHARDS"
rm -rf "$TRITON_CACHE_DIR"
echo "=== shard $SHARDS on device $DEV ==="
python3 run_generalization_matrix.py \
  --manifest generalization_matrix_v140_all_100.json \
  --output-root "$OUTROOT" \
  --profile /home/c00946898/guard_wheels/loopv2/triton/_C/ascend/costmodel_profiles/simd_simt/ascend_950pr_simd_simt_v1.json \
  --expected-bishengir /home/c00946898/bishengir-install/bin/bishengir-compile \
  --warmup 3 --repeats 7 \
  --measurement-processes 1 --disable-profiler \
  --shard-index "$SHARDS" --shard-count 8 \
  > "$OUTROOT/shard$SHARDS.out" 2>&1
echo "shard $SHARDS rc=$?"
