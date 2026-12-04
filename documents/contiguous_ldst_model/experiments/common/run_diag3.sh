#!/bin/bash
# store_r（补跑）+ E-A/E-B/E-C 三个循环补做实验，顺序跑。用法：run_diag3.sh [卡号]（默认 2）。
# 用 kill_diag3 停止。
CARD=${1:-2}
R=/root/work/ldst_runs/diag3_20261127
mkdir -p $R
D=/root/work/loadstore_078/contiguous_ldst_model/experiments
for item in \
  "store_r=common/diag_store_r.py" \
  "loop_size=common/diag_loop_size.py" \
  "loop_depth=common/diag_loop_depth.py" \
  "loop_compute=common/diag_loop_compute.py" ; do
  name=${item%%=*}; script=${item#*=}
  mkdir -p $R/$name
  /root/work/ldst_runs/run_one.sh $R/$name/$name.log $CARD $script --out-dir $R/$name
  rc=$(grep "^END" $R/$name/$name.log | tail -1)
  echo "$(date '+%F %T') $name $rc" >> $R/chain.log
done
echo "$(date '+%F %T') DIAG3_DONE" >> $R/chain.log
