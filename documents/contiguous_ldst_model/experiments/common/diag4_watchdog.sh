#!/bin/bash
# 看护：每 10 分钟按 卡1→0→3→2 顺序探测哪张卡能实际响应（torch_npu 初始化 + 小张量，
# 120 秒超时），第一张恢复响应的卡立刻启动 store_r + E-A/E-B/E-C 链条。
# 背景：2026-11-27 晚宿主负载 130~150 + Q4 pytest 编译风暴，卡 1 驱动事件楔死、
# 卡 4 初始化 180 秒无响应，暂时无法上卡。日志：$R/watchdog.log
R=/root/work/ldst_runs
D=/root/work/loadstore_078/contiguous_ldst_model/experiments
LOG=$R/watchdog.log
source /usr/local/Ascend/cann-9.1.0/set_env.sh > /dev/null 2>&1
while true; do
  for card in 1 0 3 2; do
    echo "$(date '+%F %T') probing card $card" >> $LOG
    if ASCEND_RT_VISIBLE_DEVICES=$card timeout 120 python -c "
import torch, torch_npu
torch_npu.npu.set_device(0)
x = torch.randn(1000, device='npu')
print('probe ok', float(x[:2].sum().cpu()))
" >> $LOG 2>&1; then
      echo "$(date '+%F %T') card $card OK -> launching diag chain" >> $LOG
      bash $D/common/run_diag3.sh $card
      echo "$(date '+%F %T') diag chain finished" >> $LOG
      exit 0
    fi
  done
  sleep 600
done
