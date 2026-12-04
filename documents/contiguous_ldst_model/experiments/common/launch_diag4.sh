#!/bin/bash
# 杀残留 + 清目录 + 启动看护（diag4_watchdog.sh）。整体做成文件，避免调用方命令行里
# 出现 pkill 的匹配模式（此前两次自匹配把调用方 ssh 会话杀掉了）。
bash /root/work/ldst_runs/kill_diag.sh
rm -rf /root/work/ldst_runs/diag3_20261127 /root/work/ldst_runs/diag4_20261127
chmod +x /root/work/ldst_runs/diag4_watchdog.sh
nohup bash /root/work/ldst_runs/diag4_watchdog.sh > /root/work/ldst_runs/diag4_watchdog_nohup.out 2>&1 &
sleep 2
echo "watchdog: $(ps -eo pid,etimes,args | grep "diag4_watchdog" | grep -v grep | head -1)"
exit 0
