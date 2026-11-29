#!/bin/bash
# 杀掉我们自己的诊断链条（store_r / E-A / E-B / E-C / run_diag3）。单独放成文件，
# 避免在命令行里写 pkill -f 时匹配到调用方自己的命令行。
pkill -f "diag_loop_size.py"
pkill -f "diag_loop_depth.py"
pkill -f "diag_loop_compute.py"
pkill -f "diag_store_r.py"
pkill -f "run_diag3.sh"
pkill -f "diag3_20261127"
pkill -f "diag4_20261127"
sleep 2
pkill -9 -f "diag_loop_size.py" 2>/dev/null
pkill -9 -f "diag_loop_depth.py" 2>/dev/null
pkill -9 -f "diag_loop_compute.py" 2>/dev/null
pkill -9 -f "diag_store_r.py" 2>/dev/null
exit 0
