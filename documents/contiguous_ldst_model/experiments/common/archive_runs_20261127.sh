#!/bin/bash
# 把 2026-11-27 在 37 上的各轮运行结果归档进各实验目录的 runs/ 子目录。
# 在 37 的 experiments 目录下运行：bash common/archive_runs_20261127.sh
# 每一行 = 一次运行：来源目录、名字（run_开始时间）、是否有效（valid / reference / superseded）、
# 测量骨架的版本（A / B / C / D，含义见各实验 runs/README.md）、备注。
set -u
cd "$(dirname "$0")/.." || exit 1
L=/root/work/ldst_runs
D=$L/diag_20261127
P() { python3 common/archive_run.py pack "$@" || echo "PACK FAILED: $*"; }

# ---------------- S0：冒烟与噪声、冷热（两个脚本共用 s00_basics/）----------------
P --src $L/chain_20261127_1016/s00_smoke     --dest s00_basics/runs --name smoke_run_20261127_1016     --label superseded --harness A --note "第 1 轮。旧骨架：store 的 kernel 带 anchor"
P --src $L/chain_20261127_1115/s00_smoke     --dest s00_basics/runs --name smoke_run_20261127_1115     --label reference --harness B --note "第 3 轮"
P --src $L/chain_20261127_1250/s00_smoke     --dest s00_basics/runs --name smoke_run_20261127_1251     --label valid     --harness C --note "第 4 轮。噪声地板与链路检查，结论取自此"
P --src $L/chain_20261127_1016/s00_residency --dest s00_basics/runs --name residency_run_20261127_1017 --label superseded --harness A --note "第 1 轮。旧骨架：store 的 kernel 带 anchor，store 的行作废"
P --src $L/chain_20261127_1115/s00_residency --dest s00_basics/runs --name residency_run_20261127_1116 --label reference --harness B --note "第 3 轮。有效"
P --src $L/chain_20261127_1250/s00_residency --dest s00_basics/runs --name residency_run_20261127_1252 --label valid     --harness C --note "第 4 轮。结论取自此"

# ---------------- S1：simd dtype ----------------
P --src $L/chain_20261127_1016/s01_simd_dtype --dest s01_simd_dtype/runs --name run_20261127_1019 --label superseded --harness A --note "第 1 轮。store 行带 anchor，作废；load 行有效"
P --src $L/chain_20261127_1051/s01_simd_dtype --dest s01_simd_dtype/runs --name run_20261127_1054 --label superseded --harness A --note "第 2 轮（发现 anchor 的问题后停了）。同上"
P --src $L/chain_20261127_1115/s01_simd_dtype --dest s01_simd_dtype/runs --name run_20261127_1117 --label reference --harness B --note "第 3 轮。有效，但第 2 遍里有一段约 15 秒被别的进程拖慢"
P --src $L/chain_20261127_1250/s01_simd_dtype --dest s01_simd_dtype/runs --name run_20261127_1254 --label valid     --harness C --note "第 4 轮，4 遍。结论取自此"

# ---------------- S2：mask ----------------
P --src $L/chain_20261127_1016/s02_mask --dest s02_mask/runs --name run_20261127_1023 --label superseded --harness A --note "第 1 轮。store 行带 anchor，作废"
P --src $L/chain_20261127_1115/s02_mask --dest s02_mask/runs --name run_20261127_1121 --label reference --harness B --note "第 3 轮。load 行有效；第 2 遍丢了 29 个 simt 行（哨兵误判）"
P --src $L/chain_20261127_1250/s02_mask --dest s02_mask/runs --name run_20261127_1259 --label valid     --harness C --note "第 4 轮，4 遍。结论取自此（第 2 遍 W=4 的标频失败，丢了 20 行）"

# ---------------- S3：simt dtype ----------------
P --src $L/chain_20261127_1016/s03_simt_dtype --dest s03_simt_dtype/runs --name run_20261127_1028 --label superseded --harness A --note "第 1 轮。浮点 dtype 的 store 行带 anchor，作废"
P --src $L/chain_20261127_1115/s03_simt_dtype --dest s03_simt_dtype/runs --name run_20261127_1128 --label reference --harness B --note "第 3 轮。有效"
P --src $L/chain_20261127_1250/s03_simt_dtype --dest s03_simt_dtype/runs --name run_20261127_1311 --label valid     --harness C --note "第 4 轮，4 遍。结论取自此"
P --src $L/extra_20261127_1408/diag2 --dest s03_simt_dtype/runs --name diag_dtype_pool_20261127_1411 --exp diag_dtype_pool --label valid --harness D --note "fp16 与 bf16 读同一段内存的对照（common/diag_dtype_pool.py，卡 2）。S3 里 fp16 / bf16 差别的依据" --log $L/extra_20261127_1408/diag2.log

# ---------------- S4：num_warps × superblock factor ----------------
P --src $L/chain_20261127_1016/s04_simt_warps_factor --dest s04_simt_warps_factor/runs --name run_20261127_1033 --label superseded --harness A --note "第 1 轮。12 个变体全部因哨兵误判（CLOCK64 负数）失败"
P --src $L/chain_20261127_1115/s04_simt_warps_factor --dest s04_simt_warps_factor/runs --name run_20261127_1134 --label reference --harness B --note "第 3 轮，2 遍。在 grid=56 上标频，有效"
P --src $L/chain_20261127_1250/s04_simt_warps_factor --dest s04_simt_warps_factor/runs --name run_20261127_1329 --label superseded --harness C --note "第 4 轮。标频校验的下限对 grid=56 太紧，加上脚本自己的准入逻辑，全部失败"
P --src $L/rerun_20261127_1356/s04_simt_warps_factor --dest s04_simt_warps_factor/runs --name run_20261127_1356 --label valid --harness D --note "补跑，4 遍。TIME 槽独占 cache line；改在 grid=1 上标频。结论取自此"

# ---------------- S5：grid ----------------
P --src $L/chain_20261127_1016/s05_grid --dest s05_grid/runs --name run_20261127_1034 --label superseded --harness A --note "第 1 轮。store 行带 anchor；simt 多 grid 因哨兵误判失败"
P --src $L/chain_20261127_1115/s05_grid --dest s05_grid/runs --name run_20261127_1136 --label reference --harness B --note "第 3 轮，2 遍。有效"
P --src $L/chain_20261127_1250/s05_grid --dest s05_grid/runs --name run_20261127_1331 --label superseded --harness C --note "第 4 轮。TIME 每程序 2 个槽，多程序时 t0 的写在 cache line 上争用，grid>1 的格子全被抬高，作废"
P --src $L/rerun_20261127_1356/s05_grid --dest s05_grid/runs --name run_20261127_1400 --label valid --harness D --note "补跑，4 遍。结论取自此"

# ---------------- S6：多条访问 ----------------
P --src $L/chain_20261127_1016/s06_multi_access --dest s06_multi_access/runs --name run_20261127_1036 --label superseded --harness A --note "第 1 轮。store 行带 anchor"
P --src $L/chain_20261127_1115/s06_multi_access --dest s06_multi_access/runs --name run_20261127_1142 --label reference --harness B --note "第 3 轮。simd 行有效；simt 里 load 之后有 store 的格子受 t0 下沉影响，作废"
P --src $D/validate_s06 --dest s06_multi_access/runs --name run_20261127_1248 --exp s06_multi_access --label reference --harness C --note "修正 t0 下沉之后的验证：simt、每条 4KB、4 遍" --log $D/validate_s06.log
P --src $L/chain_20261127_1250/s06_multi_access --dest s06_multi_access/runs --name run_20261127_1339 --label valid --harness C --note "第 4 轮，4 遍。结论取自此"

# ---------------- S7：循环 ----------------
P --src $L/chain_20261127_1016/s07_loop --dest s07_loop/runs --name run_20261127_1042 --label superseded --harness A --note "第 1 轮。旧脚本（pure / use / nomem 会被编译器优化掉），store 行还带 anchor"
P --src $L/chain_20261127_1115/s07_loop --dest s07_loop/runs --name run_20261127_1149 --label superseded --harness B --note "第 3 轮。旧脚本，simt 下 pure / use / nomem 被优化掉，store 变体受 t0 下沉影响"
P --src $L/chain_20261127_1250/s07_loop --dest s07_loop/runs --name run_20261127_1345 --label reference --harness C --note "第 4 轮。更正后的脚本，数据有效；日志末尾的分析只显示了 k=1（当时 best_rows 按 tag 分格子，S7 的 tag 不含 k）"
P --src $L/rerun_20261127_1356/s07_loop --dest s07_loop/runs --name run_20261127_1358 --label valid --harness D --note "补跑，grid=1，4 遍。每轮边际代价的结论取自此"
P --src $L/extra_20261127_1408/s07_grid56 --dest s07_loop/runs --name run_20261127_1408 --exp s07_loop --label valid --harness D --note "补跑，--grids 1 56，4 遍。普通寻址对 grid-stride 寻址的结论取自此"

# ---------------- S8：计算叠加 ----------------
P --src $L/chain_20261127_1016/s08_compute --dest s08_compute/runs --name run_20261127_1043 --label superseded --harness A --note "第 1 轮。旧脚本（计算链可折叠、每轮一次 tl.sum）"
P --src $L/chain_20261127_1115/s08_compute --dest s08_compute/runs --name run_20261127_1150 --label superseded --harness B --note "第 3 轮。旧脚本，simt 下 compute_only 被整个折叠"
P --src $L/chain_20261127_1250/s08_compute --dest s08_compute/runs --name run_20261127_1346 --label valid --harness C --note "第 4 轮。更正后的脚本，4 遍。结论取自此"

# ---------------- S9：store 的代价口径 ----------------
P --src $L/chain_20261127_1016/s09_store_semantics --dest s09_store_semantics/runs --name run_20261127_1045 --label superseded --harness A --note "第 1 轮。kernel 带 anchor"
P --src $L/chain_20261127_1115/s09_store_semantics --dest s09_store_semantics/runs --name run_20261127_1152 --label reference --harness B --note "第 3 轮。simd 行有效；simt 的 readback 行可能受 t0 下沉影响"
P --src $L/chain_20261127_1250/s09_store_semantics --dest s09_store_semantics/runs --name run_20261127_1348 --label valid --harness C --note "第 4 轮，4 遍。结论取自此"

# ---------------- 诊断脚本的结果（common/runs/）----------------
P --src $D/card1 --dest common/runs --name diag_launch_20261127_card1 --exp diag_launch --label reference --harness A --note "卡 1。CLOCK64 读数可以是负数的证据" --log $D/diag_launch_card1.log
P --src $D/store_codegen --dest common/runs --name diag_store_codegen_20261127_1055 --exp dump_store_codegen --label reference --harness A --note "卡 1，只编译。anchor(v) 的归约落在窗口里的证据：各 dtype 的 TTAdapter IR" --log $D/store_codegen_card1.log --extra "$D/store_codegen:ir"
P --src $D/skeleton_ab --dest common/runs --name diag_skeleton_ab_20261127_1107 --exp diag_skeleton_ab --label reference --harness A --note "卡 2。旧 store 骨架（带 anchor）对新骨架的上机对照" --log $D/skeleton_ab_card2.log
P --src $D/addr_offset --dest common/runs --name diag_addr_offset_20261127_1111 --exp diag_addr_offset --label reference --harness A --note "卡 2。窗口随起始地址的变化：4KB store 模 1KB 的两类、冷读对地址敏感" --log $D/addr_offset_card2.log
P --src $D/addr_map_card1 --dest common/runs --name diag_addr_map_20261127_card1 --exp diag_addr_map --label superseded --harness A --note "卡 1（深闲低频态，读数放大约 10 倍，只说明现象）。64 个区域 × 8 遍的方差分解" --log $D/addr_map_card1.log
P --src $D/rate_card1 --dest common/runs --name diag_rate_20261127_card1 --exp diag_rate --label reference --harness A --note "卡 1。核钟 100 tick/us（深闲态）的证据" --log $D/rate_card1.log
P --src $D/window_order_card1 --dest common/runs --name diag_window_order_20261127_card1 --exp diag_window_order --label reference --harness A --note "卡 1，只编译。ret.asm 里只有 TTIR 一层文本，看不到后端的排序" --log $D/window_order_card1.log
P --src $D/load_order_card2 --dest common/runs --name diag_load_order_20261127_1159 --exp diag_load_order --label superseded --harness B --note "卡 2。第一版对照：依赖项破坏了地址的 16 元素整除性，load 退化，结论作废" --log $D/load_order_card2.log
P --src $D/load_order_card2c --dest common/runs --name diag_load_order_20261127_1216 --exp diag_load_order --label reference --harness B --note "卡 2。t0 被下沉的证据与两种办法的对照（含热数据对照）。FINDINGS §11.1 第 3 条的数取自此" --log $D/load_order_card2c.log
P --src $D/load_order_card2d --dest common/runs --name diag_load_order_20261127_1232 --exp diag_load_order --label reference --harness C --note "卡 2。'读完 t0 立刻存'与'地址依赖 t0'的对照，含只有 store 的窗口的代价" --log $D/load_order_card2d.log
P --src $D/load_order_card2_simd --dest common/runs --name diag_load_order_20261127_1237_simd --exp diag_load_order --label reference --harness C --note "卡 2。simd 下的对照：加依赖与不加一致" --log $D/load_order_card2_simd.log
P --src $D/save_temps --dest common/runs --name diag_save_temps_20261127_1225 --exp diag_save_temps --label reference --harness B --start "2026-11-27 12:25:45" --card 1 --note "卡 1，只编译。L1S0 / L1S1 / L2S1 三个 simt kernel 的最后一层 IR（temps/）：t0 被排在 load / store 之后" --extra "$D/save_temps/temps:temps"
P --src $D/dt --dest common/runs --name diag_dtype_codegen_20261127_1337 --exp diag_dtype_codegen --label reference --harness D --start "2026-11-27 13:37:15" --card 1 --note "卡 1，只编译。各 dtype 的 load / store 最终指令形状（temps/）；fp16 与 bf16 的 kernel 逐行只差元素类型" --extra "$D/dt/temps:temps"
echo "ALL PACKED"
