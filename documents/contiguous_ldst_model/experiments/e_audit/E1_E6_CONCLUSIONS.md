# E1~E6 闭环机制实验总结与 F=1 正式标定定稿方案（2026-11-28）

> **运行环境**：`ascend-950pr-63` 卡 1（全程 `OK` / 0% 外部占用 / 温度 63~64℃），3 遍全量，共 **2,157 条实测零报错、零寄存器溢出**，`g=1` 标频稳定在 `1619~1668 tick/us`（`win/prof = 0.871~0.893`）。
> **修复**：[ldst_common.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/experiments/common/ldst_common.py) 已修复 `hot` 模式同址别名，并将默认切片对齐改为 4096B；所有新实验均统一在 `g=1` 标频、正确分配 `grid * k * E` 缓冲并设置 `do_not_specialize`。
> **原始日志**：[full_e01_e06.log](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/experiments/e_audit/runs/run_20261128_1554/full_e01_e06.log)

---

## 一、E1~E6 核心实测结论（逐项解开所有机制悬念）

### E1：循环稳态斜率 $b(\text{bytes})$ 与满核 HBM 屋顶线（[e01_loop_bw.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/experiments/e_audit/e01_loop_bw.py)）

| 模式 | W | bytes | g=1 carry `k=1` | g=1 carry `b` (`b/k1`) | g=1 store `b` | g=56 carry `b` (聚合BW) | g=56 store `b` (聚合BW) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| SIMD | - | 1 KB | 438.5 | **213.5 (`0.49`)** | 209.5 | 233.7 (245 GB/s) | 241.9 (474 GB/s) |
| SIMD | - | 4 KB | 476.5 | **232.5 (`0.49`)** | 226.8 | 294.8 (778 GB/s) | 448.1 (1024 GB/s) |
| SIMD | - | 16 KB | 592.5 | **297.8 (`0.50`)** | 280.6 | 584.9 (**1569 GB/s**) | 1235.5 (**1485 GB/s**) |
| SIMD | - | 64 KB | 1132.0 | **570.7 (`0.50`)** | 1027.5 | 2506.7 (**1464 GB/s**) | 5052.2 (**1453 GB/s**) |
| SIMT | 4 | 1 KB | 512.9 | 389.5 (`0.76`) | 404.0 | 419.5 (137 GB/s) | 431.0 (266 GB/s) |
| SIMT | 4 | 4 KB | 614.4 | 475.6 (`0.77`) | 898.7 | 509.7 (450 GB/s) | 1058.3 (433 GB/s) |
| SIMT | 16 | 4 KB | 601.7 | 427.3 (`0.71`) | 425.3 | 456.0 (503 GB/s) | 601.1 (763 GB/s) |
| SIMT | 16 | 16 KB | 1130.6 | **513.4 (`0.45`)** | 984.4 | 723.4 (**1268 GB/s**) | 2384.4 (770 GB/s) |

**关键物理规律**：
1. **SIMD UB 双缓冲精确对半折减**：1KB~64KB 全区间 `b(g=1) / T(k=1) = 0.49~0.50`（注意结合 E6 Part A：生产态 `AutoBlockify=True` 在 **64KB** 会关闭双缓冲，`g=1` 回到 `1.0 × L_cold`；≤16KB 和 `g=56` 完全一致）。
2. **Ascend 950PR 真实稳态共享 HBM 屋顶线 ≈ 1.45~1.57 TB/s**（此前 S5 单次发射带启动延迟看起来只有 ~1.0 TB/s）。满核大块下 `store` 读写总字节翻倍，耗时精确放大 **2.02~2.11×**（`5052 vs 2507 ns`，`1235 vs 585 ns`）。
3. **SIMT 高 Warp 驻留显著提升循环隐藏度**：`I=8` 时 `W=4` 仅 `b/k1 = 0.77`，而 `W=16` 达到 `b/k1 = 0.45`（且满核 `g=56` 吞吐达 `1268 GB/s`）；循环内穿插 `store` 在 `I=2` 时可被隐藏，在 `I=8` 时近乎完全串行（~1.9×）。

---

### E2：循环内 `reduction` (`tl.max` / `tl.sum`) 机制（[e02_loop_reduction.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/experiments/e_audit/e02_loop_reduction.py)）

| 模式 | W | bytes | `load_carry b` | `L_cold (k=1)` | `load_max b` | `load_sum b` | 结论 |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| SIMD | - | 1 KB | 212.0 | 431.5 | **515.1** | **492.3** | 实测 `515.1` vs `L_cold + pure_red(87.6) = 519.1`（误差 **0.8%**） |
| SIMD | - | 4 KB | 230.7 | 467.0 | **580.8** | **547.8** | 归约彻底打断 UB 双缓冲，每轮串行付出完整 `L_cold + T_red` |
| SIMD | - | 16 KB | 298.5 | 570.0 | **828.6** | **735.0** | 同上（`570 + 258 = 828`, `570 + 165 = 735`） |
| SIMT | 4 | 4 KB | 483.4 | 609.6 | **737.7** | **747.8** | 归约块内 barrier 打破跨迭代重叠，`b ≈ L_cold_eff + T_red` |
| SIMT | 16 | 4 KB | 422.1 | 602.7 | **804.7** | **800.1** | 归约使每轮耗时几乎翻倍（`pure_red ≈ 283~297 ns`） |

**建模规则**：
- 循环内 **无 reduction**（含独立循环与向量累加 `acc += load`）：享受跨迭代流水线（SIMD 双缓冲 `0.5 × L_cold`，SIMT 用实测循环斜率 `b`）。
- 循环内 **含 reduction**（`tl.max` / `tl.sum`）：**取消跨迭代访存重叠**，每轮按串行 `L_cold + T_red` 计价（SIMD/SIMT 均适用）。

---

### E3：S6 vs S9 7× 矛盾解开 + 独立/依赖 Load+Store（[e03_multi_store_alias.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/experiments/e_audit/e03_multi_store_alias.py)）

1. **SIMD 多条 store 7× 矛盾根因（100% 实测 + IR 证实）**：
   - 1KB `g=1` `K=4`：**不同基址指针 `Y0..Y3` (`diff_ptr_same_val`) = `222.5 ns`**（K=1→2→4: `223.5 → 216.5 → 222.5 ns`，+0 ns/条，完全异步并发 MTE3）；
   - **同基址指针不同偏移 `D + j*BLOCK` (`same_ptr_same_val`) = `809.5 ns`**（K=1→2→4→8: `216 → 416.5 → 809.5 → 1634.5 ns`，精确 `200 ns × K` 完全串行！）。
   - IR 对照证实：`bcmlir` 中唯一区别是目标 `memref` 源自 `%arg2..%arg5` 还是同一 `%arg2`，后端对同基址 GM store 保守插入了 `PIPE_BARRIER(MTE3)`。
2. **直线阶段 Load+Store 依赖性（Part B）**：
   - **Store 依赖 Load（`store(load + c)`）**：SIMD 与 SIMT 均**串行相加**（SIMD 16KB: `L=509, S=468.5, dep=824.5`；SIMT W4 4KB: `L=568, S=624, dep=1401`）。
   - **Store 独立于 Load**：SIMD **100% 重叠**（1KB: `431 vs 413`, 4KB: `433.5 vs 440`, 16KB: `507.5 vs 509`）；SIMT 亦**大幅重叠**（W4 4KB: `L1S1_indep = 750 vs dep = 1401`，`L2S2_indep = 966 vs dep = 1585`）。

---

### E4：SIMT 动态 Mask & SIMD 静态部分 Mask（[e04_mask_ir.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/experiments/e_audit/e04_mask_ir.py)）

1. **SIMT 动态 Mask 不能折成单一常数**：
   - `load`: `I=2` (`1KB@W4`, `4KB@W16`) 几乎无惩罚（`0.98~1.06×`）；`I=8, W=4` (`4KB`) 暴涨 **`1.55×`**（regs `20→39`）；`I=8, W=16` (`16KB`) 仅 **`1.09×`**（高 warp 掩盖了标量化延迟）。
   - `store`: `I=2` 暴涨 **`1.63~1.84×`**，`I=8, W=4` 仅 `1.01×`，`I=8, W=16` 为 **`1.43×`**。
   - **有效比例效应**：`dyn_50 ≈ stat_50`，`dyn_0` 骤降至 `112~312 ns`（纯判断+barrier）。因此 SIMT 正式标定必须保留 `mask ∈ {none, dyn}` 独立曲线。
2. **SIMD 静态部分 Mask（IR 实证）**：
   - **`store`**：直接下沉为有效长度 `memref.subview` + `memref.copy`，与等有效字节无 mask 误差仅 **`-2.0% ~ +2.9%`** → **直接按有效字节查无 mask 曲线**。
   - **`load`（带 `other=0.0`）**：`bcmlir` 证实先对整块 `BLOCK` 做 `linalg.fill(0.0, %alloc)` 再做有效字节 `memref.copy`，多出 `~45~85 ns`（`+12% ~ +21%`）的 UB 填零与 `V→MTE2` 同步开销。

---

### E5：SIMT 高 W 计算叠加 + 干净多流深度 + `W=1` Store（[e05_simt_highw_w1store.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/experiments/e_audit/e05_simt_highw_w1store.py)）

1. **SIMT 计算+访存全 `W` 严格可加**：`W ∈ {4, 8, 16}` 全区间 `P_add` 误差仅 **`-4.8% ~ +2.7%`**（`P_ovl` 误差 `+10% ~ +38%`）→ **SIMD 取 `max(mem, comp)`，SIMT 全 `W` 取 `mem + comp`**。
2. **干净多流循环深度（彻底推翻作废的 `diag_loop_depth`）**：
   - **SIMD 多流精确折叠为每轮总字节数**：`4 × 1KB = 242.5 ns` vs `1 × 4KB = 232.5 ns`（+4.3%）；`4 × 4KB = 306.5 ns` vs `1 × 16KB = 297.8 ns`（+2.9%）！
   - **SIMT 多流陡峭增长**：`W=4 4KB` `NL=1→2→4` 为 `478 → 575 (1.20×) → 1718 ns (3.59×)`；`W=16 16KB` 为 `514 → 830 (1.62×) → 2095 ns (4.07×)`，不可折叠成总字节。
3. **`W=1` Store 窗口塌陷证实与替代测法**：
   - 确认 `W=1` 下 `tl.debug_barrier()` 被省略（不等待访存完成：`issue` 恒塌陷至 `53.6~64.5 ns`，且 `ld_hot` 误把预热冷读漏进窗口）。
   - 用背靠背差分 `(sus32 - sus8)/24`（`5.2~24.2 ns`）与 Profiler 轮次差分（`30.4~37.5 ns`）测得真实稳态代价，`readback`（`189~458 ns`）确认 `W=1` completion 落盘量级与 `W=2` 同档，正式标定中 `W=1` store 必须走 **sustained 差分 + readback/profiler 口径**。

---

### E6：SIMD AutoBlockify 探针核对 + 2D Runtime Stride（[e06_autoblockify_and_2d.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/experiments/e_audit/e06_autoblockify_and_2d.py)）

1. **SIMD `SYS_CNT` 探针无偏性边界**：
   - `4KB / 16KB (g=1, 56)` 与 `64KB (g=56)` 下 `with_clk` vs `no_clk` 差异仅 **`-1.9% ~ +2.6%`**（完全无偏）。
   - **重要预警**：`64KB g=1` 循环下，生产态 `AutoBlockify=True` (`no_clk`) 会关闭 64KB 双缓冲（`1144.2 ns/it`），而探针 `with_clk` 保留了双缓冲（`572.0 ns/it`，偏乐观 2×）！建模时 `SIMD 循环 ≥ 64KB` 必须按非双缓冲（`1.0 × L_cold`）或以 profiler 校验为准。
2. **2D 行连续 + Runtime 行 Stride（普查 `c2` 类）**：
   - **SIMD**：行相邻（`stride_m = N`）与 1D 连续误差 **`0.98~1.06×`**（可合并）；行间有 gap 时 load 仅 `0.97~1.12×`，仅**短行（64B/行）store 有 gap** 会慢 `1.8×`。
   - **SIMT（重要新发现！）**：即使物理完全相邻（`stride_m = N`），runtime 2D stride 在 `I=8` (`W=4` `16x64`/`64x16`) 下使 **load 暴涨 `1.74~1.76×`**（regs `20→34`）、`W=16 64x64` 涨 `1.19~1.37×`；而 **store 反而变成 `0.50~0.54×`**（与 1D 下降路径不同）。因为 Q4 中 `c2` 类 2D 行连续占比极高，正式标定建议给 SIMT 加一组 2D runtime-stride 修正抽检。

---

## 二、F=1 正式标定定稿矩阵（Cold + Hot 全标，SIMT Store 双口径）

基于 E1~E6 锁定的物理规律，F=1 正式标定拆为 **4 个干净独立的标定套件**（预计单卡总计约 25~35 分钟跑完）：

1. **Suite A：单条基准曲线（Cold + Hot 全量，g=1 标频，4KB 对齐）**
   - **SIMD**：`{load, store}` × `{cold, hot}` × 11 档字节（`128B, 256B, 512B, 1KB, 2KB, 4KB, 8KB, 16KB, 32KB, 64KB, 128KB`）= **44 点**（fp32 代表全 dtype，dyn_alltrue 折叠；附静态部分 mask load 的 `linalg.fill` 附加开销表 9 点）。
   - **SIMT F=1 Load**：`{cold, hot}` × `W ∈ {1, 2, 4, 8, 16, 32}` × 合法 `I ∈ {1, 2, 4, 8}`（fp32 覆盖 `128B ~ 32KB`）× `{unmasked, dyn_mask}` = **~96 点**（另抽扫 `fp16/bf16/int8` 12 点确定 dtype 修正系数；另抽扫 2D runtime-stride 8 点）。
   - **SIMT F=1 Store（双口径全标）**：`{cold, hot}` × `W ∈ {1, 2, 4, 8, 16, 32}` × 合法 `I ∈ {1, 2, 4, 8}` × `{unmasked, dyn_mask}`，每点同测 **`completion`（W≥2 用 barrier 窗口，W=1 用 readback/profiler 校准）+ `sustained`（`(sus32-sus8)/24`）** = **~96 组**。
2. **Suite B：直线多条组合验证集**
   - SIMD：多条 load（验证总字节折叠）、多条异指针 vs 同指针 store（验证异步并发 vs 串行）、依赖 vs 独立 load+store。
   - SIMT：`(NL, NS)` × `{dep, indep}` 在 `W ∈ {4, 16}` 下的叠加系数。
3. **Suite C：循环稳态曲线（`k ∈ {1, 2, 4, 8, 16, 32}`，Cold + Hot）**
   - SIMD：1KB~64KB（64KB 用 profiler 校验 `AutoBlockify=True`），覆盖 `{carry, store, reduction}`。
   - SIMT：`W ∈ {2, 4, 8, 16}` × `I ∈ {2, 8}` × `{carry, store, reduction, multi_stream NL=2/4}`。
4. **Suite D：多核带宽屋顶线（`g ∈ {1, 2, 4, 8, 16, 28, 56}`）**
   - 在 `4KB, 16KB, 64KB` 下标定 `BW_read`, `BW_write`, `BW_rw` 及拓扑拐点（g2→g4），统一拟合满核共享屋顶线（~1.48 TB/s）。
