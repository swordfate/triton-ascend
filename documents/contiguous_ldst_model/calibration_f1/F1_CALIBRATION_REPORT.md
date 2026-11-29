# F=1 连续访存正式标定数据体检与核心规律报告（2026-11-28）

> **采集环境**：`ascend-950pr-63` 卡 1（全程 `OK` / 0% 外部占用），6 套脚本 3 遍全量共 **5,277 条实测零报错**，**36/36 次金丝雀体检全部 `OK`（零 `HEALTH_ALERT`）**，`g=1` 标频稳定在 `1638~1677 tick/us`（`win/prof = 0.862~0.886`）。
> **原始归档**：
> - 日志：[batch1_a1_a2_a3.log](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/batch1_20261128/batch1_a1_a2_a3.log)、[batch2_b_c_d.log](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/batch1_20261128/batch2_b_c_d.log)
> - 原始 JSONL：[raw_jsonl_20261128/](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/)

---

## 一、全套件数据体检汇总

| 套件 | 实测条数 | 报错 | 金丝雀体检 | Pass 1↔2 重复性 (>10% 格数) | 备注 |
| :--- | :-: | :-: | :-: | :-: | :--- |
| **Suite A1** (SIMD 单条 Cold+Hot+Mask) | 192 | 0 | 6/6 OK | 9/64（均在 ≤512B 冷访存双相区） | ≥1KB 与全部 Hot 格严格单调平滑 |
| **Suite A2** (SIMT Load W=1..64 Cold+Hot+dtype+2D) | 408 | 0 | 6/6 OK | 13/136（主要在 ≤512B 冷访存） | Hot 全 28 格严格双单调；精准测出 W=64 溢出点 |
| **Suite A3** (SIMT Store 双口径 W=1..64 Cold+Hot) | 1,044 | 0 | 6/6 OK | 14/348（均在 ≤512B 冷访存） | Profiler 盲检 `W=4 I=8` 误差 **0.2%**，`W=64 I=4` 误差 **4.0%** |
| **Suite B** (直线多条组合 g=1/56, W=4/16/64) | 414 | 0 | 6/6 OK | 10/138（均在 g=56 并发单发波动） | SIMT 双口径公式 `T_comp+(NS-1)T_sus` 预测误差 **0.4~3.4%** |
| **Suite C** (循环域 9 种子场景 Cold+Hot, W=2..64) | 2,595 | 0 | 6/6 OK | **1/865（99.88% < 10%）** | 精准定位 SIMD 生产态双缓冲阈值 **≤32KB 开 / ≥64KB 关** |
| **Suite D** (多核并发屋顶线 g=1..112, W=16/64) | 624 | 0 | 6/6 OK | **1/208（99.5% < 10%）** | 精准测出 `g=2→4` 拓扑台阶及 SIMD vs SIMT 不同屋顶线 |

---

## 二、F=1 标定新揭示的 6 条关键硬件/编译器规律

1. **SIMT 每核 1024 寄存器硬上限（`W × max_regs_per_thread = 1024`）**：
   - `W ≤ 16` 可用到 ~40+ regs/thread（无溢出）；`W = 32` 封顶 **32 regs**（`I=8 dyn` 触发 20B 私栈溢出）；`W = 64` 封顶 **16 regs**（`I=8 none` 溢 8B，`I=2/4/8 dyn` 溢 24~104B，`I=8 dyn` 暴涨至 **6841.5 ns**）。
   - 同时解释了 `dtype` 差异：`W=16` 下 `fp16` 多用 4 regs（24r vs 20r）获得 0.71× 加速；到 `W=64` 被封死在 16 regs 时优势完全消失（1.11×）；而 `W=64` store 32KB 下 `fp16/bf16`（`I=8` 元素）触及 8B 溢出反慢至 1.70×。
2. **SIMT Store 双口径公式高度精确**：
   - 直线多 store（Suite B）：`T_comp + (NS - 1)·T_sus` 预测 `W=4 4KB` 误差 **0.4%**（977.5 vs 973.1）、`W=16 16KB` 误差 **1.5%**（2408 vs 2373）。
   - 循环纯写（Suite C `store_only`）：所有 `W=2..64` 下循环斜率 `b` 与 Suite A3 `T_sus` 几乎完全相等（`W=4 4KB`: `124.6 vs 124.5`，`W=16 16KB`: `474.3 vs 476.3`，`W=64 32KB`: `1012.3 vs 997.2 ns`），截距 `a ≈ T_comp - T_sus`！
   - SIMT **不存在** SIMD 的“同基址多 store 串行化”（Suite B `S4_same ≈ S4_diff`）。
3. **SIMD 生产态（`AutoBlockify=True`）循环 UB 双缓冲精准阈值**：
   - Profiler 实测：`16KB carry = 291.9 ns`、`32KB carry = 368.6 ns`（双缓冲 **ON**），到 **`64KB carry = 1159.8 ns`**（跳升 **3.15×**，双缓冲 **OFF**！）。
4. **循环域新增子场景全貌（Suite C）**：
   - **SIMD `dyn_mask` in loop**：全 true (`dyn_mask_100`) 保留双缓冲（`4KB: 232.3 vs carry 231.4 ns`）；半有效 (`dyn_mask_50`, `other=0.0`) **打断双缓冲**（跳至 `469.7 ns`，2.03×）。
   - **SIMD `l1s2` in loop**：异指针 2 store 仍被藏住（`233.7 ns`）；同指针 2 store 触发 MTE3 barrier 翻倍（`430.7 ns`）。
   - **SIMT `loop_2d_c2`（2D runtime-stride 循环）**：SIMD 无惩罚（1.01×），但 SIMT 下 `W=4/16/64` 循环斜率放大 **`1.87~2.30×`**（4KB@W4: `924 vs 480 ns`；16KB@W16: `952 vs 510 ns`；32KB@W64: `1986 vs 864 ns`）。
   - **L2-Hot 循环**：SIMD 与 SIMT 均呈现大幅加速（SIMD 4KB `88.5 vs 231.4 ns` = 2.6×；SIMT W4 4KB `220.1 vs 479.7 ns` = 2.2×），且 SIMD Hot 同样支持双缓冲（`b/k1 = 0.48`）。
5. **多核屋顶线（Suite D）**：
   - **SIMD 稳态 HBM 屋顶线**：纯读 `~1.42 TB/s`、读写混合 `~1.51 TB/s`、纯写 `~1.54 TB/s`；且 `64KB` 在 `g=2→4` 存在明显片内拓扑台阶（+30~40%，随后 `g=4..8` 持平）。
   - **SIMT 稳态满核屋顶线明显低于 SIMD**：纯读 `~1.0~1.2 TB/s`，读写混合 `~0.85 TB/s`（建模必须给 SIMT 独立屋顶线，不能直接套 SIMD 的 1.5 TB/s）。
   - **`g=112`（2 waves）**：单逻辑块窗口与 `g=56` 几乎一致，验证了 `ceil(grid / 56) × T_wave(56)` 的波次缩放律。
