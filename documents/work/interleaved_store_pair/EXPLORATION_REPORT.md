# `fused_rope_qk_mqa` SIMD 严重高估根因调查、反证实验与标定修复报告

## 1. 问题现象

在 Q4 看板中，`test_fused_rope_qk_mqa`（`T=16384, Hq=8, Hk=1, D_HEAD=128, D_ROPE=128, IS_NEOX_STYLE=False, bf16`）开启 costmodel 自动选路后，SIMD 路径被严重高估并误选 `all_simt_only`：

- 实测耗时（Ascend 950PR 卡 0）：`simd = 96.01 µs`，`simd_simt_template = 95.43 µs`，`simt_only = 435.37 µs`，`auto = 464.39 µs`（劣化 **4.87×**）。
- 同算子大 head 规模（`T=16384, Hq=64, Hk=8, D=128, IS_NEOX_STYLE=False, bf16`）：`simd = 449.0 µs` vs `simt_only = 15,196.7 µs`，因 SIMD 预测 `36,035.7 µs` 误选 SIMT，劣化 **33.8×**。
- 原先猜测认为“连续两条 `StridedShort` 在硬件上合并/缺少全行覆盖 regime”，本文通过 IR 剖析与 8 组控制实验验证了真正根因。

## 2. 真实根因：编译器 `InterleaveStatusOptimization` 重写

### 2.1 Stage 级分解（`16384-8-1-128-False-bf16`，293 waves）
修复前 `all_simd` 预测总耗时 `7,259.8 µs` 中，**97.6%（`7,082.9 µs`）** 来自 4 条 stride=2 的 `tt.store`：

| Stage | 操作 | 形状与步长 | 修复前计价槽位 | 单波预测 (cycles) | 293 波合计 (µs) |
|---|---|---|---|---:|---:|
| Stage 21 | `q_out1` store | `[8, 64] bf16`, stride `[128, 2]` | `SimdStoreR2` | 8,620.88 | 2,525.9 |
| Stage 24 | `q_out2` store | `[8, 64] bf16`, stride `[128, 2]` | `SimdStoreR2` | 8,620.88 | 2,525.9 |
| Stage 29 | `k_out1` store | `[1, 64] bf16`, stride `[0, 2]` | `SimdStoreR1` | 3,466.03 | 1,015.5 |
| Stage 32 | `k_out2` store | `[1, 64] bf16`, stride `[0, 2]` | `SimdStoreR1` | 3,466.03 | 1,015.5 |
| 其余全部 Stage | load + 计算 + 边界 | — | — | — | 176.9 |
| **合计** | | | | | **7,259.8** |

### 2.2 后端 IR 实际发生的变化
在 `TritonToLinalgPass` 阶段（位于 costmodel 选路**之后**）：
- `third_party/ascend/lib/TritonToLinalg/TritonToLinalgPass.cpp:2461-2512` 遍历模块内所有写入函数 `BlockArgument` 且 `staticStrides.back() == 2` 的 `bufferization.materialize_in_destination`，按 `(BlockArgument, isMasked)` 分组；
- 仅当某组**恰好等于 2 条**（`if (materializeVec.size() != 2) continue;`）时，调用 `InterleaveOptimization.cpp` 中的 `InterleaveStatusOptimization`（无掩码）或 `InterleaveStatusWithMaskOptimization`（带掩码）；
- 进一步验证两条 store 的 `sizes`、`strides`、归一化基址偏移完全一致且奇偶槽位互补（`EVEN_MODE` vs `ODD_MODE`；带掩码时还要求掩码一致且 `extractSizes.back()` 为编译期静态常量）；
- 满足全部条件后，编译器将两条 stride=2 store 删除，重写为：
  1. `tensor.empty [..., 2*C]`
  2. 2× UB 内 `tensor.insert_slice`（stride=2，offset 分别为 0 和 1，在 UB 内完成奇偶交织）
  3. 1× `stride=1` 连续 `bufferization.materialize_in_destination`（一次性连续写回 `2*C` 个元素）
- `StridedLoadStoreRewrite.cpp` 对 `lastStride == 2` 主动退让，因此 `simd` 与 `simd_simt_template` 执行完全相同的改写。
- Load 侧此前已通过 `simd_load_stride2_r1/r2` 覆盖了单条即可触发的 `DeinterleaveStatusOptimization`，但 Store 侧漏掉了需要“精确配对”才触发的 `InterleaveStatusOptimization`。

## 3. 8 组控制与反证实验（`grid=4096, R=8, C=64, bf16`）

通过 `scripts/exp_interleave_controls.py` 与 `scripts/verify_interleave_fix.py` 在 37 机器 0 号卡实测，证明合并完全遵循编译器 Pass 契约而非硬件“全行覆盖”特性：

| 控制用例 | 构造说明 | 是否触发交织合并 | SIMD 实测 (µs) | 修复后 SIMD 预测 (µs) | SIMT 实测 (µs) | 修复后选路 |
|---|---|---|---:|---:|---:|---|
| `M0_contig_2C` | 1× `[8, 128]` 连续写 | N/A | 51.7 | 26.0 | 31.4 | `all_simd` |
| `M1_single_even` | 1× `[8, 64]` stride=2 仅偶位 | 否（count=1） | 1108.0 | 648.1 | 68.1 | `all_simt_only` |
| `M2_even_odd_pair` | 2× `[8, 64]` stride=2 奇偶互补 | **是** | **28.1** | **24.5** | 122.2 | **`all_simd`** |
| `M3_even_even` | 2× `[4, 64]` stride=2 非互补 | 否（同奇偶/异基址） | 1287.8 | 830.5 | 50.3 | `all_simt_only` |
| `M4_2pairs_4stores` | 4× `[4, 64]` stride=2（2 对全行覆盖） | **否**（`size()==4!=2`） | **2664.9** | 1634.7 | 69.1 | `all_simt_only` |
| `M5_stride4_4stores` | 4× `[8, 32]` stride=4（4d+0..3 全行覆盖） | **否**（`stride==4!=2`） | **1368.7** | 1064.1 | 112.0 | `all_simt_only` |
| `M6_masked_outer_pair` | 2× `[8, 64]` 外维掩码 `r < R_valid` 奇偶对 | **是** | **27.1** | **25.4** | 134.2 | **`all_simd`** |
| `M7_masked_inner_dyn` | 2× `[8, 64]` 内维动态掩码 `d < C_valid` 奇偶对 | **否**（内维动态） | **2253.7** | 1588.6 | 135.6 | `all_simt_only` |

## 4. 硬件标定结果（Ascend 950PR 卡 0）

### 4.1 单波 `g=1` `SYS_CNT` 测量（`data/interleave_calib.json`）
在单波非流水场景下，合并后的交织对耗时满足精确线性规律 `T_pair(2B) ≈ T_contig(2B) + 43 + 2B/195` ns（`128 B ~ 8192 B` 范围 `132 ~ 206 ns`，较未合并的 `3,247 ~ 36,492 ns` 快 25×~180×）。

### 4.2 56 核 rotate-loop 稳态单次迭代斜率标定（`data/interleave_rotloop_calib.json`）
与既有 `strided_short_completion` 槽位保持完全一致的 rotate-loop 标定口径（`K=200/1000`，56 核并发，15 组配置覆盖 `pairBytes = 128 B ~ 16384 B`、`bf16/fp16/fp32`、无掩码与外维掩码）：

- 稳态流水下 `PIPE_V` `VINTERLEAVE` 与 `MTE3` 重叠，无掩码交织对、外维掩码交织对与等字节连续写耗时在 1–3 ns 内一致；
- 分段线性拟合（`simd_store_interleaved_pair`，MAPE **3.4%**）：

$$T_{\text{pair}}(B_{\text{pair}}) = 82.0 + 0.00725 \cdot B_{\text{pair}} + 0.00425 \cdot \max(0,\, B_{\text{pair}} - 8192)$$

其中 $B_{\text{pair}} = 2 \cdot n \cdot \text{eb}$ 为一对 store 合并后的总字节数，两条互补 store 各计 `0.5 × T_pair`。

## 5. `fused_rope_qk_mqa` 修复前后实机对比

| 配置 (`T-Hq-Hk-D-NEOX-dtype`) | 修复前 SIMD 预测 / 选路 | 修复后 SIMD 预测 | SIMT 预测（实测） | 修复后选路 | 修复后 `auto` 实测 |
|---|---|---:|---:|---|---:|
| `16384-8-1-128-False-bf16` | `7259.8 µs` / `all_simt_only` | `229.9 µs` | `587.4 µs` (`493.5 µs`) | `all_simd` | `93.9 µs` (**4.95×** 提升) |
| `16384-8-1-128-False-fp16` | 误选 `all_simt_only` | `229.9 µs` | `587.4 µs` (`493.4 µs`) | `all_simd` | `99.3 µs` (**4.97×** 提升) |
| `16384-64-8-128-False-bf16` | `36035.7 µs` / `all_simt_only` | `443.9 µs`（实测 `443.0 µs`, `+0.2%`） | `11159.5 µs` (`15352.3 µs`) | `all_simd` | `457.9 µs` (**33.5×** 提升) |
| `16384-8-1-128-True-bf16` | `330.9 µs` / `all_simt_only` | `330.9 µs`（无变化） | `123.9 µs` (`359.3 µs`) | `all_simt_only` | `267.1 µs` |
| `16384-64-8-128-True-bf16` | `526.3 µs` / `all_simd` | `526.3 µs`（无变化） | `550.0 µs` (`1143.0 µs`) | `all_simd` | `486.2 µs` |

## 6. 100-case 全量回归对比（含 `de9b13fd48`）

在 37 机器 0 号卡重跑全量 100-case（`generalization_matrix_v140_all_100.json`，`ASCEND_COSTMODEL_CONTIGUOUS_RESIDENCY=hot`，`data/before100_hot_summary.json` vs `data/after100_hot_summary.json`）：

| 指标 | 修改前 | 修改后 | 变化 |
|---|---:|---:|---:|
| PASS (`<=10%`) | 81 / 100 | **81 / 100** | **0（无 PASS→FAIL）** |
| FAIL (`>10%`) | 19 / 100 | 19 / 100 | 0 |
| 选路翻转数 | — | **0 / 100** | 0 |
| 逐例预测差异数 (`>1e-6`) | — | **0 / 100** | **100/100 逐位一致** |
| 中位相对误差 (MedAPE) | 4.55% | **4.55%** | 0.00% |
| 平均相对误差 (MAPE) | 9.90% | **9.90%** | 0.00% |
| 最大相对误差 (Max) | 95.67% | **95.67%** | 0.00% |

