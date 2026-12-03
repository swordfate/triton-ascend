# 含 `tl.dot` 连续访存建模（D1–D4）的当前局限与后续完善方向

> 本文档记录本分支（`dot-contig-ldst-1204`）上已实现的 Dot 关联连续访存模型（`fp16 / bf16 / f32(ieee & tf32) / int8` 的 D1/D2/D3，对应公式 #13–#16）在架构设计、准入范围与标定覆盖上的**已知缺陷与后续演进方向**，供后续继续完善含 Dot 算子建模时参考。

---

## 一、当前分支已完成的覆盖与精度基线

- **已覆盖路径**：单 `tl.dot`（`batch == 1`）、无 mask 连续访存、`{f16, bf16, f32_ieee, f32_tf32, int8}`、直线（`K=1`）与静态确定 trip-count 的 K-loop（`hoist_ab / hoist_b / fresh_ab`）、`D2` 直写（1~2 store，f32/i32/f16 cast）及 `D3` epilogue（`bias + ReLU` / 反量化）。
- **已验证守护精度（零环境变量，`<=64 MiB` 默认 L2 热态）**：
  - `fp16/bf16` 48 路守护：**47/48 (97.9%) `<10%`**，MAPE **4.11%**，MedAPE **3.43%**；
  - `f32/int8` 63 合法路守护：**54/63 (85.7%) `<10%`**，MAPE **4.57%**，**16/16 选路 0% Regret**（标定前基线仅 2/63 = 3.2%，MAPE 45.85%）。

---

## 二、当前建模的 5 个主要局限与改进方向

### 局限 1：不支持带 Mask 的 Load/Store 送入 `tl.dot`（真实 Q4 算子覆盖缺口最大）
- **现状**：[StageRouteCostModel.cpp](../../third_party/ascend/costmodel/lib/AscendModel/RouteModel/StageRouteCostModel.cpp) 中硬性过滤 `if (acc.masked ...) eligible = false;`。只要核内任意 load/store 带 `mask=` 或 `make_block_ptr(..., boundary_check=...)`，就会回退到原有 Dot 模型。
- **真实算子影响**：根据 Q4 普查报告 [case_review_q4.md](census/case_review_q4.md)，绝大多数真实 `tl.dot` 算子（标准边界保护 GEMM、GLA、Gated Delta Rule、Attention/MLA/GQA 等）都带有 `mask=(offs_m < M) & (offs_k < K), other=0.0` 边界检查。
- **后续方向**：
  1. 补充标定带 `mask`（全 true 动态边界 mask 与尾块 50% mask + `other=0.0`）的 D1/D2/D3 实测点；
  2. 区分 SIMD（AIC `copy_gm_to_l1` 是否支持 pad/fill 或落入 AIV 预处理）与 SIMT（动态 mask 叠加谓词/寄存器压力、提前触发 `wsKb` 溢出阈值）的真实增量，再放开 `acc.masked` 准入。

### 局限 2：整核耦合替换（同时包含访存 + Dot 计算），难以直接复用到多 `tl.dot` 融合核
- **现状**：当前 `evaluateDotLdstKernel` 是**整核接管**（`plan.totalCycles = dotElapsed; dot_ldst_owns_full_elapsed = true`），同时包含了 SIMD Cube `tMac` / SIMT 向量 `tFma` 与 GM↔L1/L0/Fixpipe/AIV 访存。
- **原因**：单 `dot` 核中访存与计算高度重叠（SIMD `max(tMac, tKLd)`；SIMT `A` 被 `FMA` 隐藏 65%~85%、`B` 按 `BK` 行展开与 `FMA` 共享寄存器并触发 `tSpill`），拆开硬加会产生较大误差。
- **缺陷**：遇到 **多 `tl.dot` 融合核**（如 FlashAttention `Q@K^T → softmax → P@V`、GLA、Delta Rule、以及含 `reduction / gather / dynamic trip-count` 的复合核）时，整核闭式公式无法直接套用，只能整核放弃并回退原有模型。
- **后续方向**：
  - 将 D1（GM→L1→L0A/L0B 访存与 `tMac/tFma` 耦合段）、D2（Fixpipe 写出）、D3（AIC→AIV epilogue 跨核同步）从“整核接管”重构为 **Stage 级可组合模块（Composable Dot-Stage Model）**，使得多 `tl.dot` + softmax/归约融合核也能逐 Stage 复用标定好的 GM→L1、Fixpipe 和 SIMT `B`-row/spill 物理律。

### 局限 3：标定 Shape 范围仅覆盖 `BM, BN ∈ [16, 64], BK ∈ [16, 32]`，超大 Tile 未经实测验证
- **现状**：
  - 标定覆盖的 `(BM, BN, BK)` 仅包含 `(16,16,16)`、`(16,16,32)`（i8）、`(16,32,16)`、`(32,32,32)`、`(64,32,32)`、`(64,64,32)`，`K ∈ [1, 16]`，`grid ∈ [1, 224]`；
  - 代码中只卡了下限 `m >= 16 && n >= 16 && k >= 16`，**未卡上限**，超大 tile（如 `128×128×64`、`128×256×64`、`256×128×64`）目前靠物理公式外推。
- **外推风险**：
  - **SIMD**：当 tile 增大到超过单次 L0A/L0B/L0C 容量、触发编译器内部 L1→L0 二次切分或 L1 容量溢出时，当前单一线性 `gmToL1Cost` / `fixBw` 可能低估额外分块与同步开销；
  - **SIMT**：超大 tile 虽然会被剪枝或因 `tSpill` 惩罚而不影响选路（仍正确选 SIMD），但绝对耗时未经 `>= 128` 实测校验。
- **后续方向**：
  1. 在健康卡上补测 `64×128×64`、`128×128×64`、`128×256×64`、`K=32/64` 等典型大模型 GEMM tile；
  2. 核实 SIMD L1/L0 二次分块拐点；在未标定前可考虑给超大 tile 增加安全护栏或分段系数。

### 局限 4：保留了 `TinyCubeRoofline` 特例分支（极小单核 `g=1, K=1, flops <= 16384`）
- **现状**：为保护 100-case 中 `pytest_dot_bf16_16x32x16`（实测 `1.244 µs`，旧 `TinyCubeRoofline` 误差 `+0.1%`），代码在 `g <= 1 && K == 1 && flops <= 16384 && !isEpilogue && !isCastF16 && nStores == 1` 时特意回退旧模型。
- **原因**：统一全网格公式在 `g=1, K=1` 极小核上的固定启动项偏高约 +20%。
- **后续方向**：细化 `g=1, K=1` 极小核的启动开销斜坡（区分极小单核与满核同步底噪），最终统一吸收 `TinyCubeRoofline`，消除特例分叉。

### 局限 5：真实 GEMM 跨 CTA 的 `A`/`B` 共享复用（L2 Working Set 估算偏大）
- **现状**：`dotWsBytes` 目前按 `gLogical * (nA*BM*BK + nB*BK*BN + ...)` 统计总搬运量来判 `<= 64 MiB` 热/冷。
- **缺陷**：在真实 2D 分块 GEMM（grid = `ceil(M/BM) × ceil(N/BN)`）里，同一行 CTA 共享 `A`、同一列 CTA 共享 `B`，**唯一张量占用量**（`M×K + K×N + M×N`）远小于 `grid × 每核搬运量`！这可能导致中等尺寸真 GEMM（唯一张量仅 20 MiB，但按总流量算超过 64 MiB）被误判成全冷态。
- **后续方向**：结合 TTIR 步长/grid 维度分析估算唯一张量 footprint（或估算跨 CTA 的 L2 命中率），让真实 2D 分块 GEMM 的 L2 驻留判定更贴近物理真实。
