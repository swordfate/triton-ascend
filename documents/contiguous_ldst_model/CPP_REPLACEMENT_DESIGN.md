# C++ CostModel 连续访存计价替换设计方案（Ascend 950PR）

> 分支：`recalib-contig-ldst-1124`（基线 `4902ae4a1`）  
> 参数源：`documents/contiguous_ldst_model/calibration_f1/fitted_f1_model.json`（7,527 条实测标定 + 55 守护用例 187 路线验证：MAPE 12.8% / MedAPE 10.3%，对比基线 41.0% / 27.2%）

## 1. 基线 P1–P12 替换与保留清单

| 编号 | 基线机制 | 所在文件 | 处置策略 | 原因 |
|---|---|---|---|---|
| **P1** | SIMD 直接访存 fallback（`loadSetup + bytes/167.56`） | `StageCostModels.cpp` | **替换**（仅对被认领的连续 op 清零未覆盖量） | 线性单斜率无法刻画小块启动延迟、同指针串行与 32KB/64KB 双缓冲断崖 |
| **P2** | `independent_loop_load_group`（SIMD 1–4 FP32 独立读循环） | `StageCostModels.cpp` | **替换** | 仅覆盖 1–4 条 FP32 读，缺失写/归约/mask/64KB 断崖/HBM 屋顶线 |
| **P3** | `continuousLoadGroup/StoreGroup`（1024B FP32 曲线） | `StageCostModels.cpp` | **替换**（跳过已认领 op） | 仅覆盖 1024B FP32，极度特化 |
| **P4** | SIMT 直接访存 fallback（`warpInst / 0.149`） | `StageCostModels.cpp` | **替换**（对已认领 op 清零未覆盖量） | 未建模 `(W, I)` 2D 表面、`F>1` 寄存器竞争、双口径 store 与 `I>8` 溢出 |
| **P5** | `layout_memory` 连续曲线 | `StageCostModels.cpp` | **跳过已认领连续 op**（保留非连续/dot 交换） | 由统一 6 层连续模型覆盖 |
| **P6/P7/P8** | `IndependentPipelinedLoop` / `LoopCarriedRecurrence` / `ContinuousTileMemory` 中的连续访存项 | `StageCostModels.cpp` | **替换为 `contiguousMemoryTotal`** | 统一覆盖循环内外流水、双缓冲、归约打断、同指针串行与 `F>1` 超块 |
| **P9** | `simtStaticLoopDirectMemoryOwner`（1024 elem FP32 静态循环整核覆写） | `SimdSimtCostModel.cpp` | **禁用**（当阶段被新连续模型认领时） | 特化 1024-elem FP32 补丁，已被通用循环层覆盖 |
| **P10** | `grid_stride` SIMT F1-only 驻留补丁 | `StageRouteCostModel.cpp` | **绕过**（当阶段被新连续模型认领时） | 新模型原生支持 `grid_stride` 与任意 `F >= 1` |
| **P11/P12** | `straight_line_simd_load_startup_ownership` / `independent_loop_load_group_startup` | `StageRouteCostModel.cpp` | **跳过已认领阶段** | 已被直线连续 Run 合并 + Layer 2 多条公式原生建模 |
| **补丁** | `tinyStraightLineSimtMemoryAdjustment`（-113 ns） | `SimdSimtCostModel.cpp` | **跳过**（当 `contiguous_memory_v2_applied` 时） | 新模型已直接标定 64B–512B 小块 |
| **保留** | `StridedShort`, `StridedWide`, `IndirectGather`, `IndirectChain`, `Atomic`, `Cube/Dot`, `Reduction`, `PrefixScan`, `Sort`, `kernel_timing` 边界项 | 各独立模块 | **100% 保持不动** | 保护 100-case 非连续/混合算子零回归 |

## 2. 核心架构（两层协同 + 零重复计费）

实测 `StagePartitioner` 划分特征：
- **循环算子**：整个循环体（多 load + 多 store + 归约）落在 **单个 Stage**（`independent_pipelined_loop` / `loop_carried_recurrence`）。
- **直线算子**：每条 `tl.load` / `tl.store` 被拆成**多个连续的 `continuous_tile_memory` / `continuous_tile_store` Stage**（中间可能夹杂 `index_generation` / `predicate_mask` / `vector_issue`）。

因此采用 **Per-Stage 认领 + Route 级直线 Run 合并与全波次屋顶线** 的双层协同设计：

1. **新增独立参数资产**：`profiles/contiguous_memory/ascend_950pr_v1.json`，在 `ascend_950pr_simd_simt_v1.json` 中通过可选字段 `"contiguous_memory_profile": "../contiguous_memory/ascend_950pr_v1.json"` 引用（兼容无此字段的旧 profile / UT）。
2. **TTIR 事实补全（`StagePartitioner.cpp` + `StageRouteCostModel.h`）**：
   - `basePointerId`：按函数剥离 `tt.addptr`/`tt.splat`/`tt.broadcast`/`tt.advance`/`tt.make_tensor_ptr` 到根指针分配稳定 ID → 精确识别跨 Stage / 循环内同指针 store 串行。
   - `hasMaskOther`：`tt.load` 是否带 `other` 操作数 → 识别 SIMD `linalg.fill` 开销。
   - `isDynamicMask`：`masked && !staticPredicateTrueRatio` → 区分动态 mask 与静态部分 mask。
   - `isRuntimeRowContiguous()`：`rank >= 2 && hasUnitInnerStride() && !isFlatContiguous() && !hasStaticLayout() && rowBytes >= 32` → 覆盖 Q4 中占 43% 的 2D runtime-stride (`c2`) 连续访存。
3. **新增独立模型类（`Models/ContiguousMemoryCostModel.h/.cpp`）**：
   - 1:1 复刻经 187 路线验证的 v3 6 层模型（Layer 1 单条基准 → Layer 2 直线多条/同指针 → Layer 3 正交循环 → Layer 4 多核 HBM 屋顶线与 L2 写缓冲 → Layer 5 `F>1` 超块映射 `R=W*F` → Layer 6 异构 op-list 接口）。
   - L2 冷热判据纯粹基于 TTIR 结构：`isLoop && iter > 1 && !hasPointerInduction && workingSet <= 64MB` → `hot`，其余 `cold`。
4. **Per-Stage 认领（`StageCostModels.cpp`）**：
   - 严格在 `StridedShort`/`StridedWide`/`IndirectGather` 认领之后执行，不抢占非连续 op；排除 `hasDot`、`hasAtomicMemory`、已被 `rowwiseReductionGroupBody`/`irregularMaskedTileFloor`/`gridStridePrefixScanBody` 接管的 Stage。
   - 对认领的 op 清零 P1/P2/P3/P4/P5 未覆盖工作量，将总周期写入 `resources.contiguousMemoryTotal`；`estimateStageBase` 与 `applySuperBlock` **不再对其重复乘 `iterationCount` 或 `superblockFactor`**。
5. **Route 级合并与全波次/尾波次屋顶线（`StageRouteCostModel.cpp` `applyRuntimeSchedule`）**：
   - **循环 Stage**：调用 `evaluateStageOps(..., returnTotalAcrossWaves=true)` 精确计算 `fullWaves`（56 核）+ `tailWave`（`rem` 核）多核 HBM 屋顶线。
   - **直线连续 Run**：将同一执行域内相邻的直线连续 Stage（允许跨越纯无障碍 `vector_issue`/`index_generation`/`predicate_mask`/`scalar_issue`）聚合为联合 `ContiguousOpDesc[]`，单次调用 `evaluateStageOps(..., returnTotalAcrossWaves=true)`，消除跨 Stage 重复启动费并正确建模 `NL+NS` 重叠、同指针串行与联合 `RW` HBM 屋顶线。

## 3. 文件变更列表

- **新增**：
  - `third_party/ascend/costmodel/profiles/contiguous_memory/ascend_950pr_v1.json`
  - `third_party/ascend/costmodel/include/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.h`
  - `third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp`
- **修改**：
  - `third_party/ascend/costmodel/profiles/simd_simt/ascend_950pr_simd_simt_v1.json`
  - `third_party/ascend/costmodel/profiles/simd_simt/simd_simt_profile_schema.json`
  - `third_party/ascend/costmodel/lib/AscendModel/RouteModel/CMakeLists.txt`
  - `third_party/ascend/costmodel/include/AscendModel/RouteModel/StageRouteCostModel.h`
  - `third_party/ascend/costmodel/include/AscendModel/RouteModel/StageCostModels.h`
  - `third_party/ascend/costmodel/lib/AscendModel/Analysis/StagePartitioner.cpp`
  - `third_party/ascend/costmodel/lib/AscendModel/RouteModel/StageCostModels.cpp`
  - `third_party/ascend/costmodel/lib/AscendModel/RouteModel/StageRouteCostModel.cpp`
  - `third_party/ascend/costmodel/lib/AscendModel/RouteModel/SimdSimtCostModel.cpp`
