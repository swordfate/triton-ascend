# CostModel `auto` 选中 `all_simd` 改为走 `simd_simt_template` 调研与验证报告

## 1. 问题根因分析

当用户以 `compile_mode="simd_simt"` + `auto_simt_scope_mode="auto"` 编译算子且 costmodel 选出 `effective_decision_kind = "all_simd"` 时，原实现存在**两道叠加机制**将其锁死在纯标量 SIMD 路径，无法享受默认 `simd_simt_template` 的 SIMT 模板快速路径：

1. **Python 决策映射层**（`third_party/ascend/backend/compiler.py::_apply_cpp_simd_simt_decision`）：
   原代码在 `effective == "all_simd"` 时将 `metadata["compile_mode"]` 改写为 `"simd"`，随后 `ttir_to_linalg` 把 `compile_mode="simd"` 传给 `DiscreteMaskAccessConversion`、`TritonToUnstructure` 与 `TritonToLinalg`。
2. **MLIR C++ `isModelControlled` 门控层**（`third_party/ascend/costmodel/include/AscendModel/Transforms/SimtSelection.h`）：
   `SelectSimdSimtCostModelPass` 在模块上写入了 `ascend.simt_costmodel.effective = "all_simd"`。即使单独把 `compile_mode` 改为 `"simd_simt_template"`，只要该属性仍留在 `mod` 上：
   - `simt_selection::isModelControlled(op)` 返回 `true`；
   - `simt_selection::shouldUseSimtTemplate(op, legacyForceSimt)` 在 `isModelControlled(op)` 为真时忽略 `legacyForceSimt`，只认局部 `scope.scope<vector_mode="simt">`（而 `all_simd` 没有任何 `scope.scope`），因此恒返回 `false`；
   - 导致 `TritonToUnstructurePass`（第 977–1005 行）、`TritonToLinalgPass::processStridedLoadStoreRewriteOperations`（第 1820–1853 行）、`StridedLoadStoreRewrite`（第 1319/1369 行）及 `isSIMTOp`（第 872–883 行）全部压制 SIMT 模板，把非结构化/间接访存退化为逐元素标量 `scf.for` 循环（带 `{ExtractedLoadOrStore}`）。

## 2. 修改方案

修改集中在 `third_party/ascend/backend/compiler.py`（并同步更新单测 `third_party/ascend/unittest/costmodel_ut/test_compiler_costmodel_contract.py`）：

1. `_apply_cpp_simd_simt_decision`：`effective == "all_simd"` 时将 `metadata["compile_mode"]` 设为 `"simd_simt_template"`（原为 `"simd"`）。
2. `_run_cpp_simd_simt_costmodel`：在已将 `report` / `effective` / `superblock_factor` 提取进 `metadata` 后，若 `effective == "all_simd"`，调用 `ascend.ir.clear_simd_simt_costmodel_attrs(mod)` 清除模块上的模型控制属性（与 `all_simt_only` 路径第 1452 行的做法一致）。
   - `metadata["auto_simt_effective_kind"]`、`metadata["auto_simt_scope_report"]` 及 `auto_simt_scope_dump` 均完整保留；
   - `mixed_simd_simt`、`all_simt_only`、显式 `compile_mode="simd"` 及 `report` 模式行为完全不变；
   - 纯连续算子进入 `simd_simt_template` 后无非结构化/离散访存 op，`TritonToLinalgPass` 仍输出 `parallel_mode = "simd"`，零额外开销。

## 3. 实验验证（修改前 vs 修改后）

### 3.1 实验配置

- **硬件与环境**：`ascend-950pr-37` 卡 0（`Health: OK`，0% 外部占用），`bishengir-install` 工具链，每次编译使用全新 `TRITON_CACHE_DIR`。
- **测试脚本**：`documents/work/all_simd_template_route/exp_all_simd_indirect_demo.py`。
- **代表算子**：`dot_kloop_indirect_gather_kernel`（`grid=448, K_ITERS=16, M=64, N=64, K=32`），在 K-loop `tl.dot`（`fp16 → fp32`）内做按行间接查表 `scale = tl.load(tbl_ptr + idx)` 并乘加。
- **CostModel 选路结果（修改前后一致）**：
  - `effective_decision_kind = "all_simd"`
  - `candidate_costs`：`all_simd = 597,531` < `all_simt_only = 599,180` < `mixed_simd_simt = 607,567`

### 3.2 `ttadapter` IR 对比

**修改前（`auto` → `compile_mode="simd"`, `parallel_mode="simd"`）**：
间接访存被 `TritonToUnstructurePass` 降级为 64 次迭代的标量循环 `{ExtractedLoadOrStore}`，无任何 SIMT template 调用：

```mlir
func.func @dot_kloop_indirect_gather_kernel(...) attributes {..., mix_mode = "mix", parallel_mode = "simd"} {
  ...
  %14 = tensor.empty() : tensor<64xf32>
  %15 = scf.for %arg15 = %c0 to %c64 step %c1 iter_args(%arg16 = %14) -> (tensor<64xf32>) {
    %extracted = tensor.extract %13[%arg15] {DiscreteMemAccess} : tensor<64xi32>
    %19 = arith.index_cast %extracted : i32 to index
    %reinterpret_cast_5 = memref.reinterpret_cast %arg5 to offset: [%19], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
    %20 = memref.load %reinterpret_cast_5[%c0] : memref<1xf32, strided<[1], offset: ?>>
    %inserted = tensor.insert %20 into %arg16[%arg15] : tensor<64xf32>
    scf.yield {DiscreteMemAccess} %inserted : tensor<64xf32>
  } {ExtractedLoadOrStore}
  ...
}
```

**修改后（`auto` → `compile_mode="simd_simt_template"`, `parallel_mode="mix_simd_simt"`）**：
标量循环完全消失，自动降级为 SIMT 模板调用 `func.call @triton_indirect_load(...)`，与显式 `compile_mode="simd_simt_template"` 的 `ttadapter` IR 逻辑一致：

```mlir
func.func private @triton_indirect_load(memref<?xf32>, tensor<64xi64>) -> tensor<64xf32> attributes {isVolatile = false}
func.func @dot_kloop_indirect_gather_kernel(...) attributes {..., mix_mode = "mix", parallel_mode = "mix_simd_simt"} {
  ...
  %14 = arith.extsi %13 : tensor<64xi32> to tensor<64xi64>
  %15 = func.call @triton_indirect_load(%arg5, %14) {isVolatile = false} : (memref<?xf32>, tensor<64xi64>) -> tensor<64xf32>
  ...
}
```

### 3.3 实测性能与正确性对比

所有模式均通过与 PyTorch 参考实现的数值校验（`max_abs_err = 9.54e-7`）：

| 模式 | `metadata.compile_mode` | `metadata.parallel_mode` | IR 形态 | NPU Profiler 中位 (µs) | Event 中位 (µs) | 相对修改前 `auto` 加速比 |
|---|---|---|---|---:|---:|---:|
| **`auto`（修改前）** | `simd` | `simd` | `scf.for {ExtractedLoadOrStore}` | **1359.91** | 1391.34 | 1.00× |
| **`auto`（修改后）** | `simd_simt_template` | `mix_simd_simt` | `func.call @triton_indirect_load` | **125.58** | 141.29 | **10.83×** |
| `simd`（显式对照） | `simd` | `simd` | `scf.for {ExtractedLoadOrStore}` | 1359.53 | 1381.64 | 1.00× |
| `simd_simt_template`（显式对照） | `simd_simt_template` | `mix_simd_simt` | `func.call @triton_indirect_load` | 126.51 | 146.14 | 10.75× |
| `simt_only`（显式对照） | `simt_only` | `simt` | pure SIMT TTIR | 742.55 | 771.70* | 1.83× |

> *注：修改前 `simt_only` Profiler 中位 752.40 µs（Event 771.70 µs）；修改后同卡 Profiler 中位 742.55 µs（Event 受 host 排队偶发抖动偏高，核心设备时间以 Profiler 为准）。

### 3.4 多路线回归冒烟验证

在 37 机器 0 号卡上验证了单测与 3 条代表路线：
- 单元测试 `test_compiler_costmodel_contract.py`（3/3 PASS：`all_simd` 模式映射、属性清除、`mixed` 保持不变）；
- `contig_add`（纯连续向量加）：`eff=all_simd` → `compile_mode=simd_simt_template`, **`parallel_mode=simd`**, `has_scope=False`, `has_indirect_call=False`（零副作用）；
- `gather_heavy_simd`：`eff=mixed_simd_simt` → `compile_mode=simd_simt`, `parallel_mode=mix_simd_simt`, `has_scope=True`（混合路线不受影响）；
- `gather_1d`：`eff=all_simt_only` → `compile_mode=simt_only`, `parallel_mode=simt`（纯 SIMT 路线不受影响）。

## 4. 对后续 CostModel 误差与选路分析的启示

本次实验同时暴露了一个与“预测误差大 / 选路错”高度相关的结构性问题：
- 在 `dot_kloop_indirect_gather_kernel` 上，CostModel 给 `all_simd` 的预测是 **597.5 µs**（因为当前模型仍按**纯标量 SIMD 循环**给 `all_simd` 中的间接访存计价），而修改后 `all_simd` 走 `simd_simt_template` 的真实耗时仅 **125.6 µs**（预测高估 **4.76×**）。
- 更一般地，在含间接访存 / 离散访存 / 离散 mask 的算子上（如探测中的 `gather_1d`、`dot_epilogue_indirect_2d`），`all_simd` 候选因按标量循环估价被严重高估，从而被错误淘汰给 `all_simt_only` 或 `mixed_simd_simt`。
- 后续在分析预测误差与选路错误时，需要把 **`all_simd` 候选内可被 `simd_simt_template` 接管的非结构化/离散访存改为按 SIMT 模板代价计价**，使模型预测口径与修改后的实际编译执行口径完全对齐。
