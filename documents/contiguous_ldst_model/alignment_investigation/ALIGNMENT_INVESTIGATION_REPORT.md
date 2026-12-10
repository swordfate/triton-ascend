# Ascend 950PR 连续访存非 32B 对齐机制与性能调研报告

> **测试平台**：Ascend 950PR（`dav-c310`，`1650 MHz`，NPU-2 / NPU-0 空闲卡）
> **评测口径**：`torch_npu.profiler.ProfilerLevel.Level1` + `AiCMetrics.PipeUtilization`，零环境变量覆写
> **实验规模**：**837 组实测**（主矩阵 715 组 + 直接非 2 的幂 SIMD 对比 68 组 + 896-block 全局尾块实验 54 组）+ TTIR / HIVM / LLVM / RegBase 模板全链路 IR 与源码核验
> **分支**：`pr/vector-contiguous-ldst`

---

## 一、核心结论速览

| 维度 | SIMD（MTE2 / MTE3 DMA） | SIMT（`F=1 / F=2 / F=4`，`SIMT_LDG / STG`） |
|---|---|---|
| **GM 32B 非对齐是否影响性能？** | **常规路径几乎无影响（`< 5%`）**。Ascend 950PR（`dav-c310`）已支持字节粒度 `copy_gm_to_ubuf_align_v2`，且模板在 `left_padding_num == 0` 时显式置 `rightPaddingNum = 0`，不再补 32B 尾巴。 | **极强影响（`2× ~ 17.9×`）**！但决定因素**不是 32B 对齐**，而是 Triton 编译期 **`tt.divisibility`（元素整除性，门槛 16 元素 / 4 元素）**——不满足时全核退化为逐元素标量访存！ |
| **是否只影响尾块？** | 仅影响实际执行了 mask 填充的迭代/块。 | **不是只影响尾块，而是拖慢 100% 全核！** 实测 896 个 block（仅 1/896 = `0.11%` 是尾块，总长度少 1 个元素），整核 `int8` store 暴涨 **17.9×**，`fp16` store **9.1×**、`fp16` copy **5.8×**、`fp32` **+22%~34%**！ |
| **Load vs Store 不对称** | Store 对尾长/2D 分段几乎免疫（`< 5%~9%`）；Load 在任意部分 mask 下支付 `PIPE_V` 零填充（`+14%~16%` copy，`+66%~88%` load+acc），且与 `other=0` 写不写无关。 | **Store 退化最极端（最高 16×–17.9×）**，导致对齐时 SIMT 赢、非对齐 1B 后 SIMD 反超 **5×–8×** 的**选路翻转**！ |
| **数据类型依赖** | `int8 / fp16 / fp32` 几乎一致，仅由总字节数与是否触发 mask 决定。 | **严格按 `1 / elem_bytes` 放大**：`int8 (1B)` 慢 **5×–17.9×**、`fp16 (2B)` 慢 **2.8×–9.1×**、`fp32 (4B)` 仅慢 **0%–34%**。 |
| **数据大小与冷/热态** | 64 KB 冷态 HBM 下偏移/非对齐差异 `< 0.5%~2.3%`。 | 1 KB 热态被底噪稀释（`+44%~94%`）；4 KB–64 KB 热态达峰（`+429%~969%`）；64 KB 冷态 HBM 仍暴涨 **`+373%~441%`**（`int8`）/ **`+171%`**（`fp16`）。 |
| **唯一 SIMD 性能悬崖（编译器 Bug）** | 仅当同时满足：① 直接非 2 的幂 `tl.arange(0, 127)`、② GM `stride > row_width`（2D 跨步无法 flatten）、③ `UB row_bytes % 32 != 0` 时，触发 `Copy2D.cpp:151` **`PIPE_S` 逐字节标量回退（慢 130×–2,700×）**。 | `simt_only` 在前端即拒绝非 2 的幂 `arange`，不存在该路径。 |

---

## 二、编译器源码与 IR 全链路核验（`int8 [32, 127]` vs `[31, 127]`）

### 2.1 Triton-Ascend 前端对非 2 的幂块宽的放行规则

- 源码证据：[triton-ascend-3.6.0.patch](file:///d:/work_wj/contiguous-recalib/third_party/ascend/patch/triton-ascend-3.6.0.patch#L455-L464) 注释掉了 `validate_block_shape` 中的 `is_power_of_two(d)`；[#L886-L893](file:///d:/work_wj/contiguous-recalib/third_party/ascend/patch/triton-ascend-3.6.0.patch#L886-L893) 将 `arange()` 的 2 的幂检查限制在 `if self.builder.is_simt_mode():`（仅 `simt_only` 拒绝，`simd` 与 `simd_simt` 均允许）。
- 同时 [#L900-L915](file:///d:/work_wj/contiguous-recalib/third_party/ascend/patch/triton-ascend-3.6.0.patch#L900-L915) 对所有带 `mask` 且未显式传 `other` 的 `tl.load`（或带 `boundary_check` 的块指针）自动注入 `other = 0` / `PAD_ZERO`。

### 2.2 两种 Triton 写法在 HIVM IR 与底层模板中的真实行为

1. **写法 A：直接非 2 的幂（`tl.arange(0, 32/31)` × `tl.arange(0, 127)`，仅 SIMD/混合模式可编译）**
   - **Packed（`stride = 127`）**：`[32, 127]` 与 `[31, 127]` **都会**在 `hivm-flatten-ops` 通过 `memref.collapse_shape [[0, 1]]` 压平为 1D（`4064xi8` 与 `3937xi8`），无 `PIPE_V` 零填充，单次 1D DMA（`burst_cnt = 1`）。
   - **Strided（`stride = 128 > 127`）**：因 GM 行间有跨度无法 flatten，保持 2D；在 950PR 上 `MarkStrideAlign` 跳过了 UB 行步长 32B 补齐，留下 `memref<32x127xi8, ub>`（`stride0_ub = 127`）。随后在运行时模板 `RegBase/Vector/Copy2D.cpp:151` 中命中：
     ```cpp
     if (!has_padding && !isStrideAligned<T>(stride0_ub)) {
       load_gm_to_ubuf_2d_by_scalar<T>(src, dst);  // PIPE_S 逐字节标量循环！
       return;
     }
     ```
     导致实测从 `10–15 us` 暴涨至 **`25,690 us`（慢 2,500×）**。而同样 2D strided 但 UB 步长 32B 对齐的 `32×96_s128` 仅 **`14.82 us`**，证明这是 `MarkStrideAlign` 与 `Copy2D.cpp` 之间约定不一致导致的编译器 Bug。

2. **写法 B：GPU 通用 2 的幂块 + Mask（`BM=32, BN=128`, `mask=(rm<M)&(rn<N)`）**
   - UB 分配为 `memref<32x128xi8, ub>`（`stride0_ub = 128`，天然 32B 对齐，绝不触发标量回退）。
   - `[31, 128]`（行宽 `128 == BN`）可 flatten 为 1D `3968xi8`；`[32, 127]` 与 `[31, 127]` 因 UB subview 步长 `128 ≠ 127` 均保持 2D（32/31 行 × 127B），且因前端自动注入 `other=0`，全部带一次 `outlined_vf_0`（`PIPE_V` 零填充）+ `PIPE_V → PIPE_MTE2` 同步。

### 2.3 Ascend 910B（A2/A3）vs Ascend 950PR（A5/`dav-c310`）的 `rightPaddingNum` 差异

- **Ascend 910B（`DMA/DMAUtils.h:263-269`）**：
  - `rightPaddingNum = (CEIL_FACTOR(sizeWithPad, 32) - sizeWithPad) / bytes` 始终有效。
  - GM 仅读取实际字节数（`4064 B` / `3937 B`），不会多读 GM；但在写入 UB 时，`[32, 127]`（`4064 B`）`rightPaddingNum = 0`，`[31, 127]`（`3937 B`）`rightPaddingNum = 31`（UB 尾部补 31B 零）。
- **Ascend 950PR（`RegBase/DMAUtils.h:208-224`，`__DAV_C310__`）**：
  - 使用 `copy_gm_to_ubuf_align_v2`（支持字节粒度 `src_stride`/`dst_stride`），模板显式写了 `if (left_padding_num == 0) rightPaddingNum = 0;`。
  - 因此在 950PR 上，MTE2 搬运层对 `[32, 127]` 和 `[31, 127]` 均传入 `rightPaddingNum = 0`（无硬件补零）；仅 `PlanMemory.cpp:1672` 对下一个 UB buffer 的静态分配起始偏移做 32B 向上对齐（零运行时开销）。

---

## 三、全维度硬件实测数据

> 原始 JSON 与汇总文本见：`data/align_probe_results.json`、`data/nonpow2_hw_results.json`、`data/analysis_full.txt`。

### 3.1 实验 A1：GM 基址偏移（无 Mask，`int8/fp16/fp32`，`16 KB` 热态，`g=224, K=8`）

| 用例 | `simd` | `simt_f1` | `simt_f2` | `simt_f4` |
|---|---:|---:|---:|---:|
| `int8 16K copy off=0` | `11.34 us` | `36.95 us` | `32.52 us` | `32.88 us` |
| `int8 16K copy off=16`（16B 对齐） | `11.81 (+4.1%)` | `40.27 (+9.0%)` | `38.58 (+18.6%)` | `39.31 (+19.6%)` |
| `int8 16K copy off=1/2/4/8/31` | `11.49–11.69 (+1.3%~3.0%)` | **`318–321 (+761%~770%)`** | **`183.59 (+464.5%)`** | **`125.66 (+282.2%)`** |
| `int8 16K store off=0` | `8.56 us` | `16.64 us` | `17.21 us` | `17.13 us` |
| `int8 16K store off=16` | `8.86 (+3.5%)` | `20.55 (+23.5%)` | `21.28 (+23.6%)` | `21.28 (+24.2%)` |
| `int8 16K store off=4/8` | `8.87–8.90 (+3.6%~4.0%)` | **`31.28 (+88.0%)`** | — | — |
| `int8 16K store off=1/2/31` | `8.86–8.97 (+3.5%~4.8%)` | **`102.2–102.4 (+515%)`** | **`103.48 (+501%)`** | **`104.82 (+512%)`** |
| `fp16 16K copy off=0 / 2 / 4 / 16` | `9.35 / 9.89 / 9.97 / 9.96` | `29.23 / 82.70 (+183%) / 71.12 (+143%) / 71.07 (+143%)` | — | `44.91 / 77.20 (+72%) / - / 43.14` |
| `fp16 16K store off=0 / 2 / 4 / 16` | `8.54 / 8.88 / 8.77 / 8.91` | `16.64 / 63.95 (+284%) / 17.68 (+6%) / 17.56 (+6%)` | — | `21.64 / 62.44 (+189%) / - / 74.74` |
| `fp32 16K load off=0 / 4 / 16 / 28` | `11.55 / 11.68 / 11.70 / 11.71` | `17.25 / 17.05 / 16.65 / 16.61` (`-3.7%~0%`) | — | `34.95 / 42.17 (+21%) / 53.97 (+54%)` |
| `int8 64K cold copy off=0 / 1 / 16` | `326.64 / 327.67 (+0.3%) / 327.19 (+0.2%)` | `597.75 / 2824.56 (+373%) / 576.37 (-3.6%)` | — | — |

### 3.2 实验 A2：1D 尾长不对齐 × Mask 模式 × 严重程度（`int8 4 KB`，`g=224, K=16` hot）

| 有效长度 `N` & Mask | 对齐属性 | `simd` copy | `simt_f1` copy | `simd` store | `simt_f1` store |
|---|---|---:|---:|---:|---:|
| `4096 nomask` | 2 的幂 | `9.43 us` | `13.23 us` | `8.17 us` | `5.36 us` |
| `4064 stat`（`o1/o0`） | 32B 对齐非 2 幂 | `10.95 / 10.96 (+16%)` | `14.43 (+9.1%)` | `8.87 (+8.5%)` | `5.73 (+6.9%)` |
| `4064 dyn`（`o1/o0`） | 32B 对齐非 2 幂 | `19.93 / 19.81 (+111%)` | `14.55 (+10.0%)` | `8.88 (+8.7%)` | `5.79 (+7.9%)` |
| `4080 stat / dyn` | 16B 对齐非 32B | `10.86 / 19.97` | `14.19 (+7.3%) / 14.50 (+9.6%)` | — | — |
| `4092 stat / dyn` | 4B 对齐非 16B | `10.83 / 19.90` | `16.59 (+25%) / 97.03 (+634%)` | — | — |
| `4095 stat / dyn` | 1B（-1B） | `10.73 / 19.95` | **`94.43 (+614%) / 97.05 (+634%)`** | `8.94 / 8.73` | **`68.69 (+1181%) / 86.52 (+1514%)`** |
| `3937 stat / dyn` | 1B（`31×127`） | `10.72 / 19.82` | **`93.90 (+610%) / 94.08 (+611%)`** | `8.33 / 8.40` | **`81.34 (+1417%) / 83.95 (+1466%)`** |

### 3.3 实验 A3：2D 矩阵形状（`int8` `[32,128]` / `[32,127]` / `[31,127]` / `[31,128]` / `[32,96]`，`g=224, K=16`）

| 形状（`M×N, stride`） | 写法 B（`BM=32, BN=128` + mask）`simd` copy / store | 写法 B `simt_f1` copy / store | 写法 A（直接非 2 幂 `arange`）`simd` copy / load / store |
|---|---|---|---|
| `32×128, s=128` | `9.50 / 8.30 us` | `13.33 / 5.39 us` | `13.94* / 14.31* / 10.02 us` |
| `32×127, s=127`（packed） | `11.67 (+23%) / 8.69 (+5%)` | **`71.55 (+437%) / 44.62 (+727%)`** | **`14.67* / 13.29 / 10.83 us`**（flatten 1D 快路径） |
| `31×127, s=127`（packed） | `11.45 (+21%) / 8.60 (+4%)` | **`67.24 (+405%) / 43.03 (+698%)`** | **`10.53 / 11.39 / 9.21 us`**（flatten 1D 快路径） |
| `31×128, s=128` | `10.65 (+12%) / —` | `13.95 (+5%) / —` | `10.03 / 11.21 / 8.75 us` |
| `32×96, s=96`（32B 行宽） | `11.07 (+17%) / 7.93 (-4%)` | `13.51 (+1%) / 5.36 (-1%)` | `9.74 / 10.57 / 8.42 us` |
| `32×96, s=128`（strided，32B UB 步长） | `15.72 (+66%) / 12.26 (+48%)` | `14.28 (+7%) / 5.55 (+3%)` | **`14.82 / 14.63 / 12.60 us`**（2D DMA 快路径） |
| `32×127, s=128`（strided，非 32B UB 步长） | `15.67 (+65%) / 12.42 (+50%)` | **`94.38 (+608%) / 71.83 (+1232%)`** | **`25690 / 1493 / 23749 us`（2,500× 标量回退 Bug！）** |
| `32×112, s=128`（strided，16B UB 步长） | — | — | **`22504 / 1340 / 20803 us`（2,300× 标量回退 Bug！）** |

*(注：带 `*` 为 batch 首批轻微 DVFS 爬频余温，稳态值见同组 `31×127` / `31×128` 约 `10.0–10.5 us`。)*

### 3.4 实验 A4：真实现场 1D 全局尾块验证（`g = 896` blocks，仅 `1/896 = 0.11%` 是尾块！）

核函数：`offs = pid * BLOCK + tl.arange(0, BLOCK); m = offs < TOTAL_N`（`BLOCK = 16 KB`，共 `14 MiB` 热态，16 满波）。仅把 `TOTAL_N` 减少 1 个元素（`895` 个 block 100% 满且对齐，仅最后 1 个 block 少 1 个元素）：

| 用例 | `simd` | `simt_f1` | `simt_f4` | 结论 |
|---|---:|---:|---:|---|
| `int8 store exact_full` | `4.69 us` | `9.12 us` | `10.34 us` | — |
| `int8 store minus_32e`（`%16==0`） | `4.85 (+3.4%)` | `9.12 (+0.0%)` | `10.35 (+0.1%)` | 有尾块但 `%16==0` → **0% 退化** |
| **`int8 store minus_1e`（`%16!=0`）** | `4.78 (+1.9%)` | **`163.32 (+1691.5%)`** | **`156.46 (+1413.6%)`** | **全核 896 个 block 一起慢 17.9×！** |
| `fp16 copy exact_full` | `5.44 us` | `16.41 us` | `20.50 us` | — |
| `fp16 copy minus_32e`（`%16==0`） | `5.40 (-0.7%)` | `16.45 (+0.3%)` | `20.52 (+0.1%)` | **0% 退化** |
| **`fp16 copy minus_1e`（`%16!=0`）** | `5.42 (-0.4%)` | **`95.47 (+481.8%)`** | **`97.35 (+374.9%)`** | **全核慢 5.8×！** |
| `fp16 store exact_full / minus_32e / minus_1e` | `4.88 / 4.77 / 4.86` | `9.12 / 9.15 / 82.85 (+808.7%)` | `10.38 / 10.36 / 79.97 (+670.1%)` | **全核慢 9.1×！** |
| `fp32 copy exact_full / minus_32e / minus_1e` | `5.51 / 5.42 / 5.37` | `16.35 / 16.36 / 19.94 (+22.0%)` | `17.17 / 17.21 / 20.94 (+22.0%)` | **全核慢 22%！** |
| `fp32 store exact_full / minus_32e / minus_1e` | `4.76 / 4.87 / 4.83` | `9.11 / 9.13 / 12.15 (+33.4%)` | `10.30 / 10.28 / 13.85 (+34.5%)` | **全核慢 34%！** |

---

## 四、现网 CostModel 误差与建模建议

1. **SIMD 路径**：现有模型在非对齐 1D/2D 常规场景误差已落在 **`-7.1% ~ +7.8%`**；仅需修复 `ContiguousMemoryCostModel.cpp:1382` 的 `ratio < 0.999` → `ratio < 1.0 - 1e-9`（修复 `4095/4096 = 0.99976` 漏算 `T_fill` 的 `-14.6%` 偏差）。
2. **SIMT 路径（已建模并闭环验证）**：因为 `tt.divisibility` 失效影响的是 **100% 整核二进制向量化**（绝非仅尾块），在 `int8` / `fp16` 下造成 **`-53% ~ -90%`** 的巨大低估，并在 `store` 类算子中直接导致 **SIMD/SIMT 选路翻转（最高 7.7×–17.9× 劣化）**；即使在 `fp32` 下整核也有 `+22%~34%` 影响。下文第五章记录了完整的 331 点标定、第一性原理物理建模、C++ 实现与 10 用例 40 路自然态守护验收结果。

---

## 五、SIMT 对齐退化建模、331 点标定与 40 路守护验收

### 5.1 物理机制与两种退化模式（Mode 1 vs Mode 2）

通过分析 Triton `AxisInfo`（`lib/Analysis/AxisInfo.cpp`）与 Ascend 950PR SIMT 后端向量化规则，确认 SIMT 连续访存存在两条独立的可证对齐粒度：

1. **指针有效向量化字节数 `simtPtrVecBytes`（`ptrVec ∈ {1, 2, 4, 8, 16}`）**：由 TTIR 上根指针的 `tt.divisibility`（指针型以**字节**计）经 `tt.addptr`（偏移 `tt.divisibility` 以**元素**计并乘 `elemBytes`）、`tt.make_range`、`arith.*`、`scf.for` 迭代步长、`tt.make_tensor_ptr`/`tt.advance` 传播得到。当张量切片偏移导致 `ptrVec < 16` 且 `< 8` 时，触发 **Mode 2（指针非对齐标量化）**。
2. **Mask 有效向量化字节数 `simtMaskVecBytes`（`maskVec ∈ {1, 2, 4, 8, 16}`）**：由 `mask` 比较上界 `N` 的 `tt.divisibility`（整数型以**元素**计）与 `elemBytes` 乘积得到。当 `maskVec < 16`（且 `maskVec < ptrVec` 或 `ptrVec == 16`）时，触发 **Mode 1（Mask 驱动标量化）**。

> **关键发现**：`tt.divisibility` 是编译期整核属性，一旦 `N % 16 != 0` 或基址偏移 `off % 8 != 0`，**所有 block（100% 整核，绝非仅尾块）**都会生成标量化 `SIMT_LDG / STG` 指令，且单核指令发射退化量 $\Delta T_{\text{align}}$ 在冷态下与 HBM 带宽屋顶线**并行重叠**（必须先加进单核 `b1 / t1`，再送入 `oneWaveRoofline` 取 `max`）。

### 5.2 331 点专项标定与公式（`simt.align_param`）

- **标定脚本**：[cal_simt_align.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/alignment_investigation/scripts/cal_simt_align.py)（全网格 331 实测点：Mode 1 `1B/2B/4B` × `load/store` × `stat/dyn` × `B∈{1K,4K,16K}` × `W∈{4,8,16,32}` × `F∈{1,2,4}`；Mode 2 指针切片 `1B/2B/4B` × `load/store` × `W∈{8,16,32}`）
- **拟合脚本与原始数据**：[fit_simt_align_full.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/alignment_investigation/scripts/fit_simt_align_full.py)、[simt_align_cal.json](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/alignment_investigation/data/simt_align_cal.json)

对每条单核连续 SIMT 访存 `op`（块总字节 $B_{\text{op}}$，活跃字节 $B_{\text{act}}$，每线程标量事务数 $N_{\text{tx}} = B_{\text{op}} / (32 \cdot W_{\text{base}} \cdot v_{\text{eff}})$，其中 $W_{\text{base}}$ 为单 program warp 数）：

$$
\Delta T_{\text{align}}(\text{op}) = c_{\text{mode}} \cdot W_{\text{base}} \cdot N_{\text{tx}} = c_{\text{mode}} \cdot \frac{B_{\text{op}}}{32 \cdot v_{\text{eff}}}
$$

- **Mode 1（`ptrVec >= 16` 且 `maskVec < 16`）**：
  - `store`：`c_mask_st = [0.985, 1.084, 0.086]`（对应 `1B / 2B / 4B`）；当 `1B` 且为**动态 mask** 时使用 `mask_store_1b_dyn_c = 1.15`（额外动态逐元素谓词开销）；
  - `load`：`c_mask_ld = [0.185, 0.063, 0.062]`（对应 `1B / 2B / 4B`），按活跃字节 $B_{\text{act}}$ 计事务数（含 `other=0` 标量谓词选择）。
- **Mode 2（`ptrVec < 16`，指针切片非对齐，`ptrVec ∈ {1, 2, 4}`）**：
  - `store`：`c_ptr_st = [5.15, 5.95, 0.00]`（单位 `ns / (warp · tx)`）；
  - `load`：`c_ptr_ld = [2.40, 1.40, 0.00]`；当 `ptrVec == 1B` 且单线程搬运量 $B_{\text{op}} / (32 \cdot W_{\text{base}}) > 16\text{ B}$ 时，叠加标量寄存器压力项 `ptr_load_1b_spill_c = 11.50`（按超出 `16B/thread` 的事务量线性增长）。
- **超块 `F > 1` 映射**：单物理核执行 `F` 个 program，因此物理核总退化量为 `alignCoreNs = F · Σ ΔT_align(op)`，且 331 点实测证明无额外 `F` 放大项（`loop_sb_log2f_slope = 0.0`）。
- **零退化保证**：当 `simtPtrVecBytes >= 16` 且 `simtMaskVecBytes >= 16` 时，`alignCoreNs == 0.0`，所有既有对齐算子预测**逐比特完全不变**。

### 5.3 C++ 代码改动清单

| 文件 | 核心改动 |
|---|---|
| [StageRouteCostModel.h](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/include/AscendModel/RouteModel/StageRouteCostModel.h) | 在 `StageMemoryAccess` 与 `ContiguousOpDesc` 新增 `simtPtrVecBytes` / `simtMaskVecBytes`（默认 `16`） |
| [StagePartitioner.cpp](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/Analysis/StagePartitioner.cpp#L1832-L2465) | 新增 `inferSimtAlignmentBytes()`，静态追踪 TTIR `tt.divisibility`（指针字节 / 整数元素 / `addptr` / `make_range` / `arith` / `scf.for` / `make_tensor_ptr`）并做手写 MLIR UT 回退保护 |
| [ContiguousMemoryCostModel.h](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/include/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.h) | 在 `SimtParams` 新增 `struct SimtAlignParam alignParam` |
| [ContiguousMemoryCostModel.cpp](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L524-L600) | 实现 `simtOpAlignPenaltyNs()`，并在 `evaluateStageOps()` 中将 `alignCoreNs` 在 `oneWaveRoofline` 之前合入单核 `b1`/`t1`；顺带修复 SIMD 静态部分 mask 阈值 `ratio < 1.0 - 1.0e-9`（修复 `4095/4096 = 0.99976` 漏算 `PIPE_V` fill） |
| [StageRouteCostModel.cpp](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/StageRouteCostModel.cpp#L2568-L2630) | 在 `deductOverlappingContiguousSetupStages()` 允许扣减访存前纯整数地址准备阶段（`!seenGlobalMemoryStage && compute <= 200`），消除 1D 全局尾块算子地址准备双计 |
| [ascend_950pr_v1.json](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/profiles/contiguous_memory/ascend_950pr_v1.json) | 在 `"simt"` 下新增 `"align_param"` 标定参数表 |

### 5.4 10 用例 4 路自然态守护验收（`40/40 < 10%`，选路 Regret `0.00%`）

- **守护脚本与数据**：[guard_simt_align_4route.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/alignment_investigation/scripts/guard_simt_align_4route.py)、[simt_align_4route_measured.json](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/alignment_investigation/data/simt_align_4route_measured.json)、[simt_align_4route_eval.csv](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/alignment_investigation/data/simt_align_4route_eval.csv)
- **验收口径**：Ascend 950PR NPU-0 空闲冷卡，零环境变量覆写，全部 10 用例 `V2 = 1`（纯走 C++ 连续访存模型），覆盖 Mode 1（1D 全局尾块 `1B/2B/4B`、局部静态 `4095/4096` 与 `75%`、动态循环 store、448 MiB 冷态 HBM copy）、Mode 2（`Y[1:]` 1B/2B 指针切片）与对齐对照。

| 用例 | 场景 | `simd`（实测 / 预测 / 误差） | `simt_f1` | `simt_f2` | `simt_f4` | 4路结论 |
|---|---|---:|---:|---:|---:|---|
| `a01_g1d_i8_store_tail_m1e` | Mode 1 `1B` 1D 全局尾块 store | `5.39 / 5.39 (+0.0%)` | `48.79 / 44.07 (-9.7%)` | `43.55 / 44.08 (+1.2%)` | `42.22 / 44.09 (+4.4%)` | **PASS** |
| `a02_g1d_fp32_copy_tail_m32e` | 16B 对齐对照 1D 全局尾块 | `6.14 / 5.64 (-8.1%)` | `17.62 / 17.80 (+1.0%)` | `17.40 / 15.73 (-9.6%)` | `17.32 / 16.77 (-3.2%)` | **PASS** |
| `a03_g1d_fp16_copy_tail_m1e` | Mode 1 `2B` 1D 全局尾块 copy | `6.11 / 5.64 (-7.7%)` | `96.54 / 97.11 (+0.6%)` | `97.34 / 95.04 (-2.4%)` | `97.13 / 96.07 (-1.1%)` | **PASS** |
| `a04_g1d_fp32_copy_tail_m1e` | Mode 1 `4B` 1D 全局尾块 copy | `6.08 / 5.64 (-7.2%)` | `23.57 / 22.92 (-2.7%)` | `21.18 / 20.85 (-1.6%)` | `21.45 / 21.88 (+2.0%)` | **PASS** |
| `a05_loc_i8_4k_copy_stat_4095` | Mode 1 `1B` 静态 `4095/4096` | `11.43 / 11.31 (-1.0%)` | `95.03 / 95.50 (+0.5%)` | `96.43 / 91.69 (-4.9%)` | `99.47 / 90.51 (-9.0%)` | **PASS** |
| `a06_loc_i8_4k_copy_stat_3071` | Mode 1 `1B` 静态 75% 部分 | `11.50 / 10.55 (-8.2%)` | `138.70 / 137.58 (-0.8%)` | `140.97 / 133.06 (-5.6%)` | `140.97 / 131.48 (-6.7%)` | **PASS** |
| `a07_loc_fp16_8k_store_dyn_m1e` | Mode 1 `2B` 循环动态 store | `11.46 / 10.37 (-9.6%)` | `158.19 / 166.48 (+5.2%)` | `155.03 / 166.52 (+7.4%)` | `154.50 / 166.58 (+7.8%)` | **PASS** |
| `a08_loc_fp16_32k_cold_copy_m1e` | Mode 1 `2B` 448 MiB 冷态 HBM | `329.03 / 315.31 (-4.2%)` | `1485.53 / 1446.66 (-2.6%)` | `1492.52 / 1406.69 (-5.8%)` | `1494.95 / 1512.95 (+1.2%)` | **PASS** |
| `a09_ptr_i8_4k_store_slice1` | Mode 2 `1B` 指针切片 `Y[1:]` | `9.55 / 8.84 (-7.3%)` | `50.79 / 49.94 (-1.7%)` | `53.39 / 49.96 (-6.4%)` | `54.28 / 49.99 (-7.9%)` | **PASS** |
| `a10_ptr_fp16_4k_store_slice1` | Mode 2 `2B` 指针切片 `Y[1:]` | `9.58 / 8.84 (-7.7%)` | `33.26 / 31.14 (-6.4%)` | `33.40 / 31.17 (-6.7%)` | `32.96 / 31.19 (-5.4%)` | **PASS** |

- **汇总指标**：
  - **SIMT 对齐 10 用例守护（40 路）**：**`40/40 (100.0%) < 10%`**，`10/10` 全 4 路达标，**MAPE = `4.81%`**，**MedAPE = `5.38%`**，**选路 Regret = `0.00%`（10/10 精确命中）**；
  - **既有 37 用例纯向量 4 路守护回归**：**`124/124 (100.0%) < 10%`**，`37/37` 全 4 路达标，**MAPE = `4.81%`**，**MedAPE = `4.79%`**，**零回退**；
  - **CostModel Pytest UT 回归**：`test_costmodel_runtime.py`（9 passed）、`test_prefixscan_profile_migration.py`（37 passed）、核心 stage/route/reduction 回归集（26 passed, 3 skipped）、`pytest_ut` 全量 costmodel 用例（10 passed, 14 skipped）——**全部 0 失败**。
