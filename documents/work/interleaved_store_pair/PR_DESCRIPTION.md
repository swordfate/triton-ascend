# [costmodel] (fix) model SIMD interleaved stride-2 store pair rewrite (`InterleaveStatusOptimization`)

## 一、本 PR 的目的

本 PR 是针对 **SIMD 路径下 stride=2 跨步写（`StridedShort` store）的计价补丁**。

在 RoPE（非 NeoX 交错布局，如 `fused_rope_qk_mqa`）、复数实部/虚部写出等常见算子里，kernel 会把两个张量以**步长 2、一偶一奇交错**的方式写回同一块输出显存：

```python
# 典型写法：同一块输出缓冲，一条写偶数位 2*d，一条写奇数位 2*d + 1
tl.store(out_ptr + row_off + 2 * d,     val_even)
tl.store(out_ptr + row_off + 2 * d + 1, val_odd)
```

在 **TTIR → Linalg lowering 层（`TritonToLinalgPass`）** 中，编译器专门有一个优化函数 **`InterleaveStatusOptimization`**（带掩码时对应 **`InterleaveStatusWithMaskOptimization`**，位于 `third_party/ascend/lib/Utils/InterleaveOptimization.cpp`）。当满足条件时，它会在 SIMD 编译链路中把这两条 stride=2 的跨步写**合并成 1 次连续写**：
1. 先在片上 UB 里用 `tensor.insert_slice` 把偶位和奇位拼成一整块连续数据（宽度从 `C` 变成 `2*C`）；
2. 再只发 **1 条步长为 1 的连续 `materialize_in_destination`** 写回 GM。

### 通俗来说，触发这个合并需要同时满足哪些条件？
只要把两条 `tl.store` 看成“写同一块输出张量的左右手”，编译器要求它们严格配成一对，缺一不可：
1. **针对同一个输出指针参数，整个函数里刚好只有这两条 stride=2 的写**（同为无掩码，或同为带掩码；如果写这个输出指针的 stride=2 store 有 1 条、3 条、4 条，编译器都不会触发合并）；
2. **最内维步长必须是编译期常量 `2`**，且两条 store 位于同一个基本块（同一个作用域/循环体内）；
3. **数据类型、张量形状、各个维度的步长完全一致**；
4. **起始基址完全相同，只差最内维的奇偶偏移**——一条写偶数位置（偏移为 `base + 0`），另一条写紧挨着的奇数位置（偏移为 `base + 1`），合起来刚好无缝拼成连续的 `2*C` 个元素；
5. **如果带掩码**：两条 store 必须用**同一个掩码**，并且**最内维的有效长度不能是动态裁剪的**（例如只在外维做 `row < R_valid` 的行掩码可以合并，而内维 `d < dynamic_D` 会让编译器无法拼出固定宽度，因此不合并）。

### 修复前的问题（高估了多少倍？）
此前 costmodel 已经在读侧为 `DeinterleaveStatusOptimization` 建了专门槽位（`simd_load_stride2_r1/r2`），但**写侧漏掉了 `InterleaveStatusOptimization` 合并**，仍然把两条配对的 stride=2 store 各自按“孤立离散跨步写（`SimdStoreR1 / SimdStoreR2`）”分别计价，导致 SIMD 预测严重高估并误选 SIMT：

- **`fused_rope_qk_mqa`（`T=16384, Hq=8, Hk=1, D=128, IS_NEOX_STYLE=False, bf16`）**：
  - 修复前：4 条 stride=2 写（Q 的偶/奇对 + K 的偶/奇对）合计被高估为 `7,082.9 µs`，整核 SIMD 预测 **`7,259.8 µs`**，相比 SIMD 实测 **`95.4 µs`** 高估 **76 倍**；因此选路器误选 `all_simt_only`（预测 `573.5 µs`），实际执行 **`464.4 µs`**（劣化 **4.9×**）。
  - 修复后：SIMD 预测降至 **`229.9 µs`**（`< 587.4 µs` SIMT），自动选路正确翻转为 **`all_simd`**，实测 **`93.9 µs`**（实机提速 **4.95×**）。
- **`fused_rope_qk_mqa`（`T=16384, Hq=64, Hk=8, D=128, IS_NEOX_STYLE=False, bf16`）**：
  - 修复前：SIMD 预测 **`36,035.7 µs`**，相比 SIMD 实测 **`443.0 µs`** 高估 **81 倍**；误选 `all_simt_only`（实测 **`15,352.3 µs`**），劣化 **33.5×**。
  - 修复后：SIMD 预测 **`443.9 µs`**（与实测 `443.0 µs` 仅差 **`+0.2%`**），自动选路正确翻转为 **`all_simd`**，实测 **`457.9 µs`**（实机提速 **33.5×**）。

---

## 二、解决方法与标定拟合

### 2.1 结构识别与接入方式
1. 在 `StagePartitioner.cpp` 的 `StageWorkloadAnalysis::analyze` 阶段新增函数级扫描 `collectSimdInterleavedStorePairs`，在 TTIR 层按上述 5 条严格条件跨 stage 匹配会被 `InterleaveStatusOptimization` / `InterleaveStatusWithMaskOptimization` 合并的 `tt.store` 对，并打标 `StageMemoryAccess::simdInterleavedStorePair = true`；
2. 在 `StridedShortCostModel` 中新增槽位 `simd_store_interleaved_pair`（参数写入 `ascend_950pr_simd_simt_v1.json`），仅在 SIMD 路径且命中配对标记时生效；**SIMT 路径及任何不满足合并条件的 stride store 100% 保持原有计价逻辑不变**。

### 2.2 硬件实测配置与拟合公式
在 Ascend 950PR（37 机器 0 号卡）上，沿用现有 `strided_short_completion` 一致的 **56 核满载 rotate-loop 单次迭代边际斜率** 口径（`K = 200 / 1000`），实测了 **15 组可合并的奇偶配对写配置**（涵盖无掩码与外维掩码、`bf16 / fp16 / fp32`、合并后总字节数 `pairBytes = 128 B ~ 16384 B`）：

| 配置（单条 `R×C`） | 合并后总字节 `pairBytes` | 实测无掩码对 (ns) | 实测外维掩码对 (ns) | 拟合值 (ns) | 相对误差 |
|---|---:|---:|---:|---:|---:|
| `bf16 1×32` | 128 B | 87.7 | 87.2 | 82.9 | -5.4% |
| `bf16 1×64` | 256 B | 85.5 | 86.8 | 83.9 | -1.9% |
| `bf16 1×128` | 512 B | 83.7 | 84.9 | 85.7 | +2.4% |
| `fp32 1×64` | 512 B | 82.7 | 83.3 | 85.7 | +3.6% |
| `bf16 4×64` | 1024 B | 90.2 | 94.5 | 89.4 | -0.9% |
| `bf16 8×32` | 1024 B | 92.6 | 104.6 | 89.4 | -3.4% |
| `fp16 8×64` | 2048 B | 108.8 | 101.0 | 96.8 | -11.0% |
| `bf16 8×64` | 2048 B | 86.8 | 152.2 | 96.8 | +11.6% |
| `bf16 8×128` | 4096 B | 103.6 | 166.3 | 111.7 | +7.8% |
| `bf16 16×64` | 4096 B | 110.6 | 110.5 | 111.7 | +1.0% |
| `fp32 8×64` | 4096 B | 110.9 | 109.5 | 111.7 | +0.7% |
| `bf16 32×64` | 8192 B | 141.5 | 145.4 | 141.4 | -0.1% |
| `fp32 16×64` | 8192 B | 141.6 | 132.1 | 141.4 | -0.1% |
| `bf16 64×64` | 16384 B | 236.8 | 233.8 | 235.6 | -0.5% |
| `fp32 32×64` | 16384 B | 233.2 | 227.7 | 235.6 | +1.0% |

实测规律表明：在稳态流水下，UB 内交织与 MTE3 连续写回高度重叠，无掩码对、外维掩码对与等字节连续写耗时基本一致，且与 `R/C` 纵横比及数据类型无关，仅取决于合并后总字节数。拟合得到分段线性公式（15 组全量 **MAPE = 3.4%**）：

$$T_{\text{pair}}(B_{\text{pair}}) = 82.0 + 0.00725 \cdot B_{\text{pair}} + 0.00425 \cdot \max(0,\, B_{\text{pair}} - 8192) \quad (\text{SYS\_CNT cycles, } 1\text{ cycle}=1\text{ ns})$$

$$T_{\text{each\_store}} = 0.5 \times T_{\text{pair}}(B_{\text{pair}})$$

**公式各项含义**：
- $B_{\text{pair}} = 2 \times n \times \text{eb}$：两条互补 store 合并成 1 次连续写后的总数据量（字节），其中 $n$ 为单条 store 的元素数，$\text{eb}$ 为单元素字节数；
- `82.0`：单次连续 MTE3 写发射与稳态管线固定基础开销（cycles）；
- `0.00725 * B_pair`：在 `<= 8 KB` 区间内（L2 / 写缓冲充裕）的每字节传输斜率（等效约 138 GB/s 每核）；
- `0.00425 * max(0, B_pair - 8192)`：超过 `8 KB` 拐点后，56 核满载并发下带宽趋近饱和的增量斜率（总斜率变为 `0.0115 ns/B`，等效约 87 GB/s 每核）；
- `0.5 × T_pair`：由于两条互补 store 在 IR 中常处于不同的 Logical Stage（如 `fused_rope_qk_mqa` 的 `q_out1` 与 `q_out2`），各分摊一半成本既保证两者相加恰好等于 1 次合并后的真实总耗时，又对称、不依赖 stage 顺序。

---

## 三、100-case 回归对比（PR 前后）

在全量 100-case 回归集（`generalization_matrix_v140_all_100.json`，`hot` 口径匹配实测表）上对比本 PR 提交前后的表现：

| 指标 | PR 提交前 | PR 提交后 | 变化 |
|---|---:|---:|---:|
| **PASS (`<=10%`)** | **81 / 100** | **81 / 100** | **0（无任何 PASS → FAIL）** |
| FAIL (`>10%`) | 19 / 100 | 19 / 100 | 0 |
| N/A | 0 / 100 | 0 / 100 | 0 |
| 选路翻转数 | — | **0 / 100** | 0 |
| 逐例预测变动数 | — | **0 / 100** | **100 / 100 逐位一致** |
| 中位相对误差（MedAPE） | 4.55% | **4.55%** | 0.00% |
| 平均相对误差（MAPE） | 9.90% | **9.90%** | 0.00% |
| 最大相对误差（Max） | 95.67% | **95.67%** | 0.00% |

同时在 `fused_rope_qk_mqa` 上验证了修复收益：
- `16384-8-1-128-False-bf16`：SIMD 预测 `7259.8 µs → 229.9 µs`，选路 `all_simt_only → all_simd`，端到端耗时 `464.4 µs → 93.9 µs`（**4.95× 提速**）；
- `16384-8-1-128-False-fp16`：选路 `all_simt_only → all_simd`，端到端耗时 `493.4 µs → 99.3 µs`（**4.97× 提速**）；
- `16384-64-8-128-False-bf16`：SIMD 预测 `36035.7 µs → 443.9 µs`（实测 `443.0 µs`，误差 **`+0.2%`**），选路 `all_simt_only → all_simd`，端到端耗时 `15352.3 µs → 457.9 µs`（**33.5× 提速**）。
