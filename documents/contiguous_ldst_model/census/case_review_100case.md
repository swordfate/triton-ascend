# 100-case 逐 case 复核（交叉核对用，第二种口径）

> 来源：2026-11-26 的一次独立的只读复核，逐个 case 读 kernel 源码得出，
> 与 `ast_100case.md`（AST 启发式普查）是两种独立方法。
> 实际被编译的是 `documents/100case_harness/` 下各 driver 里内联的 kernel 副本；
> `generalization_matrix.json` 里的 `source_file` / `source_pytest` 只是出处，
> 上游 pytest 文件里是同样的 kernel、名字不同。
> 没有运行任何设备代码，没有修改任何文件。

对连续访存建模最重要的三点：

- **mask 大多是"死的"。** 37% 的访存点没有 mask；带 mask 的点里 85% 在该 case
  自己的启动配置下从不为假。449 个点里只有 33 个（7%）真的有 lane 被屏蔽。
- **小而单程序。** 35% 的 case 只启动 1 个程序，80% 恰好 1 个 `tl.store`，48% 没有循环。
- **连续，但以 fp32 为主。** 60% 的 case 所有 `tl.load` / `tl.store` 都是密集连续或标量。
  fp32 占 load 点的 74%；去掉 8 个几乎相同的 `solve_tril` case 后是 57%。

依赖这些数字之前要核对的两件事：

- **向量核数。** 形如 `min(n, num_vectorcore)` 的 grid 假定 56 核；driver 在运行时查询。
- **FZE 源码位置。** recalib 的 harness 里缺 `fze/` 子目录，case 53 是从
  `D:/work_wj/cc-harness/costmodel_generalization/fze/` 的同级副本读的（见 §7）。

## 1. 图例

- **Sites 列：** `L` 是 load，`S` 是 store，每条写作 `dtype·元素数·类别·mask`。
- **类别：**
  - `C`：密集连续。
  - `R(n)`：每行 n 个连续元素，行间有跨步。
  - `O(n)`：二维 tile，行跨步 n 小于列宽（行与行重叠，整体覆盖一段连续区间）。
  - `G`：间接 / gather 地址。
  - `S(n)`：常数跨步 n。
  - `X`：标量（1 个元素）。
  - `*`：该点在循环内，每次迭代访问一次。
- **mask：**
  - `-`：无。
  - `S`：编译期边界。
  - `D`：运行时 mask。
  - `BC`：block-pointer 的 `boundary_check`。
  - `+o`：给了 `other=`。
  - 括号里是该 case 启动配置下 mask 的真假：`T` 从不为假；`tail` 只有最后一个程序为假；
    `p a/b` b 个 lane 里 a 个有效；`data` 依赖数据。
- **循环：**
  - `dep`：循环携带的值依赖 load 进来的数据。
  - `grid-stride`：`range(pid, n, num_programs)` 或 `tl.range`，迭代之间独立。
  - `indep`：其它迭代独立的循环。
- **L/S 列：** constexpr 裁剪之后的有效点数；与源码点数不同时另注 `src`。
- **route：** `table_100case.md` 里的最终（"改后"）route。`nw` 是非 simd route 的 `num_warps`。
- **`†`：** 按表的脚注该 case 没有编译通过。
- **元素数：** 除 #52、#65（12000）、#75（4625 和 37）、#83（105）外都是 2 的幂。

## 2. kernel 源码索引

路径相对 `D:/work_wj/contiguous-recalib/documents/100case_harness/`。

| Kernel | 文件:行 | load | store | 循环 | 启动 |
|---|---|---|---|---|---|
| muls_add | `bench_muls_add_costmodel.py:19-36` | 34, 35 | 36 | 31 | 65 |
| memory_stream | `bench_memory_stream_costmodel.py:19-43` | 36, 38, 40, 42 | 43 | 33 | 69 |
| cumsum | `bench_cumsum_costmodel.py:19-33` | 31 | 33 | 30 | 58 |
| gather_dot | `bench_gather_dot_costmodel.py:27-55` | 46, 47, 50 | 52 | 48 | 89 |
| masked_layout_copy / reduction / softmax | `bench_masked_layout_costmodel.py:26-45` / `48-70` / `73-96` | 44 / 66 / 92 | 45 / 69,70 / 96 | 40 / 62 / 87 | 152 |
| grid_stride_dot | `bench_grid_stride_dot_costmodel.py:19-30` | 25, 28 | 30 | 26 | 56 |
| grid_stride_gather | `bench_grid_stride_gather_costmodel.py:19-29` | 25, 28 | 29 | 26 | 60 |
| indirect_load_add / index_div / index_and / index_maxmin | `bench_pytest_simd_simt_costmodel.py:22-27` / `30-37` / `40-44` / `47-52` | 25,26 / 33,34,35,37 / 43,44 / 50,52 | 27 / 37 / 44 / 52 | 无 | 161 / 172 / 182 / 191 |
| indirect_load_2d_min / grid, index_select, index_put, indirect_store | 同上 `55-60` / `63-81` / `84-90` / `93-99` / `102-107` | 59,60 / 77,80 / 88,89 / 97,98 / 105,106 | 60 / 78 / 90 / 99 / 107 | 无 | 200 / 208 / 224 / 235 / 253 |
| vector_add, permute_2d, sigmoid, sum_low, sum_high | `bench_pytest_ut_costmodel.py:29-36` / `39-44` / `47-55` / `58-81` / `84-110` | 34,35 / 42 / 53,54 / 77-79 / 106-108 | 36 / 44 / 55 / 81 / 110 | 无 / 无 / 50 / 74 / 99,103 | 235 / 247 / 261 / 280 / 291 |
| rms_norm, layer_norm, insert_slice, atomic_add | 同上 `113-138` / `141-168` / `171-191` / `194-202` | 129,136,137 / 159,166,167 / 184-186 / 200 | 138 / 164,165,168 / 191 / 202（+atomic 201） | 127,133 / 无 / 无 / 无 | 310 / 329 / 347 / 365 |
| exp, log, relu, where, broadcast | `bench_pytest_ut_extended_costmodel.py:28-35` / `38-42` / `45-53` / `56-64` / `67-77` | 34 / 41 / 51,52 / 62,63 / 74,75 | 35 / 42 / 53 / 64 / 77 | 32 / 无 / 48 / 59 / 无 | 178 / 192 / 205 / 220 / 235 |
| max_dim1, mean_dim1, mul_reduce, cumprod, cummax, atomic_max | 同上 `80-86` / `89-96` / `104-118` / `121-125` / `133-140` / `143-149` | 85 / 94 / 114 / 138 / 148 | 86 / 96 / 118 / 140 / 无（+atomic 149） | 无 | 247 / 261 / 276 / 288 / 300 / 314 |
| binary_loop, unary, f2i32, strided_compaction, strided_scatter, block_ptr_strided, scan3d, chunk_cumsum | `bench_pytest_ut_more_costmodel.py:26-43` / `46-54` / `57-62` / `65-73` / `76-84` / `87-94` / `102-111` / `114-122` | 33,34 / 49 / 61 / 72 / 83 / 94 / 109 / 121 | 43 / 54 / 62 / 73 / 84 / 94 / 111 / 122 | 30 / 无 / 无 / 69 / 80 / 无 / 无 / 无 | 163 / 178 / 190 / 203 / 218 / 234 / 247 / 261 |
| discrete_mask_4way, reduce_sum_epilogue, max_dim0, argmax, gather_after_reduce, view_3d | `bench_pytest_ut_structural_costmodel.py:27-36` / `39-51` / `54-60` / `63-74` / `77-87` / `90-99` | 35 / 48,50 / 59 / 69 / 83,85,86 / 96 | 36 / 51 / 60 / 72,74 / 87 / 99 | 无 / 45 / 无 / 无 / 81 / 无 | 273 / 285 / 297 / 309 / 321 / 333 |
| permute_reshape_fused, nearest_resize, sort_2d, topk, multi_input_scan, cummin_3d | 同上 `102-116` / `119-133` / `136-143` / `146-152` / `160-173` / `181-190` | 113-115 / 132 / 141 / 150 / 169,170 / 188 | 116 / 133 / 143 / 152 / 172,173 / 190 | 108,110,111 / 无 / 无 / 无 / 无 / 无 | 347 / 359 / 373 / 384 / 399 / 412 |
| histogram（structural）, scalar_reduce_store, conditional_load, dot_bf16, fused_softmax | 同上 `193-197` / `200-205` / `208-217` / `220-228` / `231-241` | 195 / 204 / 216 / 225,226 / 238 | 197 / 205 / 217 / 228 / 241 | 无 / 无 / 无 / 无 / 235 | 424 / 435 / 446 / 458 / 469 |
| atomic_address | `bench_atomic_address_costmodel.py:19-34` | 32, 33 | 无（+atomic 34） | 无 | 69 |
| histogram（bench） | `bench_histogram_costmodel.py:19-25` | 23 | 25 | 无 | 65 |
| rowwise_reduction | `bench_rowwise_reduction_costmodel.py:19-38` | 34 | 37, 38 | 31 | 64 |
| softmax（bench） | `bench_softmax_costmodel.py:19-42` | 38 | 42 | 33 | 72 |
| fbgemm_rowwise_quant | `bench_fbgemm_rowwise_quant_costmodel.py:30-77` | 51, 54, 55, 56, 61, 73（65 无效） | 69, 75 | 60, 72 | 123 |
| solve_tril（64x64） | `simd_simt/solve_tril.py:163-286` | 195-198, 239-244, 207/212/217/222（179-180 无效） | 277-286 | 206, 211, 216, 221 | `bench_solve_tril_costmodel.py:77` |
| _FZE | `D:/work_wj/cc-harness/costmodel_generalization/fze/test_fze.py:201-270` | 233, 237, 240, 255, 256（249, 259, 260 无效） | 270 | 253 | `bench_fze_costmodel.py:109` |

## 3. 逐 case 表

| # | case | route | kernel | L/S | load 点；store 点 | 循环（次数） | 计算 | grid | nw |
|---|---|---|---|---|---|---|---|---|---|
| 1 | muls_add_n2097152 | simd F1 | muls_add | 2/1 | L fp32·1024·C·D(T)* ×2；S fp32·1024·C·D(T)* | grid-stride 动态 37/36 | 逐元素 | 56 | - |
| 2 | muls_add_n1048576 | simd F1 | muls_add | 2/1 | 同 #1 | grid-stride 动态 19/18 | 逐元素 | 56 | - |
| 3 | memory_stream_l4_n2097152 | simd F1 | memory_stream | 4/1 | L fp32·1024·C·D+o(T)* ×4；S fp32·1024·C·D+o(T)* | grid-stride 动态 37/36 | 逐元素 | 56 | - |
| 4 | memory_stream_l2_n1048576 | simd F1 | memory_stream | 2/1（src 4/1） | L fp32·1024·C·D+o(T)* ×2；S fp32·1024·C·D+o(T)* | grid-stride 动态 19/18 | 逐元素 | 56 | - |
| 5 | cumsum_i32_w256 | simt F2 | cumsum | 1/1 | L i32·256·C·-*；S i32·256·C·-* | grid-stride 动态 32 | scan | 56 | 4 |
| 6 | cumsum_i32_w128_reverse | simd F1（原 simt F2） | cumsum | 1/1 | L i32·128·C·-*；S i32·128·C·-* | grid-stride 动态 32 | scan | 56 | - |
| 7 | gather_dot_f16_k16 | simt F1 | gather_dot | 3/1 | L i32·16·C·-；fp16·256·G-row(16)·-；fp16·256·G-col·-*；S fp32·256·C·-* | grid-stride 动态 4 | dot | 56 | 4 |
| 8 | gather_dot_f16_k16_p112 | simt F1 | gather_dot | 3/1 | 同 #7 | grid-stride 动态 2 | dot | 56 | 4 |
| 9 | masked_copy_r16_l64_v64_s64_k8 | simd F1 | masked_layout_copy | 1/1 | L fp32·1024·C·D+o(T)*；S fp32·1024·C·D+o(T)* | indep 静态 8 | 逐元素 | 56 | - |
| 10 | masked_copy_r64_l128_v128_s256_k12 | simd F1 | masked_layout_copy | 1/1 | L fp32·8192·R(128)·D+o(T, cols 128/256)*；S 同* | indep 静态 12 | 逐元素 | 56 | - |
| 11 | grid_stride_gather_p224 | simt F1 | grid_stride_gather | 2/1 | L i32·16·C·-；fp16·256·G-col·-*；S fp16·256·C·-* | grid-stride 动态 4 | copy | 56 | 4 |
| 12 | grid_stride_dot_p224 | simd F1 | grid_stride_dot | 2/1 | L fp16·256·C·-；fp16·256·C·-*；S fp32·256·C·-* | grid-stride 动态 4 | dot | 56 | - |
| 13 | grid_stride_dot_p56 | simt F1 | grid_stride_dot | 2/1 | 同 #12 | grid-stride 动态 1 | dot | 56 | 4 |
| 14 | grid_stride_dot_p112 | simt F1 | grid_stride_dot | 2/1 | 同 #12 | grid-stride 动态 2 | dot | 56 | 4 |
| 15 | grid_stride_dot_p336 | simd F1 | grid_stride_dot | 2/1 | 同 #12 | grid-stride 动态 6 | dot | 56 | - |
| 16 | grid_stride_dot_p448 | simd F1 | grid_stride_dot | 2/1 | 同 #12 | grid-stride 动态 8 | dot | 56 | - |
| 17 | pytest_indirect_load_add_b8 | simt F1 | indirect_load_add | 2/1 | L i64·8·C·-；fp32·8·G·-；S fp32·8·C·- | 无 | 逐元素 | 1 | 4 |
| 18 | pytest_indirect_index_div_b8 | simt F1 | indirect_index_div | 5/1 | L i64·8·C·- ×3；fp32·8·G·-；fp32·8·C·-；S fp32·8·C·- | 无 | 逐元素 | 1 | 4 |
| 19 | pytest_indirect_index_and_b8 | simt F1 | indirect_index_and | 3/1 | L i64·8·C·-；fp32·8·G·-；fp32·8·C·-；S fp32·8·C·- | 无 | 逐元素 | 1 | 4 |
| 20 | pytest_indirect_index_maxmin_b8 | simt F1 | indirect_index_maxmin | 3/1 | 同 #19 | 无 | 逐元素 | 1 | 4 |
| 21 | pytest_indirect_load_2d_min_m4_n16_k8 | simt F1 | indirect_load_2d_min | 2/1 | L i64·32·C·-；fp32·32·G·-；S fp32·32·C·- | 无 | copy | 1 | 4 |
| 22 | pytest_indirect_load_2d_grid_m4_n16_k8 | simt F1 | indirect_load_2d_grid | 2/1 | L i64·8·C·-；fp32·8·G·-；S fp32·8·C·- | 无 | copy | 4（2×2） | 4 |
| 23 | pytest_index_select_n64_d32_m8 | simd F1 | index_select | 2/1 | L i64·8·C·-；fp32·256·G-row(32)·-；S fp32·256·C·- | 无 | copy | 1 | - |
| 24 | pytest_index_put_n64_d32_m8 | mixed F1（原 simt F1） | index_put | 2/1 | L i64·8·C·-；fp32·256·C·-；S fp32·256·G-row(32)·- | 无 | copy | 1 | 4 |
| 25 | pytest_indirect_store_b8 | simt F1 | indirect_store | 2/1 | L i64·8·C·-；fp32·8·C·-；S fp32·8·G·- | 无 | copy | 1 | 4 |
| 26 | pytest_gather_dot_f16_k16_p56 | simt F1 | gather_dot | 3/1 | 同 #7 | grid-stride 动态 1 | dot | 56 | 4 |
| 27 | pytest_vector_add_n98432 | simd F1 | vector_add | 2/1 | L fp32·1024·C·D(tail) ×2；S fp32·1024·C·D(tail) | 无 | 逐元素 | 97 | - |
| 28 | pytest_permute_x64_y32 | simd F1 | permute_2d | 1/1 | L fp32·2048·C·-；S fp32·2048·C·- | 无 | copy | 1 | - |
| 29 | pytest_sigmoid_f32_2x4096x8 | simd F1 | sigmoid | 2/1 | L fp32·1024·C·D(T)* ×2；S fp32·1024·C·D(T)* | indep 静态 32 | 逐元素 | 2 | - |
| 30 | pytest_rms_norm_f16_m128_n128 | simd F1 | rms_norm | 3/1 | L fp16·8192·C·D+o(p 128/8192)* loop1；fp16·8192·C·D(p 128/8192)* loop2；fp16·8192·C·D+o(p 128/8192)* loop2；S fp16·8192·C·D(p 128/8192)* loop2 | dep 动态 1 + 动态 1 | 规约 | 128 | - |
| 31 | pytest_layer_norm_f16_m128_n128 | simt F1 | layer_norm | 3/3 | L fp16·128·C·D+o(T)；fp16·128·C·D(T) ×2；S fp32·1·X·- ×2；fp16·128·C·D(T) | 无 | 规约 | 128 | 1 |
| 32 | pytest_insert_slice_n1024_s32 | simd F1 | insert_slice | 3/1 | L fp32·1024·C·D(T) ×3（其中一个是输出缓冲）；S fp32·1024·C·D(T) | 无 | 逐元素 | 1 | - |
| 33 | pytest_atomic_add_f32_32x32_c2 † | simd F1 | atomic_add | 1/1（+1 atomic） | L fp32·512·C·D(T)；S fp32·512·C·D(T)；atomic_add fp32·512·C·D(T) | 无 | atomic | 2 | - |
| 34 | pytest_exp_f32_2x4096x8 | simd F1 | exp | 1/1 | L fp32·1024·C·D(T)*；S fp32·1024·C·D(T)* | indep 静态 32 | 逐元素 | 2 | - |
| 35 | pytest_log_f32_n781 | simd F1 | log | 1/1 | L fp32·1024·C·S(p 781/1024)；S fp32·1024·C·S(p 781/1024) | 无 | 逐元素 | 1 | - |
| 36 | pytest_relu_f32_2x4096x8 | simd F1 | relu | 2/1 | L fp32·1024·C·D(T)* ×2；S fp32·1024·C·D(T)* | indep 静态 32 | 逐元素 | 2 | - |
| 37 | pytest_where_f32_2x1024x8 | simd F1 | where | 2/1 | 同 #36 | indep 静态 8 | 逐元素 | 2 | - |
| 38 | pytest_broadcast_bf16_2x4x8 | simd F1 | broadcast | 2/1 | L bf16·32·C·-；bf16·64·C·-（读输出缓冲）；S bf16·64·C·- | 无 | 逐元素 | 1 | - |
| 39 | pytest_max_dim1_f32_m64_n8 | simd F1 | max_dim1 | 1/1 | L fp32·2048·O(8)·S+o(p 512/2048)；S fp32·64·C·S(T) | 无 | 规约 | 1 | - |
| 40 | pytest_mean_dim1_f32_m57_n3 | simd F1 | mean_dim1 | 1/1 | L fp32·1024·O(3)·S+o(p 171/1024)；S fp32·64·C·S(p 57/64) | 无 | 规约 | 1 | - |
| 41 | pytest_mul_reduce_f16_16x1x1x1x1 | simd F1 | mul_reduce | 2/1 | L fp16·16·C·- ×2；S fp16·16·C·- | 无 | 规约（长度为 1 的轴） | 1 | - |
| 42 | pytest_cumprod_f32_n1024 | simt F1 | cumprod | 1/1 | L fp32·1024·C·-；S fp32·1024·C·- | 无 | scan | 1 | 4 |
| 43 | pytest_cummax_f32_16x32_dim1 | simt F1 | cummax | 1/1 | L fp32·512·C·-；S fp32·512·C·- | 无 | scan | 1 | 4 |
| 44 | pytest_atomic_max_i32_32x32_c2 | simd F1 | atomic_max | 1/0（+1 atomic） | L i32·512·C·-；atomic_max i32·512·C·D(T) | 无 | atomic | 2 | - |
| 45 | atomic_continuous_i32_p1_b256 | simd F1 | atomic_address | 1/0（src 2/0；+1 atomic） | L i32·256·C·D+o(T)；atomic_add i32·256·C·D(T) | 无 | atomic | 1 | - |
| 46 | atomic_continuous_i32_p56_b256 | simd F1 | atomic_address | 1/0（src 2/0；+1 atomic） | 同 #45 | 无 | atomic | 56 | - |
| 47 | atomic_discrete_i32_p1_b256 | simt F1 | atomic_address | 2/0（+1 atomic） | L i32·256·C·D+o(T) ×2；atomic_add i32·256·G·D(T) | 无 | atomic | 1 | 4 |
| 48 | atomic_discrete_i32_p56_b256 | simt F1 | atomic_address | 2/0（+1 atomic） | 同 #47 | 无 | atomic | 56 | 4 |
| 49 | rowred_r16_c128_k16 | simt F1 | rowwise_reduction | 1/2 | L fp32·2048·C·D+o(T)*；S fp32·16·S(2)·D(T)* ×2 | indep 静态 16 | 规约 | 56 | 4 |
| 50 | rowred_r64_c256_k22 | simd F1 | rowwise_reduction | 1/2 | L fp32·16384·C·D+o(T)*；S fp32·64·S(2)·D(T)* ×2 | indep 静态 22 | 规约 | 56 | - |
| 51 | softmax_power2 | simd F1 | softmax（bench） | 1/1 | L fp32·16384·O(150)·D+o(tail, cols 150/256)*；S fp32·16384·O(150)·D(same)* | indep 静态 22 | softmax | 56 | - |
| 52 | softmax_original | simd F1 | softmax（bench） | 1/1 | L fp32·12000·C·D+o(tail)*；S fp32·12000·C·D(tail)* | indep 静态 18 | softmax | 56 | - |
| 53 | fze_default | simt F2 | _FZE | 5/1（src 8/1） | L i64·1·X·-；i64·64·C·D+o(tail)；i64·64·C·D+o(data)；fp32·4096·G-row(64)·D(data)*；fp32·4096·R(64)·D(T)*；S fp32·4096·R(64)·D(data) | dep 静态 16 | dot | 624（24×26） | 4 |
| 54 | solve_tril_b1_t1024_h32_bt64 | mixed F4 | solve_tril 64x64 | 14/10（src 18/10） | L fp32·256·R(16)·BC(T) ×10；fp32·16·C·-* ×4；S fp32·256·R(16)·BC(T) ×10 | dep 动态 14 ×4 个循环 | 类 matmul | 512（16×32） | 4 |
| 55 | solve_tril_b1_t1024_h64_bt64 | mixed F4 | solve_tril 64x64 | 14/10（src 18/10） | 同 #54 | dep 动态 14 ×4 | 类 matmul | 1024（16×64） | 4 |
| 56 | solve_tril_b8_t1024_h32_bt64 | simt F2（原 mixed F4） | solve_tril 64x64 | 14/10（src 18/10） | 同 #54 | dep 动态 14 ×4 | 类 matmul | 4096（16×256） | 4 |
| 57 | solve_tril_b16_t1024_h64_bt64 | simt F2（原 mixed F4） | solve_tril 64x64 | 14/10（src 18/10） | 同 #54 | dep 动态 14 ×4 | 类 matmul | 16384（16×1024） | 4 |
| 58 | solve_tril_b1_t8192_h64_bt64 | simt F2（原 mixed F4） | solve_tril 64x64 | 14/10（src 18/10） | 同 #54 | dep 动态 14 ×4 | 类 matmul | 8192（128×64） | 4 |
| 59 | solve_tril_b8_t8192_h32_bt64 | simt F2（原 mixed F4） | solve_tril 64x64 | 14/10（src 18/10） | 同 #54 | dep 动态 14 ×4 | 类 matmul | 32768（128×256） | 4 |
| 60 | solve_tril_b16_t8192_h64_bt64 | simt F2（原 mixed F4） | solve_tril 64x64 | 14/10（src 18/10） | 同 #54 | dep 动态 14 ×4 | 类 matmul | 131072（128×1024） | 4 |
| 61 | solve_tril_b4_t131072_h32_bt64 | simt F2（原 mixed F4） | solve_tril 64x64 | 14/10（src 18/10） | 同 #54 | dep 动态 14 ×4 | 类 matmul | 262144（2048×128） | 4 |
| 62 | masked_reduction_r32_l150_v256_s150_k12 | simd F1 | masked_layout_reduction | 1/2 | L fp32·8192·O(150)·D+o(T, cols 150/256)*；S fp32·32·S(2)·D(T)* ×2 | indep 静态 12 | 规约 | 56 | - |
| 63 | masked_reduction_r64_l150_v256_s150_k22 | simd F1 | masked_layout_reduction | 1/2 | L fp32·16384·O(150)·D+o(T, cols 150/256)*；S fp32·64·S(2)·D(T)* ×2 | indep 静态 22 | 规约 | 56 | - |
| 64 | masked_softmax_r32_l150_v256_s150_k12 | simd F1 | masked_layout_softmax | 1/1 | L fp32·8192·O(150)·D+o(T, cols 150/256)*；S fp32·8192·O(150)·D(same)* | indep 静态 12 | softmax | 56 | - |
| 65 | masked_softmax_r80_l150_v150_s150_k18 | simd F1 | masked_layout_softmax | 1/1 | L fp32·12000·C·D+o(T)*；S fp32·12000·C·D(T)* | indep 静态 18 | softmax | 56 | - |
| 66 | pytest_fbgemm_rowwise_quant_t256_d1024_e8_v512 | simt F2（原 simt F4） | fbgemm_rowwise_quant | 6/2（src 7/2） | L i32·1·X·- ×3；fp16·1·X·-（间接）；fp16·1024·C·-* loop1；fp16·1024·C·-* loop2；S fp32·1·X·-；fp8·1024·C·-* loop2 | dep 静态 1 + 静态 1 | 规约 | 512 | 4 |
| 67 | pytest_sum_low_f32_64x8192 | simd F1 | sum_low | 3/1 | L fp32·2048·R(32)·-* ×3；S fp32·64·C·- | dep 动态 256 | 规约 | 1 | - |
| 68 | pytest_sum_high_f32_64x8192 | simd F1 | sum_high | 3/1 | L fp32·4096·R(64)·-* ×3；S fp32·64·C·-* 外层循环 | dep 静态 4 × 动态 1 | 规约 | 32 | - |
| 69 | histogram_i32_r8192_b256_uniform † | mixed F1 | histogram（bench） | 1/1 | L i32·256·C·-；S i32·256·C·- | 无 | 直方图 | 8192 | 4 |
| 70 | histogram_i32_r8192_b256_single † | mixed F1 | histogram（bench） | 1/1 | 同 #69 | 无 | 直方图 | 8192 | 4 |
| 71 | histogram_i32_r8192_b256_radix † | mixed F1 | histogram（bench） | 1/1 | 同 #69 | 无 | 直方图 | 8192 | 4 |
| 72 | pytest_discrete_mask_4way_f16_8x8 | simd F1（原 simt F1） | discrete_mask_4way | 1/1 | L fp16·64·C·S+o(p 16/64)；S fp16·64·C·S(p 16/64) | 无 | 逐元素 | 1 | - |
| 73 | pytest_reduce_sum_epilogue_f32_8x8x512 | simd F1 | reduce_sum_epilogue | 2/1 | L fp32·1024·C·D(T)*；fp32·2·C·D(T)*；S fp32·2·C·-* | indep 静态 4 | 规约 | 8 | - |
| 74 | pytest_max_dim0_f32_64x8 | simd F1 | max_dim0 | 1/1 | L fp32·2048·O(8)·S+o(p 512/2048)；S fp32·32·C·S(p 8/32) | 无 | 规约 | 1 | - |
| 75 | pytest_argmax_f32_37x125_dim1 | simt F1 | argmax | 1/1（src 1/2） | L fp32·4625·C·S(T)；S i32·37·C·- | 无 | 规约 | 1 | 4 |
| 76 | pytest_gather_after_reduce_f32_16x1024 | simd F1 | gather_after_reduce | 3/1 | L fp32·128·C·D+o(T)*；i64·1·X·-；fp32·1·X·-（间接）；S fp32·1·X·- | dep 动态 8 | 规约 | 16 | - |
| 77 | pytest_view_f32_2x256x16 | simd F1 | view_3d | 1/1 | L fp32·8192·C·-；S fp32·8192·C·- | 无 | copy | 1 | - |
| 78 | pytest_permute_reshape_fused_f32 | simd F1 | permute_reshape_fused | 3/1 | L fp32·512·C·-* ×2；fp32·512·R(8)·-*；S fp32·512·R(8)·-* | indep 静态 2×12×1 | 逐元素 | 32 | - |
| 79 | pytest_nearest_resize_i32_1x4x64x64 | simt F1 | nearest_resize | 1/1 | L i32·32·S(2)·-；S i32·32·C·S(T) | 无 | copy | 128（4×32×1） | 4 |
| 80 | pytest_sort_f32_256x16 | simd F1 | sort_2d | 1/1 | L fp32·4096·C·-；S fp32·4096·C·- | 无 | 排序 | 1 | - |
| 81 | pytest_topk_f32_16x64_k4 | simt F1 | topk | 1/1 | L fp32·1024·C·-；S fp32·64·C·- | 无 | topk | 1 | 8 |
| 82 | pytest_multi_input_scan_f32_2x5x10 | simt F1 | multi_input_scan | 2/2 | L fp32·16·C·D+o(p 10/16)；i32·16·C·D+o(p 10/16)；S fp32·16·C·D(p 10/16)；i32·16·C·D(p 10/16) | 无 | scan | 10 | 4 |
| 83 | pytest_cummin_f32_3x5x7_dim1 | simd F1 | cummin_3d | 1/1 | L fp32·105·C·-；S fp32·105·C·- | 无 | scan | 1 | - |
| 84 | pytest_histogram_i32_2048_bins2 † | mixed F1 | histogram（structural） | 1/1 | L i32·2048·C·-；S i32·2·C·- | 无 | 直方图 | 1 | 4 |
| 85 | pytest_scalar_reduce_store_f32_n16 | simd F1 | scalar_reduce_store | 1/1 | L fp32·4·C·D(T)；S fp32·1·X·- | 无 | 规约 | 4 | - |
| 86 | pytest_conditional_load_f32_n32 | simt F1 | conditional_load | 1/1 | L fp32·32·C·S+o(T)（按 program_id 的 if/else）；S fp32·32·C·- | 无 | copy | 1 | 4 |
| 87 | pytest_dot_bf16_16x32x16 | simd F1 | dot_bf16 | 2/1 | L bf16·512·C·- ×2；S fp32·256·C·- | 无 | dot | 1 | - |
| 88 | pytest_fused_softmax_f32_128x257 | simd F1 | fused_softmax | 1/1 | L fp32·512·C·D+o(p 257/512)*；S fp32·512·C·D(p 257/512)* | grid-stride 动态 4 | softmax | 32 | - |
| 89 | pytest_add_f32_2x4096x8 | simd F1 | binary_loop | 2/1 | L fp32·1024·C·D(T)* ×2；S fp32·1024·C·D(T)* | indep 静态 32 | 逐元素 | 2 | - |
| 90 | pytest_sqrt_f32_n781 | simd F1 | unary | 1/1 | L fp32·1024·C·S(p 781/1024)；S fp32·1024·C·S(p 781/1024) | 无 | 逐元素 | 1 | - |
| 91 | pytest_strided_scatter_f32_s16 | simt F1 | strided_scatter | 1/1 | L fp32·256·C·D(T)*；S fp32·256·S(16)·D(T)* | indep 静态 8 | copy | 2 | 4 |
| 92 | pytest_block_ptr_strided_f32_4x8_s32x4 | simt F1 | block_ptr_strided | 1/1 | L fp32·32·S(4)·-（block ptr，无 boundary_check）；S fp32·32·C·- | 无 | copy | 1 | 4 |
| 93 | pytest_cos_f32_n781 | simd F1 | unary | 1/1 | 同 #90 | 无 | 逐元素 | 1 | - |
| 94 | pytest_mul_f32_2x4096x8 | simd F1 | binary_loop | 2/1 | 同 #89 | indep 静态 32 | 逐元素 | 2 | - |
| 95 | pytest_associative_scan_max_f32_128x4x16_dim2 | simt F1 | scan3d | 1/1 | L fp32·8192·C·-；S fp32·8192·C·- | 无 | scan | 1 | 4 |
| 96 | pytest_div_f32_2x4096x8 | simd F1 | binary_loop | 2/1 | 同 #89 | indep 静态 32 | 逐元素 | 2 | - |
| 97 | pytest_f2i32_f32_n3 | simd F1 | f2i32 | 1/1 | L fp32·32·C·S(p 3/32)；S i32·32·C·S(p 3/32) | 无 | 逐元素（cast） | 1 | - |
| 98 | pytest_chunk_cumsum_f32_b4_t2048_h8_bt128 | simt F2 | chunk_cumsum | 1/1 | L fp32·128·S(8)·BC(T)；S fp32·128·S(8)·BC(T) | 无 | scan | 512（16×32） | 4 |
| 99 | pytest_maximum_f32_2x4096x8 | simd F1 | binary_loop | 2/1 | 同 #89 | indep 静态 32 | 逐元素 | 2 | - |
| 100 | pytest_strided_compaction_f32_s16 | simd F1 | strided_compaction | 1/1 | L fp32·256·S(16)·D(T)*；S fp32·256·C·D(T)* | indep 静态 8 | copy | 2 | - |

合计：274 个有效 load 点、175 个有效 store 点，另有 6 个 atomic 读改写点。
`num_warps` 在所有 driver 里都是 4，只有 #30（8）、#31（1）、#81（8）例外。

## 4. 统计

route（最终）：simd 56、simt 37、mixed 7。按 factor：simd F1 56，simt F1 27、F2 10，
mixed F1 5、F4 2。

**(a) 每个 case 的 `tl.load` 点数**

| 个数 | 有效 | 源码 |
|---|---|---|
| 0 | 0 | 0 |
| 1 | 46（46%） | 44（44%） |
| 2 | 30（30%） | 31（31%） |
| 3+ | 24（24%） | 25（25%） |

**(b) 每个 case 的 `tl.store` 点数**

| 个数 | 有效 | 源码 |
|---|---|---|
| 0 | 5（5%） | 5（5%） |
| 1 | 80（80%） | 79（79%） |
| 2 | 6（6%） | 7（7%） |
| 3+ | 9（9%） | 9（9%） |

5 个没有 store 的 case 是 atomic（#44–48）。

**(c) (n_load, n_store) 联合分布（有效点数）**

| (nL, nS) | case 数 | | (nL, nS) | case 数 |
|---|---|---|---|---|
| (1, 1) | 39 | | (2, 0) | 2 |
| (2, 1) | 27 | | (5, 1) | 2 |
| (3, 1) | 11 | | (2, 2) | 1 |
| (14, 10) | 8 | | (3, 3) | 1 |
| (1, 2) | 4 | | (4, 1) | 1 |
| (1, 0) | 3 | | (6, 2) | 1 |

按源码点数，(14, 10) 变成 (18, 10)，(1,2)、(2,0)、(4,1) 变成 5、4、2。

**(d) 每个点的 dtype**

| dtype | load（274） | load 去 solve_tril（162） | store（175） | store 去 solve_tril（95） |
|---|---|---|---|---|
| fp32 | 204（74%） | 92（57%） | 158（90%） | 78（82%） |
| fp16 | 29（11%） | 29（18%） | 5（3%） | 5（5%） |
| bf16 | 4（1%） | 4（2%） | 1（1%） | 1（1%） |
| fp8 | 0 | 0 | 1（1%） | 1（1%） |
| int32 | 22（8%） | 22（14%） | 10（6%） | 10（11%） |
| int64 | 15（5%） | 15（9%） | 0 | 0 |

没有 int8 和 fp64 的点。8 个 `solve_tril` case 贡献了 112 个 fp32 load 和
80 个 fp32 store，所以两种口径都列出。15 个 int64 load 全是索引张量。

**(e) 每个点的 mask 种类**

| 种类 | load（274） | store（175） | 全部（449） | 去 solve_tril（257） |
|---|---|---|---|---|
| 无 | 117（43%） | 48（27%） | 165（37%） | 133（52%） |
| 静态 | 10（4%） | 9（5%） | 19（4%） | 19（7%） |
| 动态 | 66（24%） | 37（21%） | 103（23%） | 103（40%） |
| boundary_check | 81（30%） | 81（46%） | 162（36%） | 2（1%） |

- **`other=`：** 157 个带 mask 的 load 里 36 个有，127 个带 mask 的 store 里 4 个有，分布在 27 个 case。
- **284 个带 mask 的点在运行时的真假：** 从不为假 242（85%），部分为假 33（12%），
  只有尾部为假 6（2%），依赖数据 3（1%）。
- **按 case：** 无 41，静态 11，动态 48。其中纯动态 35，动态与无 mask 混合 13，
  纯静态 8，静态与无 mask 混合 3。
- **静态 mask 的来源：** 11 个静态 case 全部用 `tl.constexpr` 边界
  （#35、39、40、72、74、75、79、86、90、93、97）。

**(f) 循环结构**

| 种类 | case 数 | 迭代次数 | case 编号 |
|---|---|---|---|
| 无 | 48（48%） | - | 17–25、27、28、31–33、35、38–48、69–72、74、75、77、79–87、90、92、93、95、97、98 |
| 带依赖 | 14（14%） | 静态 2、动态 11、混合 1 | 30、53、54–61、66、67、68、76 |
| grid-stride | 16（16%） | 全部动态 | 1–8、11–16、26、88 |
| 独立 | 22（22%） | 全部静态 | 9、10、29、34、36、37、49–52、62–65、73、78、89、91、94、96、99、100 |

- 所有 grid-stride 循环的迭代都独立，没有 case 把 grid-stride 循环和依赖循环混在一起。
- 依赖循环分三类：对 load 或 dot 结果的累加（#30、53、66、67、68）、标量 running max（#76）、
  逐行递推（#54–61）。

**(g) 计算类型**

| 计算 | case 数 |
|---|---|
| 逐元素 | 27 |
| 规约（含 argmax 和 #41 里长度为 1 的 `tl.reduce`） | 17 |
| 纯 copy | 13 |
| dot | 10 |
| 类 matmul（递推 + dot） | 8 |
| scan | 8 |
| 仅 atomic | 6 |
| softmax | 5 |
| 直方图 | 4 |
| 排序 | 1 |
| topk | 1 |

**(h) grid 规模**

| 分桶 | case 数 |
|---|---|
| 1 | 35（35%） |
| 2–55 | 20（20%） |
| 56–112 | 28（28%） |
| >112 | 17（17%） |

**(i) `num_warps`，非 simd route 的 case（44 个）**

| num_warps | case 数 |
|---|---|
| 4 | 42（95%） |
| 1 | 1（#31 layer_norm） |
| 8 | 1（#81 topk） |

## 5. 联合 pattern（n_load, n_store, 循环, 计算, mask）

最常见的前十种；第十名是 4 个 case，第十一名是 3 个，切分干净。
合计覆盖 50 个 case，其余 50 个分散在 33 种 pattern 上，其中 20 种只出现一次。

| 名次 | (nL, nS, 循环, 计算, mask) | case 数 | case 编号 |
|---|---|---|---|
| 1 | (14, 10, dep, 类 matmul, 动态) | 8 | 54–61 |
| 2 | (2, 1, indep, 逐元素, 动态) | 7 | 29、34、36、37、89、94、96、99 |
| 3 | (1, 1, none, 逐元素, 静态) | 5 | 35、72、90、93、97 |
| 4 | (2, 1, grid-stride, dot, 无) | 5 | 12–16 |
| 5 | (2, 1, none, copy, 无) | 5 | 21–25 |
| 6 | (1, 1, indep, softmax, 动态) | 4 | 64、65、88 及另一个 |
| 7 | (1, 1, none, 直方图, 无) | 4 | 69–71、84 |
| 8 | (1, 1, none, 规约, 静态) | 4 | 39、40、74、75 |
| 9 | (1, 1, none, scan, 无) | 4 | 42、43、83、95 |
| 10 | (1, 2, indep, 规约, 动态) | 4 | 49、50、62、63 |

第 2 行列了 8 个编号但计数是 7；分段打印的结果相差 1，没有定位到是哪一个，
该行的编号列表仅供参考。

## 6. 只看密集连续的点

60 个 case 的所有 `tl.load` / `tl.store` 都是密集的或标量：
1–6、9、12–16、27–38、41–48、52、65、66、69–73、75–77、80–90、93–97、99。
它们共有 158 个这样的点。#47、#48 也算，因为它们唯一的离散访问是 atomic 目标。

| 每点元素数 | 无 mask | 静态从不为假 | 静态部分 | 动态从不为假 | 动态尾部 | 动态部分 | 合计 |
|---|---|---|---|---|---|---|---|
| 1 | 11 | 0 | 0 | 0 | 0 | 0 | 11 |
| 2–64 | 11 | 1 | 4 | 2 | 0 | 4 | 22 |
| 65–512 | 33 | 0 | 0 | 13 | 0 | 2 | 48 |
| 513–4096 | 11 | 0 | 6 | 44 | 3 | 0 | 64 |
| >4096 | 4 | 1 | 0 | 2 | 2 | 4 | 13 |
| 合计 | 70 | 2 | 10 | 61 | 5 | 10 | 158 |

| dtype | 1 | 2–64 | 65–512 | 513–4096 | >4096 |
|---|---|---|---|---|---|
| fp32 | 6 | 9 | 15 | 60 | 9 |
| fp16 | 1 | 5 | 14 | 2 | 4 |
| bf16 | 0 | 3 | 2 | 0 | 0 |
| fp8 | 0 | 0 | 0 | 1 | 0 |
| int32 | 3 | 5 | 17 | 1 | 0 |
| int64 | 1 | 0 | 0 | 0 | 0 |

| route（42 个 simd，18 个 simt/mixed） | 角色 | 1 | 2–64 | 65–512 | 513–4096 | >4096 |
|---|---|---|---|---|---|---|
| simd | load | 2 | 8 | 16 | 37 | 6 |
| simd | store | 2 | 5 | 8 | 20 | 4 |
| simt + mixed | load | 4 | 3 | 16 | 5 | 2 |
| simt + mixed | store | 3 | 6 | 8 | 2 | 1 |

这 158 个点里 131 个（83%）无 mask 或从不被屏蔽。

全部 449 个点按访问类别：

| 类别 | load（274） | load 去 solve_tril（162） | store（175） | store 去 solve_tril（95） |
|---|---|---|---|---|
| C 密集 | 152（55%） | 120（74%） | 73（42%） | 73（77%） |
| R 行连续 | 89（32%） | 9（6%） | 83（47%） | 3（3%） |
| O 重叠 | 7（3%） | 7（4%） | 2（1%） | 2（2%） |
| G 间接 | 15（5%） | 15（9%） | 2（1%） | 2（2%） |
| S 跨步 | 4（1%） | 4（2%） | 10（6%） | 10（11%） |
| X 标量 | 7（3%） | 7（4%） | 5（3%） | 5（5%） |

## 7. 未解决的 case 与注意事项

- **未解决：无。** 100 个 case 都对应到了 kernel 源码。
- **FZE（#53）不在 recalib 仓库里。** `generalization_matrix.json` 写的是
  `fze/bench_fze_costmodel.py`，但 `D:/work_wj/contiguous-recalib/` 下没有 `fze/` 目录。
  是从 `D:/work_wj/cc-harness/costmodel_generalization/fze/` 读的。那个目录下的 13 个
  matrix driver 与 recalib harness 里的副本除换行符外完全相同，`_FZE` kernel 在
  哈希过的四个同级副本里完全一致；bench driver 只在计时代码上不同。
- **5 个 case 没有编译通过**（表的脚注：#33、#69–71、#84），它们的 route 是名义上的。
- **点数是 constexpr 裁剪之后的。** #4、#45、#46（条件 load）、#53、#54–61、#66
  （死分支）、#75（constexpr store 分支）的源码点数更高，上面两种都给了。
- **静态 / 动态 mask** 的判断标准是边界是否 `tl.constexpr`。"从不为假"是按每个 driver
  的启动参数手工推出来的，不是从编译后的 IR 得到的。
- **元素数**是每个点、每个程序、每次访问的。乘上循环列里的次数才是每个程序的总量。
- **mixed route**（#24、#54、#55、#69–71、#84）无法从源码拆成 simd 和 simt 两部分。
  auto 跑的是没有标注的 kernel；只有没用到的 `_mix` 变体把递推循环标成了 simt
  （`solve_tril.py:334`）。
- **次要的离群点：**
  - #66 是唯一用了 cache modifier 或 eviction policy 的 case（`.cg` store，三个带
    `eviction_policy` 的 load）。
  - #32 读并改写自己的输出；#38 读自己的输出缓冲。
  - #76 有一个间接的标量 load。
