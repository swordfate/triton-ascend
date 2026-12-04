# Triton kernel 连续访存 pattern 静态普查（AST 启发式）

- 根目录：`D:/work_wj/Q4TritonKernel算子分析/Q4TritonKernel`；py 文件 112 个；被 launch 的 jit kernel 120 个
- kind：contig1d=一维连续 run；contig2d_packed=二维紧排（静态可证）；rowcontig2d=二维块行内连续、行距运行时（紧排与否取决于张量）；strided2d=行内连续但行距≠行宽（行间有洞）；strided=最内维步长≠1；contig_loaded_base=连续 run 但地址依赖另一条 load；indirect=索引来自 load（gather/scatter）

## 去重

> 同一 kernel 体出现在多个文件时只计一次

| 取值 | 计数 |
|---|---:|
| unique kernels | 120 |
| duplicate copies removed | 5 |

## kernel：访存种类组合

| 取值 | 计数 |
|---|---:|
| contig1d+scalar | 21 |
| contig1d | 9 |
| contig1d+rowcontig2d+indirect+scalar | 9 |
| contig1d+rowcontig2d | 8 |
| contig1d+rowcontig2d+contig_loaded_base | 8 |
| contig1d+rowcontig2d+contig_loaded_base+scalar | 8 |
| contig1d+rowcontig2d+scalar | 6 |
| contig1d+scalar+blockptr | 6 |
| contig1d+indirect+scalar | 5 |
| contig_loaded_base+indirect+scalar | 5 |
| indirect+scalar | 5 |
| contig1d+rowcontig2d+contig_loaded_base+indirect+scalar | 4 |
| scalar+blockptr | 4 |
| contig1d+contig_loaded_base+indirect+scalar | 3 |
| contig1d+rowcontig2d+strided2d+scalar | 3 |
| contig1d+contig_loaded_base+scalar | 2 |
| contig1d+rowcontig2d+scalar+blockptr | 2 |
| contig_loaded_base+scalar | 2 |
| rowcontig2d+contig_loaded_base+scalar | 2 |
| rowcontig2d+indirect+scalar | 2 |
| scalar | 2 |
| blockptr | 1 |
| contig1d+rowcontig2d+strided+indirect+scalar | 1 |
| contig1d+strided2d+scalar | 1 |
| rowcontig2d+scalar | 1 |

## kernel：是否含纯连续访存（contig1d/contig2d_packed）

| 取值 | 计数 |
|---|---:|
| yes | 96 |
| no | 24 |

## kernel：是否含'地址依赖 load 的连续段'

> 分页表/索引表→基址→连续段

| 取值 | 计数 |
|---|---:|
| no | 86 |
| yes | 34 |

## kernel：有未能内联的设备函数（计数可能偏少）

| 取值 | 计数 |
|---|---:|
| no | 114 |
| yes | 6 |

## kernel：循环个数（≥5 记 5）

| 取值 | 计数 |
|---|---:|
| 1 | 62 |
| 2 | 25 |
| 0 | 23 |
| 3 | 6 |
| 5 | 3 |
| 4 | 1 |

## kernel：launch grid 形态

> 字面量 1 / 其它字面量 / 计算得出

| 取值 | 计数 |
|---|---:|
| computed | 119 |
| multi-site | 1 |

## kernel：grid 表达式（前 25 种）

> lambda 原文，可看是按 B*S*H 还是按头/批 起 grid

| 取值 | 计数 |
|---|---:|
| grid | 47 |
| (batch_size, num_q_heads) | 7 |
| (programs,) | 4 |
| (NT, B * H) | 3 |
| grid_split | 3 |
| (NS,) | 2 |
| (T, triton.cdiv(H, block_h)) | 2 |
| (T,) | 2 |
| (batch_size * num_score_chunks, num_kv_heads) | 2 |
| (batch_size,) | 2 |
| (cores,) | 2 |
| (grid,) | 2 |
| (max_q, (cu_q.shape[0] - 1) * num_kv_heads) | 2 |
| (max_seqlen_k, (cu_seqlens.shape[0] - 1) * num_kv_heads) | 2 |
| (nt_len, bh_len) | 2 |
| (seq, n_head_blocks) | 2 |
| (seq, n_head_blocks, kv_splits) | 2 |
| (seq,) | 2 |
| (total_q,) | 2 |
| grid_attn | 2 |
| grid_fused | 2 |
| grid_reduce | 2 |
| grid_splitk | 2 |
| lambda meta: (triton.cdiv(D, meta['BD']), n_len) | 2 |
| merge_grid | 2 |

## host 侧张量 dtype 出现次数（按文件）

> torch.<dtype> 文本计数

| 取值 | 计数 |
|---|---:|
| float32 | 780 |
| bfloat16 | 508 |
| int32 | 405 |
| float16 | 191 |
| int64 | 122 |
| uint8 | 109 |
| bool | 101 |
| int8 | 58 |
| int16 | 53 |
| float8_e4m3fn | 27 |
| float64 | 1 |

## kernel 内 .to(tl.<dtype>) 目标类型计数

> load 后转成什么算

| 取值 | 计数 |
|---|---:|
| float32 | 410 |
| int64 | 257 |
| bfloat16 | 203 |
| int32 | 134 |
| uint8 | 29 |
| int8 | 3 |

## 直线部分（不在动态循环内）的连续 load/store 条数

> ≥4 记 4

| 取值 | 计数 |
|---|---:|
| L1_S1 | 18 |
| L2_S1 | 14 |
| L4_S4 | 14 |
| L1_S0 | 9 |
| L2_S0 | 8 |
| L2_S2 | 7 |
| L4_S2 | 4 |
| L0_S1 | 3 |
| L0_S4 | 3 |
| L2_S4 | 3 |
| L3_S2 | 3 |
| L1_S3 | 2 |
| L2_S3 | 2 |
| L3_S3 | 2 |
| L1_S4 | 1 |
| L3_S1 | 1 |

## 循环：种类

| 取值 | 计数 |
|---|---:|
| plain | 81 |
| gridstride | 58 |
| static_range | 14 |

## 动态循环：携带依赖

> independent=无；acc_from_load=acc+=load 类（load 本身不依赖前次）；pointer_induction=地址用了循环携带的指针/偏移（每轮加常数，良性）；true_addr_dep=地址依赖携带的数据值

| 取值 | 计数 |
|---|---:|
| acc_from_load | 99 |
| independent | 37 |
| true_addr_dep | 2 |
| pointer_induction | 1 |

## 循环：tl.range 的 num_stages

| 取值 | 计数 |
|---|---:|
| 3 | 11 |
| 1 | 2 |

## 含连续访存的动态循环体：种类/依赖/每迭代连续 L,S 条数

> ≥4 记 4

| 取值 | 计数 |
|---|---:|
| gstride/acc_from_load/L2_S0 | 14 |
| plain/acc_from_load/L4_S0 | 14 |
| gstride/acc_from_load/L1_S0 | 9 |
| plain/acc_from_load/L3_S0 | 6 |
| plain/acc_from_load/L1_S0 | 5 |
| plain/acc_from_load/L2_S0 | 5 |
| plain/independent/L1_S1 | 4 |
| plain/independent/L0_S1 | 3 |
| plain/independent/L1_S0 | 3 |
| gstride/acc_from_load/L4_S0 | 2 |
| gstride/independent/L0_S1 | 2 |
| gstride/independent/L2_S0 | 2 |
| gstride/independent/L4_S2 | 2 |
| plain/acc_from_load/L0_S4 | 2 |
| plain/acc_from_load/L4_S2 | 2 |
| gstride/acc_from_load/L3_S0 | 1 |
| gstride/acc_from_load/L4_S4 | 1 |
| gstride/independent/L0_S2 | 1 |
| gstride/independent/L2_S1 | 1 |
| gstride/independent/L2_S2 | 1 |
| gstride/independent/L3_S4 | 1 |
| gstride/independent/L4_S1 | 1 |
| gstride/pointer_induction/L3_S2 | 1 |
| plain/acc_from_load/L3_S2 | 1 |
| plain/acc_from_load/L4_S1 | 1 |

## 含连续访存的动态循环体：同体内还有哪些其它访存

| 取值 | 计数 |
|---|---:|
| pure_contig(+scalar) | 57 |
| indirect | 23 |
| blockptr | 6 |
| strided2d | 3 |
| indirect+other | 1 |

## 含连续访存的动态循环体：体内是否含归约/dot/scan

> 含则 load+计算在同一 stage（基线循环域 gate 拒绝曲线计价）

| 取值 | 计数 |
|---|---:|
| has_reduce_or_dot | 73 |
| pure_memory(+elementwise) | 17 |

## 含连续访存的动态循环体：携带依赖标志

> acc=累加值来自 load；addr=地址用携带值

| 取值 | 计数 |
|---|---:|
| acc | 59 |
| none | 24 |
| accaddr | 6 |
| addr | 1 |

## 访存条目：kind×方向

| 取值 | 计数 |
|---|---:|
| scalar/L | 286 |
| contig1d/L | 208 |
| indirect/L | 208 |
| rowcontig2d/L | 179 |
| rowcontig2d/S | 151 |
| contig_loaded_base/L | 103 |
| contig1d/S | 94 |
| blockptr/L | 41 |
| scalar/S | 35 |
| blockptr/S | 33 |
| strided2d/L | 31 |
| contig_loaded_base/S | 15 |
| indirect/S | 14 |
| other/L | 12 |
| strided/L | 1 |
| strided2d/S | 1 |

## 访存条目：kind×上下文

| 取值 | 计数 |
|---|---:|
| rowcontig2d/straight | 266 |
| scalar/straight | 198 |
| contig1d/straight | 149 |
| indirect/loop_gridstride | 147 |
| contig1d/loop | 100 |
| scalar/loop | 68 |
| contig_loaded_base/loop | 56 |
| indirect/loop | 52 |
| contig_loaded_base/loop_gridstride | 48 |
| blockptr/loop | 45 |
| contig1d/loop_gridstride | 45 |
| scalar/loop_gridstride | 45 |
| rowcontig2d/loop | 35 |
| blockptr/straight | 29 |
| strided2d/loop | 22 |
| indirect/straight | 21 |
| rowcontig2d/loop_gridstride | 20 |
| contig_loaded_base/straight | 14 |
| scalar/loop_static_range | 10 |
| other/loop_gridstride | 9 |
| rowcontig2d/loop_static_range | 9 |
| contig1d/loop_static_range | 8 |
| strided2d/loop_gridstride | 8 |
| indirect/loop_static_range | 2 |
| other/straight | 2 |

## 连续类条目：方向×mask

> dynamic=启发式判定用到运行时参数

| 取值 | 计数 |
|---|---:|
| L/static | 360 |
| S/static | 135 |
| L/dynamic | 112 |
| S/dynamic | 99 |
| L/none | 49 |
| S/none | 27 |

## 连续类条目：方向×dtype（launch 站点推断）

| 取值 | 计数 |
|---|---:|
| L/unknown | 505 |
| S/unknown | 178 |
| S/float32 | 38 |
| S/bfloat16 | 27 |
| S/int32 | 18 |
| L/float32 | 11 |
| L/int32 | 4 |
| L/bfloat16 | 1 |

## 连续类条目：方向×每条字节数

> 解析不出记 unknown

| 取值 | 计数 |
|---|---:|
| L/unknown | 521 |
| S/unknown | 256 |
| S/<=2048 | 2 |
| S/<=256 | 2 |
| S/<=1024 | 1 |
