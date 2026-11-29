# Triton kernel 连续访存 pattern 静态普查（AST 启发式）

- 根目录：`D:/work_wj/contiguous-recalib/documents/100case_harness`；py 文件 44 个；被 launch 的 jit kernel 96 个
- kind：contig1d=一维连续 run；contig2d_packed=二维紧排（静态可证）；rowcontig2d=二维块行内连续、行距运行时（紧排与否取决于张量）；strided2d=行内连续但行距≠行宽（行间有洞）；strided=最内维步长≠1；contig_loaded_base=连续 run 但地址依赖另一条 load；indirect=索引来自 load（gather/scatter）

## 去重

> 同一 kernel 体出现在多个文件时只计一次

| 取值 | 计数 |
|---|---:|
| unique kernels | 96 |
| duplicate copies removed | 3 |

## kernel：访存种类组合

| 取值 | 计数 |
|---|---:|
| contig1d | 49 |
| contig1d+indirect | 6 |
| rowcontig2d | 6 |
| contig1d+rowcontig2d | 4 |
| contig2d_packed | 4 |
| scalar | 4 |
| contig1d+scalar | 3 |
| strided | 3 |
| blockptr | 2 |
| contig1d+contig2d_packed | 2 |
| contig1d+rowcontig2d+contig_loaded_base | 2 |
| rowcontig2d+indirect | 2 |
| contig1d+contig2d_packed+contig_loaded_base | 1 |
| contig1d+indirect+scalar | 1 |
| contig1d+rowcontig2d+contig_loaded_base+indirect | 1 |
| contig1d+rowcontig2d+indirect | 1 |
| contig1d+strided | 1 |
| contig1d+strided2d | 1 |
| contig2d_packed+strided | 1 |
| contig2d_packed+strided2d | 1 |
| strided2d | 1 |

## kernel：是否含纯连续访存（contig1d/contig2d_packed）

| 取值 | 计数 |
|---|---:|
| yes | 78 |
| no | 18 |

## kernel：是否含'地址依赖 load 的连续段'

> 分页表/索引表→基址→连续段

| 取值 | 计数 |
|---|---:|
| no | 92 |
| yes | 4 |

## kernel：有未能内联的设备函数（计数可能偏少）

| 取值 | 计数 |
|---|---:|
| no | 96 |

## kernel：循环个数（≥5 记 5）

| 取值 | 计数 |
|---|---:|
| 0 | 55 |
| 1 | 36 |
| 2 | 4 |
| 3 | 1 |

## kernel：launch grid 形态

> 字面量 1 / 其它字面量 / 计算得出

| 取值 | 计数 |
|---|---:|
| computed | 48 |
| literal 1 | 43 |
| literal small | 5 |

## kernel：grid 表达式（前 25 种）

> lambda 原文，可看是按 B*S*H 还是按头/批 起 grid

| 取值 | 计数 |
|---|---:|
| (1,) | 41 |
| (grid,) | 37 |
| (args.grid,) | 3 |
| (rows,) | 2 |
| (1, 1) | 1 |
| (1, 1, 1) | 1 |
| (10,) | 1 |
| (16,) | 1 |
| (2, 2) | 1 |
| (32, 1, 1) | 1 |
| (32,) | 1 |
| (4, 32, 1) | 1 |
| (4,) | 1 |
| (8,) | 1 |
| (args.rows,) | 1 |
| (args.valid,) | 1 |
| (nt, batch * heads) | 1 |

## host 侧张量 dtype 出现次数（按文件）

> torch.<dtype> 文本计数

| 取值 | 计数 |
|---|---:|
| float32 | 137 |
| float16 | 40 |
| int32 | 38 |
| int64 | 21 |
| bfloat16 | 6 |
| int8 | 3 |
| float8_e4m3fn | 2 |
| bool | 1 |

## kernel 内 .to(tl.<dtype>) 目标类型计数

> load 后转成什么算

| 取值 | 计数 |
|---|---:|
| float32 | 34 |
| int32 | 18 |
| int64 | 4 |
| float16 | 1 |

## 直线部分（不在动态循环内）的连续 load/store 条数

> ≥4 记 4

| 取值 | 计数 |
|---|---:|
| L1_S1 | 20 |
| L0_S1 | 13 |
| L2_S1 | 12 |
| L1_S0 | 6 |
| L2_S0 | 3 |
| L3_S1 | 3 |
| L4_S1 | 2 |
| L1_S2 | 1 |
| L2_S2 | 1 |

## 循环：种类

| 取值 | 计数 |
|---|---:|
| gridstride | 27 |
| plain | 19 |
| static_range | 1 |

## 动态循环：携带依赖

> independent=无；acc_from_load=acc+=load 类（load 本身不依赖前次）；pointer_induction=地址用了循环携带的指针/偏移（每轮加常数，良性）；true_addr_dep=地址依赖携带的数据值

| 取值 | 计数 |
|---|---:|
| independent | 31 |
| acc_from_load | 14 |
| pointer_induction | 1 |

## 循环：tl.range 的 num_stages

| 取值 | 计数 |
|---|---:|

## 含连续访存的动态循环体：种类/依赖/每迭代连续 L,S 条数

> ≥4 记 4

| 取值 | 计数 |
|---|---:|
| gstride/independent/L1_S1 | 7 |
| gstride/independent/L2_S1 | 6 |
| plain/acc_from_load/L1_S0 | 6 |
| plain/independent/L1_S1 | 5 |
| gstride/acc_from_load/L1_S0 | 4 |
| gstride/independent/L0_S1 | 3 |
| gstride/acc_from_load/L3_S0 | 2 |
| gstride/independent/L2_S2 | 1 |
| gstride/independent/L3_S2 | 1 |
| gstride/independent/L4_S1 | 1 |
| gstride/pointer_induction/L0_S1 | 1 |
| plain/independent/L0_S1 | 1 |
| plain/independent/L1_S0 | 1 |
| plain/independent/L2_S0 | 1 |
| plain/independent/L2_S1 | 1 |

## 含连续访存的动态循环体：同体内还有哪些其它访存

| 取值 | 计数 |
|---|---:|
| pure_contig(+scalar) | 37 |
| indirect | 2 |
| other | 1 |
| strided2d | 1 |

## 含连续访存的动态循环体：体内是否含归约/dot/scan

> 含则 load+计算在同一 stage（基线循环域 gate 拒绝曲线计价）

| 取值 | 计数 |
|---|---:|
| pure_memory(+elementwise) | 32 |
| has_reduce_or_dot | 9 |

## 含连续访存的动态循环体：携带依赖标志

> acc=累加值来自 load；addr=地址用携带值

| 取值 | 计数 |
|---|---:|
| none | 28 |
| acc | 12 |
| addr | 1 |

## 访存条目：kind×方向

| 取值 | 计数 |
|---|---:|
| contig1d/L | 99 |
| contig1d/S | 66 |
| rowcontig2d/L | 18 |
| scalar/L | 11 |
| contig2d_packed/L | 10 |
| indirect/L | 10 |
| rowcontig2d/S | 10 |
| scalar/S | 9 |
| contig2d_packed/S | 6 |
| strided/L | 5 |
| strided/S | 4 |
| contig_loaded_base/L | 3 |
| strided2d/L | 3 |
| blockptr/L | 2 |
| blockptr/S | 2 |
| other/S | 2 |
| strided2d/S | 2 |
| contig_loaded_base/S | 1 |
| indirect/S | 1 |

## 访存条目：kind×上下文

| 取值 | 计数 |
|---|---:|
| contig1d/straight | 100 |
| contig1d/loop_gridstride | 49 |
| contig1d/loop | 16 |
| scalar/straight | 14 |
| contig2d_packed/straight | 13 |
| rowcontig2d/straight | 13 |
| rowcontig2d/loop_gridstride | 10 |
| indirect/straight | 9 |
| strided/straight | 9 |
| rowcontig2d/loop | 5 |
| blockptr/straight | 4 |
| contig_loaded_base/straight | 4 |
| scalar/loop | 4 |
| strided2d/straight | 3 |
| contig2d_packed/loop | 2 |
| indirect/loop_gridstride | 2 |
| other/loop | 2 |
| scalar/loop_gridstride | 2 |
| strided2d/loop | 2 |
| contig2d_packed/loop_gridstride | 1 |

## 连续类条目：方向×mask

> dynamic=启发式判定用到运行时参数

| 取值 | 计数 |
|---|---:|
| L/none | 68 |
| L/dynamic | 56 |
| S/none | 47 |
| S/dynamic | 30 |
| L/static | 9 |
| S/static | 8 |

## 连续类条目：方向×dtype（launch 站点推断）

| 取值 | 计数 |
|---|---:|
| L/float32 | 53 |
| S/float32 | 45 |
| L/unknown | 33 |
| L/float16 | 21 |
| S/unknown | 19 |
| L/int64 | 17 |
| S/int32 | 11 |
| L/int32 | 7 |
| S/int64 | 7 |
| L/bfloat16 | 2 |
| S/float16 | 2 |
| S/float8_e4m3fn | 1 |

## 连续类条目：方向×每条字节数

> 解析不出记 unknown

| 取值 | 计数 |
|---|---:|
| L/unknown | 89 |
| S/unknown | 57 |
| L/<=64 | 19 |
| S/<=64 | 10 |
| L/<=4096 | 5 |
| L/<=8192 | 5 |
| S/<=256 | 5 |
| L/<=16384 | 4 |
| L/<=2048 | 4 |
| S/<=2048 | 4 |
| L/<=1024 | 2 |
| L/<=128 | 2 |
| S/<=128 | 2 |
| S/<=4096 | 2 |
| S/<=512 | 2 |
| L/<=256 | 1 |
| L/<=32768 | 1 |
| L/<=512 | 1 |
| S/<=1024 | 1 |
| S/<=16384 | 1 |
| S/<=32768 | 1 |
