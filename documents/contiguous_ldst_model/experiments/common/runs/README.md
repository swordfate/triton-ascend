# 诊断脚本的结果：2026-11-27 上机过程中用来定位问题的对照实验

`common/diag_*.py` 不属于 S0~S9 任何一个实验，它们是在数据里发现反常之后，为了回答一个具体问题临时写的上机对照。
这里的每个目录对应一次运行：`run.log` 是完整输出，`results/` 是原始结果，`cells.md` / `cells.csv` 是逐格子的表，
`meta.json` 记着时间、卡、命令。它们各自的结论已经写进 `../../../FINDINGS.md` §11.1（测量问题）和 §11.4（新现象），
这个文件是那些结论的证据索引。

| 目录 | 时间（11-27） | 卡 | 脚本 | 回答的问题 | 结论 |
|---|---|---|---|---|---|
| [`diag_launch_20261127_card1/`](diag_launch_20261127_card1/) | 10:44 | 1 | `diag_launch.py` | 多程序 launch 后 TIME 槽是不是都被写了？CLOCK64 的读数长什么样？ | 都被写了。读数的高位因核而异，有的核符号位是 1，读成 int64 是负数（例如同一个 kernel 里 `9092762009522119077` 和 `-4647925916509214927` 并存，各自的差值正常）。当时共享模块用 `min(t) < 0` 判断"没写"，所以 grid=1 时调度到"负数核"上的变体被误判，grid > 1 时必然误判 |
| [`diag_store_codegen_20261127_1055/`](diag_store_codegen_20261127_1055/) | 10:55 | 1 | 一次性的只编译脚本（已删除） | simd 的 store 为什么强烈依赖 dtype？ | `ir/*.ttadapter` 是证据：fp32 / fp16 / bf16 的 store kernel 里，读钟之后先对整个 `v` 做归约（`anchor(v)`），再 store；int8 / int64 的 kernel 里归约被常量折叠掉，窗口里只有读钟和 store。所以浮点 dtype 的 store 多量了一个归约 |
| [`diag_skeleton_ab_20261127_1107/`](diag_skeleton_ab_20261127_1107/) | 11:07 | 2 | `diag_skeleton_ab.py` | 旧 store 骨架（带 anchor）对新骨架差多少 | simd store 每程序 1KB / 16KB / 64KB：旧 326.5 / 698.5 / 2184.5 ns，新 207.0 / 238.5 / 472.5 ns。新骨架和整数 dtype 的 store 是同一条线 |
| [`diag_addr_offset_20261127_1111/`](diag_addr_offset_20261127_1111/) | 11:11 | 2 | `diag_addr_offset.py` | 窗口随起始地址怎么变 | 4KB store 由起始地址模 1KB 决定：128~512 → 约 200 ns，640~896 → 约 118 ns；load 的时间有 4KB 周期的结构（按模 4096 分组的组间方差占比 0.56~0.59）；粗扫（步长 32KB）冷读在 251~3111 ns 之间起伏，4KB store 稳定在 216~228。数据在各偏移的中位数里（`results/*.jsonl` 的 `median_by_offset`、`eta_sq`），脚本打印的表在 `run.log` |
| [`diag_addr_map_20261127_card1/`](diag_addr_map_20261127_card1/) | 11:24 | 1 | `diag_addr_map.py` | 冷访问的时间有多少取决于数据在内存里的位置 | **作废**：卡 1 处于深闲低频态（核钟 100 MHz），所有读数放大约 10 倍，方差分解没有意义。要在正常频态的卡上重做 |
| [`diag_rate_20261127_card1/`](diag_rate_20261127_card1/) | 11:25 | 1 | `diag_rate.py` | 卡 1 当时的核钟是多少 | 标频 100 tick/µs（深闲态，生产状态约 1650）；同一时刻 simd 的 256B load 量到 3.4 微秒（正常约 350 ns）。核频在标频会话中间变化时，窗口 / profiler 掉到 0.58~0.60，差分出的 rate 不可信 |
| [`diag_window_order_20261127_card1/`](diag_window_order_20261127_card1/) | 11:56 | 1 | `diag_window_order.py` | TTIR 里 load / store 相对读钟的顺序对不对 | `ret.asm` 里只有 TTIR 一层文本，看不到后端的排序。TTIR 的顺序是对的（读钟在前）；要看后端得用 `--save-temps` |
| [`diag_load_order_20261127_1159/`](diag_load_order_20261127_1159/) | 11:59 | 2 | `diag_load_order.py`（第一版） | 窗口里的 load 会不会被提前到读钟之前 | **作废**：给地址加的依赖项破坏了 16 元素的整除性，load 退化成窄指令，"加依赖后变慢"是错误的原因 |
| [`diag_save_temps_20261127_1225/`](diag_save_temps_20261127_1225/) | 12:25 | 1 | `diag_save_temps.py` | 用 `--save-temps` 导出最后一层 IR，看读钟到底排在哪 | `temps/simt__L1S1/temps/module.hivm.opt.mlir` 是证据：`sync_threads → load → fadd → store → clock64 → sync_threads`，第一次读钟被排到了 load 和 store 之后；`L1S0`（只有 load）里读钟在原位 |
| [`diag_load_order_20261127_1216/`](diag_load_order_20261127_1216/) | 12:16 | 2 | `diag_load_order.py`（更正版，保持整除性，加热数据对照） | t0 被下沉的上机证据；两种办法（地址依赖 t0、读完立刻存）是否一致 | 见下面的表 |
| [`diag_load_order_20261127_1232/`](diag_load_order_20261127_1232/) | 12:32 | 2 | `diag_load_order.py` | "读完 t0 立刻存"这个修法的上机对照和代价 | 见下面的表 |
| [`diag_load_order_20261127_1237_simd/`](diag_load_order_20261127_1237_simd/) | 12:37 | 2 | `diag_load_order.py`（`--modes simd`） | simd 下有没有同样的问题 | 没有：加依赖与不加一致（只有 store 的窗口 216 对 211、223 对 225 ns） |
| [`diag_dtype_codegen_20261127_1337/`](diag_dtype_codegen_20261127_1337/) | 13:37 | 1 | `diag_dtype_codegen.py` | simt 下各 dtype 的 load / store 最终是什么指令 | 每个线程 4 条 8 字节的向量 load（int8 `4 × v8.i8`，fp16 / bf16 `4 × v4.b16`，fp32 `4 × v2.f32`，int64 `4 × v1.i64`）；`temps/load__fp16` 与 `temps/load__bf16` 的最后一层 IR 逐行只差元素类型 |

| [`diag_store_r_20261128_0058/`](diag_store_r_20261128_0058/) | 11-28 00:53 | 1 | `diag_store_r.py` | store 是否也满足 R = num_warps × factor 可合并 | R≥8 三种拆法一致（1.2%/4.3%/10.0%）→ store 可写成 f(字节数, R)；R4 组每逻辑程序字节数不同（128/256/512B），微小 store 窗口直接随字节数和 W 变，不适用 |
| [`diag_loop_size_20261128_0106/`](diag_loop_size_20261128_0106/) | 11-28 01:06 | 1 | `diag_loop_size.py` | E-A：循环稳态每轮代价 b 随每轮字节量（512B~16KB，xor 与 load→store 两种循环体） | simd xor：67.7/77.3/89.6/153.8 ns；simt W4 xor：129.7/148.3/215.2/403.0——b 随每轮字节量增长且次线性（流水+带宽） |
| [`diag_loop_depth_20261128_0110/`](diag_loop_depth_20261128_0110/) | 11-28 01:10 | 1 | `diag_loop_depth.py` | E-B：流水深度（每轮 L=1/2/4 条独立 4KB load）+ pointer-chase 串行下界 | L1→L2 +42%、L1→L4 +76~82%（次线性，4 条流时到达每程序流水的带宽上限）；chase 串行链 6959.5 ns/步 |
| [`diag_loop_compute_20261128_0112/`](diag_loop_compute_20261128_0112/) | 11-28 01:12 | 1 | `diag_loop_compute.py` | E-C：循环体 load→C 步计算→store（C=0/4/16），S8 规则带 store 的验证 | simd：b(C16)=539.6 ≈ 每轮计算代价 542（取大确认）；simt：ΔC4=+2（计算完全藏进 load 流水）、ΔC16=+105（部分重叠，S8 单独测为 238） |

另有一个诊断放在它所服务的实验目录下：`../../s03_simt_dtype/runs/diag_dtype_pool_20261127_1411/`
（`diag_dtype_pool.py`，14:11，卡 2）——fp16 与 bf16 读同一段内存的对照，结论是两者的差别来自 dtype 而不是地址。

## diag_load_order_20261127_1216：t0 下沉的证据

simt、grid=1、每条 1KB / 4KB、冷数据，ns。"加依赖" = 让访存的地址依赖 t0 本身，它就不可能早于读钟发出。

| kernel（每条 1KB / 4KB） | 原写法 | 加依赖 | 热数据：原写法 / 加依赖 |
|---|---|---|---|
| 只有一条 load | 490.1 / 606.9 | 499.3 / 634.8 | 217.2 / 227.0；339.1 / 368.0 |
| 1 条 load | 469.5 / 599.6 | 497.1 / 631.5 | 209.9 / 233.1；344.5 / 373.4 |
| 2 条 load | 500.5 / 702.3 | 516.0 / 726.9 | 224.5 / 245.2；431.0 / 459.8 |
| 1 条 load + 1 条 store | **426.2 / 559.4** | **736.3 / 1453.5** | 188.0 / **356.6**；281.5 / **698.1** |
| 2 条 load + 1 条 store | **276.0 / 542.9** | **766.7 / 1566.9** | 157.6 / **379.1**；281.5 / **784.5** |

只有 load 的 kernel：加不加依赖一样。load 之后有 store 的 kernel：原写法比单条 load 还短，加依赖后变长，
热数据下也一样——说明原写法量到的只是 store 那一段，load 根本不在窗口里。

## diag_load_order_20261127_1232：修法的对照

simt、冷数据，ns。

| 每条 1KB / 4KB | 原写法 | 地址依赖 t0 | 读完 t0 立刻存 | 两种办法叠加 |
|---|---|---|---|---|
| 1 条 load + 1 条 store | 433.0 / 602.1 | 717.6 / 1451.5 | 702.8 / 1419.0 | 737.2 / 1445.5 |
| 2 条 load + 1 条 store | 282.1 / 523.5 | 768.7 / 1585.4 | 716.4 / 1499.0 | 760.5 / 1570.6 |
| 只有 1 条 store | 270.0 / 633.4 | 269.1 / 678.8 | 300.3 / 681.5 | 319.3 / 683.3 |
| 只有 1 条 load | 484.7 / 608.4 | 488.7 / 638.8 | 480.8 / 609.6 | — |

"读完立刻存"与"地址依赖"给出的结果一致（相差不到 7%）；只有 load 的窗口不受影响；
只有 store 的窗口多 30~50 ns（窗口里多了一条 8 字节的 store）。

## 这些诊断是在哪一版共享模块上跑的

都在当时正在排查的那一版上，和当前的共享模块不完全一样（当时的 TIME 还是每程序 2 个槽、读钟的位置各异）。
`meta.json` 里的 `harness` 是当时测量骨架的代号，含义见各实验 `runs/README.md` 里的表。要重跑某个诊断，
用当前的共享模块即可，结论性的对照（1216、1232）对槽的布局不敏感，因为都在 grid=1 下。

```bash
python common/diag_load_order.py --modes simt --out-dir <输出目录>
python common/diag_addr_offset.py --out-dir <输出目录>
```

重新看某一次的结果：

```bash
python common/summarize_run.py common/runs/diag_load_order_20261127_1216 --cells
```
