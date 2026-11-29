> **更正（2026-11-27，上机后）**：本文件里凡是写 `t0 = clk() + anchor(x)` 的地方，现在的脚本都是
> `t0 = clk()`。anchor 对整个张量求最大值，编译出来是**先读钟、后归约**，归约落在计时窗口里
> （只有 x 是 fp32/fp16/bf16 时才留下，整数和 bool 会被常量折叠掉）。操作数在第一个 barrier
> 之前算好就够了，anchor 已从共享模块和所有 kernel 里删除。详见 `../README.md`"踩过的坑"第 2 条。
> 第 1 轮（chain_20261127_1016）的 store 曲线带 anchor，数据作废；load 曲线不受影响。第 4 轮（chain_20261127_1250，4 遍）起是有效数据。

# S5 设计说明：grid 1 对 grid 56

> **编译检查（2026-11-27，37 卡，`--dry-run`，只编译不启动）**：完整取值 36 个变体全部编过，0 失败。
> **溢出策略（2026-11-27 决定）**：寄存器溢出到私栈（stack_bytes > 0）但能跑的点保留并参与结论，只在表里标出；编不过或运行出错的点跳过。脚本已按此改好；下文若有"溢出行排除 / SPILL 不参与"的说法，以本行为准。
> **没有在任何 NPU 上启动过。** 下面的状态段是编写当时的记录，其中"没有编译过"一条已由本行更新。


> 脚本：`s05_grid.py`。
> 状态：只做过本地语法检查，以及用"假的 torch / triton"把脚本的控制流从头到尾跑过一遍。
> **没有编译过，没有上过机。**

## 1 问题

56 个物理程序同时搬运时会争抢 L2 / HBM 带宽（FINDINGS §2.3 的 P8）。costmodel 现在只标
grid = 1 与 grid = 56 两档，更大的 grid 按波数乘上去。这里量出"同一个程序在 56 并发时比独占时慢多少"，
并用 `--grids` 给出 1 → 56 之间的过渡形状，决定 grid 这一维是否要保留、怎么取档。

## 2 变体表

每条曲线是一个 (mode, num_warps, op, bytes)，曲线内每个 grid 一个变体。

| 变体 | 与对照的唯一差别 | 说明 |
|---|---|---|
| `simd/<op>/<bytes>B/g<grid>` | 同时在跑的物理程序数（grid） | 对照是同一曲线的 g=1；MTE 搬运，num_warps 不参与 |
| `simt/W<num_warps>/<op>/<bytes>B/g<grid>` | 同时在跑的物理程序数（grid） | 对照是同一曲线的 g=1；逐线程访存，num_warps ∈ {4, 16} |

- load 变体（与"单条访问"的 load 骨架相同，只换了名字）：
  `offs = pid × BLOCK + arange`；`debug_barrier`；`t0 = clk()`；`x = tl.load(X + offs)`；
  `debug_barrier`；`t1 = clk()`；之后是 sink store `OUT + offs ← x` 和两个 TIME 槽。
- store 变体：`v = (offs + 1).to(fp32)`（要写的值，由运行时的 pid 算出来，在窗口前算好）；
  `debug_barrier`；`t0 = clk() + anchor(v)`（钉住）；`tl.store(D + offs, v)`；`debug_barrier`；
  `t1 = clk()`；两个 TIME 槽。所有 store 变体（两种模式、所有 grid、所有字节量）都这样写。
- load 变体和 store 变体互不比较，各自是一条曲线。
- simt 与 simd 之间也不比较；同一个字节量下 simt 的两种 num_warps 是两条曲线。

## 3 固定量清单

- **kernel**：`s05_load`、`s05_store` 各一份源码，所有 grid 共用。
- **dtype** fp32；每个程序的字节数在一条曲线内固定；无 mask。
- **数据驻留**：默认 cold（`--residency` 可改），每次 launch 换一段。
- **缓冲**：load 变体每次 launch 取 X、OUT 两段各 grid × bytes；store 变体取 D 一段。
- **启动参数**：simd 是 `{"compile_mode": "simd"}`，与 grid 无关；simt 是
  `H.launch_kwargs("simt", grid, num_warps)`，只有 grid 提示随变体变。
- **launch 次数**：每个变体每遍 `--warmup`（默认 2）+ `--n-launch`（默认 10）次；遍数 `--passes`（默认 2）。
- **标频**（simt）：每一遍开始时给每个 grid 各标一次 load、一次 store，num_warps = 4；
  该 grid 的 load 变体和 store 变体都用**该 grid 的 load rate** 换算（README 的约定）。
- **测量顺序**：同一条曲线的各个 grid 相邻测量，内层循环是 grid。

## 4 取值网格

| | simd 字节量 | simt (num_warps, 字节量) | grid | 编译次数 |
|---|---|---|---|---|
| 默认（2026-11-27 起） | 1024, 4096, 16384, 65536, 131072 | (4, 1024), (4, 4096), (16, 4096), (16, 16384) | 1, 2, 4, 8, 16, 28, 56 | 80 |
| `--quick` | 4096 | (4, 4096), (16, 4096) | 同 `--grids`（默认 7 档） | 44 |
| `--grids 1 56` | 同默认 | 同默认 | 两档 | 30 |

- 编译次数的算法：simd 每个 (op, 字节量) 编一次、各 grid 共用；simt 每个 (num_warps, op, 字节量, grid)
  编一次；标频 kernel 每个 (op, grid) 编一次。
- costmodel 只用 1 和 56 两档（大于 56 按波数乘）；默认把 2~28 也测出来，是为了看
  100-case 里落在 2~55 的那 20% case 该怎么在两档之间取值。默认 80 次编译超出了一般实验的量
  （约 7~40 分钟），需要时用 `--op load`、`--op store` 或 `--mode` 分开跑。
- simt 的每线程元素数：W = 4 时 1024 B → I = 2，4096 B → I = 8；W = 16 时 4096 B → I = 2，16384 B → I = 8。
- `--grids` 只接受 1~56：本实验只看一波以内。simt 下更大的 grid 会被启动器截到 56 个物理程序、
  靠 AutoBlockify 的循环跑完，那是多波的问题。列表里没有 1 时会自动补上（比值基准）。

## 5 预测

- simd、大 tile：56 并发时每程序明显变慢，字节量越大越明显（131072 B 最显著）。
- simd、小 tile（1024 B）：变化不大。
- simt、4 warp：几乎不变（FINDINGS §3 的初步观测里 load 64KB 只慢约 3%）。
- simt、16 warp：可能略有变慢，没有把握。
- 过渡形状：simd 大 tile 随 grid 单调上升；simt 基本平。

## 6 判据

数据来自 `results/s05_<时间>.jsonl`。用到的行字段：`status`、`pass_idx`、`mode`、`num_warps`
（simd 行记 0）、`op`、`bytes`、`grid`、`ppmax_ns`、`pmed_ns`、`ppmax_ticks`、`rate_med`、`stack_bytes`。

1. **取哪些行**：`status == "ok"` 且 `pass_idx == _header.passes − 1`（最后一遍，没有编译间隔）。
2. **比值**：对每条曲线 (mode, num_warps, op, bytes)，
   ratio_g = `ppmax_ns`(grid = g) / `ppmax_ns`(grid = 1)。
3. **判定**（每条曲线）：设 g* 是这条曲线测到的最大 grid。
   |ratio_{g*} − 1| > 5% → **grid 这一维要保留**；≤ 5% → 56 并发对这类配置没有可见影响。
4. **过渡**：ratio_g − 1 > 5% 的最小 g，即"从几并发开始变慢超过 5%"。
5. **阈值**：5%（任务书给定）。FINDINGS §6 的通用口径是"噪声地板的 2 倍与 5% 取大"，
   s00 的噪声地板超过 2.5% 时要调大。
6. **辅助列**（不进判定）：
   - `pmed_ratio` = `pmed_ns`(g) / `pmed_ns`(1)：各程序中位数的比值。ppmax 是"程序间取最大"，
     程序数从 1 变成 56 时最大值本身就会被程序间的离散抬高；pmed_ratio 明显小于 ns_ratio，
     说明抬高主要来自离散而不是真的变慢。
   - `ticks_ratio`：ticks 的比值。simt 下 ns 比值里混着两个 grid 各自标频时的频率状态，
     ticks 比值和 ns 比值给出的判定不一致时，要看 `rate_med` 那一列。
7. **溢出**：`stack_bytes > 0` 的行标 SPILL，测到的不是纯访存代价，不进结论。
   simd 行没有私栈报告，不适用。
8. 其它辅助输出：最后一遍相对第 0 遍的 ppmax ticks 偏离、各 grid 两遍之间 load 标频的漂移。

## 7 没能控制住的混杂因素

- **ppmax 是极值统计量。** grid = 1 时它只是那一个程序的值；grid = 56 时它是 56 个程序里最慢的。
   即使没有任何争用，后者也会比前者大。方法文档 §2.5 的实测里 store 32B 的 ppmax 从 122 ns（g1）变成
   201 ns（g56），中位数只从 122 变到 118。判据按任务书用 ppmax，但读数时要连同 pmed_ratio 一起看。
- **simd 没有标频可归一。** simd 的窗口用的是 SYS_CNT 挂钟（1 tick = 1 ns），核频状态直接进读数。
   两个 grid 在同一遍里相邻测量，漂移应当很小，但没有验证。
- **simt 的 rate 是在 num_warps = 4 下标的**，也用来换算 num_warps = 16 的行。rate 是核钟走速，
   理应与 kernel 无关。
- **AutoBlockify V1 在 simt 下总是开着**（显式 simt_only 关不掉）。grid ≤ 56 时循环只有一个迭代，
   所有 grid 都是同一种状态，曲线内部一致；但它和"没有 V1"的 kernel 是否一样，没有对照。
- **同时搬运的数据量随 grid 增长**（grid × bytes）。这正是要研究的效应，但也意味着 L2 里的
   总驻留和 HBM 的总压力是 grid 的函数，二者分不开。
- **simd 的二进制在一条曲线内共用**，所以第 0 遍里 g = 1 是在编译间隔之后测的、g = 56 不是。
   结论只用最后一遍，不受影响。
- **g = 1 的程序落在哪个核上**没有控制；不同核之间有固定的快慢差。
- **store 的窗口是"发射窗口"**，`debug_barrier` 不等 GM 写回；并发下写通道的争用有多少落进窗口、
   多少落在窗口之后，这个实验区分不了。

## 8 上机前要确认的风险

- **simd 131072 B 的 tile 可能编不过或放不下 UB**（256 KB 的 UB 里 load 进来再存出去）。
   编不过或启动失败会记成 error 行，不影响其它曲线。
- **`anchor(v)` 的钉住效果没有在机上验证过**：读钟是否真的排在 v 的计算之后，要用 `--dump-ir` 看 IR。
   所有 store 变体的写法相同，即使钉不住，曲线内部也是同一种偏差。
- **`H.calibrate_rate` 依赖 profiler 的 `kernel_details.csv`**，解析没在机上看过。标频失败时
   该 grid 的 simt 变体记成 error 行，其它 grid 照常。
- **阈值 5% 没有用噪声地板校准**，要等 s00 的结果；小 tile 的窗口只有一两百 ns，噪声占比更大。
- **编译量**：默认 7 档 grid 是 80 次（约 7~40 分钟）；第一次上机可先 `--quick`，再跑默认。
  只关心 costmodel 用的两档时用 `--grids 1 56`（30 次）。
- 脚本本身只做过语法检查和假环境下的控制流自检，运行时的显存、标频、耗时都没有在机上看过。
