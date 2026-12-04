> **更正（2026-11-27，上机后）**：本文件里凡是写 `t0 = clk() + anchor(x)` 的地方，现在的脚本都是
> `t0 = clk()`。anchor 对整个张量求最大值，编译出来是**先读钟、后归约**，归约落在计时窗口里
> （只有 x 是 fp32/fp16/bf16 时才留下，整数和 bool 会被常量折叠掉）。操作数在第一个 barrier
> 之前算好就够了，anchor 已从共享模块和所有 kernel 里删除。详见 `../README.md`"踩过的坑"第 2 条。
> 第 1 轮（chain_20261127_1016）里 fp32/fp16/bf16 的 store 数据因此作废；load 数据不受影响。第 4 轮（chain_20261127_1250，4 遍）起是有效数据。

# S3 设计说明：simt 下 dtype 怎么起作用

> **编译检查（2026-11-27，37 卡，`--dry-run`，只编译不启动）**：完整取值 62 个变体全部编过，0 失败，0 溢出（私栈都是 0）。
> **溢出策略（2026-11-27 决定）**：寄存器溢出到私栈（stack_bytes > 0）但能跑的点保留并参与结论，只在表里标出；编不过或运行出错的点跳过。脚本已按此改好；下文若有"溢出行排除 / SPILL 不参与"的说法，以本行为准。
> **没有在任何 NPU 上启动过。** 下面的状态段是编写当时的记录，其中"没有编译过"一条已由本行更新。


> 脚本：`s03_simt_dtype.py`。状态：**尚未在任何 NPU 上编译或运行**，只做过静态检查。
> 背景见上一级的 `FINDINGS.md` §2.2 的 P5、§4 的 F3（T 一栏）和 F4、§6。

## 1 问题

simt 下每个线程用自己的线程号访问 GM（经 DCache），warp = 32 线程。与 dtype 有关的两个派生量：

- **I** = 元素数 / (32 × num_warps)：每线程的元素数，也就是一条 warp 级访存指令要发多少轮；
- **一条 warp 级指令覆盖的字节数** = 32 × itemsize：int8 只有 32 B，fp32 才 128 B。

FINDINGS 的 P5：dtype 可能有影响——同字节量下窄类型的指令数是 fp32 的 4 倍；如果编译器把窄类型
打包成更宽的访存，差别会缩小，**现在不知道**。本实验裁决：simt 的时间是由 I 决定，还是由字节数
决定。若是前者，costmodel 里 simt 的 (dtype, 元素数, num_warps) 就能并成 (I, R)（FINDINGS §5）。

两个网格从两个方向看同一件事：

- **B 组（同 I）**：I 相同、dtype 不同，字节量就不同。若各 dtype 的 ticks 接近，时间只看 I。
- **A 组（同字节）**：字节量相同、dtype 不同，I 就不同。若时间只看 I，int8（元素多 4 倍）应约为
  fp32 的 4 倍。

## 2 变体表

| 组 | op | 变体 | 与对照的唯一差别 | 说明 |
|---|---|---|---|---|
| B | load | I × dtype | dtype（同 num_warps、同 I 内比） | 元素数 = I × 32 × num_warps；对照是同 (num_warps, I) 的其它 dtype |
| B | store | 同上 | dtype | `v = (offs + 1).to(元素类型)`，窗口前算好并钉住 |
| A | load | bytes × dtype | dtype（同 bytes 内比） | 元素数 = bytes / itemsize；同 bytes 的所有 dtype 用同一个 num_warps |
| A | store | 同上 | dtype | 同 B 的 store |

A、B 两组用的是同一对 kernel、同一行代码，没有任何开关；区别只在取值网格怎么摆（按 I 对齐还是
按字节对齐）。dtype 只来自张量类型。

窗口骨架（load；store 把窗口内的 load 换成 `tl.store(D + offs, v)`，没有 sink）：

```
pid = tl.program_id(0)
offs = pid * BLOCK + tl.arange(0, BLOCK)    # 窗口前：地址
[v = (offs + 1).to(D.dtype.element_ty)]     # 窗口前：只在 store 里
tl.debug_barrier()
t0 = clk()  [+ anchor(v)]                   # store 的 v 由运行时的 pid 算出，读钟钉在它之后
x = tl.load(X + offs)                       # 被测操作
tl.debug_barrier()
t1 = clk()
tl.store(OUT + offs, x)                     # 窗口外的 sink（只有 load）
tl.store(TIME + pid * 2, t0)
tl.store(TIME + pid * 2 + 1, t1)
```

这副骨架与 S1 相同（S1 的 `N_VALID` 开关这里用不上，没有抄过来）。load 的窗口内没有由运行时量
算出的操作数，`t0 = clk()`；store 的 `v` 由运行时的 `pid` 算出，`t0 = clk() + anchor(v)`。

## 3 固定量清单

| 量 | 取值 | 说明 |
|---|---|---|
| 执行模式、启动参数 | `compile_mode="simt_only"`，factor = 1 | `H.launch_kwargs` |
| grid | 1 | 整个实验固定 |
| num_warps | A 组：每个 bytes 一个，W = min(bytes / 512, 16)；B 组：`--num-warps`（默认 4） | 见下表与 §4。A 组同一个 bytes 下所有 dtype 相同 |
| 骨架、barrier 与读钟位置 | 见 §2 | 同一格的 dtype 之间逐行对应 |
| tile | A 组最大 16384 B（int8 是 16384 个元素）；B 组最大 1024 个元素 | |
| 数据缓冲 | `H.Slicer`，默认 cold | |
| launch 次数 | 每个变体 warmup（默认 2）+ n_launch（默认 10） | |
| 遍数 | `--passes`，默认 2 | 结论只用最后一遍；每遍开头重新标频 |
| rate | 每个 num_warps 在每遍开头各标一次 load、store | 换算统一用 load 的 rate（README 的规则） |
| 时钟 | `clk()`：simt 下编译时被换成 clock64 | 结果行的 `clock_patched` 应大于 0 |
| 溢出判据 | `stack_bytes == 0` | 见下面的说明 |

对照 README 的设计检查单：

1. **唯一 intended 差别**：同一格内只有 dtype 不同（A 组的格 = 一个 bytes；B 组的格 = 一个
   (num_warps, I)）。
2. **窗口外**：地址在第一个 barrier 之前；store 的 `v` 用 `anchor()` 钉住。
3. **没有死代码**：load 的 `x` 被 sink 用掉；store 写的是 `v`。
4. **运行时量**：S3 没有运行时标量，没有 mask。
5. **探针不溢出**：见下面的说明。**唯一判据是结果行的 `stack_bytes == 0`**；`stack_bytes > 0` 的行
   标 SPILL，不进任何极差和判据。
6. **算得出来**：见 §6。
7. **混杂与风险**：见 §7、§8。

### A 组的 num_warps 与 I（为什么是 2 / 8 / 16，以及 int8 的 I 为什么超过 8）

README 的检查单第 5 条：溢出的唯一判据是 `stack_bytes == 0`；`1 ≤ I ≤ 8`、num_warps ≤ 32 只是
取值上的保守默认。A 组要让同一个字节量下的 5 个 dtype 用同一个 num_warps，而 int8（每元素 1 字节）
的 I 总是最大，所以：

| bytes | num_warps | int8 | fp16 / bf16 | fp32 | int64 | 依据 |
|---|---|---|---|---|---|---|
| 1024 B | 2 | 16 | 8 | 4 | 2 | W = bytes / 512 |
| 4096 B | 8 | 16 | 8 | 4 | 2 | W = bytes / 512 |
| 16384 B | 16 | 32 | 16 | 8 | 4 | W = bytes / 512 = 32，但**封顶 16** |

（格子是每线程元素数 I。）

封顶 16 的原因是一条编译检查的事实：**fp16 / bf16 在 W = 32、I = 8 时就已经用了私栈 12 字节**。
下面那张溢出图只测了 fp32；窄类型在 32 个 warp 下比 fp32 更紧，所以最大字节量不用 W = 32。

int8 的 I 超过 8 是有意为之（否则 16384 B 的 int8 要 W = 64，那里 I = 8 就溢出）。int8 每个元素占多少
寄存器取决于后端是否打包，fp32 的溢出图管不到它，所以 A 组的每一行都以结果行的 `stack_bytes` 为准；
大于 0 的行标 SPILL，不进任何极差和判据。

溢出图（协调方在真实工具链上用 `--dry-run` 测得，fp32、copy 形 kernel"x = load 整块；sink 在窗口后"，
每格是私栈字节数（寄存器数），私栈 > 0 即溢出；与 README 里的表相同）：

| num_warps \ I | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| 1 ~ 4 | 0 (14) | 0 (14) | 0 (16) | 0 (20) | 0 (28) | 0 (44~46) | 0 (76~78) | 48 (127) |
| 8 | 0 (14) | 0 (14) | 0 (16) | 0 (20) | 0 (30) | 0 (46) | 0 (78) | 56 (127) |
| 16 | 0 (14) | 0 (14) | 0 (16) | 0 (22) | 0 (30) | 0 (46) | 48 (64) | 328 (64) |
| 32 | 0 (14) | 0 (14) | 0 (16) | 0 (22) | 0 (30) | 48 (32) | 200 (32) | — |
| 64 | 0 (14) | 0 (14) | 0 (16) | 8 (16) | 48 (16) | 136 (16) | — | — |

窄类型每个元素占的寄存器可能和 fp32 不同，这张图只覆盖 fp32。A 组每一行都要看 `stack_bytes`。

## 4 取值网格

默认（grid = 1）：

| 组 | 取值 | num_warps | 每行的 I（int8 / fp16 / bf16 / fp32 / int64） | 行 / 遍 | 编译变体 |
|---|---|---|---|---|---|
| A | bytes ∈ {1024, 4096, 16384} × dtype ∈ {int8, fp16, bf16, fp32, int64} × op | 2 / 8 / 32 | 16 / 8 / 8 / 4 / 2（每个 bytes 都一样） | 30 | 30 |
| B | I ∈ {1, 2, 4, 8} × dtype ∈ {int8, fp16, fp32, int64} × num_warps {4} × op | 4 | 就是 I | 32 | 32 |
| 标频 kernel | num_warps 2 / 4 / 8 / 32 各一对（load、store） | | | — | 8 |
| 合计 | | | | 62 / 遍 | **62 + 8** |

A 组和 B 组的 num_warps 不同，二进制不共用。时间估计：编译只在第 1 遍，70 × (5 ~ 30 s) ≈ 6 ~ 35 分钟；
每遍 4 个 num_warps × 2 个 op = 8 次标频。

A 组的字节数与元素数：

| bytes | W | int8 | fp16 / bf16 | fp32 | int64 |
|---|---|---|---|---|---|
| 1024 | 2 | 1024 | 512 | 256 | 128 |
| 4096 | 8 | 4096 | 2048 | 1024 | 512 |
| 16384 | 32 | 16384 | 8192 | 4096 | 2048 |

B 组的元素数与字节数（num_warps = 4）：

| I | 元素数 | int8 | fp16 | fp32 | int64 |
|---|---|---|---|---|---|
| 1 | 128 | 128 B | 256 B | 512 B | 1024 B |
| 2 | 256 | 256 B | 512 B | 1024 B | 2048 B |
| 4 | 512 | 512 B | 1024 B | 2048 B | 4096 B |
| 8 | 1024 | 1024 B | 2048 B | 4096 B | 8192 B |

`--quick`：A 组 bytes {4096}（W = 8），B 组 I {1, 8}。26 个被测变体 + 4 个标频 kernel。

覆盖取值：

- `--num-warps`：**只作用于 B 组**，是列表（默认 `4`），每个值是 2 的幂、1 ~ 32（README 的取值
  要求 num_warps ≤ 32）。B 组对列表里每个 num_warps 各跑一遍。
- `--bytes`：只作用于 A 组，2 的幂，512 ~ 16384 B（使 W = bytes / 512 落在 [1, 32]）。
- 通用参数：`--n-launch`、`--warmup`、`--residency`、`--passes`、`--dry-run`、`--dump-ir`、`--out-dir`。

## 5 预测

- **B 组（主预测）**：同 I 的 4 个 dtype 的 ticks 接近（极差 < 5%）。若时间其实由字节数或
  DCache 行数决定，宽类型会更慢（int64 的字节数是 int8 的 8 倍）。
- **B 组的 ticks / I**：随 I 增大先降后平（延迟被摊薄），各 dtype 的拐点应当一致。
- **A 组**：int8 ≈ 4 × fp32，fp16 / bf16 ≈ 2 × fp32，int64 ≈ 0.5 × fp32（I 的比例）。
- **例外**：若编译器把窄类型打包成更宽的 load，A 组 int8 对 fp32 的倍数会小于 4，同时 B 组里
  int8 会比 fp32 慢（同 I 下）。

## 6 判据

### 6.1 用到的字段

结果文件 `results/s03_simt_dtype_<时间>.jsonl`，每个变体一行；首行 `_header` 里有 `passes`，
`rates` 里是每遍、每个 num_warps 的标频结果。每一行都带 `elements`、`bytes`、`I`、`num_warps`。
用到：

- `status`、`pass_idx`：只取 `status == "ok"` 且 `pass_idx == passes - 1` 的行；`stack_bytes > 0`
  的行排除。
- 分组：`group`（A / B）、`op`、`dtype`、`elements`、`bytes`、`I`、`num_warps`。
- 测量值：`ppmax_ticks`（主）、`ppmax_ns`（harness 用 ns = ticks / rate × 1000 换算，rate 的单位是
  tick / µs，取 load 标出来的那个）。
- 自检：`pure_simt`、`clock_patched`、`stack_bytes`、`used_regs`。

### 6.2 主判据：时间是否只由 (I, num_warps) 决定（B 组）

对每个 (num_warps, op, I)，令 t_d = 该格 dtype = d 的 `ppmax_ticks`：

```
spread  = (max_d t_d - min_d t_d) / mean_d(t_d) × 100%        # d 取 int8、fp16、fp32、int64
ticks/I = t_d / I                                              # 每条线程级访存指令的拍数
```

4 个 dtype 都有干净的行，这一格才有结论。

**判据：所有 (num_warps, op, I) 格的 spread < 5% ⇒ simt 的时间只依赖 (I, num_warps)，dtype 只
通过元素数起作用。** 任一格 ≥ 5% ⇒ dtype 有独立于 I 的影响，脚本列出超阈值的格，再结合 A 组的
int8 / fp32 比值看是哪个 dtype 往哪边偏。

为什么比 ticks 而不是 ns：CLOCK64 的拍数是直接测量量，FINDINGS §3 的观测是在这些配置下 ticks
几乎不随频率状态变；同一遍里所有行共用同一个 rate，比 ticks 与比 ns 是等价的，ticks 少一次换算。
阈值 5% 是任务给的起点，最终取 max(5%, 2 × 噪声地板)。

### 6.3 A 组（预测的核对，描述性）

对每个 (op, bytes)：各 dtype 的 `ppmax_ns`、`ns / byte`、跨 dtype 极差、int8 对 fp32 的比值。
预期 int8 / fp32 ≈ 4。A 组的各 dtype 本来就有不同的 I，所以极差大是预期的，不进判据。

### 6.4 自检

- 最后一遍的 ok 行必须 `pure_simt == true` 且 `clock_patched > 0`。
- 每个格的 4 个（A 组是 5 个）dtype 必须是同一个 num_warps。
- 各个 num_warps 标出来的 rate 应当一致（同一个核钟）；脚本把每遍的 rate 都打印出来。
- `--dry-run` 只编译、不分析。

## 7 没能控制住的混杂因素

- **A 组不同 bytes 的 num_warps 不同**（2 / 8 / 16）。寄存器上限、每核驻留的 warp 数都不同，所以
  A 组**只能在同一个 bytes 内比 dtype**，不能跨 bytes 比绝对时间，也不能拿 A 组的字节数曲线去拟合。
  跨 num_warps 的比较由 B 组（同 num_warps）负责。
- **A 组 int8 的 I 是 16 或 32**，比其余 dtype 大。每线程 16 / 32 个 int8 占多少寄存器取决于后端是否
  打包；若与 fp32 不同，int8 在 A 组里的时间会带着一份别的时间（溢出或额外的打包指令）。
  `stack_bytes` 能看出溢出，看不出打包指令。
- **同 I 下的字节数和 DCache 行数不同**。B 组里 int64 的字节数是 int8 的 8 倍，占的 128 B 行也多。
  这不是混杂，正是要区分的两种解释；但 grid = 1 时 DCache 和 HBM 都远未饱和，"字节数"这条解释
  在本实验里只会通过行数（而非带宽）起作用。
- **sink 在窗口外，但随 dtype 变**。字节数相同、元素数不同，窗口后写出的指令数不同；不影响窗口，
  但改变编译器面对的程序和寄存器压力。
- **store 的 `anchor(v)`**。在 `v` 自己的 dtype 上求最大值（不转 fp32），不同 dtype 的归约指令不同，
  都在窗口之外。
- **rate 用的是 load 的标定**。store 行的 ns 也用它换算（README 的规则）；主判据用 ticks，不受影响。
- **只有 grid = 1、factor = 1**。结论只对这个配置成立；R（驻留 warp 数）变大后是否还只看 I，
  由 S4 回答。
- **频率状态**。ticks 比较稳，但 ns 的换算依赖每遍开头的 rate。

## 8 上机前要确认的风险

1. **A 组各格是否溢出，尤其是 16384 B 的 int8（W = 16、I = 32）**。fp32 在 W = 16、I = 32 处用 46 个
   寄存器（上限 64）；int8 若不打包也接近。看结果行的 `stack_bytes`；溢出的行会被标 SPILL 并排除，
   那一格就没有干净的数。
2. **num_warps = 2、8、16 的 kernel 和标频 kernel 能否编译和运行。** 仓库约束是
   num_warps × superblock_factor ≤ 64，16 在范围内；标频 kernel 固定 BLOCK = 8，在 8 和 16 个 warp
   下元素比线程少，属于退化配置，W = 4 时本来就是（8 / 128）。要看四个 num_warps 标出来的 rate
   是否一致。
3. **`anchor()` 还没有上过机**（由 `s00_smoke.py` 先验）。本实验的 store 行全部依赖它。
4. **读钟钉住的强度。** `anchor` 保证 t0 的加法在 `v` 之后；读钟指令本身的先后要靠后端不把带
  副作用的指令提前。上机时用 `--dump-ir` 确认归约在读钟之前。
5. **数据池初始化与显存。** `common` 里 int64 用 `random_`、bf16 用 `uniform_`，torch_npu 是否支持
   要在 S0 里确认；不支持会让该 dtype 的所有行出错，B 组就少一个 dtype。数据池现在是每个 dtype
   1 GB，本实验用到 5 个 dtype，共 5 GB 显存。
6. **int8 的 `v = (offs + 1).to(int8)` 会回绕。** 写入的是回绕后的值，对时间没有影响；但如果
  后端对窄类型的转换有额外的饱和或打包指令，它们在窗口之外。
7. **额外的编译标志。** 结果行里有 `auto_blockify_loop` 和 `super_block_factor`；如果它们在各个
  num_warps 之间不一致，读数时要注明。
