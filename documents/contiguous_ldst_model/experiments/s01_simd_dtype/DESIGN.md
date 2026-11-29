> **更正（2026-11-27，上机后）**：本文件里凡是写 `t0 = clk() + anchor(x)` 的地方，现在的脚本都是
> `t0 = clk()`。anchor 对整个张量求最大值，编译出来是**先读钟、后归约**，归约落在计时窗口里
> （只有 x 是 fp32/fp16/bf16 时才留下，整数和 bool 会被常量折叠掉）。操作数在第一个 barrier
> 之前算好就够了，anchor 已从共享模块和所有 kernel 里删除。详见 `../README.md`"踩过的坑"第 2 条。
> 第 1 轮（chain_20261127_1016）里所有浮点 dtype 的 store 数据因此作废（simd 64KB 的 fp32/fp16/bf16 多量了 1700~3600 ns，
> 当时被误读成"store 依赖 dtype"）；load 数据不受影响。第 4 轮（chain_20261127_1250，4 遍）起是有效数据。

# S1 设计说明：simd 下 dtype 能否并入字节数

> **编译检查（2026-11-27，37 卡，`--dry-run`，只编译不启动）**：完整取值 70 个变体全部编过，0 失败。
> **溢出策略（2026-11-27 决定）**：寄存器溢出到私栈（stack_bytes > 0）但能跑的点保留并参与结论，只在表里标出；编不过或运行出错的点跳过。脚本已按此改好；下文若有"溢出行排除 / SPILL 不参与"的说法，以本行为准。
> **没有在任何 NPU 上启动过。** 下面的状态段是编写当时的记录，其中"没有编译过"一条已由本行更新。


> 脚本：`s01_simd_dtype.py`。状态：**尚未在任何 NPU 上编译或运行**，只做过静态检查。
> 背景见上一级的 `FINDINGS.md` §2.1、§4（F3、F19）、§6；测量方法见
> `../../triton_ldst_timing/triton_loadstore标定方法_20261125.md`。

## 1 问题

simd 路线的向量核不能直接访问 GM，`tl.load` / `tl.store` 由 MTE（DMA）在 GM 与 UB 之间搬运
（FINDINGS §2.1，【硬件】）。DMA 按字节搬运，所以先验推测 P1 是：单次访问耗时 ≈ 启动开销 +
字节数 / 带宽，与 dtype 无关。如果这一点成立，costmodel 里 simd 一侧的 (dtype, 元素数)
两个因子就可以并成一个"每次访问的字节数"（FINDINGS 的 F3，S 一栏；§8 指出现有模型隐含了
"dtype 只通过字节数起作用"这个假设，正是要检验的对象）。

本实验回答两个子问题：

- **Q1（A 组）**：每次访问的总字节数相同、dtype 不同（int8 / fp16 / bf16 / fp32 / int64，
  元素数相差 8 倍）时，窗口时间是否相同？
- **Q2（B 组）**：用静态 mask 做出来的"非 2 的幂有效字节数"，时间落在哪条曲线上——按有效
  字节（mask 省掉了搬运量），还是等于补齐到 2 的幂的那一块（mask 什么都不省），还是都不像
  （出现台阶）？对应 FINDINGS 的 F19。

## 2 变体表

| 组 | op | 变体 | 与对照的唯一差别 | 说明 |
|---|---|---|---|---|
| A | load | bytes × dtype，`N_VALID = 0`（无 mask） | dtype（itemsize 1 / 2 / 2 / 4 / 8） | 对照是同 bytes 的其它 dtype。同一个 jit 函数，dtype 只来自张量类型；元素数 = bytes / itemsize = BLOCK |
| A | store | 同上 | dtype | `v = (offs + 1).to(元素类型)`，窗口前算好并钉住 |
| Bref | load | fp32，BLOCK = 不小于 N_VALID 的最小 2 的幂，`N_VALID = 0` | 无（它是 B 的对照） | 与紧随其后的 B 点 BLOCK、dtype 相同，时间上相邻 |
| Bref | store | 同上 | 无（它是 B 的对照） | 同上 |
| B | load | fp32，BLOCK 同上，`N_VALID = N` | 窗口内的 load 多了静态 mask | `x = tl.load(X + offs, mask=m)`，`m = offs_local < N_VALID` |
| B | store | fp32，BLOCK 同上，`N_VALID = N` | 窗口内的 store 多了静态 mask | `tl.store(D + offs, v, mask=m)` |

对照关系：

- **A 组内部**：同 grid、同 op、同 bytes，5 个变体只有 dtype 不同。
- **B 对 Bref**：同 grid、同 op、同 dtype、同 BLOCK、时间上相邻，只有"被测访存带不带 mask"不同。
- **B 的有效字节**（N_VALID × 4）对 fp32 无 mask 的 2 的幂曲线（A 组的 fp32 各点加 Bref）。

实现方式：一个 jit 函数配一个 constexpr 开关 `N_VALID`（0 表示无 mask）。A 组和 Bref 组就是
`N_VALID = 0` 的同一份代码（同一个编译变体），B 组是 `N_VALID = N`。

窗口骨架（load；store 把窗口内的 load 换成 `tl.store(D + offs, v[, mask=m])`，没有 sink）：

```
pid = tl.program_id(0)
offs_local = tl.arange(0, BLOCK)
offs = pid * BLOCK + offs_local              # 窗口前：地址
[m = offs_local < N_VALID]                   # 窗口前：只在 N_VALID > 0 时存在（编译期开关）
[v = (offs + 1).to(元素类型)]                # 窗口前：只在 store 里存在
tl.debug_barrier()
t0 = clk()  [+ anchor(v)]                    # store 的 v 由运行时的 pid 算出，读钟钉在它之后
x = tl.load(X + offs[, mask=m])              # 被测操作
tl.debug_barrier()
t1 = clk()
tl.store(OUT + offs, x)                      # 窗口外的 sink，三个组逐字相同
tl.store(TIME + pid * 2, t0)
tl.store(TIME + pid * 2 + 1, t1)
```

几处需要说明的选择：

- **钉住**：store 的 `v` 由运行时的 `pid` 算出，三个组的 store 都写 `t0 = clk() + anchor(v)`。
  load 的窗口内没有由运行时量算出的操作数（地址在 barrier 之前算好，静态 mask 是 constexpr），
  所以 load 一律 `t0 = clk()`。
- **sink 不带 mask**：三个组的 sink 都是 `tl.store(OUT + offs, x)`。这样 B 对 Bref 的差别只有
  窗口内那一处。B 组里被屏蔽的 lane 写出去的是 masked load 未定义的值；OUT 是数据池里的临时
  缓冲，没有人读它。`x` 的所有 lane 都被 sink 用掉，没有死代码。
- **Bref 在 A 组出现过的 BLOCK 上复用二进制**：`s01_load` / `s01_store`、同一组 constexpr、
  同样的指针类型和对齐，所以不重新编译；紧挨着 B 点再测一次，既当对照又当重复性检查。

## 3 固定量清单

| 量 | 取值 | 说明 |
|---|---|---|
| 执行模式、启动参数 | `compile_mode="simd"`（`H.launch_kwargs`） | simd 不看 num_warps，启动参数里也没有它 |
| 骨架、barrier 与读钟位置 | 见 §2 | 所有变体同一副；两个 `tl.debug_barrier()`，读钟紧贴 barrier |
| tile | 每程序每次访问 B 字节，最大 64 KB | 低于 simd 的 128 KB 上限 |
| grid | 默认 1；`--grids` 给的每个 grid 一个 Runner | 每个程序处理自己的一段：`offs = pid × BLOCK + offs_local` |
| 数据缓冲 | `H.Slicer`，默认 cold | 数据池轮换，每次 launch 换一段；`--residency hot` 可换成固定一段 |
| launch 次数 | 每个变体 warmup（默认 2）+ n_launch（默认 10） | 同一组内相同 |
| 遍数 | `--passes`，默认 2 | 第 1 遍边编译边测，只作参考；**结论只用最后一遍**（没有编译间隔） |
| dtype 的来源 | 只有张量类型 | kernel 源码里没有任何 dtype 分支 |
| 时钟 | `clk()`：simd 下就是 SYS_CNT，1 tick = 1 ns | 结果行的 `clock_patched` 应当是 0 |

对照 README 的设计检查单：

1. **唯一 intended 差别**：见 §2 的对照关系。
2. **窗口外**：地址、静态 mask、`v` 都在第一个 barrier 之前算好；`v` 用 `anchor()` 钉住。
3. **没有死代码**：load 的 `x` 全部被窗口外的 sink store 用掉；store 写的是 `v`。
4. **运行时量**：S1 没有运行时标量。mask 的界 `N_VALID` 是 constexpr，本来就该在编译期定。
5. **探针不溢出**：simd tile 最大 64 KB，低于 128 KB。溢出判据同样是 `stack_bytes`；bishengir 只对
   SIMT VF 打印这个数，所以 simd 行预期是 null（上机时在 `--dry-run` 的输出里确认）。
6. **算得出来**：见 §6。
7. **混杂与风险**：见 §7、§8。

## 4 取值网格

默认（grid = 1）：

| 组 | 取值 | 行数 | 编译变体 |
|---|---|---|---|
| A | bytes ∈ {256, 1024, 4096, 16384, 65536} × dtype ∈ {int8, fp16, bf16, fp32, int64} × op ∈ {load, store} | 50 | 50 |
| Bref | BLOCK ∈ {64, 128, 1024, 8192, 16384}，fp32，`N_VALID = 0`，× op | 10 | 4（其余 6 个就是 A 组 fp32 在 bytes = 256 / 4096 / 65536 的变体） |
| B | N_VALID ∈ {37, 105, 781, 4625, 12000}，fp32，× op | 10 | 10 |
| 合计 | | 70 / 遍 | **64** |

A 组里 bytes → 各 dtype 的 BLOCK（= 元素数）：

| bytes | int8 | fp16 / bf16 | fp32 | int64 |
|---|---|---|---|---|
| 256 | 256 | 128 | 64 | 32 |
| 1024 | 1024 | 512 | 256 | 128 |
| 4096 | 4096 | 2048 | 1024 | 512 |
| 16384 | 16384 | 8192 | 4096 | 2048 |
| 65536 | 65536 | 32768 | 16384 | 8192 |

B 组：

| N_VALID | BLOCK | 有效字节（N_VALID × 4） | 补齐后的字节（BLOCK × 4） |
|---|---|---|---|
| 37 | 64 | 148 | 256 |
| 105 | 128 | 420 | 512 |
| 781 | 1024 | 3124 | 4096 |
| 4625 | 8192 | 18500 | 32768 |
| 12000 | 16384 | 48000 | 65536 |

时间估计：编译只在第 1 遍，64 × (5 ~ 30 s) ≈ 5 ~ 32 分钟；每一遍 70 个配置 × 12 次 launch。

`--quick`：bytes ∈ {1024, 16384}，N_VALID ∈ {781}。A 20 + B 2 + Bref 新增 2（BLOCK = 1024 不在
quick 的 A 组里）= **24 个编译变体**。

其它开关：`--grids`（默认 `1`），通用参数 `--n-launch`、`--warmup`、`--residency`、`--passes`、
`--dry-run`、`--dump-ir`、`--out-dir`。

## 5 预测

- **A 组**：同 bytes 的 5 个 dtype 时间相同，极差 < 5%。小 tile（256 B）以启动开销为主，各 dtype
  更应当分不开；64 KB 上如果 DMA 有最小搬运粒度或对齐要求，窄类型最可能在这里露出来。
- **B 组**：取决于编译器怎么降静态 mask。
  - 降成"按有效长度搬运"：时间落在有效字节处，比同 BLOCK 的无 mask 快（class = eff-bytes）。
  - 降成"整块搬运再选择性保留"：时间等于同 BLOCK 的无 mask（class = padded-block）。
  - 小 tile 上两种参照都落在启动开销里，分不出来（class = both），这是预期的，不算失败。
- **重复性**：A 组 fp32 与 Bref 同 BLOCK 的两次测量之差（脚本里的 A/Bref 列）应当在噪声地板内。

## 6 判据

### 6.1 用到的字段

结果文件 `results/s01_simd_dtype_<时间>.jsonl`，每个变体一行。用到：

- `status`、`pass_idx`：只取 `status == "ok"` 且 `pass_idx == passes - 1` 的行（`passes` 在首行
  `_header` 里）。`stack_bytes` 大于 0 的行是寄存器溢出的探针，排除；simd 行预期不报告这个数
  （null），不算溢出。
- 分组：`group`（A / Bref / B）、`op`、`grid`、`dtype`、`bytes`、`block`、`n_valid`、`eff_bytes`。
- 测量值：`ppmax_ns`（simd 下等于 `ppmax_ticks`，各程序多次 launch 取中位后的最大值；grid = 1 时
  就是那一个程序的中位数）。
- 自检：`pure_simt`（应为 false）、`clock_patched`（应为 0）。

### 6.2 Q1：dtype 能否并入字节数（A 组，主判据）

对每个 (grid, op, bytes)，令 v_d = 该格 dtype = d 的 `ppmax_ns`：

```
spread = (max_d v_d - min_d v_d) / mean_d(v_d) × 100%
```

5 个 dtype 都有干净的行，这一格才有结论。

**判据：所有 (grid, op, bytes) 格的 spread < 5% ⇒ simd 下 dtype 并入字节数。**
任一格 ≥ 5% ⇒ 不并入；脚本会列出超阈值的格，再从表里看是哪个 dtype 偏离、偏离是否随 bytes
单调（那是粒度或对齐效应）。

阈值：5% 是任务给的起点。按 FINDINGS §6 的总则，最终阈值取 max(5%, 2 × 噪声地板)，噪声地板
由 S0.1 给出；本实验自带的 A/Bref 重复性差可以作旁证，但不能代替 S0.1。

### 6.3 Q2：非 2 的幂的有效字节落在哪条曲线上（B 组）

对每个 (grid, op, N_VALID)：

```
r_block = T_masked / T_unmasked(BLOCK) - 1        # 直接对照：B 对 Bref
T_interp = 在 fp32 无 mask 的 2 的幂曲线上，把 N_VALID × 4 字节线性内插到相邻两个点之间
r_eff   = T_masked / T_interp - 1                  # N_VALID × 4 低于曲线最小点时无法内插，记 n/a
```

分类（阈值同为 5%）：

| class | 条件 | 含义 |
|---|---|---|
| both | \|r_block\| < 5% 且 \|r_eff\| < 5% | 曲线在这里是平的，两种参照分不开 |
| padded-block | 只有 \|r_block\| < 5% | 时间跟补齐后的 BLOCK 走，mask 不省时间 |
| eff-bytes | 只有 \|r_eff\| < 5% | 时间跟有效字节走 |
| neither | 两个都 ≥ 5% | 出现台阶 |

结论的读法：

- 出现 `neither` ⇒ 非 2 的幂的有效字节处有台阶，F19 不能并入 F2，要单列。
- 没有 `neither`，且 `eff-bytes` 或 `both` 占多数 ⇒ 静态 mask 可以按有效字节数并入字节曲线。
- 没有 `neither`，且 `padded-block` 或 `both` 占多数 ⇒ 静态 mask 不省时间，应按补齐后的 BLOCK 计。

内插为什么用字节线性：P1 的形式是 T ≈ a + b × bytes，在这种形式下相邻两个 2 的幂点之间按字节
线性内插是精确的；按对数内插反而不是。但 T ≈ a + b × bytes 正是 Q1 要检验的东西，所以
"对内插曲线"这一半是描述性的，主证据是 `r_block` 这个直接对照。

### 6.4 自检

- 最后一遍的 ok 行必须 `pure_simt == false` 且 `clock_patched == 0`，否则脚本打印 WARN，数据不能用。
- `--dry-run` 只编译、不分析：每个变体的状态应是 `compiled`；`compile_error` 的行要在上机测量前解决。

## 7 没能控制住的混杂因素

- **频率状态**。simd 的窗口是真实时间（SYS_CNT），核频状态直接进数。第 1 遍有编译间隔，所以只
  用最后一遍；但最后一遍里不同变体之间仍有 launch 间隔，同 bytes 的 5 个 dtype 是连着测的，
  不同 bytes 之间不是。本实验只比同 bytes 内的 dtype，受影响较小。
- **L2 冷热**。"冷"的保证来自数据池轮换，小 tile 的总足迹远小于数据池，实际含义是"本进程没有
  读过这一段"，不是"肯定不在 L2 里"。
- **anchor 的归约**。store 变体在读钟之前对整个 `v` 做一次转 fp32 再求最大值的归约，占 UB，
  可能影响编译器的排布。三个组的 store 都有，是共同的；但它转成 fp32 后的中间量是元素数 × 4 字节，
  窄类型比宽类型大得多（见 §8 第 1 条），所以它对 int8 的影响不一定与 fp32 相同。
- **sink 在窗口外但占资源**。load 变体的 UB 占用随 dtype 变（字节数相同、元素数不同），地址张量
  的大小也不同。这些都在窗口外，但会改变编译器面对的程序。
- **读钟本身的固定开销**。两次 `clk()` 和两个 barrier 的开销加在所有变体上，对小 tile 是相对大的
  加性项，会压低相对极差，让 5% 的判据在小 tile 上偏宽松。
- **静态 mask 的比较落在哪**。`m = offs_local < N_VALID` 是编译期常量，按约定不钉。如果编译器
  没有把它折叠掉、又把它排到读钟之后，它的执行会落进 B 组的窗口。B 组因此可能略偏慢。
- **grid > 1**。每个程序的窗口各自计时，ppmax 取最慢的程序；56 并发时会有 L2 / HBM 争用。
- **没有跨进程重复**。只有一个会话，噪声地板要靠 S0.1。

## 8 上机前要确认的风险

1. **`anchor()` 还没有上过机**（README 的待验证点，由 `s00_smoke.py` 先验）。尤其要小心 simd 的
   大 tile：`anchor(v)` 先把 `v` 转成 fp32 再归约，中间量是元素数 × 4 字节。int8 @ 65536 B 是
   65536 个元素，中间量 256 KB，等于每 AIV 的 UB 容量；这一行的 store 变体最可能编译失败或被
   拆成多段。失败只影响那一行（Runner 记成 error），A 组在该 bytes 上就不完整。
2. **钉住的强度**。`anchor` 保证的是 t0 的加法在操作数算完之后；读钟指令本身排在操作数计算之后，
   靠的是后端不把带副作用的指令提前。上机时用 `--dump-ir` 看 TTIR 的顺序（归约在读钟之前），
   并对照 `s00_smoke.py` 对 anchor 的检查结果。
3. **simd 下 64 KB tile 的中间量**。地址（int32 偏移）和指针张量在元素多时也大，取决于后端是否
   把连续访存化成整块搬运。同样只会让个别的行出错。
4. **数据池初始化与显存。** `common` 里 int64 用 `random_`、bf16 用 `uniform_`，torch_npu 是否支持
   要在 S0 里确认；不支持会让该 dtype 的所有行出错。数据池现在是每个 dtype 1 GB，本实验用到
   5 个 dtype，共 5 GB 显存。
5. **静态 mask 在 simd 下的降法未知**。B 组可能很慢（逐元素的谓词访存），也可能编不过；这正是
   S2 要细看的东西，这里只要它不崩。
6. **Bref 复用二进制的假设**。依赖指针的 16 字节对齐 specialization 与 A 组相同。如果重编，只多花
   编译时间，不影响数据。
7. **小 tile 上的判据偏宽松**。256 B 的窗口只有一百多 ns，读钟和 barrier 的固定开销占比大，
   spread 很容易小于 5%；结论应以 4 KB 以上的格为主。
