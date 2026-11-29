> **更正（2026-11-27，上机后）**：本文件里凡是写 `t0 = clk() + anchor(x)` 的地方，现在的脚本都是
> `t0 = clk()`。anchor 对整个张量求最大值，编译出来是**先读钟、后归约**，归约落在计时窗口里
> （只有 x 是 fp32/fp16/bf16 时才留下，整数和 bool 会被常量折叠掉）。操作数在第一个 barrier
> 之前算好就够了，anchor 已从共享模块和所有 kernel 里删除。详见 `../README.md`"踩过的坑"第 2 条。
> 第 1 轮（chain_20261127_1016）的 store 变体带 anchor(v)，数据作废；load 的动态 mask 用的是 anchor(m)，m 是 bool、归约被折叠，窗口是干净的，load 数据不受影响。第 4 轮（chain_20261127_1250，4 遍）起是有效数据。

# S2 设计说明：mask 对纯 load / store 的影响

> **编译检查（2026-11-27，37 卡，`--dry-run`，只编译不启动）**：完整取值 84 个变体全部编过，0 失败。
> **溢出策略（2026-11-27 决定）**：寄存器溢出到私栈（stack_bytes > 0）但能跑的点保留并参与结论，只在表里标出；编不过或运行出错的点跳过。脚本已按此改好；下文若有"溢出行排除 / SPILL 不参与"的说法，以本行为准。
> **没有在任何 NPU 上启动过。** 下面的状态段是编写当时的记录，其中"没有编译过"一条已由本行更新。


> 脚本：`s02_mask.py`。状态：**尚未在任何 NPU 上编译或运行**，只做过静态检查。
> 背景见上一级的 `FINDINGS.md` §1（动态 mask 占线上连续访存点的 60%，带 mask 的点里 85% 从不
> 为假）、§2.1 的 P2、§4 的 F8、§6。

## 1 问题

两个其它方面完全相同的程序，一个不带 mask，一个带"运行时全 true 的动态 mask"（另有一个带
静态 mask），窗口内的 load / store 本身差多少？simd 和 simt 下各是多少？

- FINDINGS F8：静态 mask = 无 mask（【已验证】，本轮用 `stat_full` / `stat_part` 再看一眼）；
  动态 mask 的代价取决于编译器怎么降（P2），**现在不知道是哪种**，由本实验裁决。
- 线上绝大多数动态 mask 在运行时是全 true 的，所以"动态全 true 的 mask 能不能并入无 mask"直接
  决定 costmodel 要不要给 60% 的访存点单立一项。

整个实验的重点是：**mask 必须在计时窗口之外生成**。动态 mask `offs_local < cut` 是一条向量比较，
如果它落进窗口，测到的是"比较 + 访存"。所以动态 mask 用 `anchor()` 钉在读钟之前。

额外对照（"有效元素数"）：遮掉一部分的静态 mask，时间是不是等于"只有那么多元素、不带 mask"的
程序？这决定静态 mask 能否按有效元素数并入无 mask（README 里已定的规则）。

## 2 变体表

load（每格 = 同 grid、同 bytes；sink 是窗口外的 `tl.store(OUT + offs, x)`，各变体逐字相同、不带 mask）：

| 变体 | 与对照 none 的唯一差别 | 说明 |
|---|---|---|
| `none` | 无 mask（对照） | `x = tl.load(X + offs)`；`t0 = clk()` |
| `dyn` | 窗口内的 load 带动态 mask；读钟钉在 mask 上 | `m = offs_local < cut`，`cut` 是运行时标量（`do_not_specialize`），宿主传 `cut = BLOCK`，所以运行时全 true；`t0 = clk() + anchor(m)`；`x = tl.load(X + offs, mask=m)` |
| `dyn_other` | 同 `dyn`，load 另带 `other = 0.0` | `x = tl.load(X + offs, mask=m, other=0.0)`；其余与 `dyn` 相同 |
| `stat_full` | 窗口内的 load 带静态 mask（全 true） | `m = offs_local < BLOCK`（constexpr）；`x = tl.load(X + offs, mask=m)`；`t0 = clk()` |
| `stat_part` | 窗口内的 load 带静态 mask（遮掉一半） | `m = offs_local < N_VALID`，`N_VALID = BLOCK // 2`；其余与 `stat_full` 相同 |

store（`v = (offs + 1).to(tl.float32)`，窗口前算好；每个变体都钉 `v`）：

| 变体 | 与对照 none 的唯一差别 | 说明 |
|---|---|---|
| `none` | 无 mask（对照） | `tl.store(D + offs, v)`；`t0 = clk() + anchor(v)` |
| `dyn` | 窗口内的 store 带动态 mask；读钟再钉在 mask 上 | `tl.store(D + offs, v, mask=m)`；`t0 = clk() + anchor(v) + anchor(m)` |
| `stat_full` | 窗口内的 store 带静态 mask（全 true） | `tl.store(D + offs, v, mask=m)`；`t0 = clk() + anchor(v)` |
| `stat_part` | 窗口内的 store 带静态 mask（遮掉一半） | 同上，`N_VALID = BLOCK // 2` |

额外对照 X（有效元素数；不在 `--quick` 里）：

| 对 | masked 一侧 | unmasked 一侧 | simt 的 num_warps |
|---|---|---|---|
| p1 | `stat_part`(BLOCK = 1024, N_VALID = 512)：就是主表 bytes = 4096 那一格的 `stat_part` | `none`(BLOCK = 512)，2048 B（新增行） | 4 |
| p2 | `stat_part4`(BLOCK = 4096, N_VALID = 1024)：新增行 | `none`(BLOCK = 1024)，4096 B（新增行） | 16 |

- 每一对的两侧 num_warps 相同，按 masked 一侧的 BLOCK 用 §4 的规则定。
- 一对的两侧**每线程的 slot 数必然不同**：masked 一侧带着不活跃的 slot（p1 是 8 对 4，p2 是 8 对 2）。
  这是"有效元素数"对照固有的，也正是它要暴露的东西——时间如果按有效元素走，两侧应当相等。
- p2 的 unmasked 一侧不是主表 bytes = 4096 的 `none`（那一格在 simt 下是 W = 4），而是 W = 16 下的
  新增行。simd 下 num_warps 无关，它与主表那一行是同一个编译变体。

实现方式：load、store 各一个 jit 函数，所有变体共用同一副骨架；变体之间只差 constexpr 开关
`MASK_KIND` ∈ {`"none"`, `"dyn"`, `"stat"`}、`N_VALID`、`OTHER`，以及窗口内那一条访存语句。
`cut` 是唯一的位置运行时标量，所有变体都传（不用它的变体忽略它）。

窗口骨架（load；store 把窗口内的 load 换成 `tl.store(D + offs, v[, mask=m])`，没有 sink）：

```
pid = tl.program_id(0)
offs_local = tl.arange(0, BLOCK)
offs = pid * BLOCK + offs_local              # 窗口前：地址
[m = offs_local < cut]                       # 窗口前：动态 mask（只在 MASK_KIND = "dyn"）
[m = offs_local < N_VALID]                   # 窗口前：静态 mask（只在 MASK_KIND = "stat"）
[v = (offs + 1).to(tl.float32)]              # 窗口前：只在 store 里
tl.debug_barrier()
t0 = clk()  [+ anchor(v)]  [+ anchor(m)]     # 由运行时量算出的操作数，读钟钉在它之后
x = tl.load(X + offs[, mask=m[, other=0.0]]) # 被测操作
tl.debug_barrier()
t1 = clk()
tl.store(OUT + offs, x)                      # 窗口外的 sink（只有 load）
tl.store(TIME + pid * 2, t0)
tl.store(TIME + pid * 2 + 1, t1)
```

钉住的规则：

- `dyn`：`m` 由运行时标量算出，必须钉（load：`anchor(m)`；store：`anchor(v) + anchor(m)`）。
- `stat_*`：`m` 由 constexpr 算出，按约定不钉（store 仍然钉 `v`）。
- `none`：load 没有要钉的操作数；store 钉 `v`。

对照关系（都在同一格 grid × mode × bytes × op 内）：

- `dyn / none`：动态全 true mask 的纯粹代价。**主判据。**
- `dyn_other / none`、`dyn_other / dyn`：`other` 带来的额外代价。
- `stat_full / none`：对"静态全 true = 无"的复核；也相当于一次重复性检查。
- `stat_part / none`：遮掉一半的静态 mask 相对不遮的差别。
- p1、p2：静态 mask 能否按有效元素数并入无 mask。

## 3 固定量清单

| 量 | 取值 | 说明 |
|---|---|---|
| dtype | fp32 | 全实验只有 fp32 |
| tile | 每程序每次访问 bytes；simd 最大 16 KB | 低于 128 KB |
| 骨架、barrier 与读钟位置 | 见 §2 | 同一格的变体之间逐行对应 |
| grid | 默认 1；`--grids` 给的每个 grid 一组 | 每个程序处理自己的一段 |
| num_warps（simt） | 每个 bytes 一个，**同格所有变体相同** | 规则见 §4；simd 不看 num_warps |
| 数据缓冲 | `H.Slicer`，默认 cold | `--residency hot` 可换 |
| launch 次数 | 每个变体 warmup（默认 2）+ n_launch（默认 10） | 同一格内相同 |
| 遍数 | `--passes`，默认 2 | 结论只用最后一遍；每遍开头重新标频 |
| `cut` 的运行时值 | = BLOCK | 所以 `dyn` 的 mask 运行时全 true |
| sink | `tl.store(OUT + offs, x)`，不带 mask | load 的各变体逐字相同；`x` 的全部 lane 被用掉 |

对照 README 的设计检查单：

1. **唯一 intended 差别**：见 §2。`dyn` 相对 `none` 在源码上有两处：访存多一个 `mask=`，读钟多一个
   `anchor(m)`。后者是"把 mask 挡在窗口外"这件事本身的代价，属于同一个处理，见 §7。
2. **窗口外**：地址、mask、`v` 都在第一个 barrier 之前；由运行时量算出的（`v`、动态 mask）用
   `anchor()` 钉住；静态 mask 是 constexpr，不钉。
3. **没有死代码**：load 的 `x` 被 sink 用掉；store 写的是 `v`。`stat_part` 和 `dyn` 里被屏蔽的
   lane 上 `x` 是未定义值，写进 OUT（临时缓冲，无人读取）。
4. **运行时量**：`cut` 用 `@triton.jit(do_not_specialize=["cut"])`，宿主传 `BLOCK`，不会被折叠成常量。
5. **探针不溢出**：simt 的每一格都取在实测无溢出区里（见 §4）。**溢出的唯一判据是结果行的
   `stack_bytes == 0`**；`stack_bytes > 0` 的行标 SPILL，不进任何比值和判据。
6. **算得出来**：见 §6。
7. **混杂与风险**：见 §7、§8。

## 4 取值网格

simt 的 num_warps 规则（每个 bytes 一个，同格所有变体相同）：让 I = BLOCK / (32 × num_warps)
落在 [1, 8]。以 base（`--num-warps`，默认 4）为准：I 在 [1, 8] 内就用 base；I < 1（元素比线程少）
时降到 I = 2；I > 8 时升到 I = 8。

| bytes | BLOCK | simt num_warps | I（每线程 slot 数） |
|---|---|---|---|
| 256 | 64 | 1 | 2 |
| 1024 | 256 | 4 | 2 |
| 4096 | 1024 | 4 | 8 |
| 16384 | 4096 | 16 | 8 |
| X：`none`(512) | 512 | 4 | 4 |
| X：`none`(1024) | 1024 | 16 | 2 |
| X：`stat_part4`(4096) | 4096 | 16 | 8 |

这些点都在协调方用真实工具链测得的溢出图（fp32、copy 形 kernel）的无溢出区内：W ≤ 4 时 I ≤ 64
不溢出，W = 16 时 I ≤ 32 不溢出。窄类型的寄存器需求可能不同，但本实验只有 fp32。

默认（grid = 1）：

| 部分 | 取值 | 行 / 遍 | 编译变体 |
|---|---|---|---|
| simd 主表 | bytes {256, 1024, 4096, 16384} ×（load 5 个变体 + store 4 个变体） | 36 | 36 |
| simd 额外对照 | p1 的 `none`(512)；p2 的 `none`(1024)、`stat_part4`(4096) | 6 | 6 |
| simt 主表 | 同上，num_warps 按 bytes 取 1 / 4 / 4 / 16 | 36 | 36 |
| simt 额外对照 | 同上三行，num_warps 4 / 16 / 16 | 6 | 6 |
| 标频 kernel | num_warps 1 / 4 / 16 各一对（load、store） | — | 6 |
| 合计 | | 84 / 遍 | **84 + 6** |

时间估计：编译只在第 1 遍，90 × (5 ~ 30 s) ≈ 8 ~ 45 分钟；每遍每个 grid 有 6 次标频（3 个 num_warps
× 2 个 op）。这个量超过了"每个实验约 60 个编译变体"的指导值，协调方已认可；要缩减用 `--bytes`。

`--quick`：bytes {1024, 4096}（simt 都是 W = 4），不含额外对照。每遍 36 行，36 个编译变体 + 2 个
标频 kernel。

覆盖取值：

- `--bytes`：2 的幂，256 ~ 32768 B。256 B 是 I ≥ 1 的最小格；32768 B 时 num_warps = 32、I = 8。
  更大的字节量要 num_warps = 64 才能让 I ≤ 8，那既违反 README 的取值要求（num_warps ≤ 32），
  溢出图也显示 W = 64、I = 8 已经溢出，所以脚本不接受。
  不含 4096 时 p1 的 masked 一侧不存在，脚本在额外对照表里显示 `-`。
- `--num-warps`：base 的列表（默认 `4`），每个值是 2 的幂、1 ~ 32。simt 部分对每个 base 各跑一遍；
  行里记 `warps_base`。base 再大，推出的 num_warps 也不超过 32。
- `--grids`：默认 `1`。标频按 (grid, num_warps) 各做一次。

## 5 预测

- `stat_full` 等于 `none`：mask 在编译期已知全 true，应当被折掉。
- `dyn − none` 是动态 mask 的纯粹代价。
  - simd：如果 mask 只是 DMA 长度参数，≈ 0；如果 masked store 被降成"读回—改—整块写"，
    会明显大于 0（P2 的两种可能）。
  - simt：比较在窗口外；窗口内多的是访存指令的谓词。预计很小，但未必为 0。
- `dyn_other` 比 `dyn` 多一次选择或清零，可能略贵。
- `stat_part`：simd 下如果按有效长度搬运，时间接近 `none` 的一半；simt 下遮掉一半的 lane
  不一定省时间。
- 额外对照：`stat_part`(1024, 512) ≈ `none`(512)，`stat_part4`(4096, 1024) ≈ `none`(1024)
  ⇒ 静态 mask 可以按有效元素数并入无 mask。

## 6 判据

### 6.1 用到的字段

结果文件 `results/s02_mask_<时间>.jsonl`，每个变体一行；首行 `_header` 里有 `passes`，`rates` 里是
每遍的标频结果。用到：

- `status`、`pass_idx`：只取 `status == "ok"` 且 `pass_idx == passes - 1` 的行；`stack_bytes > 0`
  的行排除。
- 分组：`grid`、`mode`（simd / simt）、`warps_base`（simd 行是 null）、`op`、`bytes`、`mask`
  （变体名）、`block`、`num_warps`、`I`、`n_valid`、`pair` / `role`（额外对照）。
- 测量值：`ppmax_ns`；`ppmax_ticks`（simt 下 harness 用 ns = ticks / rate × 1000 换算，rate 的单位是
  tick / µs，取 load 标出来的那个）。
- 自检：`pure_simt`、`clock_patched`、`stack_bytes`、`used_regs`。

### 6.2 主判据：动态全 true mask 能否并入无 mask

对每个格 (grid, mode, warps_base, op, bytes) 和每个变体 v：

```
dev_v = T_v / T_none - 1          # T = ppmax_ns
```

`none` 和 `dyn` 都有干净的行，这一格才算完整。同一格里的变体共用同一个 rate，所以 simt 下
`dev_v` 等价于 ticks 之比减 1。

**判据：所有完整格的 |dev_dyn| < 5% ⇒ 动态全 true mask 并入无 mask。**
任一格 ≥ 5% ⇒ 不并入，保留为二级因子，并用 §6.4 的 IR 说明差异来自哪类指令。

阈值：5% 是任务给的起点，最终取 max(5%, 2 × 噪声地板)（FINDINGS §6）。`stat_full` 对 `none` 的
偏离是同一次运行里现成的噪声旁证：它应当全部小于 5%。

同一张表里一起读的量：

- `dev_dyn_other`，以及它减 `dev_dyn`（`other` 的代价）。
- `dev_stat_full`：对"静态全 true = 无"的复核。
- `dev_stat_part`：遮掉一半的静态 mask 相对不遮的差别。

### 6.3 额外对照：有效元素数

```
p1: T(stat_part, bytes = 4096 行) / T(none, bytes = 2048 行) - 1
p2: T(stat_part4, bytes = 16384 行) / T(none, bytes = 4096 的 X 行) - 1
```

每对两侧的 `num_warps` 必须相同（脚本打印出来核对）。|偏离| < 5% ⇒ 静态 mask 按有效元素数并入
无 mask；否则看它更像哪一边：接近 1 说明 mask 什么都没省，按补齐后的 BLOCK 计。

### 6.4 佐证：用 `--dump-ir` 看 mask 变成了什么

运行时加 `--dump-ir`（只编译用 `--quick --dry-run --dump-ir`），输出目录（默认 `s02_mask/results/`）
下有：

- `ir/<tag>.ttir.mlir`：编译钩子在调 bishengir 之前存下的 TTIR 原文（时钟占位符还没被换成
  clock64）。文件名是完整 tag 把 `/` 换成 `__`、`#` 换成 `_`，例如
  `s02_mask__M__simt__g1__load__b4096_dyn.ttir.mlir`。
- `ir/<tag>.<stage>`：预热 launch 时存的 `kernel.asm` 各阶段文本，例如
  `s02_mask__M__simd__g1__load__b4096_dyn.ttadapter`。阶段名以实际落盘为准：本机源码里 simd 是
  `ttir` / `ttadapter` / `mlirbc` / `bcmlir` / `npubin`，`simt_only` 只有 `ttir` 和二进制的 `npubin`。
- `compile_logs/<序号>_<tag>.log`：bishengir 的命令行和输出，里面有 SIMT VF 的私栈与寄存器数。

同一个格的五个（store 是四个）变体只有 mask 不同，直接两两 diff。

TTIR 里要看的：

1. **mask 的来源。** `tt.make_range {start = 0, end = BLOCK} : tensor<BLOCKxi32>` 之后是一条
   `arith.cmpi slt`。`dyn` 的另一个操作数必须是函数入口的 `%cut: i32`（block argument）；如果看到
   `arith.constant 1024` 这类常量，说明 `do_not_specialize` 没有生效，这一格作废。`stat_full`、
   `stat_part` 的另一个操作数是 `arith.constant`。
2. **顺序。** mask 的 `cmpi` 必须在读钟（`tt.elementwise_inline_asm "MOV $0, SYS_CNT"`）之前；
   `dyn` 里 `anchor` 的 `tt.reduce` / `arith.maximum` 应当在 `cmpi` 之后、读钟之前。
3. **load 的操作数。** `none` 是 `tt.load %ptr`；其余是 `tt.load %ptr, %mask`；只有 `dyn_other` 是
   `tt.load %ptr, %mask, %other`，其中 `%other` 来自 `arith.constant 0.000000e+00 : f32`。
   `dyn` 和 `stat_*` 的屏蔽 lane 上是后端给的未定义值。
4. **store 的操作数。** `none` 是 `tt.store %ptr, %value`；其余是 `tt.store %ptr, %value, %mask`。

TTIR 之后（simd 的 `ttadapter` 及之后的阶段；simt 如果有文本阶段）：

- `stat_full` 的 mask 有没有被折掉，load / store 是否退回与 `none` 相同的整块搬运；
- masked load / store 被降成什么：整块搬运加一次逐元素选择（多一个 UB 缓冲）、按连续有效长度的
  更短搬运、还是逐元素的谓词访存；
- masked store 有没有多出一次 GM → UB 的回读（"读回—改—写"）；
- `dyn_other` 比 `dyn` 多了什么。

把这些和同一格的 `dev_v`、`stack_bytes` / `used_regs` 对起来，就能说明差异来自哪类指令。
比如：`stat_full` 的 IR 与 `none` 相同而时间相等，`dyn` 多了一条谓词而时间也相等，就说明
"动态 mask 在这个尺寸下是免费的"。

### 6.5 自检

- simt 行必须 `pure_simt == true` 且 `clock_patched > 0`；simd 行必须 `clock_patched == 0`。
- 每个格的 `none` 和 `dyn` 必须是同一个 num_warps。
- 每遍的 load、store 两次标频的中位 rate 应当接近（同一个核钟）；脚本把每遍的 rate 都打印出来。
- `--dry-run` 只编译、不分析：每个变体的状态应是 `compiled`。

## 7 没能控制住的混杂因素

- **`dyn` 在读钟之前多了一次归约。** `anchor(m)` 是对整个 mask 求最大值的归约，在窗口之外，
  但它让所有线程在读钟那一刻对齐得更紧；`none` 只有一个 barrier。所以 `dyn / none` 的差里除了
  "访存带谓词"，还混着"读钟前最后一条指令是什么"。静态变体没有这个归约，所以 `dyn` 对 `stat_*`
  的比较里也混着它。这一项无法在现有的钉住写法下去掉。
- **钉住的强度。** `anchor` 保证 t0 的加法在操作数之后；读钟指令本身的先后要靠后端不把带副作用
  的指令提前。如果 mask 的 `cmpi` 仍被排到读钟之后，`dyn` 的窗口里就含有比较的时间，那正是这把
  尺子要量的东西之外的东西。
- **频率状态。** simd 的窗口是真实时间；simt 的 ticks 比较稳，但换算成 ns 要用 rate。结论只用
  最后一遍，同一格的变体是连着测的。
- **`cut` 是个没用上的参数。** `none`、`stat_*` 的 kernel 签名里也有 `cut`，只是不用。多传一个
  标量不进 kernel 的工作量，但让这些变体与"完全不写 cut 的 kernel"不是逐字相同的程序。
- **`stat_part` 的屏蔽 lane。** load 的 `x` 在屏蔽 lane 上未定义，sink 把它们原样写出；数据值本身
  不影响时间，但未定义值在 simd 下可能是 UB 里的旧内容。
- **sink 不带 mask。** 真实程序里 masked load 之后多半也是 masked store；这里为了只留一处差别，
  sink 一律不带 mask。sink 在窗口之外，不影响窗口，但占 UB。
- **grid > 1** 时每个程序各自计时，ppmax 取最慢的程序。
- **不同 bytes 的 num_warps 不同**（simt 是 1 / 4 / 4 / 16）。所以 simt 下只能在同一格内比变体，
  不能跨 bytes 比绝对时间；跨 bytes 的比较在 S3、S4 里做。

## 8 上机前要确认的风险

1. **`anchor()` 还没有上过机**（由 `s00_smoke.py` 先验）。本实验的 `dyn` 完全依赖它；它不成立时
   `dyn` 的窗口里会含有 mask 的计算。
2. **读钟钉住的强度**（见 §7）。上机时用 `--dump-ir` 确认 TTIR 里归约在读钟之前。
3. **masked store 在 simd 下的降法未知。** 如果编译器走"读回—改—写"，需要额外的 UB 缓冲，最大
   的格（16384 B）有可能超限而编译失败；只影响那一行。
4. **`do_not_specialize` 是否真的让 `cut` 保持运行时。** 若不生效，`dyn` 就退化成 `stat_full`，
   两者会给出相同的数；§6.4 的第 1 条能直接看出来。
5. **num_warps = 1 和 16 的 simt kernel、以及对应的标频 kernel 能否编译和运行。** 标频 kernel
   固定 BLOCK = 8，在 16 个 warp 下元素比线程少，属于退化配置；W = 4 时它本来就是这样的
   （8 / 128），预期没问题，但要看三个 num_warps 标出来的 rate 是否一致。
6. **编译量。** 90 个编译变体，第 1 遍要 8 ~ 45 分钟。
7. **额外的编译标志。** 结果行里有 `auto_blockify_loop` 和 `super_block_factor`；协调方实测带时钟
   占位符的 simt kernel 本来就会带 `--enable-auto-blockify-loop`。本实验没有循环，预期没有影响，
   但如果不同 num_warps 下这个标志不一致，要在读数时注明。
