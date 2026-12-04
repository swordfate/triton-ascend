> **更正（2026-11-27，上机后）**：simt 下第一次读钟 t0 会被编译器下沉到窗口操作之后（clock64 是纯函数，
> 结果在窗口之后才被用到）。窗口里 load 之后还有 store 的 kernel 受影响：本实验 simt 的
> store 变体 在第 1、3 轮（chain_20261127_1016 / _1115）里量到的只是"barrier 等待"的时间，数据作废。
> 修法是读完 t0 立刻 `tl.store(TIME + pid * 2, t0)`，所有 kernel 已改。另外默认改为 4 遍测量，
> 分析时每个格子取各遍里中位数最小的一遍（共享卡上别的进程会成片拖慢 launch）。
> 详见 `../README.md`"写脚本时已经踩过的坑"和 `../FINDINGS.md` §11.1。第 4 轮起是有效数据。

# S7 设计说明：循环里的 load——迭代次数、携带依赖、普通 / grid-stride 寻址

> **编译检查（2026-11-27，37 卡，`--dry-run`，只编译不启动）**：默认取值加 `--grids 1 56`（含 grid-stride 寻址的变体）共 24 个变体全部编过，0 失败。
> **溢出策略（2026-11-27 决定）**：寄存器溢出到私栈（stack_bytes > 0）但能跑的点保留并参与结论，只在表里标出；编不过或运行出错的点跳过。脚本已按此改好；下文若有"溢出行排除 / SPILL 不参与"的说法，以本行为准。
> **没有在任何 NPU 上启动过。** 下面的状态段是编写当时的记录，其中"没有编译过"一条已由本行更新。


> 脚本：`s07_loop.py`。
> 状态：本地用 CPython 3.11 做过语法编译；用假的 torch / triton 在**真实的** `ldst_common` 上把宿主代码
> 从头到尾跑过（默认取值、`--quick`、`--dry-run`、多 grid / 多 num_warps、`--residency hot`、注入的
> launch 失败、注入的溢出、非法参数），拟合能还原注入的已知模型；分析函数另用手工算好期望值的行直接
> 测过。协调方报告在真实工具链上 `--dry-run --quick` 12/12 个变体编过、无溢出。
> **没有在任何 NPU 上运行过。**

## 1 问题

线上的 kernel 以"循环 + 累加依赖"为主（FINDINGS §1：Q4 的 120 个 kernel 里普通循环 81 个、
grid-stride 58 个，动态循环里累加依赖占 71%）。costmodel 要预测"循环里的一段连续 load"，
打算拟合成 T(k) = a + b·k（F13），但有三件事没有定：

1. 迭代次数 k 是只通过 b·k 起作用，还是另有效应（流水填充、L2）；
2. 循环有没有携带依赖（`acc += load`）是否改变每次迭代的代价（F12，背后是"在飞的访存数"）；
3. 普通寻址和 grid-stride 寻址能不能合并（F11）。

做法：每个迭代读一段连续的 E 个 fp32，**窗口包住整个循环**，比较不同循环体下的 window(k)。
load 本身（tile、连续性、dtype）在所有变体里完全一样，变的只是循环体里对 load 结果做什么。

## 2 变体表

只有一个 kernel `s07_loop_kernel`，`VARIANT`、`ADDR`、`E` 是 constexpr 开关，开关之外的代码
所有变体逐字共用；编译出来的每个变体等同于一份手写的 kernel。窗口骨架：

```
pid = program_id；lane = arange(0, E)
acc = zeros([E], fp32)；s = -1.0e30
debug_barrier
t0 = clk()
for i in range(k):                      # k 是运行时标量（do_not_specialize）
    base = pid*k + i  或  i*num_programs(0) + pid
    p = X + base*E + lane
    <变体语句>
debug_barrier
t1 = clk()
store(OUT + pid, s)  或  store(OUT + pid*E + lane, acc)     # sink
两个 TIME 槽
```

| 变体 | 与对照的唯一差别（`p = ...` 之后的那一条语句） | 说明 |
|---|---|---|
| pure | `acc = tl.load(p)` | 对照。每轮覆盖，轮与轮之间、load 与 load 之间没有依赖 |
| use | `acc = tl.load(p) + 1.0` | 当轮立即使用，不跨迭代 |
| carry | `acc += tl.load(p)` | 累加型循环携带依赖，线上最常见 |
| nomem | `acc = acc * 1.0` | 完全不访存：循环自身开销的下界 |
| store | `x = tl.load(p); tl.store(Y + base*E + lane, x + 1.0)` | 每轮独立的 load → 算 → store |
| scalar | `x = tl.load(p); s = tl.maximum(s, tl.max(x, axis=0))` | 携带的是一个标量（running max） |

对照关系：pure 是对照，use、carry、nomem、store、scalar 都与它比。sink：scalar 存 `s`，
其余存 `acc`（store 变体的 acc 没被循环改过，存出去的是 0，只是为了各变体的骨架一致；
它的 load 结果由窗口内的 Y store 用掉）。

寻址（`ADDR`，constexpr）：

| 寻址 | `base` | 什么时候跑 |
|---|---|---|
| plain | `pid*k + i` | 所有 grid |
| stride | `i*num_programs(0) + pid` | 只在 grid ≠ 1 时，且只给 store、carry 两种变体加跑 |

grid = 1 时 `num_programs(0) = 1`，两种寻址算出的地址序列完全相同，所以只跑 plain。

## 3 固定量清单

- **kernel 源码**：只有 `s07_loop_kernel` 一份；`VARIANT`、`ADDR`、`E` 是 constexpr，分支在编译期裁掉。
- **窗口**：barrier → 读钟 → 整个循环 → barrier → 读钟。循环体内没有 barrier，没有读钟。
- **load 本身**：每次迭代一段连续的 E 个 fp32，无 mask。simd 取 E = 1024（4KB）；simt 取
  E = 8·32·num_warps（每线程 8 个元素，I = 8；num_warps = 4 时 E = 1024）。
- **k 是运行时标量**（`do_not_specialize=["k"]`）：换 k 不重新编译，k = 1 与 k = 64 跑的是同一份循环。
- **acc、s** 都在窗口前初始化：各变体里用不到的那个是常量，不产生代码。
- **窗口里没有需要钉住的操作数**：窗口内唯一由运行时量算出的操作数是地址（`base`、`p`），
  它依赖循环变量 i，只能在循环里算。不依赖 i 的部分（`pid*k`）是循环不变量，会被编译器提到循环外，
  但仍在窗口之内，计入截距 a。六个变体都一样，所以没有用 `anchor`。
- **grid**：默认 1；`--grids` 可给多个。**num_warps**：simt 默认 4，只接受 ≤ 32 的 2 的幂（README 检查单第 5 条：
  I = 8 时只有 num_warps ≤ 32 才保证不溢出），更大的值打一行说明后不跑。simd 不看 num_warps。
- **缓冲与切片**：每次 launch 按 X、Y、OUT 的顺序取切片，长度分别是 grid·k·E、grid·k·E、grid·E。
  不写 Y 的变体也照样取 Y 的切片，这样每个变体每次 launch 从数据池里取走的段数、长度、顺序完全一样。
- **数据驻留**：默认 cold（`--residency` 可改）。
- **launch 次数**：每个变体每遍 `--warmup`（默认 2）+ `--n-launch`（默认 10）次；遍数 `--passes`（默认 2）。
  第 1 遍边编译边测，只作参考；结论只用最后一遍。
- **标频**（simt）：每一遍开头、每个 grid，在 num_warps = 4 下标一次 load、一次 store；换算用 load 的 rate。
  两个 rate 都写进 JSONL 的头部。只跑 simd（`--modes simd`）时不标频。
- **溢出**：`stack_bytes > 0` 的变体标 SPILL，不进拟合，也不进任何比较。

## 4 取值网格

| | mode | num_warps | grid | k | 变体 / 寻址 | 要编译的变体数 |
|---|---|---|---|---|---|---|
| 默认 | simd、simt | 4 | 1 | 1, 2, 4, 8, 16, 32, 64 | 6 个变体 × plain | 6 + 6 = **12** |
| `--quick` | simd、simt | 4 | 1 | 1, 4, 16 | 6 个变体 × plain | 12（编译的变体与默认相同） |
| `--grids 1 56` | simd、simt | 4 | 1、56 | 同默认 | grid = 56 加 store、carry × stride | simd 6 + 2，simt 每个 grid 6（+2）→ **22** |
| `--num-warps 1 4 16` | simd、simt | 1、4、16 | 1 | 同默认 | 6 个变体 × plain | 6 + 6×3 = **24** |
| 两者合用 | simd、simt | 1、4、16 | 1、56 | 同默认 | | simd 8 + simt (6 + 8)×3 = **50** |

- k 是运行时标量，不触发重编译，所以 7 个 k 只对应一份编译产物。
- `--dry-run` 下 k 列表自动缩成一个值（同样是因为 k 不影响编译）。
- 默认 12 次编译（约 1~6 分钟）；每遍 84 个配置（2 种模式 × 6 个变体 × 7 个 k）× 12 次 launch
  （`--warmup` 2 + `--n-launch` 10），两遍共 2016 次 launch。

## 5 预测

- **pure ≤ use ≈ carry**。carry 和 use 的 load 地址都不依赖上一轮的数据，携带依赖只决定
  "下一条 load 能不能在上一条的结果回来之前发出"（FINDINGS 的 P7）。如果编译器 / 硬件允许提前发出，
  三者的 b 一样；只有在必须等到结果才能发下一条的情形下（warp 少、没有软件流水）carry、use 才会慢。
- **nomem 给出循环自身开销的下界**：其余变体的 b 都不小于 b_nomem。
- **window(k) 近似线性**：k ≥ 4 的点拟合残差小；k = 1 的 window/k 明显大于 b（截距没有摊薄）。
- **plain 与 stride 的 b 一致**：两种寻址下每次迭代都是一段同样的连续 tile，迭代之间的地址间隔
  只是二阶效应（F11 的先验）。grid = 1 时两者本来相同。
- simt 与 simd 各自单独下结论，不互相比。

## 6 判据

数据来自 `results/s07_loop_<时间>.jsonl`。用到的行字段：`status`、`pass_idx`、`mode`、`grid`、`num_warps`、
`k`、`variant`、`addr`、`ppmax_ns`、`stack_bytes`、`used_regs`。

1. **取哪些行**：`status == "ok"` 且 `pass_idx == _header.passes − 1` 且 `stack_bytes` 不大于 0
   （simd 行没有私栈报告，`stack_bytes` 为 null，照用）。simt 行的 `stack_bytes` 为 null 说明没有拿到
   私栈报告、溢出检查对它没有生效，脚本会打一行 WARN；看到这行 WARN 先不要下结论。
2. **拟合**：对每个 (mode, grid, num_warps, variant, addr) 组，用 k ≥ 4 的点做最小二乘
   window = a + b·k，window 取 `ppmax_ns`：
   b = (n·Σk·w − Σk·Σw) / (n·Σk² − (Σk)²)，a = (Σw − b·Σk) / n。同时打印最大残差。
3. **每迭代时间**：window/k，每个 k 各列一个。
4. **依赖类型有没有影响**（同一 (mode, grid, num_warps) 组内，plain 行）：
   Δ(v) = (b_v − b_pure) / b_pure，v ∈ {use, carry, store, scalar}。|Δ| < 5% 记为无差别。
5. **循环开销的下界**：所有变体的 b ≥ b_nomem × (1 − 5%)。不成立的变体单独列出。
6. **寻址有没有影响**（只在 grid ≠ 1 时有数据）：Δ_stride(v) = (b_{v,stride} − b_{v,plain}) / b_{v,plain}，
   v ∈ {store, carry}。|Δ_stride| < 5% → 两种寻址合并；否则保留为因子。
7. **阈值**：5%（FINDINGS §6 的口径是"噪声地板的 2 倍与 5% 取大"，S0.1 的噪声地板更大时要调大）。
8. b − b_nomem 作为辅助列给出：扣掉循环自身开销后每次迭代的访存代价（含地址运算，见第 7 节）。

b_nomem 接近 0 时第 5 条恒成立（见第 7 节第 2 条），这时它不提供信息。

## 7 没能控制住的混杂因素

- **地址运算在窗口里**：`base`、`p` 每个迭代算一次。依赖 i 的部分（一次加法、一次乘法、指针加法）
  计入 b，所有访存变体一样；不依赖 i 的 `pid*k` 计入 a。所以 b − b_nomem 里含有地址运算。
- **nomem 测到的是"编译器留下的循环"**：`p` 在 nomem 里没有被用到，地址运算是死代码会被删掉；
  `acc * 1.0` 是常量折叠；循环体可能完全为空，甚至整个循环被删掉（窗口里只剩 barrier 和读钟）。
  这时 b_nomem 接近 0，下界成立但很松。
- **store 变体**每个迭代多算一次 Y 的地址、多一次 `x + 1.0`，b_store 里含这些。
- **scalar 变体**每个迭代多一次块内归约 `tl.max`（simt 下含跨 warp 同步）和一次 `maximum`。
  b_scalar 与 pure 的差主要是归约的代价，不能单独归因于"标量携带依赖"。
- **编译器的调度没有控制**：simd 的 multibuffer 默认开、simt 的 AutoBlockify 默认开、软件流水与否
  都没有开关。变体之间的差别里包含了编译器对不同循环体的不同调度——这正是要测的东西，
  但结论只对"这个编译器、这些开关"成立。
- **plain 对 stride 的差里含寻址运算的差**：stride 每个迭代多一次乘法（i × num_programs）。
  grid = 56 时两种寻址让 56 个程序在同一时刻访问的地址分布不同（plain：各占一段；stride：
  所有程序同一轮挤在同一个连续区）。这是寻址方式固有的，分不开。
- **取了但没碰的切片**：不写 Y 的变体也取 Y（第 3 节）。默认配置下整个进程只消耗几十 MB，1GB 的池
  根本不会绕回。只有大配置（`--grids 56` 配大 k 或多个 num_warps）才会绕回：只读 X 的变体每次
  launch 只碰到取走的一半，同一个切片两次使用之间隔开的流量约是池的一半（约 500MB），
  仍远大于 L2；只有把池改回 256MB 时这个间隔才会降到约等于 L2（128MB），"冷"就不再有保证。
- **grid = 56 时 ppmax 取 56 个程序里最慢的那个**：跨程序的 L2 / HBM 争用算在里面。
- **频率**：simt 的 ns 依赖每一遍开头标出来的 rate；两遍之间 rate 可能漂移（每个 rate 都写进了
  JSONL 头部，带 `pass_idx`）。卡在深闲频态（rate < 1000 tick/µs）时脚本会提示，这时的绝对时间
  只对该频态成立。
- **第 1 遍的编译间隔**：结论只用最后一遍。

## 8 上机前要确认的风险

- **`tl.num_programs(0)`**（stride 寻址）在 triton-ascend 的 simd 和 simt_only 下的降法没有单独验证过。
  默认的 `--dry-run` 不包含 stride 变体，上机前先跑一次 `--grids 1 56 --dry-run`。编不过会记成
  error 行，不影响其它变体。
- **真实工具链只检查过默认取值**：`--dry-run --quick` 12/12 编过，编译的变体与完整取值相同。
  `--num-warps 1 16` 和 grid = 56 的变体没有在真实工具链上编过。
- **simt 下动态循环 + E = 1024 的溢出**：按溢出边界表（num_warps ≤ 32、I = 8）应当没有溢出，
  协调方的 dry-run 也报告无溢出；上机后以结果行的 `stack_bytes == 0` 为准。
- **scalar 变体的数值**：`s = -1.0e30` 加循环里的 `tl.maximum(s, tl.max(x, axis=0))` 是循环携带的标量，
  编译检查确认能编过，但算出来的数没有验证过。数据在 [0, 1)，OUT 里存的应当是全体元素的最大值
  （≥ 0 且 < 1）；想核对的话上机后读一下 OUT。
- **`pid*k` 是否真的被提到循环外**：只影响截距 a，不影响 b 和所有比较；用 `--dump-ir` 可以看。
- **i32 索引**：grid·k·E 最大 56 × 64 × 4096 ≈ 1.5×10⁷，远小于 2³¹，不会溢出。
- **显存**：数据池 1GB；最大配置（grid = 56、k = 64、num_warps = 16）每次 launch 读 58.7MB、写 58.7MB。
- **阈值 5% 没有用噪声地板校准**；b 是 5 个点的拟合值，单点的噪声会被摊薄一些。
- 脚本本身只做过本地语法检查和假环境下的控制流自检；运行时的显存、标频、耗时都没有在机上看过。
