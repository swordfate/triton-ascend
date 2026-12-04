> **更正（2026-11-27，上机后）**：本文件里凡是写 `t0 = clk() + anchor(x)` 的地方，现在的脚本都是
> `t0 = clk()`。anchor 对整个张量求最大值，编译出来是**先读钟、后归约**，归约落在计时窗口里
> （只有 x 是 fp32/fp16/bf16 时才留下，整数和 bool 会被常量折叠掉）。操作数在第一个 barrier
> 之前算好就够了，anchor 已从共享模块和所有 kernel 里删除。详见 `../README.md`"踩过的坑"第 2 条。
> 第 1 轮（chain_20261127_1016）的 issue / sustained / readback / load_ref_hot 都带 anchor，数据作废。第 4 轮（chain_20261127_1250，4 遍）起是有效数据。

# S9 设计说明：store 的"代价"指什么——发射、读回（含排空）、连续写

> **编译检查（2026-11-27，37 卡，`--dry-run`，只编译不启动）**：完整取值 35 个变体全部编过，0 失败，0 溢出（另有 2 个按设计跳过：16384 B 配 num_warps = 4 时每线程 32 个元素）。
> **溢出策略（2026-11-27 决定）**：寄存器溢出到私栈（stack_bytes > 0）但能跑的点保留并参与结论，只在表里标出；编不过或运行出错的点跳过。脚本已按此改好；下文若有"溢出行排除 / SPILL 不参与"的说法，以本行为准。
> **没有在任何 NPU 上启动过。** 下面的状态段是编写当时的记录，其中"没有编译过"一条已由本行更新。


> 脚本：`s09_store_semantics.py`。
> 状态：本地用 CPython 3.11 做过语法编译；用假的 torch / triton 在**真实的** `ldst_common` 上把宿主代码
> 从头到尾跑过（默认取值、`--quick`、`--dry-run`、`--grids 1 56`、`--k 4`、只跑 simd、注入的 launch 失败、
> 注入的溢出、模拟"预热 load 被合并"、非法参数）；分析函数另用手工算好期望值的行直接测过。
> 真实工具链上的 `--dry-run` 还没有做：S8 那次崩溃的元数据键同名问题（`kernel`，已改名 `kind`）
> 在这个脚本里也有，等协调方重跑。**没有在任何 NPU 上运行过。**

## 1 问题

已经知道 simt 下 store 的双 barrier 窗口只是**发射**窗口：store 64KB 的窗口是 329 ns，而 profiler
看到的整核时长是 µs 级（FINDINGS §3、方法文档 §2.5）。那么 costmodel 该预测哪一个量
（FINDINGS 的 D2：发射窗口、含排空、还是整核时长）？要回答它，先把三个量分开测出来：

- **issue**：只发射一条 store 的窗口；
- **drain**：一条 store 写下去，到能读回来为止要多久；
- **sustained**：K 条背靠背 store 的稳态代价。

simd 下的预期不同：barrier 会等 MTE3 做完，所以 issue 里应当已经含了写的时间，"发射"和"能读回"
只差一次读。

## 2 变体表

五个 kernel，窗口骨架与语句顺序相同（pid → offs → v → barrier → t0 → 窗口内的操作 → barrier → t1
→ 窗口外的 sink → 存 TIME），只有窗口内的操作和随之而来的 sink 不同。
`v = (offs + 1).to(tl.float32)` 在窗口外算好；凡是窗口里要写 v 的变体，读钟都写成 `t0 = clk() + anchor(v)`。

| 变体 | 与对照（issue）的唯一差别 | 说明 |
|---|---|---|
| issue | 窗口内：`tl.store(D + offs, v)` | 对照：只发射一条 store |
| sustained | 窗口内换成 `for j in tl.static_range(K): tl.store(D + j*BLOCK + offs, v)`；`offs` 从 `pid*K*BLOCK` 起 | K 次背靠背 store，写同一个 v，地址互不重叠 |
| readback | 窗口内在 store 之后加 `x = tl.load(D + offs)`；窗口外加 sink `tl.store(OUT + offs, x)` | 写完立刻读回 |
| load_ref | 窗口内只有 `x = tl.load(D + offs)`；窗口外加 sink `tl.store(OUT + offs, x)`；没有 v，`t0 = clk()` | 参照：**冷**读同样大小的一段。只作参照，不拿来减 readback |
| load_ref_hot | 同 load_ref，另加：第一个 barrier 之前先把同一批地址读一遍（`w = tl.load(D + offs)`），`t0 = clk() + anchor(w)`，窗口外多一个 sink `tl.store(WARM + offs, w)` | 参照：**热**读 |

**为什么参照必须是热读。** readback 里那条 load 读的是窗口里刚被 store 写过的地址，这些行已经在
L2 / 写通路上，按构造就是热读。原来的冷参照（load_ref）读的是 HBM 上的数据，比热读慢；
`readback − load_ref` 里混着"store 到 load 的周转"和"热读减冷读"两件事，差值可能偏小甚至为负。
所以估计排空用的是 `drain_est = readback − load_ref_hot`。

**drain_est 仍然不是纯粹的写排空时间**：它里面还含着 store→load 的转发 / 往返延迟，
是"到能读回为止"的**上限式**估计。冷参照 load_ref 保留在表里，只用来对照"冷读同样大小要多久"。

## 3 固定量清单

- **窗口**：barrier → 读钟 → 窗口内的操作 → barrier → 读钟。readback 里 store 与 load 之间没有 barrier。
- **钉住**：issue、sustained、readback 用 `t0 = clk() + anchor(v)`；load_ref 没有 v，`t0 = clk()`；
  load_ref_hot 用 `t0 = clk() + anchor(w)`——窗口里的 load 和预热的 w 之间没有数据依赖，不钉住的
  话读钟可能排在预热的读数据回来之前，窗口里就混进了预热 load 的尾巴。
  readback 与 load_ref_hot 之间唯一的骨架差别就是 readback 多了 v 和它的 anchor（两者都把读钟
  钉在一个窗口外已经读好 / 算好的操作数之后）。
- **dtype 与大小**：fp32；每次 store 的字节数 b ∈ {1024, 4096, 16384}，BLOCK = b / 4 个元素。
  simd 的 tile 最大 16KB（上限 128KB）。
- **simt 的每线程元素数**：I = (b/4) / (32·num_warps)，要求 1 ≤ I ≤ 8，且 num_warps ≤ 32
  （README 检查单第 5 条）。不满足的 (b, num_warps) 在编译之前就跳过，打一行说明，并记一行
  `status = "skipped_precheck"`；num_warps > 32 的值打一行说明后不跑。
- **缓冲与切片**：每个 kernel 每次 launch 都按 D、OUT（、WARM）的顺序从 slicer 取切片。
  - D 的长度只有 sustained 不同：grid·K·BLOCK（它全写到）；其余四个都是 grid·BLOCK。
    **这是变体之间 D 的切片长度唯一不同的地方。**
  - WARM 只有 load_ref_hot 取，紧跟在 OUT 之后，长度与 OUT 相同（grid·BLOCK）。
  - issue、sustained 不写 OUT，但照样传、照样取切片，各变体的缓冲才一致。
- **sustained 的地址**：每个程序占连续的 K·BLOCK 个元素（`offs` 从 `pid*K*BLOCK` 起，
  第 j 条 store 再偏移 `j*BLOCK`），所以一个程序内 K 块互不重叠，程序之间也不重叠。
  （早先的写法是 `offs = pid*BLOCK` 再偏移 `j*BLOCK`，grid > 1 时相邻程序会写同一段地址，
  已经改掉。）
- **K** 是 constexpr，默认 8（`--k`，1~64）。
- **grid**：默认 [1]（`--grids` 可给多个）。
- **数据驻留**：默认 cold（`--residency` 可改）。
- **launch 次数**：每个变体每遍 `--warmup`（默认 2）+ `--n-launch`（默认 10）次；遍数 `--passes`（默认 2）。
  第 1 遍边编译边测，只作参考；结论只用最后一遍。
- **标频**（simt）：每一遍开头、每个 grid，在 num_warps = 4 下标一次 load、一次 store；换算用 load 的 rate。
  两个 rate 都写进 JSONL 的头部。只跑 simd 时不标频。
- **溢出**：`stack_bytes > 0` 的格子标 SPILL，不进任何数；依赖它的差值也不算。

## 4 取值网格

simt 默认 `--num-warps 4 16`，让三种字节数都有不溢出的组合：

| bytes | W = 4 | W = 16 |
|---|---|---|
| 1024 | I = 2 | I = 0.5，跳过 |
| 4096 | I = 8 | I = 2 |
| 16384 | I = 32，跳过 | I = 8 |

| | mode | grid | bytes | K | 要编译的变体数 |
|---|---|---|---|---|---|
| 默认 | simd、simt | 1 | 1024, 4096, 16384 | 8 | simd 3×5 + simt 4×5 = **35** |
| `--quick` | simd、simt | 1 | 4096 | 8 | simd 5 + simt 2×5 = **15** |
| `--grids 1 56` | simd、simt | 1、56 | 同默认 | 8 | simd 15 + simt 20×2 = **55** |
| `--k 4` | simd、simt | 1 | 同默认 | 4 | sustained 要重编，总数仍是 35 |

- **16384 B 是在 W = 16 上测的**，1024 B 和 4096 B 在 W = 4 和 W = 16 上都有。
  不同 W 组之间**不能直接比**（同样的字节数处在不同的 I 下），只能在同一个 (mode, grid, W) 组内比。
  分析表按 (mode, grid, W) 分组。
- 默认 35 次编译（约 3~18 分钟）；每遍 35 个变体 × 12 次 launch，两遍共 840 次 launch。
- `--dry-run` 编译的变体与正式运行相同。

## 5 预测

- **simd**：barrier 等 MTE3 做完，所以 issue 已经是整块写完的时间；
  readback ≈ issue + load_ref_hot，即 drain_est − issue ≈ 0（差的 5% 以内）；
  sustained/K ≤ issue（固定开销被摊薄，MTE3 流水起来）。
- **simt**：barrier 只等到发射，issue 小；readback − load_ref_hot 明显大于 issue，
  即写下去之后到能读回还有一段（drain_est − issue 超过 issue 的 5%）；sustained/K 是发射吞吐。
- load_ref_hot < load_ref（同样的地址已经在 L2 里）。
- issue、readback、两个参照都随字节数增长。
- **数据不是这样，就照实报告。** 例如 simd 下 readback 远大于 issue + 热读，说明 barrier 并没有等到
  能读回；simt 下 drain_est ≈ issue，说明写下去立刻就能读回。

## 6 判据

数据来自 `results/s09_store_semantics_<时间>.jsonl`。用到的行字段：`status`、`pass_idx`、`mode`、`grid`、
`num_warps`、`bytes`、`I`、`kind`（kernel 名）、`K`、`ppmax_ns`、`stack_bytes`、`used_regs`。

1. **取哪些行**：`status == "ok"` 且 `pass_idx == _header.passes − 1` 且 `stack_bytes` 不大于 0。
   simt 行的 `stack_bytes` 为 null 说明没有拿到私栈报告、溢出检查对它没有生效，脚本会打一行 WARN；
   看到这行 WARN 先不要下结论。
2. 对每个 (mode, grid, num_warps, bytes) 记：issue = T(issue)，sust = T(sustained) / K，rb = T(readback)，
   cold = T(load_ref)，hot = T(load_ref_hot)，T 取 `ppmax_ns`。
3. **drain_est** = rb − hot。
4. **issue 里含不含排空**：rel = (drain_est − issue) / issue。
   - |rel| ≤ 5%：readback ≈ issue + 热读，issue 里已经含了"写到能读回"的时间；
   - rel > 5%：发射之外还要再等 drain_est − issue 才能读回，"发射窗口"和"能读回"是两个量；
   - rel < −5%：readback 比 issue + 热读还快（store 与 load 之间有重叠，或者参照的口径不对）。
5. **摊薄倍数**：sust / issue（描述性，不设阈值）。
6. **参照的一致性**：表里给出 readback − cold（**不作 drain**）和 hot − cold；后者应当是负的。
7. **参照的可靠性——两条报警**（任一条触发，这一行 / 这一组的 drain_est 不用）：
   - 热参照不到冷参照的 25%；
   - 组内最大字节数 ≥ 4 倍最小字节数时，最大字节的热参照不到最小字节的 1.1 倍
     （窗口几乎不随字节数变化，说明预热的那条 load 被编译器合并或删掉，窗口里已经没有 load）。
   第一条触发时这一行的判定直接写成"作废"。
8. **对 D2 的含义**：simt 下若 rel > 5%，模型必须明确选"发射"还是"能读回"之一；simd 下若 |rel| ≤ 5%，
   对同一块数据这两个口径只差一次热读的时间。
9. **阈值**：5%（FINDINGS §6 的口径是"噪声地板的 2 倍与 5% 取大"，S0.1 的噪声地板更大时要调大）。

## 7 没能控制住的混杂因素

- **drain_est 是上限式估计**：里面有 store→load 的转发 / 往返延迟，不只是把数据写到能被读到的时间。
- **两种"热"不完全一样**：readback 的行是刚被本程序**写**过的；load_ref_hot 的行是刚被本程序**读**过的。
  写分配之后的行状态可能与只读过的不同。
- **readback 里 store 与 load 背靠背**：两条指令在同一队列里排队的时间也在窗口里。
- **issue 的含义在两种模式下不同**：simd 下 barrier 等的是 MTE3 完成，simt 下只等到发射。
  两个模式的 issue 不能互相比。
- **sustained 可能被编译器合并**：K 条 store 写同一个 v、地址是编译期常量偏移，simd 下编译器可能把相邻的
  store 合并成一条大 store。若被合并，sustained/K 是"一条大 store 的单位成本"，不是"K 条背靠背 store
  的稳态"。用 `--dump-ir` 数 store 的条数可以确认。
- **sustained 的 v 与其它变体的数值不同**（`offs` 多了 K 倍），不影响时序；它的 D 切片也更长（第 3 节）。
- **热参照的预热 load 在窗口之外，但会把数据搬进 UB / 寄存器**，可能改变窗口内 load 的缓冲区排布；
  readback 里 store 占用的 UB 与之类似但不完全相同。
- **grid > 1 时**sustained 的各程序写得都不重叠（第 3 节），但 56 个程序仍共享写带宽；ppmax 取最慢的程序。
- **地址对齐**：切片按 512B 对齐，BLOCK ≥ 1KB，每次 store 至少 512B 对齐；更大的对齐随切片起点变化。
- **频率**：simt 的 ns 依赖每一遍开头标出来的 rate；两遍之间可能漂移（每个 rate 都写进了 JSONL 头部，
  带 `pass_idx`）。卡在深闲频态（rate < 1000 tick/µs）时脚本会提示。
- **第 1 遍的编译间隔**：结论只用最后一遍。

## 8 上机前要确认的风险

- **真实工具链上的编译还没做**（元数据键同名的问题已修，等重跑）。以下写法在 README 的编译检查清单里
  没有逐条点名：`tl.static_range(K)` 循环里是 store（清单点名的循环是 load）；第一个 barrier 之前的
  预热 load；`WARM` 这个多出来的输出缓冲。
- **预热 load 与窗口内的 load 被合并**（最要紧的一条）：两条 load 地址相同、中间没有写，若编译器把它们
  当成同一条，窗口里就没有 load，drain_est 会被高估 issue 那么多。第 6 节第 7 条的两条报警是兜底；
  上机后用 `--dump-ir` 确认 `s09_store_load_ref_hot` 里有两条 load。
- **readback 里的 load 被编译器转发**（直接拿 store 的值当 load 结果）：表现为 readback ≈ issue、
  drain_est ≤ issue。同样用 `--dump-ir` 确认 readback 里 store 和 load 都在。
- **sustained 的 store 被合并**：见第 7 节。
- **溢出**：这些 kernel 比 copy 形式多存活几个值（readback 有 v 和 x，load_ref_hot 有 w 和 x）。
  溢出边界表不是按它们测的，上机后以结果行的 `stack_bytes == 0` 为准。
- **编译量**：默认 35 次，`--grids 1 56` 55 次。
- **显存**：数据池 1GB；sustained 的 D 切片是 grid·K·BLOCK，grid = 56、16384B、K = 8 时是 7.3MB。
- **阈值 5% 没有用噪声地板校准**；1024B 的窗口很短，固定开销占比大。
- 脚本本身只做过本地语法检查和假环境下的控制流自检；运行时的显存、标频、耗时都没有在机上看过。
