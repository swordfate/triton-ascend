# S8 设计说明：计算与访存的叠加规则（可加还是重叠）

> **编译检查（2026-11-27，37 卡，`--dry-run`，只编译不启动）**：完整取值 22 个变体全部编过，0 失败。
> **溢出策略（2026-11-27 决定）**：寄存器溢出到私栈（stack_bytes > 0）但能跑的点保留并参与结论，只在表里标出；编不过或运行出错的点跳过。脚本已按此改好；下文若有"溢出行排除 / SPILL 不参与"的说法，以本行为准。
> **没有在任何 NPU 上启动过。** 下面的状态段是编写当时的记录，其中"没有编译过"一条已由本行更新。


> 脚本：`s08_compute.py`。
> 状态：本地用 CPython 3.11 做过语法编译；用假的 torch / triton 在**真实的** `ldst_common` 上把宿主代码
> 从头到尾跑过（默认取值、`--quick`、`--dry-run`、多个 num_warps、`--c` 里不给 0、只跑 simd、注入的
> launch 失败、注入的溢出、非法参数）；注入一个严格可加的模型时，自检通过、C = 4/16/64 被判为"像可加"；
> 分析函数另用手工算好期望值的行直接测过。真实工具链上的 `--dry-run` 还没有通过：第一次因为结果行的
> 元数据键 `kernel` 与 `Runner.run` 的参数同名而崩溃，已改名 `kind`，等协调方重跑。
> **没有在任何 NPU 上运行过。**

## 1 问题

真实的循环体里，load 后面总跟着计算（逐元素、块内归约、dot）。costmodel 需要一条规则：
一段循环的时间是把 load 和计算**加起来**，还是取两者的**最大值**（FINDINGS 的 F15）。simd 下这取决于
MTE 与向量流水能不能重叠（有没有 UB 多缓冲，P4）；simt 下取决于 warp 数和有没有软件流水（P7）。

做法：固定 load（每个迭代读一段连续的 fp32），把计算量参数化成 C 步逐元素乘加链，
量出"只算""只读""又读又算"三个时间，看第三个能不能由前两个推出来：

- 可加：T_full ≈ T_load_only + (T_compute_only(C) − T_compute_only(0))；
- 重叠：T_full ≈ max(T_load_only, T_compute_only(C))。

**本实验故意没有 store**：窗口里多一条 store 就多出一个没被控制的访存。所以结论只覆盖
"load 与计算怎样叠加"，不含 store。

## 2 变体表

三个 kernel `s08_compute_only`、`s08_load_only`、`s08_full`，签名相同、语句顺序逐句相同：

```
pid = program_id；lane = arange(0, E)
s = 0.0
debug_barrier
t0 = clk()
for i in range(k):                      # k = 16，运行时标量（do_not_specialize），每次都用 16 启动
    <y 的来源，三个 kernel 只在这一行不同>
    s += tl.sum(y, axis=0)              # 标量 sink：每个迭代把 y 归约成一个数累加进 s
debug_barrier
t1 = clk()
store(OUT + pid, s)                     # s 在窗口外存出去
两个 TIME 槽
```

计算链是独立的 jit 函数 `s08_chain(y, C)`：
`for s in tl.static_range(C): y = y * (1.0 + 0.001 * s) + (0.001 * s)`。C 是 constexpr，C = 0 时原样返回。

| kernel | y 的来源（唯一的差别） | 说明 |
|---|---|---|
| compute_only | `y = s08_chain((lane + i).to(tl.float32), C)` | 不访存，只有计算 |
| load_only | `y = tl.load(p)`，`p = X + (pid*k + i)*E + lane` | 只读；**只会以 C = 0 运行** |
| full | `y = s08_chain(tl.load(p), C)` | 读 + 算 |

对照关系：没有单独的对照变体。每个 C 上的 full 与"由 load_only 和 compute_only 推出的两个预测"比；
另外有两处自身对照：full(0) 对 load_only（同一段代码，自检），compute_only(C) 对 compute_only(0)
（计算链的增量）。

- `load_only` 的签名里也有 `C`，只是为了与另外两个 kernel 一致，函数体不用；脚本只给它 C = 0。
- `compute_only` 不算地址：它没有任何访存，地址在它里面是死代码。
- 三个 kernel 拿到同样的缓冲：compute_only 不读 X，但照样取 X 的切片，切片顺序就一致了。

## 3 固定量清单

- **循环**：runtime 循环，k = 16，`do_not_specialize=["k"]`，所有 launch 都用 16。
- **骨架与 sink**：三个 kernel 的 barrier、读钟位置、`s += tl.sum(y, axis=0)`、`store(OUT + pid, s)` 完全相同。
- **计算链**：`s08_chain` 只有一份定义，compute_only 和 full 调的是同一个函数。
- **load**：每个迭代一段连续的 E 个 fp32，无 mask，地址是 plain 的（`pid*k + i`；grid = 1）。
  simd 取 E = 1024（4KB）；simt 取 E = 8·32·num_warps（每线程 8 个元素，I = 8；num_warps = 4 时 E = 1024）。
- **grid 固定为 1**。
- **num_warps**：simt 默认 4，只接受 ≤ 32 的 2 的幂，更大的值打一行说明后不跑（README 检查单第 5 条）。
- **缓冲与切片**：每次 launch 按 X、OUT 的顺序取切片，长度分别是 16·E 和 grid（每个程序存一个标量）。
- **数据驻留**：默认 cold（`--residency` 可改）。
- **launch 次数**：每个变体每遍 `--warmup`（默认 2）+ `--n-launch`（默认 10）次；遍数 `--passes`（默认 2）。
  第 1 遍边编译边测，只作参考；结论只用最后一遍。
- **标频**（simt）：每一遍开头在 grid = 1、num_warps = 4 下标一次 load、一次 store；换算用 load 的 rate。
  两个 rate 都写进 JSONL 的头部。只跑 simd 时不标频。
- **溢出**：`stack_bytes > 0` 的格子标 SPILL，不进任何预测，也不参与判定。

## 4 取值网格

| | mode | num_warps | grid | C | 要编译的变体数 |
|---|---|---|---|---|---|
| 默认 | simd、simt | 4 | 1 | 0, 1, 4, 16, 64 | 每个 (mode, W)：compute_only ×5 + load_only ×1 + full ×5 = 11 → **22** |
| `--quick` | simd、simt | 4 | 1 | 0, 4, 16 | 每个 (mode, W) 7 个 → **14** |
| `--num-warps 1 4 16` | simd、simt | 1、4、16 | 1 | 同默认 | 11 + 11×3 = **44** |

- C 是 constexpr，每个 C 单独编译。0 是基线（可加预测要用 compute_only[0]），`--c` 里不给 0 会自动补上。
- `--dry-run` 编译的变体与正式运行相同（没有可以合并的运行时参数）。
- 默认 22 次编译（约 2~11 分钟）；每遍 22 个变体 × 12 次 launch，两遍共 528 次 launch。

## 5 预测

- **C = 0 时 full 就是 load_only**（同一段代码），相对差应在 5% 以内。
- **小 C 时两个预测分不清**：计算增量占窗口不到 5% 时，可加与重叠的预测值相差不到 5%。
- **大 C 时能分开**。粗算两个量级（simt，num_warps = 4）：load_only 是 16 次迭代 × 4KB；
  FINDINGS §3 里 simt 读 64KB 是 5.8 µs，所以 load_only 大约是几 µs。C = 64 时每个线程每个迭代
  64 条乘加 × 8 个元素，16 个迭代共 8192 条。两者量级相近，所以大 C 处两个预测会明显分开。
- **先验上偏向哪一边**：
  - simt：循环体里每个迭代都有一次块内归约（`tl.sum`，含跨 warp 同步）和一次对 s 的累加，
    下一迭代的 load 很可能要等这一迭代的归约做完才能发出 → 偏向**可加**。如果编译器做了软件流水、
    把下一迭代的 load 提前发出，就会偏向重叠。
  - simd：load 走 MTE2、计算走向量流水，编译器若做了 UB 多缓冲，下一次搬运可以和这一次的计算重叠
    → 偏向**重叠**；单缓冲时只能"搬 → 等 → 算"串行 → 偏向可加。
- 不管落在哪一边，照实报告；两个预测都偏 5% 以上时说明需要更细的规则。

## 6 判据

数据来自 `results/s08_compute_<时间>.jsonl`。用到的行字段：`status`、`pass_idx`、`mode`、`num_warps`、
`kind`（kernel 名）、`C`、`ppmax_ns`、`stack_bytes`、`used_regs`。

1. **取哪些行**：`status == "ok"` 且 `pass_idx == _header.passes − 1` 且 `stack_bytes` 不大于 0。
   simt 行的 `stack_bytes` 为 null 说明没有拿到私栈报告、溢出检查对它没有生效，脚本会打一行 WARN；
   看到这行 WARN 先不要下结论。
2. 记 T(kind, C) = 该行的 `ppmax_ns`（grid = 1，就是那一个程序的窗口）。以下都在同一个
   (mode, num_warps) 组内算，T_load = T(load_only, 0)。
3. **自检**：rel₀ = (T(full, 0) − T_load) / T_load，|rel₀| ≤ 5% 才算通过。不通过时这一组的数先不要用
   （两个本应相同的 kernel 测出了差别，说明测量本身有问题）。
4. **两个预测**，对每个 C：
   P_add = T_load + (T(compute_only, C) − T(compute_only, 0))；P_ovl = max(T_load, T(compute_only, C))。
5. **相对误差**：err_add = (T_full − P_add) / T_full；err_ovl = (T_full − P_ovl) / T_full。
   err > 0 表示预测偏小（低估）。
6. **每个 C 的判定**：
   - |P_add − P_ovl| / T_full < 5% → 分不清（计算量太小）；
   - 否则 |err_add| ≤ 5% 且 |err_ovl| > 5% → 像可加；|err_ovl| ≤ 5% 且 |err_add| > 5% → 像重叠；
   - 两个都 > 5% → 两种都不够；两个都 ≤ 5% → 分不清。
7. **每个 (mode, num_warps) 的结论**：像可加的 C 的个数对像重叠的 C 的个数，多的一边是结论；
   相等或都是 0 → 分不清。
8. **阈值**：5%（FINDINGS §6 的口径是"噪声地板的 2 倍与 5% 取大"，S0.1 的噪声地板更大时要调大）。

## 7 没能控制住的混杂因素

- **每个迭代一次块内归约**（`tl.sum`）：三个 kernel 都有，口径一致。但它是三个时间里共有的一个固定项，
  simt 下含跨 warp 同步，很可能本身就阻止了下一迭代的 load 提前发出。所以结论偏向可加，
  而且只覆盖"循环体里有块内归约"这种形态；纯逐元素的循环体可能不同。
- **compute_only 的基线**：T(compute_only, 0) 里有 `(lane + i).to(float32)` 的转换和归约；
  可加预测只扣掉了 C = 0 的部分，这三项在 full 里与 load 怎样排布，正是实验要测的。
- **"计算量"的单位**：`enable_fp_fusion` 默认开，`y*a + b` 很可能被融合成一条 FMA，
  所以 C 步链就是 C 条 FMA / 元素。
- **编译器的调度没有控制**：没有试 `tl.range(num_stages=...)`，也没有看 IR 里下一迭代的 load
  排在哪里（`--dump-ir` 可以看）。
- **没有 store**：结论不含 store 的叠加（见第 1 节）。
- **grid = 1、冷数据**：没有并发争用；单程序、单 tile 的行为。
- **寄存器压力随 C 变化**：计算链是就地更新 y，寄存器数不应该随 C 增长；溢出边界表是按 copy 形式
  测的，不是这个 kernel，以结果行的 `stack_bytes` 为准。
- **取了但没碰的切片**：compute_only 不读 X 也照样取 X（第 2 节）。
- **频率**：simt 的 ns 依赖每一遍开头标出来的 rate；两遍之间可能漂移（每个 rate 都写进了 JSONL 头部，
  带 `pass_idx`）。卡在深闲频态（rate < 1000 tick/µs）时脚本会提示。
- **第 1 遍的编译间隔**：结论只用最后一遍。

## 8 上机前要确认的风险

- **真实工具链上的编译还没通过**：上一次 dry-run 在编译之前就崩了（元数据键 `kernel` 与 `Runner.run`
  的参数同名，已改成 `kind`）。`s08_chain` 是带 constexpr 参数、在循环体里调用的独立 jit 函数；
  编译检查确认的是"`tl.static_range(C)` 链在循环里"能编过，不是以独立函数的形式验证的。
- **标量 sink** `tl.store(OUT + pid, s)`：存的是循环携带的 rank-0 浮点数，与 TIME 槽的写法相同，
  但作为 sink 只在这里和 S7 出现，没有单独验证过。
- **窗口很长**：k = 16、C = 64 时窗口是 16 × 64 = 1024 条 FMA / 元素加 16 次 4KB 的 load。
  读钟返回的是 int64，不会回绕。
- **自检不过时不要下结论**：先看两个 kernel 的编译产物是否相同（`--dump-ir`）。
- **22 次编译（默认）、44 次（三个 num_warps）**。
- **阈值 5% 没有用噪声地板校准**。
- 脚本本身只做过本地语法检查和假环境下的控制流自检；运行时的显存、标频、耗时都没有在机上看过。
