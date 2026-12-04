# S4 设计说明：num_warps 与 superblock factor 能否合并成 R

> **编译检查（2026-11-27，37 卡，`--dry-run`，只编译不启动）**：完整取值 12 个变体全部编过，0 失败，0 溢出；factor = 2 / 4 的 kernel 与自检探针的编译命令都带上了 `--super-block-factor` 和 `--enable-auto-blockify-loop`。
> **溢出策略（2026-11-27 决定）**：寄存器溢出到私栈（stack_bytes > 0）但能跑的点保留并参与结论，只在表里标出；编不过或运行出错的点跳过。脚本已按此改好；下文若有"溢出行排除 / SPILL 不参与"的说法，以本行为准。
> **没有在任何 NPU 上启动过。** 下面的状态段是编写当时的记录，其中"没有编译过"一条已由本行更新。


> 脚本：`s04_simt_warps_factor.py`。
> 状态：只做过本地语法检查，以及用"假的 torch / triton"把脚本的控制流从头到尾跑过一遍
> （自检、两遍测量、分析、写 JSONL）。**没有编译过，没有上过机**；凡是涉及 Triton / 硬件行为的说法
> 都还没有被验证，见第 8 节。

## 1 问题

把同一个 tile 分给更多 warp（`num_warps`），和让一个物理程序同时带上更多逻辑程序
（`superblock factor`），先验上都只是增加"在飞的访存数"（FINDINGS §2.2 的 P6）。如果
(R, I) 相同的配置时间也相同，simt 的 (num_warps, factor) 两个因子就可以合并成一个 R。

- I = 每线程元素数 = E / (32 × num_warps)，E 是一个逻辑程序处理的 fp32 元素数；
- R = 每核驻留 warp 数 = num_warps × factor。

factor 在 grid=1 下不起作用（没有多余的逻辑程序可以并），所以只在满波下研究：
逻辑 grid = 56 × factor，启动器把它截到 56 个物理程序，每个物理程序带上 factor 个逻辑程序。
被测的是**一个逻辑程序的窗口**（barrier → t0 → 一条 load → barrier → t1）的 ppmax ticks；
前提是"窗口 ≈ 一个物理程序搬完 I × 32 × R 个元素的用时"。这个前提成立与否，实验里另外诊断（见第 6 节）。

## 2 变体表

三元组是 (num_warps, factor, E)。同一个组里 R、I、每核元素数 I × 32 × R 都相同。

| 组 | 变体 (num_warps, factor, E) | 与对照的唯一差别 | 说明 |
|---|---|---|---|
| R4 | (1, 4, 32) | 组内的拆分方式 | 4 个逻辑程序并进 1 个物理程序，每个逻辑程序 1 个 warp；R = 4，I = 1 |
| R4 | (2, 2, 64) | 同上 | 2 并 1，每程序 2 个 warp |
| R4 | (4, 1, 128) | 同上 | 基线：不并，每程序 4 个 warp |
| R8 | (2, 4, 128) | 同上 | R = 8，I = 2 |
| R8 | (4, 2, 256) | 同上 | |
| R8 | (8, 1, 512) | 同上 | 基线 |
| R16 | (4, 4, 512) | 同上 | R = 16，I = 4 |
| R16 | (8, 2, 1024) | 同上 | |
| R16 | (16, 1, 2048) | 同上 | 基线 |
| R32 | (8, 4, 2048) | 同上 | R = 32，I = 8 |
| R32 | (16, 2, 4096) | 同上 | |
| R32 | (32, 1, 8192) | 同上 | 基线 |

- "与对照的唯一差别"指的是：组内任意两个变体之间，只有 (num_warps, factor, E) 的拆分不同。
  R、I、每核元素数、一次 launch 的总数据量（56 × I × 32 × R 个元素）都相同。
- 每组有一个 factor = 1 的基线。显式 `compile_mode="simt_only"` 下 AutoBlockify V1 总是开着、关不掉
  （编译检查确认，`enable_auto_blockify=False` 被忽略），所以这个基线是"factor = 1 时的 V1"，
  不是"没有 V1"。组内三种拆分都在同一个 V1 状态下比较。
- 四组沿对角线取 I = 1、2、4、8（每核元素数 128、512、2048、8192）。脚本一律现算 I，不写死标签。
- `--blacklist-override` 不是变体，只是编译方面的兜底（见第 8 节），默认不开。

## 3 固定量清单

同一个组内、以及全部变体之间保持不变的量：

- **kernel 源码**：只有一个 kernel `s04_copy_window(X, OUT, TIME, BLOCK)`。窗口骨架：
  `pid = program_id`；`offs = pid × BLOCK + arange`；`debug_barrier`；`t0 = clk()`；`x = tl.load(X + offs)`；
  `debug_barrier`；`t1 = clk()`；之后才是 sink store `OUT + offs ← x` 和两个 TIME 槽。
  窗口里没有由运行时量算出来的操作数，所以不需要 `anchor`。
- **dtype**：fp32。
- **逻辑 grid** = 56 × factor，即恰好一波占满 56 个物理程序。
- **每个逻辑程序一条 load、无 mask**。
- **一次 launch 的总数据量**（组内相同）：X 和 OUT 各 56 × E × factor 个 fp32。
- **tile 对齐**：每个 tile 的起点是 E × 4 字节的整数倍；E ≥ 32，所以 tile 起点都在 128 字节边界上
  （R4 组 E = 32 时是 128 字节边界，其余组 ≥ 512 字节）。
- **数据驻留**：默认 cold（`--residency` 可改），每次 launch 换一段。
- **启动参数**：`H.launch_kwargs("simt", 56 × factor, num_warps, factor)`，只有 num_warps 与
  superblock_factor 随变体变。
- **launch 次数**：每个变体每遍 `--warmup`（默认 2）次预热 + `--n-launch`（默认 10）次测量；
  遍数由通用参数 `--passes`（默认 2）决定。
- **自检**：每一遍、每个配置测量之前都启动一次 `pid_probe`。
- **标频**：每一遍开始时在 grid = 56、num_warps = 4、factor = 1 下标一次 load、一次 store；
  所有配置（包括 factor > 1、num_warps ≠ 4 的）都换算到同一个 load rate 上。

组内**没有**保持相同、也无法保持相同的量（它们本来就是"拆分方式"的一部分，见第 7 节）：
每个物理程序的线程数（32 × num_warps）、地址计算的份数、每个线程持有的值个数（如果 F 个逻辑程序
共享同一组线程，就是 I × F）。

## 4 取值网格

| | 配置数 | 编译次数 | 说明 |
|---|---|---|---|
| 默认 | 4 组 × 3 = 12 | 12 × 2（pid_probe + kernel）+ 2（标频 kernel）= 26 | 5~30 秒一次，约 2~13 分钟 |
| `--quick` | R16 一组，3 个 | 3 × 2 + 2 = 8 | |

其余都是通用参数（`--n-launch`、`--warmup`、`--residency`、`--passes`、`--dry-run`、`--out-dir` …）。
`--dry-run` 只编译（pid_probe 与被测 kernel），并照样核对编译标志，不启动、不标频、不做聚合诊断。

## 5 预测

- **主预测**：R、I 相同的配置，一个物理程序搬完同样多元素用的时间相同，即组内 ppmax ticks 的
  (max − min) / mean < 5%，四组都如此 → num_warps 与 factor 可以合并成 R = num_warps × factor。
- **可能的其它结果**：
  - factor > 1 的变体按每元素算更慢（窗口更长）→ factor 不如 num_warps 能增加在飞的访存数；
  - factor > 1 的变体更快 → 相反；
  - 聚合诊断不过 → 编译器只是把 F 个逻辑程序一个接一个放进同一个物理程序，并没有让它们同时跑。
    这时窗口只覆盖 E 个元素，"窗口 = 物理程序的工作量"的前提不成立，不能按窗口下结论。
- 元素 / tick 的绝对值：同一组里应当相同；不同组之间（I 不同、R 不同）没有预测，只记录。

## 6 判据

数据来自 `results/s04_<时间>.jsonl`，首行是 `{"_header": {...}, "rates": [...]}`。
用到的行字段：`status`、`pass_idx`、`group`、`W`、`F`、`E`、`I`、`elems_per_core`、`ppmax_ticks`、
`ppmax_ns_rate_med`、`stack_bytes`、`used_regs`、`auto_blockify_loop`、`super_block_factor`、
`clock_patched`、`pure_simt`、`probe_pass`、`probe_info`、`t0_ratio_chunk`、`t0_ratio_stride`、
`win_ratio_chunk`、`win_ratio_stride`、`span_ticks_chunk`、`span_ticks_stride`、`diag_error`。

1. **取哪些行**：`status == "ok"` 且 `pass_idx == _header.passes − 1`（最后一遍，没有编译间隔）。
   第 0 遍的行只用来算重复性。
2. **自检与编译标志**：脚本在测量时已经核对过，不符的行是 `skipped_precheck`，带 `reason`：
   - `pid_probe`：56 × F 个逻辑程序的 program_id 各不相同，并且每个程序的 TIME 槽都写到了；
     探针的编译命令带 `--enable-auto-blockify-loop`，F > 1 时带 `--super-block-factor=F`。
   - 被测 kernel 的编译记录：`pure_simt` 为真、`clock_patched > 0`、`auto_blockify_loop` 为真，
     F > 1 时 `super_block_factor == str(F)`，F = 1 时为空串。
3. **溢出**：`stack_bytes > 0` 的行标 SPILL，测到的不是纯 load 代价，**不参与组内比较**。
   一组里没有溢出的变体不足 2 个时，这一组不下结论；只比较了部分变体时会注明。
   `stack_bytes` 读不到（bishengir 没打出那一行）时标 `?`，只提示、不剔除。
4. **聚合诊断**（只对 F > 1 的行）。物理程序与逻辑程序的对应关系有两种假设：
   连块（第 b 个物理程序带逻辑程序 [b·F, b·F + F)）和跨步（带 b, b + 56, …）。
   对每种假设 m，`t0_ratio_m` = 同一个物理程序里各逻辑程序 t0 的极差 / 窗口中位数（先对 launch 取中位，
   再对各物理程序取中位），`win_ratio_m` 同理但是窗口的极差。
   a_m = max(t0_ratio_m, win_ratio_m)；**min_m a_m < 0.5 才算"并在一起同时跑"**。
   逻辑程序被一个接一个执行时，两种假设下的 t0 极差都至少是 (F − 1) 个窗口，所以不会误判成聚合；
   对应关系既不是连块也不是跨步时会被判成"不过"，即宁可不下结论。
5. **吞吐**：thr_i = `elems_per_core` / `ppmax_ticks`（= I × 32 × R / ppmax ticks）。
6. **组内极差**：spread_g = (max_i T_i − min_i T_i) / mean_i T_i，T = `ppmax_ticks`，
   i 取组内过了第 3、4 步的行。对 thr 算 (max − min) / mean 得到的是同一个数。
7. **判定**：
   - 每一组都有至少 2 个可比的行，且所有 spread_g < 5% → **可以合并成 R**；
   - 任一组的 spread_g ≥ 5% → **不能合并**，并指出是哪一组、哪种拆法偏慢或偏快；
   - 其余情况（变体不全、聚合诊断不过、可比的行不足）→ **数据不足，不下结论**。
8. **阈值**：5%（任务书给定）。FINDINGS §6 的通用口径是"噪声地板的 2 倍与 5% 取大"，
   所以如果 s00 量出的噪声地板超过 2.5%，阈值要相应调大再看。
9. **辅助输出**（不进判定）：`span`（一个物理程序里最早的 t0 到最晚的 t1，按更像聚合的假设算）、
   最后一遍相对第 0 遍的 ppmax ticks 偏离、两遍之间 load 标频的漂移。聚合诊断不过时，
   另外按 span 给出一个"参考（不作结论）"的组内极差。

## 7 没能控制住的混杂因素

- **AutoBlockify V1 关不掉。** 显式 `compile_mode="simt_only"` 下，带时钟占位符的 kernel 总是带
  `--enable-auto-blockify-loop`，`enable_auto_blockify=False` 被后端忽略。所以：
  factor = 1 的基线是"factor = 1 时的 V1"，组内每一种 (num_warps, factor) 拆分都在同一个 V1 状态下比较；
  本套件里其它 simt 实验（S3、S5、S6、S7、S8）也都在同一个状态下测，彼此一致。
  "V1 在 factor = 1 时改不改时间"在本工具链上没有办法单独隔离。
- **superblock 的实现方式未知**。F 个逻辑程序是共享同一组线程（每线程持有 I × F 个值），还是各占
  W 个 warp，文档没有说。两种情况下寄存器压力、调度都不同。能控制的只有事后看 `stack_bytes`、`used_regs`。
- **寄存器预算随 W × F 变化**。factor > 1 时每个核要养 W × F 个 warp 的量。按"每线程约 12 + I × F 个
  寄存器、上限随 warp 数下降"粗算，(8, 4, 2048) 最紧（32 个 warp 的预算，约 44 个寄存器），可能溢出。
  溢出的行会被标出来并剔除，但那样这一组就只剩 2 个变体。
- **对应关系（连块还是跨步）未知**，不同核的 clock64 读数也不能直接比。诊断里两种假设都算，
  取更像聚合的那一个；span 用的是同一个假设。
- **窗口的含义依赖 barrier 的范围**。聚合之后，一个逻辑程序的 barrier 是否等到同物理程序里其它
  逻辑程序的 load 都完成，取决于编译器怎么处理重复的 barrier。如果 F 个副本各自的 barrier 被保留、
  又被交错排布，窗口可能只盖住一部分工作；聚合诊断只能分辨"完全同时"和"完全串行"两个极端。
- **地址计算的份数不同**：F > 1 的变体每个线程要算 F 组偏移，这部分在窗口外，但会影响寄存器占用。
- **频率状态**：只有一组在 (56, W = 4, F = 1) 下标的 rate，所有配置都用它的 `rate_med` 换算。
  结论用的是 ticks，不受换算影响；表里的 ns 只作参考。
- **第 0 遍的编译间隔**：各变体身后的编译时间长短不一，核频可能被拉低。结论只用最后一遍；
  两遍之间的偏离打印出来作为提示。
- **启动偏差**：56 个物理程序不是同时开始的。ppmax 取的是最慢的那个；组内三种拆法受偏差的影响应当相近，但没有验证。
- **自检本身**：每个配置测量前多一次 `pid_probe` launch，所有变体一样。

## 8 上机前要确认的风险

- **superblock 下 program_id / TIME 槽的运行时语义**没看过。`H.check_program_ids` 在每一遍、每个配置前
  自检；不过的配置记成 `skipped_precheck`，数据不用。启动器把 grid = 56 × F 截到 56 个物理程序，
  多出来的逻辑程序要靠 AutoBlockify 的循环覆盖；循环没生效时探针会直接报 ids_ok = False。
- **编译标志逐个配置核对**：`--enable-auto-blockify-loop` 必须在，F > 1 时 `--super-block-factor=F`
  必须等于 F，`clock_patched > 0`，`pure_simt` 为真；不符就跳过并提示用 `--blacklist-override` 重跑。
  编译检查已经确认默认就带着这些标志，`--blacklist-override`（放开 inline-asm 黑名单）只是兜底，没有在机上试过。
- **superblock 可能只是"并进去"而没有"同时跑"**。编译标志在，不代表二进制真的把 F 个逻辑程序的
  访存交叠起来了。靠聚合诊断分辨；诊断不过时不按窗口下结论，只给 span 的参考值。
- **factor > 1 时可能寄存器溢出**（见第 7 节）。`stack_bytes == 0` 才算数。
- **带 superblock 的 kernel 和 pid_probe 从来没有在机上启动过**，可能启动失败、设备侧报错甚至挂住。
  失败会记成 error 行继续往下跑；挂住只能人工中断。
- **`--dry-run` 只能确认能编过**，自检、聚合诊断、计时都要真正上机才能看。
- **阈值 5% 没有用噪声地板校准**，要等 s00 的结果。
- 脚本本身只做过语法检查和假环境下的控制流自检；`H.calibrate_rate` 的 profiler 解析、显存、
  `H.Runner` 的真实行为都还没有在机上看过。
