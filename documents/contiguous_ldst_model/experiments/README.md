# 连续访存小实验（experiments/）

> 状态：**2026-11-27 在 37 卡 2 上跑完四轮，十个实验都有了有效的数据。** 结果和结论见
> `../FINDINGS.md` §11。上机过程中修正了测量模块的九处问题（见下面"写脚本时已经踩过的坑"），
> 修正之前受影响的数据已作废，§11.1 列了每一处的现象、原因、修法和作废范围。
> 正式标定之前建议用最终版的共享模块把十个实验整套再跑一遍。
> 计划与因子梳理见上一级的 `FINDINGS.md`。测量方法见
> `../../triton_ldst_timing/triton_loadstore标定方法_20261125.md`。

## 目录

| 目录 | 回答的问题 |
|---|---|
| `common/ldst_common.py` | 共享测量模块（窗口骨架、clock64 补丁、标频、冷热数据、结果记录、窗口内容检查） |
| `common/selftest_units.py` | 测量模块的无设备自测（不需要 NPU）：注入已知的时钟模型，核对算出来的 rate、时间、单位、哨兵、窗口内容 |
| `common/diag_launch.py` | 诊断：多程序 launch 后哪些程序写了 TIME、读数长什么样（CLOCK64 负数的证据） |
| `common/diag_skeleton_ab.py` | 诊断：旧的"钉读钟"骨架对新骨架的上机对照 |
| `common/diag_addr_offset.py` | 诊断：同一条 load/store 的窗口随地址偏移怎么变 |
| `common/diag_addr_map.py` | 诊断：冷访问的时间有多少取决于数据在内存的什么地方（64 个区域 × 多遍的方差分解） |
| `common/diag_rate.py` | 诊断：这张卡现在的核钟走速，以及同一时刻 simd 的窗口 |
| `common/diag_load_order.py` | 诊断：窗口里的访存相对两次读钟的先后（t0 被下沉的证据与修法的对照） |
| `common/diag_save_temps.py` | 诊断：把交给 bishengir 的 TTIR 存下来，用 `--save-temps` 看最后一层 IR 里的操作顺序 |
| `common/diag_window_order.py` | 诊断：各层文本 IR 里访存、读钟、同步的出现顺序（`ret.asm` 里只有 TTIR 一层文本） |
| `common/diag_dtype_codegen.py` | 诊断：simt 下各 dtype 的 load / store 最终编译成什么访存指令 |
| `common/diag_dtype_pool.py` | 诊断：fp16 与 bf16 的 load 时间差是 dtype 造成的还是数据地址造成的（同一段内存按两种 dtype 读） |
| `common/summarize_run.py` | 一轮实验的数据质量汇总：各遍状态、标频、格子各遍之间的不一致、launch 间离散度、窗口内容；`--cells` 逐格子打印各遍的值和中位（报告里的数从这里取）。可以喂给它一个运行目录 |
| `common/archive_run.py` | 把一次运行的结果归档进实验目录的 `runs/`（原始结果、日志、逐格子表、元数据） |
| `common/archive_runs_20261127.sh` | 2026-11-27 各轮运行的归档清单：每一行是从哪里来的、是否有效、为什么 |
| `common/reanalyze.py` | 不上卡，用当前的共享模块重新分析已经存下的结果（S4、S7） |
| `common/runs/` | 诊断脚本在 2026-11-27 的结果，`README.md` 是索引：每个诊断回答了什么问题、结论、证据在哪 |
| `s00_basics/` | 测量本身可不可信：冒烟与噪声、冷热 |
| `s01_simd_dtype/` | simd 下 dtype 能否并入字节数 |
| `s02_mask/` | 动态全 true mask、静态 mask 对纯 load/store 的影响 |
| `s03_simt_dtype/` | simt 下 dtype 起作用的方式（每线程元素数还是字节宽度） |
| `s04_simt_warps_factor/` | num_warps 与 superblock factor 能否合并成"驻留 warp 数" |
| `s05_grid/` | grid=56 相对 grid=1，每程序的 load/store 时间怎么变 |
| `s06_multi_access/` | 一个程序里多条 load / store 怎么组合（可加还是重叠） |
| `s07_loop/` | 循环：迭代次数、依赖有无、普通与 grid-stride |
| `s08_compute/` | 计算量与访存的叠加规则（max 还是求和） |
| `s09_store_semantics/` | store 的代价：发射窗口、读回（含排空）、连续写 |

每个实验目录里有：实验脚本、`DESIGN.md`（问题、变体表、固定量、取值、预测、判据、
没控制住的混杂因素）、运行后生成的 `results/`，以及 **`runs/`**：

| `runs/` 下 | 内容 |
|---|---|
| `README.md` | 怎么跑的（环境、命令、协议）、2026-11-27 各轮的清单（哪一轮有效、哪一轮作废及原因）、当前代码和当时代码的差别、怎么再分析、怎么归档新的运行 |
| `CONCLUSIONS.md` | 这个实验的结论（结论先行 + 详细结果 + 要注意的），注明数据取自哪一轮 |
| `run_<时间>/` | 每次运行一个目录：`results/*.jsonl`（原始结果）、`run.log`（完整输出）、`cells.md` / `cells.csv`（逐格子：各遍的值和中位）、`meta.json`、`compile_records.jsonl` |

十个实验的结论和它们之间的联系在 `../FINDINGS.md` §11；每个实验的 `runs/CONCLUSIONS.md` 是同一份结论里属于它的那一部分。

## 已经定下的规则

- **拟合单位是 ns，取每程序窗口的 ppmax。** simt 用 CLOCK64 的 ticks 除以该 vec
  自己的 rate；simd 用双 barrier + SYS_CNT。
- **rate 在同一进程内标定**：load、store 各标一次（R1 对 R128 轮数差分），
  换算统一用 load 标出来的逐 vec rate（散布小），store 的标定结果一并记录作核对。
- **grid 只标 1 和 56。** 大于 56 由现有代码按波数乘上去。
- **store 的预测目标是它自己的时间窗口**（发射、含排空两种口径都测），不是整核时长。
- **mask**：无 mask、静态 mask、动态全 true mask 都是重要场景；静态 mask 按
  有效元素数与无 mask 合并标定。
- **dot 本轮不管**，先把 vector 的拟合好。
- **100-case 和 Q4TritonKernel 里出现的情况都要覆盖**，优先高频的。
- **溢出但能跑的点照常保留并参与拟合**；编不过或运行出错的点跳过。
- **计时窗口里只放被测的那条访存。** 窗口内要用的操作数（地址、mask、要写的值）一律在第一个
  barrier **之前**算好，读钟就是 `t0 = clk()`。不要用归约去"钉"读钟（见坑的第 2 条）。
- **读完 t0 立刻存进 TIME**：`t0 = clk()` 的下一行就是 `tl.store(TIME + pid * 16, t0)`。simt 下读钟被
  换成 `clock64` 内建函数，编译器把它当纯函数，会把它下沉到窗口操作之后；被一条 store 用掉之后
  就不会了（见坑的第 3 条）。代价是 simt 下只有 store 的窗口多 30~65 ns；simd 下没有影响。
- **每个程序的 TIME 槽独占一条 cache line**：`TIME + pid * 16`（16 个 int64 = 128 字节，只用前两个），
  宿主端用 `H.read_time` 读。不要每个程序只占 2 个槽：t0 是在窗口里存的，多程序时各程序的 t0
  会挤进同几条 cache line，写与写互相串行化，窗口里多出 200~700 ns 的争用（见坑的第 3 条）。

- 共享模块会解析每个变体的 TTIR，把两个 barrier 之间的操作名记进结果行的 `window_ops`
  （其中第一个 `tt.store` 就是存 t0 的那一条）。
- **多遍测量**（默认 4 遍）：第 1 遍边编译边测、只作参考；之后各遍没有编译间隔，每遍都是完整的一遍。
  分析时每个格子取各遍的**中位**（`H.best_rows`）。原因是共享卡上别的进程会成片地拖慢 launch
  （2026-11-27 第 3 轮 S1 里有约 15 秒的窗口，期间 launch 慢 2~10 倍）；三遍里有一遍被干扰，
  中位那遍仍然是干净的。不取最小：store 的窗口常常是双相的（同一格在不同遍里落在快相或慢相），
  取最小会系统性地偏快。simt 每遍重新标 rate，这一遍的 ticks 用这一遍自己的 rate 换算。
- **superblock factor 只测 1、2、4**；grid 的过渡形状也量出来（S5 默认
  `--grids 1 2 4 8 16 28 56`）。
- **频率不作为问题处理**；脚本仍会把每次会话标出的 rate 写进结果，供事后核对。

## 怎么跑

```bash
# 环境同 triton_ldst_timing 文档 §2.4：先 source，再 export bishengir-install
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=~/bishengir-install/bin:$PATH
export LD_LIBRARY_PATH=~/bishengir-install/lib:${LD_LIBRARY_PATH:-}
export ASCEND_RT_VISIBLE_DEVICES=<空闲卡>          # 37 只能用 0~3

cd documents/contiguous_ldst_model/experiments
python common/selftest_units.py                       # 任何有 Python 的机器上都行，不需要 NPU：
                                                     # 用假的 torch/triton 核对测量模块自己的算术
python s01_simd_dtype/s01_simd_dtype.py --dry-run --quick   # 只编译不启动，先确认都能编过
python s00_basics/s00_smoke.py                           # 冒烟：测量链路 + 噪声地板
python s00_basics/s00_residency.py                       # 冷热
python s07_loop/s07_loop.py --quick                      # 各实验先 --quick 跑通，再去掉 --quick
```

通用参数（`H.add_common_args`）：

| 参数 | 含义 |
|---|---|
| `--dry-run` | 只编译不启动：每个变体用 `kernel.warmup` 编译一遍，不分配显存、不发射 kernel、不标频 |
| `--passes N`（默认 4） | 测量遍数。第 1 遍边编译边测、只作参考；之后各遍没有编译间隔。分析用 `H.best_rows`：每个格子取各遍的中位（见"已经定下的规则"） |
| `--residency cold\|hot` | 数据不在 L2（每次 launch 换一段，1GB 池里轮换）/ 一直在 L2 |
| `--n-launch`（默认 10）、`--warmup`（默认 5） | 每个变体的测量 launch 数、编译后丢弃的预热 launch 数（编译后头几次 launch 的 ticks 明显不同，要丢掉） |
| `--quick` | 最小取值，只求跑通 |
| `--device`、`--out-dir`、`--dump-ir`、`--keep-cache` | 逻辑卡号、结果目录、保存 IR、保留编译缓存 |

每次运行会生成：
`results/<实验>_<时间>.jsonl`（每个变体一行）、`compile_records.jsonl`、`compile_logs/`、
`--dump-ir` 时的 `ir/`。

跑完之后归档（在服务器上、experiments 目录下；`--name` 用开始时间，`--harness` 是测量骨架的代号，
`--label` 是 valid / reference / superseded 之一）：

```bash
python common/archive_run.py pack --src <这次运行的输出目录> --dest <实验目录>/runs \
    --name run_YYYYMMDD_HHMM --label valid --harness D --note "备注"
python common/summarize_run.py <实验目录>/runs/<name> --cells      # 看逐格子表
```

归档后把 `runs/README.md` 里的清单加一行；结论变了就改 `runs/CONCLUSIONS.md` 和 `../FINDINGS.md` §11。

结果行里和结论直接相关的字段：

| 字段 | 含义 |
|---|---|
| `status` | `ok` / `error`（测量时失败）/ `compiled`（dry-run）/ `compile_error` |
| `ppmax_ns`、`pmed_ns` | 各程序窗口（多次 launch 取中位）的最大值、中位数，单位 ns |
| `ppmax_ticks`、`ticks_med`、`ns_per_program` | 每程序的 ticks 与 ns（逐程序数组） |
| `ppmax_ticks_per_launch` | 每次 launch 的 ppmax ticks，用来看离散度 |
| `pp_p25_ticks`、`ppmin_ticks` | 逐 launch 的 25% 分位与最小值（ticks）。别的进程干扰时比中位数更接近"没有干扰时"的值 |
| `chosen_pass` | 只在交给分析的行上有：这一行的数取自第几遍（`H.best_rows` 选出来的） |
| `rate_med`、`rate_op`、`rate_grid` | 换算用的 CLOCK64 走速及其来源 |
| `stack_bytes`、`used_regs` | 编译器对 SIMT VF 报告的私栈字节数与寄存器数；**`stack_bytes > 0` 即寄存器溢出** |
| `window_ops` | 这个变体的 TTIR 里，两个 barrier 之间的操作名。窗口里只应有读钟、被测的访存和地址计算 |
| `pure_simt`、`clock_patched` | 是否 `--pure-simt` 编译、时钟占位符被替换的处数（simt 应为 2） |
| `auto_blockify_loop`、`super_block_factor` | 编译命令里有没有 `--enable-auto-blockify-loop`、`--super-block-factor` 的值 |

## ldst_common 接口速查

```python
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import ldst_common as H
import triton, triton.language as tl, torch
from ldst_common import clk

@triton.jit
def demo_load(X, OUT, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)      # ① 窗口前的准备
    tl.debug_barrier()                            # ②
    t0 = clk()                                    # ③
    tl.store(TIME + pid * 16, t0)                  # ③' 读完立刻存：t0 不会被编译器下沉（见坑的第 3 条）
    x = tl.load(X + offs)                         # ④ 被测操作
    tl.debug_barrier()                            # ⑤
    t1 = clk()                                    # ⑥
    tl.store(OUT + offs, x)                       # ⑦ 窗口外的 sink
    tl.store(TIME + pid * 16 + 1, t1)              # TIME 每程序 2 个 int64 槽

@triton.jit
def demo_store(D, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(D.dtype.element_ty)         # 要写的值：第一个 barrier 之前算好
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)                  # 读完立刻存
    tl.store(D + offs, v)                         # 窗口里只有读钟、存 t0 和那一条 store
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)

ap = H.add_common_args(argparse.ArgumentParser())
args = ap.parse_args()
ctx = H.begin(args, "sXX")                                     # 设卡、挂钩子、建输出目录
rows, rates = [], []
for p in range(ctx["passes"]):                                 # 多遍测量，每遍都是完整的一遍
    rate = H.calibrate_rate("load", grid=1, num_warps=4)       # simt 每遍重新标频（标完自动校验）
    run = H.Runner("simt", grid=1, num_warps=4, rate=rate, exp="sXX")
    run.run(demo_load, lambda tb, sl: (sl.get(256, torch.float32), sl.get(256, torch.float32), tb),
            tag="demo/256", constexpr={"BLOCK": 256}, pass_idx=p, bytes=1024)
    rows += run.rows
if ctx["dry_run"]:
    sys.exit(H.finish(ctx, rows, rates))                        # dry-run 只确认能编过
# 分析：先把 rows 过一遍 H.best_rows（每个格子取各遍的中位），
# 再用 pass_idx == ctx["passes"] - 1 且 status == "ok" 的行
H.finish(ctx, rows, rates)
```

| 接口 | 用途 |
|---|---|
| `clk()` | 读钟。simt 下编译时被换成 `ascend_dpx.clock64`；simd 下就是 SYS_CNT（1 tick = 1 ns） |
| `H.window_ops(ttir)`、`H.window_problem(ttir)` | 从 TTIR 里读出两个 barrier 之间的操作；`Runner` 对每个变体自动做，记进 `window_ops`，认出"归约落在窗口里"就把这个变体记成 error 行 |
| `H.Runner(mode, grid, num_warps, factor, rate, residency, exp)` | mode 是 `"simd"` 或 `"simt"`；simt 必须给 rate |
| `run.run(kernel, make_args, tag, constexpr=, rate=, grid=, **meta)` | make_args(time_buf, slicer) 返回位置参数元组；单个变体失败会记成一行 error 并继续；meta 原样进结果行 |
| `sl.get(nelem, dtype)` | 取一段数据。cold 每次换一段，hot 始终同一段 |
| `H.calibrate_rate(op, grid, num_warps, factor)` | 同进程标频，返回 `rate`（逐 vec）、`rate_med` 等。每次标完做两道校验：窗口/profiler 在可信带内（grid=1：[0.65, 1.05]；grid>1 的下限是 0.60，因为取中位的 vector 的窗口比 profiler 记的最慢 vector 短），并且 rate ≥ 1000 tick/µs（生产状态约 1600~1760；更低说明卡处于深闲低频态，或 profiler 时长被编译后的首次 launch 搞乱）。不在范围内就重标，最多 3 次，仍不过则报错 |
| `H.best_rows(rows, passes)` | 交给分析的行：每个格子取各遍 ppmax_ns 的中位那一遍并标成最后一遍（`how="min"` 可改成取最小）；第 0 遍和失败的行原样保留 |
| `H.launch_kwargs(mode, grid, num_warps, factor)` | 启动参数；factor > 1 时才会带 `superblock_factor` |
| `H.check_program_ids(grid, kw)` | superblock 自检：逻辑程序号与计时槽是否一一对应 |
| `H.begin(args, exp, superblock_clock=False)` | `superblock_clock=True` 是备用手段（见下），默认不要开 |

## 设计对照实验的检查单

每个实验都要能回答下面每一条（写进它的 `DESIGN.md`）：

1. **被比较的两个变体之间，有且只有一处 intended 差别。** 其余全部相同：骨架、
   barrier 与读钟的位置、tile 大小、dtype、grid、num_warps、数据缓冲、启动参数、
   launch 次数、冷热。
2. **窗口外能算的都放在窗口外，而且放在第一个 barrier 之前。** 地址、mask、要写的值都在
   第一个 barrier 之前算好。读钟就是 `t0 = clk()`：TTIR 的操作顺序就是源码顺序，读钟排在
   barrier 之后，不会被提到这些计算之前。编译后看结果行的 `window_ops` 核对窗口里有什么。
   窗口外算好、但窗口里的操作不依赖它的值的东西（例如只为预热而读的 load），在窗口之后
   用掉它（sink store）来保活。
3. **没有死代码。** load 的结果必须被用掉；用 t1 之后的 sink store。
4. **该是运行时的量不能被编译期折叠。** 循环次数、mask 的界这类标量用
   `@triton.jit(do_not_specialize=[...])`。
5. **溢出的点照常保留。** 寄存器溢出到私栈（结果行 `stack_bytes > 0`）但能跑的点是
   真实行为，照常参与拟合，只在表里标出；编不过或运行出错的点由共享模块记成
   error / compile_error 行并跳过。下面"编译检查已经确认的事实"里的溢出边界表
   只是设计取值时的参考。同一个字节量下的所有变体用同一个 num_warps。
   simd 下 tile 不超过 128KB。
6. **算得出来。** 写明从 JSONL 的哪些字段、用什么公式得到结论，阈值取多少。
7. **诚实列出没控制住的因素**，以及上机前要先确认的风险。

## 写脚本时已经踩过的坑

- **共享卡上别的进程会成片地拖慢 launch。** 37 的 0~3 卡上都有别的进程（各占几 GB 显存），
  它们活动时我们的 launch 慢 2~10 倍，一次持续十几秒；单个变体连续测 10 次（约 1 秒）可能整段
  落在里面（2026-11-27 第 3 轮 S1：bf16 4KB load 的 10 次是 582~6017 ns，正常约 430）。
  对策是多遍测量、每个格子取各遍的中位（`H.best_rows`）；分析时还可以看 `ppmin_ticks`。
  `summarize_run.py --cells` 会列出每个格子各遍的值，各遍之间相差超过阈值的格子单独报出来。
  `common/summarize_run.py` 能一条命令扫完整轮结果的数据质量。
- **空闲的卡处于深闲低频态，不能拿来标定。** 卡长时间没有负载时核钟降到 100 MHz
  （simt 标频 rate = 100 tick/µs），窗口里按核周期计的固定开销在挂钟上放大 10 倍：simd 的
  256B load 量到 3.4 µs（正常约 350 ns）。SYS_CNT 本身没有问题（固定 1 GHz 的系统时钟），
  量到的是真实的挂钟时间；问题是那不是生产状态的核频。simd 没有自己的 rate 可查，
  所以标定前先看同一张卡上 simt 的 rate 是不是在 1600 左右。核频在一次标频会话中间变化时，
  差分出来的 rate 不可信，表现为窗口/profiler 远离 0.85~0.96；`calibrate_rate` 现在会校验并重标。
- **CLOCK64 的读数可以是负数，"有没有写 TIME"只能按哨兵判断。** CLOCK64 的高位因核而异
  （同一个核两次读数高位相同、差值正常），有的核符号位是 1，读成 int64 是负数。共享模块曾用
  `min(t) < 0` 判断"没写"：grid=1 时调度到"负数核"上的变体被误判（S2 第 2 遍连续丢了 27 个
  simt 变体，几秒后调度换了核才恢复），grid>1 时必然误判（S4 全部、S5 的 96 个 simt 多 grid
  变体）。现在哨兵是 int64 最小值，按"等于"判断。
- **不要用归约去"钉"读钟。** 曾把读钟写成 `t0 = clk() + anchor(x)`（anchor 对整个张量 x 求
  最大值再比较），想让读钟依赖 x 的计算。TTIR 显示编译出来是**先读钟、后归约**：归约整个落在
  计时窗口里。而且 x 是整数或 bool 时这个归约被常量折叠掉，只有 x 是 fp32/fp16/bf16 时留下。
  后果：所有 store 变体（要写的值是 fp32）量的是"归约 + store"，simd 下 64KB 多量了约 1700 ns
  （2200 对 472），看起来像 store 强烈依赖 dtype；动态 mask 的 load（mask 是 bool）没受影响。
  操作数放在第一个 barrier 之前算好就够了。`common/diag_skeleton_ab.py` 是这件事的上机对照，
  结果行的 `window_ops` 现在会显示窗口里到底有什么。
- **simt 下第一次读钟（t0）会被编译器下沉到窗口操作之后。** simt 的读钟在 TTIR 里被换成
  `ascend_dpx.clock64` 内建函数，它没有副作用，结果只在最后存 TIME 时才被用到，调度器就把它尽量
  往后排。用 `--save-temps` 导出的最后一层 IR 里，"1 条 load + 1 条 store" 的 kernel 是
  `sync_threads → load → fadd → store → clock64 → sync_threads`：t0 和 t1 几乎贴在一起，
  窗口里只剩"barrier 等待"的时间（量到 433 ns，实际约 703 ns）；而只有 load 的 kernel 里 t0 留在原位。
  什么时候下沉取决于调度器的启发式，不能靠运气。修法是读完 t0 立刻 `tl.store(TIME + pid * 16, t0)`。
  `common/diag_load_order.py` 是这件事的上机对照（含"地址依赖 t0"这种硬办法和热数据对照）。
  **这个修法自己带来过一个假象**：一开始 TIME 还是每个程序 2 个槽，56 个程序的 t0（共 448 字节）
  挤在同几条 cache line 里，写与写互相串行化，第二个 barrier 又要等它们完成。第 4 轮 S5 里
  simd store 1KB 在 grid=56 是 637 ns、grid=1 是 228（第 3 轮是 210 对 207），load 也被抬高。
  现在每个程序独占一条 line（`TIME + pid * 16`）。第 4 轮里 grid>1 的数据（S5 全部、S7 的 grid=56 部分）
  因此作废，S4、S5、S7 是之后重跑的；grid=1 的实验不受影响。
  第 3 轮（chain_20261127_1115）里 simt 的 S6 混合格子、S7 的 store 变体、S9 的 readback 因此作废。
- **窗口里的东西会被编译器优化掉。** 只编译不启动的检查只看得到 TTIR，这些都是在后端发生的。
  上机时见到的三种（都是"数不合常理"先暴露出来，再回头查原因的）：
  1. **死 load**：循环里每一轮的结果都被下一轮覆盖、只有最后一步被用到（S7 原来的 `acc = tl.load(p)`），
     simt 下编译器把前面各轮的 load 删了——窗口不随迭代次数增长（k=1 和 k=64 都是约 650 ns）。
  2. **可折叠的计算**：系数是常量的线性递推 `y = y * a + b`、输入只由下标算出的计算，整个被折叠
     （S8 原来的 `compute_only` 16 轮只要 48 ns）；`acc * 1.0` 折叠成 0；`acc = acc * a + b` 在 simt 下
     被求了闭式（斜率为 0）。
  3. **纯计算的循环被挪出窗口**：循环体里没有任何访存（S7 的 `nomem`），simt 下整个循环被排到了
     窗口之后，k=1、4、16 的窗口一分不差。
  写法上的要求：每一轮的结果都要留下可观察的痕迹（存出去，或累加进一个最后存出去的量）；
  计算链要非线性并依赖运行时数据（S8 用 `y = y * (1 - y)`，输入在窗口外读入）；纯计算的循环里
  放一条 mask 永远不成立的 store 把它钉在窗口里（`tl.store(OUT + lane, acc, mask=acc < -1.0)`）。
  注意最后这一条只能用在 simt：simd 的运行时循环里放带 mask 的 store，后端编译失败
  （`hivmc-a5`：`cannot find any bitcode files for host`，2026-11-27 在 37 上确认）；simd 下不需要它。
- **simd 下读钟的内联汇编让编译器关掉 AutoBlockify。** 编译 simd 的探针 kernel 时会打
  `AutoBlockify disabled for kernel '...'. Unsafe ops: inline elementwise assembly`。
  也就是说 simd 探针都是在 AutoBlockify 关闭的状态下测的；真实 kernel 没有这段汇编，是开着的。
  simt_only 的 kernel 没有这个警告。tile 放得进 UB 时两者应当没有差别，但没有对照验证过。
- **单位**：rate 是 tick/微秒，ticks ÷ rate 得到的是**微秒**，乘 1000 才是纳秒。
  共享模块曾在这里错过（所有 simt 时间小 1000 倍），编译检查发现不了；
  `common/selftest_units.py` 就是专门守这一点的，改过共享模块都要跑。
- **结果行的附加字段不能和 `Runner.run` 的参数重名**：`run.run(..., **meta)` 里出现
  `kernel`、`make_args`、`tag`、`grid`、`rate`、`constexpr`、`kw_extra` 会报
  `got multiple values for argument`。用 `kind`、`variant` 之类的名字。
- **kernel 的运行时标量参数必须出现在参数元组里**：循环次数、mask 的界这类参数要按签名
  顺序放进 `make_args` 返回的元组（在 constexpr 参数之前）。漏了会报缺位置参数。
- **`@triton.jit` 函数里不能引用模块级的普通全局变量**（数字、字符串常量、列表都不行），
  会报 `Cannot access global variable ... from within @jit'ed function`。所有大小和开关
  都通过 constexpr 参数传进去，kernel 里只写字面量。
- **取指针的元素类型用 `ptr.dtype.element_ty`**，`elem_ty` 不存在。
- 从别的模块 import 的 `@triton.jit` 函数（如 `clk`）可以直接在 kernel 里调用。

## 编译检查已经确认的事实（只编译，未运行）

- 显式 `compile_mode="simt_only"` 下，带时钟占位符的 kernel 会带上
  `--enable-auto-blockify-loop`；`superblock_factor > 1` 时会带上 `--super-block-factor=F`。
  **不需要放开黑名单**，所以 `H.begin(..., superblock_clock=True)` 只是备用手段。
- `enable_auto_blockify=False` 会被忽略（只打一条弃用警告），AutoBlockify 关不掉。
  也就是说所有 simt 实验都是在 AutoBlockify 开着、factor=1 的同一个状态下测的。
- bishengir 对每个 SIMT VF 打印 `Stack size: N bytes, Used register number: R`
  （已解析进结果行）。
- **溢出边界表**（2026-11-27 在 37 上用一次性的溢出扫描脚本 `--dry-run` 测得，73 个
  变体全部编过；该脚本已按决定删除；copy 形式
  "x = load 整块；sink 在窗口后"，fp32；格子是私栈字节数(用到的寄存器数)，
  私栈 > 0 即溢出）：

  | num_warps \ 每线程元素数 I | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
  |---|---|---|---|---|---|---|---|---|
  | 1~4 | 0(14) | 0(14) | 0(16) | 0(20) | 0(28) | 0(44~46) | 0(76~78) | **48**(127) |
  | 8 | 0(14) | 0(14) | 0(16) | 0(20) | 0(30) | 0(46) | 0(78) | **56**(127) |
  | 16 | 0(14) | 0(14) | 0(16) | 0(22) | 0(30) | 0(46) | **48**(64) | **328**(64) |
  | 32 | 0(14) | 0(14) | 0(16) | 0(22) | 0(30) | **48**(32) | **200**(32) | — |
  | 64 | 0(14) | 0(14) | 0(16) | **8**(16) | **48**(16) | **136**(16) | — | — |

  寄存器开销约等于 12 + I；每线程寄存器上限随 warp 数下降，所以这种写法下
  不溢出的条件折算回来就是"每程序总元素数 ≤ 16384（fp32 即 64KB）、num_warps ≤ 32"。
  `num_warps = 64` 时 I = 8 就已经溢出 8 字节。
  另外，"拆成 K 条小 load 逐条累加"的写法寄存器并不是常数：编译器会让约 K 个值
  同时存活，W ≤ 16 时 K = 64 还不溢出，W = 32 时 K = 64 溢出 136 字节。
  **这张表只测了 fp32。窄类型更紧**：store 探针里 fp16 / bf16 在
  num_warps = 32、I = 8 时私栈 12 字节、寄存器 32 个；int8 在 num_warps = 16、I = 8 时
  私栈 0、寄存器 17 个。溢出的点照常保留（见检查单第 5 条）；S3 把最大字节量封顶在
  num_warps = 16 是为了让对照更干净，是取值上的选择，不是排除规则。
- simd 下 int8 的 64KB store 探针（int32 下标张量 + 值）能编过，没有出现 UB 不够。
- 这些写法在 simd 和 simt_only 下都能编过：动态 mask（带与不带 `other=`）、窗口内的
  constexpr `if`、`do_not_specialize` 的运行时循环、`tl.static_range` 循环、标量累加
  （`s = 0.0; s += tl.sum(y, axis=0)`、`s = tl.maximum(s, tl.max(x, axis=0))`）、
  窗口内 store 后读回。
- （已作废）关于 `anchor()` 的几条编译检查结论：anchor 本身已经从共享模块和所有 kernel 里
  删掉，原因见"踩过的坑"第 2 条。

## 上了机之后仍然没有确认的

（2026-11-27 更新：superblock 下 program_id 与计时槽的对应、各脚本的运行时行为都已经在机上确认。）

- **simd 的探针 kernel 都是在 AutoBlockify 被编译器关掉的状态下测的**（读钟的内联汇编所致）。
  真实 kernel 没有这段汇编，AutoBlockify 是开着的。tile 放得进 UB 时两者应当没有差别，但没有对照。
- **小 load 的快 / 慢两个状态、store 随起始地址模 1KB 的快慢**：原因没有查明，≤ 4KB 的格子因此有
  ±25% 以上的不确定性（`../FINDINGS.md` §11.4）。
- **simt 下 fp16 与 bf16 的 load 时间为什么不同**：最后一层 IR 里两者只差元素类型（§11.3 的 S3）。
- **没测到的取值**：simt 的 num_warps > 4 时的计算叠加、每程序 > 128KB 的 tile、多波、热数据下的
  mask / 多条访问 / 循环 / 计算叠加（§11.6 末尾）。
