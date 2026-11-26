# Triton load/store 时间标定方法（2026-11-25，11-26 简化法修订）

**simd** 用 SYS_CNT 挂钟 + 双 barrier 直接测（1 tick = 1 ns）；
**simt** 的 CLOCK64 跟着核频走（动态），标定方程与 078 双钟法相同：
`rate = Δticks / Δ真实µs`，固定开销在差分中抵消——区别只在"真实 µs"
的来源：简化法用**同一 profiler session 内 rounds 差分**（R1 vs R128 交错），
不再需要 LLVM AIV 插桩、audit、controls（bishengir 仍按 §2.4 硬性要求用
bishengir-install，但不再依赖 audit 所需的 --save-temps 等版本特性）。

主方法脚本：`simt_dualclock_simple/measure_simt_lat.py`（单文件，本目录内，
说明见同目录 README），命令见 §2.4，结果见 §2.5；078 全流程降为备选（§2.7）。
**备选的繁琐方案（LLVM AIV 插桩 + audit + controls）具体操作见同目录
`078双钟复现_63卡0_20261125.md`。**

**costmodel 标定硬性要求（两法统一）**：必须使用 bishengir-install 下的
bishengir-compile 与 hivmc-a5（63、37 均为 `~/bishengir-install/bin`；
37 容器用户为 c00946898，镜像自带完整安装）。简化法已在该工具链下验证
全链路绿（全新缓存时 TTIR 补丁自动触发）。

---

## 1. simd：SYS_CNT（1 GHz）+ 双 barrier

### 1.1 原理

simd 的 load/store 走 MTE DMA，`tl.debug_barrier()`（BAR.ALL）等 DMA
完成。窗口 = 真实搬运时间。SYS_CNT 全局挂钟固定 1 GHz，1 tick = 1 ns。

### 1.2 kernel

```python
import triton, triton.language as tl

@triton.jit
def _clock():
    return tl.inline_asm_elementwise(
        asm="MOV $0, SYS_CNT", constraints="=l,~{memory}", args=[],
        dtype=tl.int64, is_pure=False, pack=1)

@triton.jit
def probe_load(src, out, tick_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    tl.debug_barrier()            # ① 窗口前
    t0 = _clock()
    acc += tl.load(src + offs)
    tl.debug_barrier()            # ② 窗口后
    t1 = _clock()
    tl.store(out + offs, acc)
    tl.store(tick_ptr + pid * 2, t0)
    tl.store(tick_ptr + pid * 2 + 1, t1)
```

store 版把 `tl.load` 换成 `tl.store` 即可。运行参考本目录
`measure_triton_ldst_simd.py`（BARR=1 模式，即上面 kernel 的
窗口结构；BARR=0 变体用于验证 load 是否被异步发出）。

### 1.3 时间计算

| grid | 公式 |
|---|---|
| 1 | `ns = t1 − t0` |
| 56 | `ns = max(t1) − min(t0)`（SYS_CNT 全局同步） |

### 1.4 实测（512B，63 卡 2）

| grid | load (ns) | store (ns) |
|---|---|---|
| 1 | 108.2 | 93.0 |
| 56 | 125.9 | 112.2 |

store 93 ns 与 CCE 探针 92 ns 收敛。

---

## 2. simt：clock64 ticks + 同会话 rounds 差分标频（简化法）

### 2.1 原理

simt 的 CLOCK64 是**每核自己的计数器**，走速 = 当时核频。核频动态
（实测 100 MHz ~ 1.65 GHz 都出现过），ticks 不直接等于时间——必须先
标定"当时的秒表走速"。标定方程与 078 相同：

```
rate[v] (tick/µs) = (ticks_大[v] − ticks_小[v]) / (真实µs_大 − 真实µs_小)
time[v] = ticks[v] / rate_med         # 换算用 rate_med（见 §2.3），ppmax = max_v
```

两个"配置"的固定开销（kernel 进出、barrier、时钟读数本身）在差分中抵消。
简化法与 078 的唯一区别是两个量的来源：

| 量 | 078 双钟法 | 简化法 |
|---|---|---|
| ticks_大/小 | 内层 CLOCK64（R1 vs R16 轮数差） | 同左（R1 vs R128 轮数差） |
| 真实 µs_大/小 | AIV 层 SYS_CNT 括号（需 LLVM 插桩） | **同一 profiler session 内交错的 kernel Duration 差分** |

profiler 的 Duration 含 ~1µs 固定启动开销且会话间漂移可达 ±0.3µs，
所以必须**同 session 交错**（公共模式抵消）且**轮数差够大**（R128 时
Δprof 达几十 µs，profiler 噪声可忽略）。跨 session 差分被证伪：rate 可错 3 倍。

### 2.2 kernel 与 TTIR 补丁

**测量 kernel**（rounds=1 的双 barrier 窗口；`win_load` / `win_store`）：

```python
@triton.jit
def win_load(X, OUT, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    tl.debug_barrier()
    t0 = _clock()
    acc += tl.load(X + offs)
    tl.debug_barrier()
    t1 = _clock()
    tl.store(OUT + offs, acc)
    tl.store(TIME + pid * 2, t0)
    tl.store(TIME + pid * 2 + 1, t1)
```

`win_store` 把 load 换成 store（无 OUT sink，数据是 `(offs+1).to(float32)`）。

**标定 kernel**（同一函数体外套 `rounds` 动态循环，仅用于标定，BLOCK 固定 8）：

```python
@triton.jit(do_not_specialize=["rounds"])
def lat_load(X, OUT, TIME, rounds, BLOCK: tl.constexpr):
    # 同 win_load，但窗口内是 for _ in range(rounds): {acc += tl.load; barrier}
```

**为什么需要 TTIR 补丁**：`MOV $0, SYS_CNT` 在 simt 模式（`--pure-simt`）下
非法，直接编译报 MLIRCompilationError（实测）；补丁把该占位符替换为
`ascend_dpx.clock64`，后端降为 `S2RL R, CLOCK` 核钟读指令。补丁就是脚本里
十几行的 `subprocess.run` 钩子：

```python
PATCH_RE = re.compile(r'tt\.elementwise_inline_asm "MOV \$0, SYS_CNT"[^>]*-> i64')

def _hooked_run(cmd, *a, **kw):
    if cmd and "bishengir" in Path(str(cmd[0])).name:
        for arg in cmd[1:]:
            p = Path(str(arg))
            if p.suffix in (".ttir", ".mlir", ".ll") and p.exists():
                text = p.read_text()
                if "MOV $0, SYS_CNT" in text and ("@lat_load" in text
                                                  or "@lat_store" in text
                                                  or "@win_load" in text
                                                  or "@win_store" in text):
                    new, n = PATCH_RE.subn("ascend_dpx.clock64", text)
                    if n:
                        p.write_text(new)
            break
    return _orig_run(cmd, *a, **kw)

subprocess.run = _hooked_run      # 全程挂着（阶段2 kernel 首次编译也要补丁）
```

**编译限制（实测）**：`do_not_specialize` 动态循环 + 大 BLOCK（16384）会把
acc 数组压爆 simt 栈（`--simt-stack-limit=1152`），编译失败；所以标定 kernel
固定小 BLOCK，测量 kernel 用无循环的静态版本——静态 kernel BLOCK 到 16384
（64KB）都能编过。**triton 缓存命中时不触发编译、补丁不打火属正常**
（缓存的二进制本来就是补丁后编译的）。

### 2.3 流程：每 op 各自标定 + 测量，同一程序完成

**标定与测量在同一个程序（同一会话）里做，结果才可信。** load、store
各自标定各自的 rate：

**标定**（对 load、store 分别执行；同一 profiler session 内交错跑
rounds=1 与 rounds=128 各 8 对，标定 kernel 固定 32B 小 BLOCK）：

```
rate[v] (tick/µs) = (ticks_128[v] − ticks_1[v]) / (prof_128 − prof_1)
rate_med = median_v(rate[v])
```

**测量**（各 size，rounds=1 双 barrier 窗口静态 kernel，普通 launch 9 次
取每 vec 中位）：

```
time[v] = ticks[v] / rate_med        # ppmax = max_v
```

**换算统一用 rate_med（整核代表值）**，per-vec rate 数组写入 json 供诊断。
原因：store 在 g56 下 rounds>1 有跨 vec 写通道争用，per-vec rate 散布大
（深闲频态实测 26~101 tick/µs，中位稳定），把散布的 per-vec rate 乘回
干净的 R1 窗口反而引入噪声；load 的 per-vec rate 本身很紧（生产档 ±0.65%，
两种换算差异 <1%）。

**纪律**：rate 是会话态（DVFS 漂移），**标定与测量必须在同一程序完成**；
每个 case 编译后的第一次 launch 是冷启动（ticks 可大 20 倍），必须丢弃；
标定轮数差要大（R128 时 Δprof 达几十 µs，profiler 噪声可忽略；跨 session
差分被证伪，rate 可错 3 倍）。

### 2.4 环境与命令

```bash
# ★ 顺序必须是：先 source set_env.sh，再 export PATH —— set_env.sh 会把
#   cann 的 bin 前插到 PATH，先 export 会被覆盖，bishengir 就用错版本。
source /usr/local/Ascend/cann-9.1.0/set_env.sh
# ★ costmodel 标定硬性要求：bishengir-compile / hivmc-a5 必须用
#   bishengir-install 下的（63、37 均为 ~/bishengir-install/bin）。
export PATH=~/bishengir-install/bin:$PATH
export LD_LIBRARY_PATH=~/bishengir-install/lib:${LD_LIBRARY_PATH:-}

export ASCEND_RT_VISIBLE_DEVICES=<空闲卡>          # 37 仅可用 0~3
# python：37 容器自带 triton-ascend 3.2.2 直接用；
#         63 用 conda activate /data/miniconda3/envs/wj_autoscope（绝对路径）

# 脚本位置：仓库 documents/triton_ldst_timing/simt_dualclock_simple/measure_simt_lat.py
#           （37：/root/work/loadstore_078/simt_dualclock_simple/
#            63：~/loadstore_078/simt_dualclock_simple/）
cd <脚本目录>
python measure_simt_lat.py --grid 1  --bytes 32 65536
python measure_simt_lat.py --grid 56 --bytes 32 65536
# 输出：RESULTS_simt_lat_g<grid>.json（每 vec rate / ticks / time 数组）
```

### 2.5 实测（37 卡 1，2026-11-26）

**标定**（R1 vs R128，同 session 交错 8 对；每 op 各自标定）：

| 会话 | load rate med | store rate med | 说明 |
|---|---|---|---|
| 生产档（g1 与 g56，rate≈1620） | 1620 | （同会话 load rate） | 满频 ≈1.62 GHz；per-vec 散布 ±0.65% |
| 深闲频档 g1 | 100 | 100 | 核频 ≈100 MHz，全流程自洽 |
| 深闲频档 g56 | 55（55~56） | 78（26~101） | store per-vec 散布大（写争用），中位稳定 |

**⚠ rate 不是参考值**：核频随时间、程序负载、卡、温度动态变化——同一台
卡不同时刻跑出 1620、1649、100、55 都正常。上表（以及下文所有实测数值）
只是我们会话的快照，**你跑出来的 rate 几乎必然和表中不同，这不是异常**。
判断结果可信与否，看的是同一会话内"标定 → 换算"的自洽性：大轮数下
window/prof 收敛（§3.2，0.83~0.97），而不是 rate 是否接近某个数。

深闲频档两次复跑数值一致（load rate 55、window/prof 0.834/0.973 可复现）；
rate 换算见 §3.2——**任意频态下大轮数窗口/prof 收敛到 0.83~0.97，
说明 ticks×rate 的时间预估是对的**。

**测量**（R1 双 barrier 窗口 ÷ rate_med；生产档会话）：

| op | size | g1 med (ns) | g56 med (ns) | g56 ppmax (ns) |
|---|---|---|---|---|
| load | 32B | 168 | 155 | 184 |
| load | 64KB | 5826 | 5828 | 6013 |
| store | 32B | 122 | 118 | 201 |
| store | 64KB | 329 | 325 | 431 |

（此表 store 行与 load 共用同会话 rate；store 自标定后，深闲频档对比
两者差异在争用噪声内。）

深闲频档（g1，rate=100）对应测量值，展示频态追踪能力：

| op | size | med (ns) |
|---|---|---|
| load | 32B | 2956 |
| load | 64KB | 104854 |
| store | 32B | 1950 |
| store | 64KB | 6019 |

物理解读：
- **load 64KB 生产档 ≈ 5.8µs** 是 simt LSU 串行读的真实语义（load 数据被
  sink 消费，窗口等数据回来；单 vec ≈ 11.6 GB/s，×56 vec ≈ 650 GB/s 聚合）；
  grid1 与 grid56 中位完全一致（5826 vs 5828）——load 无跨 vec 争用。
- **store 64KB 生产档 ≈ 0.33µs** 是发射窗口：`debug_barrier` 只等发射不等
  GM 写回 drain（与 profiler 的 5.5µs 量级差距即 drain，GM 带宽受限 →
  costmodel 定价用真实 µs 而非 cycles）。
- store 的 ppmax 比 med 大 ~70%（118→201）：vec 启动偏差 + 写争用，
  整核代表值取 ppmax 保守正确。
- 绝对时间随频态变化（32B load 生产档 0.17µs vs 深闲频档 2.9µs），
  **取数必须连同会话 rate 一起记录**。

### 2.6 本方法特有坑

1. **跨 session profiler 差分必错**：Duration 会话间漂移 ±0.3µs 量级，
   小差分信号全被淹没（实测 rate 错 3 倍）；必须同 session 交错 + 轮数差大。
2. **补丁钩子必须全程挂着**：只在预热段挂的话，后续 kernel 首次编译
   拿到的是未补丁 IR，后端报 `Not supported instr`。
3. **编译混在测量序列里会污染整段数据**：编译间隔几十秒，核频跌到低谷，
   之后整批 ticks 偏大（实测 32B store 中位 1889 vs 正常 86）；先编译预热、
   丢第一次 launch，再测量。
4. **动态循环 + 大 BLOCK 爆 simt 栈**：标定 kernel（带 rounds）只能配小
   BLOCK；测量用静态 kernel。
5. **深闲频态不是错误**：卡空闲久了核频跌到 ~100/55 MHz，测出的绝对时间
   变大（32B load 生产档 0.17µs → 深闲频档 2.9µs），但 ticks×rate 与
   profiler 的收敛（R128 时 0.83~0.97，§3.2）不受影响——时间预估正确性
   以收敛比值为准；结果离谱（rate 散布异常、比值明显偏离）就再跑一次，
   复跑仍一致则该频态的结果可用，取数时连同会话 rate 一起记录。
6. **bishengir-install 工具链已验证**：全新 triton 缓存 + bishengir-install
   的 bishengir-compile/hivmc-a5 下，编译、TTIR 补丁、标定、测量全链路绿
   （37 卡 2 实测，rate=1649/1647，补丁自动触发 4 次）。

### 2.7 备选：078 双钟全流程（AIV SYS_CNT 括号）

适用场景：需要 **kernel 内 ns 级真实 µs 括号**（profiler 不可用/不便时）、
或需要 NOP controls 对照与汇编审计。完整复现记录见
`078双钟复现_63卡0_20261125.md`；脚本在本目录 `simt_dualclock/`
（scripts/ 下 8 个备选流程脚本、tests/ 4 个、后端命令模板 json）。

```bash
# 环境同 §2.4：先 source /usr/local/Ascend/cann-9.1.0/set_env.sh，
# 再 export PATH=~/bishengir-install/bin:$PATH（★ bishengir 版本强依赖，
# 顺序反了会被 set_env.sh 覆盖）和 LD_LIBRARY_PATH。

cd <078 工作区>                          # 63：~/loadstore_078/simt_dualclock_clean
                                         # 37：/root/work/loadstore_078/simt_dualclock_clean
python scripts/measure_clock75_simt.py build       # 编译 + audit + controls
python scripts/measure_clock76_dual.py results/timing_review/grid1
python scripts/measure_clock77_blocks.py results/timing_review/grid56
python scripts/analyze_clock77.py results/timing_review/grid56
```

两法同源：078 的 rate 来自 AIV 层 SYS_CNT 括号（kernel 内，ns 级、无
profiler 噪声），是简化法的"金标准"交叉验证（2026-11-26 同日同卡偏差 ≤2%）。

---

## 3. 实测汇总

### 3.1 simd（63 卡 2，248KB×16 轮）

| grid | op | profiler (µs) | 核内跨度 (µs) | 跨度/prof |
|---|---|---|---|---|
| 1 | load | 30.627 | 29.833 | 0.974 |
| 1 | store | 33.594 | 32.317 | 0.962 |
| 56 | load | 191.212 | 182.271 | 0.953 |
| 56 | store | 87.716 | 86.769 | 0.989 |

平均偏差 **3.04%**。

### 3.2 simt（37 卡 1，深闲频会话 rate=100/55~78，R128 大轮数）

轮数大 → load/store 时间占窗口主要部分 → 窗口应与 profiler 整核
Duration 近似。R128 实测（简化法，每 op 自标定，同会话）：

| grid | op | R128 窗口 med (µs) | prof_R128 (µs) | 窗口/prof |
|---|---|---|---|---|
| 1 | load | 92.4 | 101.6 | **0.910** |
| 1 | store | 292.8 | 301.7 | **0.971** |
| 56 | load | 168.6 | 202.2 | **0.834** |
| 56 | store | 1225.7 | 1259.6 | **0.973** |

**结论：R128 时窗口已占 profiler 的 0.83~0.97**——load/store 的搬运时间
占主要，窗口换算的时间就是整核真实搬运时间的近似；差值部分是 kernel
进出/barrier 等固定开销（R1 时窗口/prof 仅 0.12~0.14，轮数越大越收敛，
这正是标定要用轮数差消固定开销的原因）。该会话 rate=100/55~78（深闲频
档），换算与 profiler 依然收敛，证明频态不影响时间预估的正确性。
生产档会话（37 卡 2，rate=1649/1647）同口径复测：R128 收敛
load 0.893 / store 0.955——两个频态结论一致。
