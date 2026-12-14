# Ascend 950PR SIMT 纯写 HBM 带宽 `STG` 指令条数断崖与 `dtype` 打包宽度调研及修复方案

> **文档目的**：完整记录“SIMT 冷态 HBM 纯写屋顶线不能对所有 `dtype` 统一按 `I <= 2 → 1450 GB/s` 建模”这一发现的全部实验证据、脚本与原始数据、机器码反汇编证明、现有守护用例漏检原因，以及可直接落地的 C++ 最小改动方案与回归验证清单，供后续开发者或 AI 无缝接手修改与验证。
>
> **测试平台**：Ascend 950PR（`dav-c310`，56 个物理 AIV 核，128 MiB Write-Back L2 Cache，`ascend-950pr-37` 空闲卡 0 / 卡 2）
> **编译器与工具链**：本分支预构建 `triton-ascend`（`triton-ascend-contig-pr`，含 `superblock_factor` 与 `logical_program_count_hint`）+ `CANN 9.2.0` + `Torch-npu 2.10.0.post7`
> **基准分支**：`pr/vector-contiguous-ldst`（基准 commit `1dbaf9746`）

---

## 一、执行摘要：为什么需要改？一句话结论

现网 [ContiguousMemoryCostModel.cpp#L853-L858](../../../third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp) 在冷态 HBM 纯写（`isPureWrite`）分支中，对**所有数据类型**统一使用每线程 4B 字数 $I = B / (128 \cdot W)$ 作为高速/低速屋顶线开关：

```cpp
// 现网实现（ContiguousMemoryCostModel.cpp:855-857）
if (mode == StageMode::SIMT && simtI > 0.0) {
  bwW = interp1D({2.0, 4.0, 8.0}, {1450.0, 700.0, 700.0}, simtI);
  bwW = std::clamp(bwW, 700.0, 1450.0);
}
```

**硬件实测 + `llvm-objdump -d` 反汇编证明**：
1. 真正触发 **高速档（`~1.48–1.53 TB/s`，追平 SIMD）** vs **半速档（`~625–665 GB/s`，慢于 SIMD `2.4×`）** 断崖的物理判据，**不是**所有 dtype 统一的 $I \le 2$（$\text{bpt} \le 8\text{ B}$），也**不是**每线程元素个数 $\text{ept} \le 2$，而是**编译后单线程发出的全局写指令条数 `st_cnt == 1` vs `st_cnt >= 2`**：
   $$\text{bpt} = \frac{B}{32 \cdot W}, \qquad \text{st\_cnt} = \left\lceil \frac{\text{bpt}}{w_{\max}(\text{dtype})} \right\rceil$$
2. 当前 BiShengIR SIMT 后端的最大单条写指令位宽 $w_{\max}(\text{dtype})$ 存在 **dtype 分化**：
   - **`fp32`**：支持 64-bit 打包 `STG.C.NMFV.b64`（$w_{\max} = 8\text{ B}$） → `bpt <= 8 B`（`I <= 2`）即出 `1 × STG`，实测 **`1,482–1,533 GB/s`**（现网公式对 `fp32` **完全准确**）；
   - **`fp16 / int8`**：目前最高只打包到 32-bit `STG.C.NMFV.b32`（$w_{\max} = 4\text{ B}$），**不会合成 `STG.b64`** → 在 **`bpt = 8 B`（即 `I = 2`）** 时仍被拆成 **`2 × STG.b32`（`st_cnt = 2`）**，实测真 HBM 写带宽只有 **`651–655 GB/s`**，而现网模型会按 `1,450 GB/s` 计价，导致 **`~2.2×` 的带宽高估（耗时低估 ~55%）**！
3. **仅限纯写（`Store only`）存在此高速追平档**：冷态 HBM 满核下，SIMT **纯读（Load）始终在 `~1.0–1.08 TB/s`**、**读写混合（Copy）始终在 `~0.81–0.85 TB/s`**（低 `I` 最高 `~1.2 TB/s`），均不追平 SIMD（`1.42–1.57 TB/s`）；唯独纯写在 `st_cnt == 1` 时可追平 SIMD。

---

## 二、本目录脚本与原始数据索引

所有复现脚本与原始实测 JSON 均已归档在本目录下：

| 实验编号 | 实验目标 | 脚本路径 | 原始数据路径 | 规模 |
|---|---|---|---|---|
| **Exp-0** | `grid = 56` 单波 `clock64 + debug_barrier` 基线（冷/热态） | [scripts/bench_ldst_32b_64k.py](scripts/bench_ldst_32b_64k.py) | [data/results_v2.json](data/results_v2.json) | 288 点 |
| **Exp-1** | **大 Grid（`4,480..64,512`）无插桩 Profiler 全量扫点**（`32 B..64 KB` × `SIMD` + `SIMT W4 F=1/2/4/8/16`，Load & Store） | [scripts/bench_ldst_huge_grid.py](scripts/bench_ldst_huge_grid.py) | [data/results_huge.json](data/results_huge.json) | 144 点 |
| **Exp-2** | **大 Grid `clock64 + debug_barrier + store(TIME)` 冷写对照**（验证插桩盲区后台排水失真 + 双盲验证 `~650 GB/s`） | [scripts/bench_store_clock64_huge.py](scripts/bench_store_clock64_huge.py) | [data/results_store_clk64.json](data/results_store_clk64.json) | 72 点 |
| **Exp-3** | **SIMT 变 `W`（`W = 4/8/16/32/64`, `F = 1`, `fp32`）真 HBM 纯写对照**（`1/8/16/32 KB`，总写 `275–294 MB > 2× L2`） | [scripts/bench_store_sweep_W.py](scripts/bench_store_sweep_W.py) | [data/results_store_sweep_W.json](data/results_store_sweep_W.json) | 21 点 |
| **Exp-4** | **`fp32 / fp16 / int8` 正交对照 + `llvm-objdump` 机器码核验**（`8 KB / 16 KB @ 293.6 MB` × `W = 16/32/64`） | [scripts/bench_store_dtype_W.py](scripts/bench_store_dtype_W.py) | [data/results_store_dtype_W.json](data/results_store_dtype_W.json) | 15 点 |

---

## 三、测试方法论与核心 Kernel

### 3.1 核心测试 Kernel

#### (1) 无插桩纯 Store / Load Kernel（Exp-1、Exp-3）
```python
@triton.jit
def pure_store_kernel(D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.full([BLOCK], 1.0, dtype=tl.float32) + pid.to(tl.float32) * 0.01
    tl.store(D + offs, v)

@triton.jit
def pure_load_kernel(X, OUT, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    # 128B 步长标量落盘：防 DCE、零伪共享、写流量 <0.1%
    tl.store(OUT + pid * 32, tl.sum(x, axis=0))
```

#### (2) `fp32 / fp16 / int8` 正交对照 Kernel（Exp-4）
```python
@triton.jit
def store_fp32(D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.full([BLOCK], 1.0, dtype=tl.float32) + pid.to(tl.float32) * 0.01
    tl.store(D + offs, v)

@triton.jit
def store_fp16(D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.full([BLOCK], 1.0, dtype=tl.float16) + (pid % 17).to(tl.float16)
    tl.store(D + offs, v)

@triton.jit
def store_int8(D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.full([BLOCK], 1, dtype=tl.int8) + (pid % 17).to(tl.int8)
    tl.store(D + offs, v)
```

*(注：后续若要单独验证 `fp16 / int8` 在 `W = 64, bpt = 4 B` 纯 `1 × STG.b32` 下的无 ALU 干扰上限，建议将 `(pid % 17)` 改为无取模的常量或 `(pid & 15)`，详见 §7.2。)*

### 3.2 如何保证测到的是“真正写穿 HBM（GM）”而非 L2 Write-Back 缓冲？

1. **硬件背景**：Ascend 950PR 的 128 MiB L2 Cache 采用 **Write-Back** 策略。Kernel 退出（或核内 `tl.debug_barrier()`）仅保证写事务到达 L2 一致性点，不强制刷盘到片外 HBM。因此单波 `grid = 56 × 64 KB = 3.67 MB` 或 `B <= 1 KB × 64512 = 66 MB` 均会被 L2 写缓冲吃下（实测 `1.2–2.5 TB/s`）。
2. **双硬条件锁定真 HBM 写带宽**：
   - **容积逼宫**：单次 Kernel 连续写入 **`264–294 MB`（> 2× 128 MiB L2）**，并配 512 MiB 轮转冷池（`ColdPool` / `ByteColdPool`，每次 launch 顺延切 4 KB 对齐新地址段）；
   - **背靠背稳态 Profiler**：使用 `torch_npu.profiler`（`Level1 + PipeUtilization`，`skip_first=2, warmup=2, active=10`）连续发射，前一次 launch 填满的 128 MiB 脏 L2 会在下一次 launch 第 1 波开始就被迫持续逐出写回 HBM，整核耗时 `190–470 us`（启动开销 `< 1%`）。
3. **为什么不能在大 Grid 每个 program 内插 `clock64 + debug_barrier + store(TIME)` 测带宽？（Exp-2 实证）**：
   - **小块（`B <= 1 KB`）偏低 2–7×**：`store(TIME, t0) + debug_barrier()` 自占 `150–250 ns` 且打碎跨波流水（如 `W4 F1 @ 1 KB` 从 `47.9 ns/w56 (1197 GB/s)` 恶化到 `329.5 ns/w56 (174 GB/s)`）；
   - **中大块（`16–32 KB`）反常虚高 +33%–65%（占空比稀释 / 盲区后台排水）**：插桩把整核拉慢 1.5× 后，45%–59% 的时间落在 `[t1 → 下波 t0]` 计时盲区，期间 HBM 仍在后台悄悄排空 L2 脏行，导致 `t0..t1` 测出超过硬件真 HBM 极限的假带宽（如 `SIMD 32 KB` 插桩整核仅 `1,153 GB/s`，`Clk64` 却虚高到 `2,293 GB/s`；`SIMT W4 F4 16 KB` 插桩整核仅 `441 GB/s`，`Clk64` 却虚高到 `1,071 GB/s`）；
   - **仅在计时窗占整核 `> 94%` 时双盲吻合**：`SIMT 64 KB` 全 `F=1..16` 下，无插桩 Profiler（`640–664 GB/s`）与 `Clk64`（`620–661 GB/s`）偏差 `< 4%`，直接验证了无插桩大 Grid Profiler 的纯净性。

---

## 四、逐步实验证据链（4 步锁定根因）

### 4.1 步骤 1（Exp-1）：固定 `W = 4` 大 Grid 扫 `B = 32 B..64 KB × F = 1..16` — 发现 SIMT 真写 HBM 全部锁死 `~650 GB/s`

摘录关键结果（完整 144 点见 [data/results_huge.json](data/results_huge.json)）：

| `B` | `grid` (waves) | 总数据 | **Cold Store (`GB/s`)**：SIMD / `W4 F1` / `F4` / `F8` / `F16` | **Cold Load (`GB/s`)**：SIMD / `W4 F1` / `F4` / `F8` / `F16` |
|---:|---:|---:|---|---|
| 1 KB | 64512 (1152) | 66.1 MB (`<L2`) | 283 / 1197 / 1222 / 1208 / 1229 | 121 / 85 / 255 / 389 / **485** |
| **2 KB** | 64512 (1152) | **132.1 MB (`>L2`)** | 531 / **678 / 666 / 654 / 670** | 226 / 158 / 454 / 609 / **655** |
| **4 KB** | 64512 (1152) | **264.2 MB (`>L2`)** | 1028 / **677 / 660 / 659 / 659** | 417 / 270 / 724 / 808 / **820** |
| **8 KB** | 35840 (640) | **293.6 MB (`>L2`)** | 349† / **660 / 579* / 652 / 643** | 733 / 437 / 881 / **985** / 864 |
| **16 KB** | 17920 (320) | **293.6 MB (`>L2`)** | **1573** / **663 / 651 / 653 / 642** | **1140** / 493 / 899 / 908 / 815 |
| **32 KB** | 8960 (160) | **293.6 MB (`>L2`)** | **1551** / 102* / **648 / 649 / 657** | **1379** / 450 / **1053** / 858 / 783 |
| **64 KB** | 4480 (80) | **293.6 MB (`>L2`)** | 947* / **662 / 647 / 640 / 664** | **1539** / 630 / 919 / 894 / 699 |

**观察**：
- Load 与历史标定 100% 吻合：SIMD 达 `1.38–1.54 TB/s`，SIMT `W4 F4` 最高 `1.05 TB/s`（`F=16` 因寄存器墙回落至 `699 GB/s`）；
- Store 出现惊人现象：SIMD 达 `1.55–1.57 TB/s`，但 SIMT 在 `W = 4` 下从 `B = 2 KB` 到 `64 KB`、无论 `F = 1..16` 全部锁死 **`640–678 GB/s`**！
- 注意在 `W = 4` 下，`B = 1 KB → 2 KB` 刚好同时跨越了 **`I = 2 → 4`** 和 **`66 MB → 132 MB`（L2 红线）**，因此必须设计 Exp-3 解耦这两者。

---

### 4.2 步骤 2（Exp-3）：固定总写 `275–294 MB > 2× L2`，扫 `W = 4..64`（`F = 1`, `fp32`）— 证实 `I <= 2` 真 HBM 暴涨 2.41× 追平 SIMD！

完整 21 点结果（见 [data/results_store_sweep_W.json](data/results_store_sweep_W.json)，空闲卡 2）：

| `op` | `B` | `grid` | 总数据 | `W` | `bpt` (`I`) | `avg_us` (`min_us`) | **`BW_avg`** (`BW_min`) | 物理现象 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| store | 1 KB | 268800 | 275.3 MB | 4 | 8 B (**2.0**) | 223.5 (`223.1`) | **`1,231.8`** (`1,233.9`) | **写穿 HBM 后 `I=2` 仍高速！** |
| store | 1 KB | 268800 | 275.3 MB | 8 | 4 B (**1.0**) | 259.7 (`259.3`) | **`1,060.0`** (`1,061.7`) | 高速 |
| store | 8 KB | 35840 | 293.6 MB | 4 / 8 / 16 | 64 / 32 / 16 B (`16 / 8 / 4`) | 443 / 446 / 466 | 663 / 659 / **630.0** | 全在半速档 |
| **store** | **8 KB** | **35840** | **293.6 MB** | **32** | **8 B (`2.0`)** | **193.7** (`190.1`) | **`1,516.1`** (`1,544.4`) | **原地暴涨 2.41×，追平 SIMD！** |
| **store** | **8 KB** | **35840** | **293.6 MB** | **64** | **4 B (`1.0`)** | **198.2** (`197.6`) | **`1,481.4`** (`1,485.8`) | **保持 `1.48 TB/s`！** |
| store | 16 KB | 17920 | 293.6 MB | 8 / 16 / 32 | 64 / 32 / 16 B (`16 / 8 / 4`) | 446 / 459 / 467 | 658 / 640 / **628.5** | 全在半速档 |
| **store** | **16 KB** | **17920** | **293.6 MB** | **64** | **8 B (`2.0`)** | **194.0** (`191.5`) | **`1,513.3`** (`1,533.4`) | **原地暴涨 2.41×，追平 SIMD！** |
| store | 32 KB | 8960 | 293.6 MB | 4 / 16 / 32 / 64 | 256..16 B (`64..4`) | 446 / 456 / 461 / 456 | 659 / 645 / 637 / **644.6** | `W` 到顶 64 仍 `I=4`，永锁半速 |

**关键对比（`W` vs `F` 的本质区别）**：
- `8 KB @ 293.6 MB`，单物理核同为 **32 warps**：`W=4, F=8`（`I=16`）仅 **`652.1 GB/s`**；`W=32, F=1`（`I=2`）达 **`1,516.1 GB/s`**（快 **2.33×**）。
- `16 KB @ 293.6 MB`，单物理核同为 **64 warps**：`W=4, F=16`（`I=32`）仅 **`642.2 GB/s`**；`W=64, F=1`（`I=2`）达 **`1,513.3 GB/s`**（快 **2.36×**）。

---

### 4.3 步骤 3（Exp-4）：`fp32 / fp16 / int8` 正交实验 + `llvm-objdump -d` 反汇编 — 彻底证伪统一 `I <= 2`，锁定 `st_cnt == 1`！

完整 15 点结果 + 反汇编（见 [data/results_store_dtype_W.json](data/results_store_dtype_W.json)，全部 `293.6 MB > 2× L2` 真写 HBM，空闲卡 2）：

| `dtype` | `B` | `W` | `bpt` (`I`) | `ept` | `llvm-objdump -d` 真实 `STG` 指令 | `avg_us` (`min_us`) | **`BW_avg`** (`BW_min`) |
|---|---:|---:|---:|---:|---|---:|---:|
| **`fp32`** | 8 KB | 16 | 16 B (`4`) | 4 | `2 × STG.C.NMFV.b64` | 466.0 (`459.0`) | `630.1` (`639.6`) GB/s |
| **`fp32`** | 8 KB | **32** | **8 B (`2`)** | **2** | **`1 × STG.C.NMFV.b64`** | **191.5** (`188.2`) | **`1,533.4`** (`1,560.0`) GB/s |
| **`fp32`** | 8 KB | **64** | **4 B (`1`)** | **1** | **`1 × STG.C.NMFV.b32`** | **198.0** (`197.5`) | **`1,482.5`** (`1,486.8`) GB/s |
| **`fp16`** | 8 KB | 16 | 16 B (`4`) | 8 | `4 × STG.C.NMFV.b32` | 529.6 (`527.0`) | `554.4` (`557.2`) GB/s |
| **`fp16`** | 8 KB | 32 | **8 B (`2`)** | 4 | **`2 × STG.C.NMFV.b32`**（未合成 b64） | 450.5 (`449.1`) | **`651.7`** (`653.8`) GB/s |
| **`fp16`** | 8 KB | **64** | **4 B (`1`)** | 2 | **`1 × STG.C.NMFV.b32`** | 332.7 (`332.5`) | **`882.4`**\* (`883.0`) GB/s |
| **`int8`** | 8 KB | 16 | 16 B (`4`) | 16 | `4 × STG.C.NMFV.b32` | 535.4 (`533.1`) | `548.4` (`550.7`) GB/s |
| **`int8`** | 8 KB | 32 | **8 B (`2`)** | 8 | **`2 × STG.C.NMFV.b32`**（未合成 b64） | 450.7 (`448.6`) | **`651.4`** (`654.5`) GB/s |
| **`int8`** | 8 KB | **64** | **4 B (`1`)** | 4 | **`1 × STG.C.NMFV.b32`** | 376.9 (`376.4`) | **`778.9`**\* (`780.1`) GB/s |
| **`fp32`** | 16 KB | 32 / **64** | 16 B / **8 B** | 4 / 2 | `2×` / **`1× STG.b64`** | 470.2 / **195.1** | `624.4` / **`1,504.9`** GB/s |
| **`fp16`** | 16 KB | 32 / 64 | 16 B / **8 B** | 8 / 4 | `4×` / **`2× STG.b32`** | 518.1 / 449.0 | `566.7` / **`653.9`** GB/s |
| **`int8`** | 16 KB | 32 / 64 | 16 B / **8 B** | 16 / 8 | `4×` / **`2× STG.b32`** | 525.8 / 448.2 | `558.4` / **`655.1`** GB/s |

**`llvm-objdump -d` 机器码实证（`8 KB, W = 32, bpt = 8 B, I = 2`）**：
```text
# fp32 -> 单条 64-bit STG (1,533.4 GB/s)
300:  2c2800071c0c009c  STG.C.NMFV.b64  R22, [R20]    rs:0 wait:0b0000000 stall:2

# fp16 -> 被拆成 2 条 32-bit STG (651.7 GB/s)
3c8:  2c3400451c0c009c  STG.C.NMFV.b32  R22, [R26+1]  rs:0 wait:0b0000000 stall:2
3d0:  2c3400053c0c009c  STG.C.NMFV.b32  R22, [R26]    rs:1 wait:0b0000000 stall:2

# int8 -> 被拆成 2 条 32-bit STG (651.4 GB/s)
3f8:  2e0000451c0c009c  STG.C.NMFV.b32  R23, [R0+1]   rs:0 wait:0b0000000 stall:2
400:  2e0000053c0c009c  STG.C.NMFV.b32  R23, [R0]     rs:1 wait:0b0000000 stall:2
```

*(注：`*` 处 `fp16 / int8 @ W = 64` 虽已降为 `1 × STG.b32`，但因测试核里 `(pid % 17)` 在 64-warp 循环中多生成了 ~18 条整数取模 + `PRMT`/`SHFI+LOP3` 打包指令——总指令数 `158 / 167` vs `fp32` `123`——导致在 `W=64` 提前撞到 ALU 发射天花板，停在 `882 / 779 GB/s`。但 `int8` 在 `ept = 4` 时仍降成 `1 × STG.b32` 并跳出 650 GB/s 悬崖，已彻底排除“元素数 `ept <= 2`”假设。)*

---

## 五、为什么现有守护用例集没有发现这个 Bug？

要触发此 Bug 必须**同时满足 4 个必要条件**：
1. `dtype` 为小位宽类型（`fp16 / bf16 / int8`，`elemBytes < 4`）；
2. 冷态 HBM 写穿（工作集 `> 64 MiB` 进冷态分支，且总写 `> 128 MiB` 写穿 L2）；
3. 纯写（`isPureWrite`，无读）；
4. 高 `W` 使每线程字节数恰好落在 **`bpt = 8 B`（`I = 2`，或 `2 < I < 4` 插值区）**，且对齐。

逐一审计 `triton-ascend-costmodel-tests` 中 `f240d1b`（37 算子 124 路）及对齐守护集（10 算子 40 路），发现它们是**单因素分别覆盖**，没有任何一条落入上述四维交集：

| 已有守护用例 | `dtype` | 操作 | 工作集（冷/热） | `B` & `W` → `bpt` (`I`) | 漏检原因 |
|---|---|---|---|---|---|
| `v54_sl_fill_fp16_16k_g448` | `fp16` | 纯写 | `7.0 MiB`（热） | `16 KB, W=8` → `64 B` (`I=16`) | 缺②（热态 L2）且缺④（`I=16`） |
| `g1_fill_fp16_16k_w16` | `fp16` | 纯写 | `16 KB`（单核热） | `16 KB, W=16` → `32 B` (`I=8`) | 缺②（`g=1` 不进 L4）且缺④（`I=8`） |
| `v10 / v11 / v12` | `fp16/bf16/int8` | 拷贝 | `14 MiB`（热） | `16 KB, W=8` → `64 B` (`I=16`) | 缺②③④ |
| **`v27_cold_fill_16k_k64_g224`** | **`fp32`** | **纯写** | `224 MiB`（**冷**） | `16 KB, W=8` → `64 B` (`I=16`) | **唯一冷态纯写用例**，但为 `fp32` 且 `I=16`（缺①④） |
| `v25 / v28 / v29b / v31` | `fp32` | 拷贝/归约 | `>= 224 MiB`（冷） | `W=8` → `I=8..64` | 缺①③④ |
| `a01 / a07 / a09 / a10`（对齐守护） | `int8/fp16` | 纯写 | `7–28 MiB`（热） | `4–8 KB, W=16` | 缺②（热态 L2 + 非对齐标量化） |
| `a08_loc_fp16_32k_cold_copy_m1e` | `fp16` | 拷贝 | `448 MiB`（冷） | `32 KB, W=16` → `64 B` (`I=16`) | 缺③④（非纯写 + `I=16`） |

---

## 六、修复方案：为什么靠谱 + 精确 C++ 改动位置

### 6.1 方案设计（零回归、第一性原理）

在 `oneWaveRoofline(...)` 的 `isPureWrite` 分支，将 SIMT 纯写屋顶线的分段自变量从统一的 `simtI = bpt / 4` 改为**有效单线程写指令数 `stCnt = bpt / maxStgBytes`**：

```cpp
// 按当前 BiShengIR SIMT 后端打包宽度定义 maxStgBytes：
//   elemBytes >= 4 (fp32 / int32 / int64 / fp64) -> STG.b64 -> 8.0 B
//   elemBytes <  4 (fp16 / bf16 / int8 / uint8)  -> STG.b32 -> 4.0 B
const double maxStgBytes = (storeElemBytes >= 4) ? 8.0 : 4.0;
const double bpt = opBytes / (32.0 * wEff);          // 等价于 4.0 * simtI
const double stCnt = std::max(1.0, bpt / maxStgBytes);
// stCnt == 1 -> 1450 GB/s；stCnt >= 2 -> 650~700 GB/s（4 条 b32 可选轻微折减至 ~560 GB/s）
bwW = interp1D({1.0, 2.0, 4.0}, {1450.0, 650.0, 650.0}, stCnt);
bwW = std::clamp(bwW, 650.0, 1450.0);
```

*(注：若要保持与现有 `fp32` 守护用例 `v27_cold_fill` 等 100% 逐比特零扰动，可将 `stCnt >= 2` 设为现有 `700.0` 或经守护验证后设为 `650.0`；当 `storeElemBytes >= 4` 时，`stCnt = simtI / 2`，因此 `interp1D({1.0, 2.0, 4.0}, {1450.0, 700.0, 700.0}, stCnt)` 对所有 `fp32 / int64` 与原公式 `interp1D({2.0, 4.0, 8.0}, {1450.0, 700.0, 700.0}, simtI)` **数学上逐比特完全等价**！)*

### 6.2 精确 C++ 改动点（仅 1 个文件、3 处传参）

文件：[third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp](../../../third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp)

1. **`oneWaveRoofline` 签名与实现（`#L814-L858`）**：
   - 末尾增加默认参数 `int64_t storeElemBytes = 4`；
   - `#L855-L858` 改为按 `maxStgBytes = (storeElemBytes >= 4) ? 8.0 : 4.0` 计算 `stCnt` 并插值 `bwW`。
2. **循环调用点（`#L1556-L1560` & `#L1658-L1659`）**：
   - 在 `isStoreOnly` 分支中，已有 `mainS`，记录 `int64_t storeElemBytes = mainS->elemBytes;`（非纯写默认 `4`）；
   - 调用 `oneWaveRoofline(..., isMultiWave, /*stride2d=*/false, storeElemBytes)`。
3. **SIMT 直线调用点（`#L1847` & `#L1888-L1890`）**：
   - 当 `!stores.empty()` 时已有 `sSorted.front()`，取 `int64_t storeElemBytes = stores.empty() ? 4 : sSorted.front().elemBytes;`；
   - 调用 `oneWaveRoofline(..., isMultiWave, anyStride2D, storeElemBytes)`。
   - *(SIMD 直线调用点 `#L1751` 不进 SIMT 分支，沿用默认值 `4` 即可。)*

---

## 七、后续 AI 动手修改前的验证与回归清单

在真正合入代码前，建议按以下 4 步闭环验证（预计总共 < 15 分钟）：

1. **补 2 个极速微核实（30 秒，消除最后两个边角假设）**：
   - **核实 A（`bf16` & `int64`）**：用 `bench_store_dtype_W.py` 增测 `bf16` 和 `int64` 在 `8 KB, W = 32 (bpt = 8 B)` 的带宽与 `llvm-objdump -d`，确认 `bf16` 是否与 `fp16` 一样只出 `2 × STG.b32`（`~650 GB/s`）、`int64` 是否出 `1 × STG.b64`（`~1,500 GB/s`）。
   - **核实 B（去 `% 17` 的纯净 `fp16/int8 @ W = 64, bpt = 4 B`）**：将 `store_fp16` / `store_int8` 的 `(pid % 17)` 改为无取模的常量写或 `(pid & 15)`，确认 `1 × STG.b32` 无重 ALU 干扰时能否同样冲到 `~1,400–1,500 GB/s`（决定 `stCnt == 1` 对 `fp16/int8` 是给 `1450` 还是需要独立档位）。
2. **新增 2 条冷态 HBM 守护用例**（加入 `triton-ascend-costmodel-tests` 的 `cases/family/contiguous/`）：
   - `v55_cold_fill_fp16_8k_k64_g560_w32`（或 `g35840` 直线）：`fp16` 纯写、`B = 8 KB`、`W = 32`（`bpt = 8 B, I = 2, st_cnt = 2`）、总写 `>= 224 MiB`，验证改前低估 ~55%、改后 4 路全 `< 10%`；
   - `v56_cold_fill_int8_8k_k64_g560_w32`：`int8` 纯写、同上，验证改后 4 路全 `< 10%`；
   - *(可选)* `v57_cold_fill_fp32_8k_k64_g560_w32`：`fp32` 纯写、`B = 8 KB`、`W = 32`（`bpt = 8 B, st_cnt = 1`），正面锁死 `fp32` 的 `~1.5 TB/s` 高速档不退化。
3. **全量既有守护回归（零退化）**：
   - 重跑 37 算子 124 路连续访存守护集（预期全部 `124/124 < 10%`，且 `fp32` 与热态用例预测逐比特不变）；
   - 重跑 10 算子 40 路 SIMT 对齐守护集（预期全部 `40/40 < 10%`）。
4. **C++ 单元测试**：
   - 在 `costmodel_ut` 增加单测：固定 `B = 8 KB, W = 32, grid = 35840`（`294 MB` 冷态纯写），断言 `fp32` 预测带宽 `~1,450 GB/s` 而 `fp16 / int8` 预测带宽 `~650–700 GB/s`（耗时比 `~2.1–2.2×`）。
