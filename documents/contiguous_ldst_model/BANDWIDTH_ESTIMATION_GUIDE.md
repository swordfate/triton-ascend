# 连续访存带宽实测依据与 SIMD/SIMT 心算估算手册（Ascend 950PR）

> 本文档整理了“**SIMD ~1.5 TB/s vs SIMT ~0.85 TB/s**”结论的完整测量程序逻辑、全部 13 组 `grid = 1..112` 原始实测数据、同总字节数下“读写 vs 纯读/纯写”延迟差异的硬件机理解释，以及日常可直接套用的 Roofline 心算速判公式。

### 术语精确定义（先看口径，再看数字）

平时简说的“**SIMD ~1.5 TB/s vs SIMT ~0.85 TB/s**”，其精确物理含义是：
- **访问模式**：**读写混合**（既有 `load` 又有 `store`，如 `Y = X + 1` / copy / 常见 elementwise 算子）。
- **统计口径**：**全片 56 核聚合的双向 HBM 总流量速率**，分子是 **读字节数 + 写字节数之和**（不是单边），单位用十进制 `1 GB/s = 10^9 B/s = 1 B/ns`：
  $$\text{BW}_{\text{rw}} = \frac{\text{全片读字节数} + \text{全片写字节数}}{\text{执行时间}}$$
  例如拷贝 `1 GB` 数组（读 `1 GB` + 写 `1 GB` = 总流量 `2 GB`），SIMD 耗时约 `2 GB / 1500 GB/s = 1.33 ms`，SIMT 耗时约 `2 GB / 850 GB/s = 2.35 ms`。
- **生效前提**：**冷 HBM**（数据不在 L2 Cache）+ **56 核满载并发** + **稳态大中块**（若数据热命中 L2，走 L2 聚合带宽 ~5.5 TB/s，不适用此天花板）。
- **按访问类型细分的精确天花板**（对照配置文件 [ascend_950pr_v1.json](../../third_party/ascend/costmodel/profiles/contiguous_memory/ascend_950pr_v1.json)）：

| 访问类型（冷 HBM，56 核聚合） | 分子口径 | SIMD 天花板（模型值 / Suite D 实测） | SIMT 天花板（模型值 / Suite D 实测） |
| :--- | :--- | :---: | :---: |
| **读写混合（`load + store`）** | `读字节 + 写字节` | **1506 GB/s**（实测 1495~1518，简记 **~1.5 TB/s**） | **833 GB/s**（实测 814~850，简记 **~0.85 TB/s**） |
| **纯读（`load` only）** | `读字节` | **1412 GB/s**（实测 1416，简记 **~1.4 TB/s**） | **1075 GB/s**（`g=56` 实测 982~1004，简记 **~1.0 TB/s**） |
| **纯写（`store` only，写穿 HBM）** | `写字节` | **1566 GB/s**（实测 1532，简记 **~1.55 TB/s**） | **1075 GB/s**（简记 **~1.07 TB/s**） |

---

## 一、测量程序逻辑与防漏洞审计

多核聚合带宽上限来自标定套件 [suite_d_grid_bw.py](calibration_f1/suite_d_grid_bw.py)，底层测量与时钟标定封装在 [ldst_common.py](experiments/common/ldst_common.py)。

### 1. Kernel 骨架（极简、无多余计算）

每个 program（核上实例）分配互不重叠的冷地址区间，在循环中连续搬运 `k` 轮，共 3 个变体：
- `carry`（纯读）：每轮 `acc += tl.load(X + base)`
- `store_only`（纯写）：每轮 `tl.store(Y + base, v + i * 0.01)`
- `store_dep`（读 + 写 copy）：每轮 `x = tl.load(X + base); tl.store(Y + base, x + 1.0)`

计时窗口严格写作：
```python
tl.debug_barrier()
t0 = clk()
tl.store(TIME + pid * 16, t0)          # 读完立即落盘，防 SIMT 编译器把 t0 下沉到循环后
for i in range(k):
    base = (pid * k + i) * E + lane    # 核与核、轮与轮地址完全互不重叠
    ...                                # carry / store_only / store_dep
tl.debug_barrier()
t1 = clk()
tl.store(TIME + pid * 16 + 1, t1)
```

### 2. 专门堵住 5 个常见基准测试漏洞的设计

1. **防 L2 缓存作弊（真打 HBM）**：
   - `ldst_common.py` 分配 **1 GB 显存池**（远大于芯片约 128 MB 的 L2），`Slicer(residency="cold")` 每次 launch 往后顺延切出全新 4 KB 对齐地址段，绕回一圈旧数据早已被挤出 L2。
   - kernel 内部地址 `(pid * k + i) * E + lane` 保证同一次 launch 内不同核、不同迭代访问完全不同的地址，零复用。
2. **防编译器展开循环或删掉死代码**：
   - kernel 标注 `@triton.jit(do_not_specialize=["k"])`，强制 `k=1` 与 `k=8/16` 执行完全同一份编译后的机器码，杜绝按 `k` 特化展开。
   - 编译钩子自动检查 TTIR 中两个 `gpu.barrier` 之间的 `window_ops`，确认没有混入归约或地址预计算。
3. **防启动/barrier/首轮建管线污染（斜率差分消元）**：
   - 同配置分别测 `k = 1` 与 `k_hi = 16`（大块 `64KB @ g >= 56` 及 `SIMT 32KB @ g >= 56` 用 `k_hi = 8` 避免超过 1 GB 池），用斜率差分提取**纯稳态每轮耗时**：
     $$b = \frac{T(k_{\text{hi}}) - T(1)}{k_{\text{hi}} - 1}$$
   - 全片聚合带宽统一采用十进制字节速率（`1 B/ns = 1 GB/s`）：
     $$\text{BW}_{\text{chip}} = \frac{\min(g, 56) \times B_{\text{iter}}}{b}$$
     其中 `store_dep` 每轮读 $B$ + 写 $B$，总搬运量 $B_{\text{iter}} = 2B$。
4. **防多核写计时数组争用 + 防快核掩盖慢核**：
   - `TIME` 缓冲区每个 program 独占 `16 × 8B = 128 B`（一整条 cache line），消除 56 核同时写 `t0` 抢占同一条 cache line 带来的 200~700 ns 假延迟。
   - 每个点跑 10 次 launch，取各 program 中位耗时的最大值 `ppmax_ns`（整波耗时由最慢核决定）；并连续跑 3 遍（`pass_idx = 0, 1, 2`），抛弃含编译间隔的第 0 遍，取稳态第 2 遍。
5. **防 SIMT 时钟换算漂移**：
   - SIMD 直接读芯片全局 `SYS_CNT`（硬件 1 tick = 1 ns）。
   - SIMT 读核内 `CLOCK64`，但在同一进程内先用 `g=1, W=4` 跑 `R=1` 对 `R=128` 轮，用 **NPU Profiler 真实端到端 Duration 差值**标定精确的 `ticks/ns` 换算率。

---

## 二、Suite D 完整原始实测数据（`grid = 1 → 112`）

以下全部 13 组数据均直接提取自原始日志 [cal_f1_d_grid_bw_20261128_171554.jsonl](calibration_f1/runs/raw_jsonl_20261128/cal_f1_d_grid_bw_20261128_171554.jsonl)（`pass_idx = 2`，`b` 为稳态每轮耗时 ns，`BW` 为全片聚合带宽 GB/s）。

### 1. SIMD（4 KB / 16 KB / 64 KB 全量）

| 变体（单核每轮总搬运 $B_{\text{iter}}$） | `g=1` | `g=2` | `g=4` | `g=8` | `g=16` | `g=28` | **`g=56`（满核）** | `g=112`（2 波） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SIMD 4KB 纯读** (`carry`, 4 KB) | 218.8 ns<br>19 GB/s | 232.2 ns<br>35 GB/s | 241.4 ns<br>68 GB/s | 250.9 ns<br>131 GB/s | 289.6 ns<br>226 GB/s | 342.7 ns<br>335 GB/s | **493.4 ns**<br>**465 GB/s** | 396.5 ns<br>579 GB/s |
| **SIMD 4KB 纯写** (`store_only`, 4 KB) | 217.3 ns<br>19 GB/s | 218.8 ns<br>37 GB/s | 216.0 ns<br>76 GB/s | 222.5 ns<br>147 GB/s | 220.5 ns<br>297 GB/s | 224.7 ns<br>510 GB/s | **229.1 ns**<br>**1001 GB/s** | 231.1 ns<br>993 GB/s |
| **SIMD 4KB 读写** (`store_dep`, 8 KB) | 225.2 ns<br>36 GB/s | 239.6 ns<br>68 GB/s | 251.5 ns<br>130 GB/s | 264.4 ns<br>248 GB/s | 324.2 ns<br>404 GB/s | 366.5 ns<br>626 GB/s | **530.8 ns**<br>**864 GB/s** | 520.8 ns<br>881 GB/s |
| **SIMD 16KB 纯读** (`carry`, 16 KB) | 287.4 ns<br>57 GB/s | 306.7 ns<br>107 GB/s | 331.8 ns<br>197 GB/s | 354.9 ns<br>369 GB/s | 425.9 ns<br>615 GB/s | 565.4 ns<br>811 GB/s | **778.3 ns**<br>**1179 GB/s** | 675.9 ns<br>1357 GB/s |
| **SIMD 16KB 纯写** (`store_only`, 16 KB) | 242.6 ns<br>68 GB/s | 241.5 ns<br>136 GB/s | 276.1 ns<br>237 GB/s | 271.6 ns<br>483 GB/s | 271.2 ns<br>966 GB/s | 280.0 ns<br>1638 GB/s | **426.9 ns**<br>*2149 GB/s*\* | 558.3 ns<br>1643 GB/s |
| **SIMD 16KB 读写** (`store_dep`, 32 KB) | 272.4 ns<br>**120 GB/s** | 290.5 ns<br>226 GB/s | 314.6 ns<br>417 GB/s | 354.0 ns<br>741 GB/s | 537.1 ns<br>976 GB/s | 764.2 ns<br>1201 GB/s | **1227.4 ns**<br>**1495 GB/s** | 1275.5 ns<br>**1439 GB/s** |
| **SIMD 64KB 纯读** (`carry`, 64 KB) | 560.3 ns<br>117 GB/s | 571.5 ns<br>229 GB/s | 800.3 ns<br>328 GB/s | 796.4 ns<br>658 GB/s | 954.7 ns<br>1098 GB/s | 1296.1 ns<br>**1416 GB/s** | **2592.1 ns**<br>**1416 GB/s** | 2747.6 ns<br>1336 GB/s |
| **SIMD 64KB 纯写** (`store_only`, 64 KB) | 594.7 ns<br>110 GB/s | 599.3 ns<br>219 GB/s | 779.7 ns<br>336 GB/s | 779.8 ns<br>672 GB/s | 780.4 ns<br>1344 GB/s | 1183.7 ns<br>1550 GB/s | **2395.2 ns**<br>**1532 GB/s** | 2396.8 ns<br>**1531 GB/s** |
| **SIMD 64KB 读写** (`store_dep`, 128 KB) | 1012.4 ns<br>**129 GB/s** | 1033.5 ns<br>254 GB/s | 1180.4 ns<br>444 GB/s | 1370.9 ns<br>765 GB/s | 1996.4 ns<br>1050 GB/s | 2641.8 ns<br>1389 GB/s | **4836.6 ns**<br>**1518 GB/s** | 4828.8 ns<br>**1520 GB/s** |

> \*注：`SIMD 16KB 纯写 @ g=56` 出现 `2149 GB/s` 是因为总写量 $16\text{ KB} \times 56 \times 16 = 14.3\text{ MB}$ 远小于 ~128 MB L2 写回缓冲，写操作短时被 L2 吃下而未立刻冲刷到 HBM；当单核块增至 64 KB（总写 28.7 MB 超出写回排空速率）或读写混合（16KB/64KB `store_dep`）时，全部收敛回真实的 HBM 天花板 **1.50~1.53 TB/s**。

### 2. SIMT（`W=16` 16 KB & `W=64` 32 KB 全量）

| 变体（单核每轮总搬运 $B_{\text{iter}}$） | `g=1` | `g=2` | `g=4` | `g=8` | `g=16` | `g=28` | **`g=56`（满核）** | `g=112`（2 波） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SIMT `W=16` 16KB 纯读** (`carry`, 16 KB) | 538.6 ns<br>30 GB/s | 532.3 ns<br>62 GB/s | 543.6 ns<br>121 GB/s | 570.6 ns<br>230 GB/s | 607.7 ns<br>431 GB/s | 729.8 ns<br>629 GB/s | **934.4 ns**<br>**982 GB/s** | 852.2 ns<br>1077 GB/s |
| **SIMT `W=16` 16KB 读写** (`store_dep`, 32 KB) | 977.4 ns<br>**34 GB/s** | 997.7 ns<br>66 GB/s | 1023.4 ns<br>128 GB/s | 1022.0 ns<br>256 GB/s | 1119.2 ns<br>468 GB/s | 1350.1 ns<br>680 GB/s | **2255.3 ns**<br>**814 GB/s** | 2450.9 ns<br>749 GB/s |
| **SIMT `W=64` 32KB 纯读** (`carry`, 32 KB) | 904.7 ns<br>36 GB/s | 908.4 ns<br>72 GB/s | 923.2 ns<br>142 GB/s | 967.6 ns<br>271 GB/s | 998.4 ns<br>525 GB/s | 1295.3 ns<br>708 GB/s | **1827.4 ns**<br>**1004 GB/s** | 1516.5 ns<br>1210 GB/s |
| **SIMT `W=64` 32KB 读写** (`store_dep`, 64 KB) | 1861.1 ns<br>**35 GB/s** | 1870.4 ns<br>70 GB/s | 1870.7 ns<br>140 GB/s | 1866.9 ns<br>281 GB/s | 1876.4 ns<br>559 GB/s | 2384.6 ns<br>770 GB/s | **4319.6 ns**<br>**850 GB/s** | 4148.5 ns<br>**885 GB/s** |

### 3. 核心结论一览（`g=28 → g=56` 撞墙指纹）

- **SIMD 撞墙**：`64KB 读写` 在 `g=28 → 56` 时核数翻 2 倍，每轮耗时从 `2642 ns` 同步翻倍到 `4837 ns`，总带宽死死钉在 **1518 GB/s**（`g=112` 为 `1520 GB/s`）；`64KB 纯读` 在 `g=28` 和 `g=56` 都是精确的 **1416 GB/s**；`64KB 纯写` 为 **1532 GB/s**。
- **SIMT 撞墙**：`32KB 读写` 在 `g=1..16` 完全无争用（耗时纹丝不动停在 `1861~1876 ns`，带宽 35→70→140→281→559 GB/s 严格线性扩展）；但 `g=28 → 56` 核数翻倍时，耗时直接跳涨 `2385 → 4320 ns`，总带宽卡死在 **850 GB/s**（`16KB W=16` 为 **814 GB/s**）；纯读则稳定在 **~1.0 TB/s**（`982~1004 GB/s`）。

---

## 三、为什么同总 KB 下，读写的延迟会高于纯读或纯写？

先说一个**非常关键的事实**：不要一概而论——**SIMD 和 SIMT 的表现正好相反**！结合单核循环 Suite C 原始日志 [cal_f1_c_loop_20261128_171328.jsonl](calibration_f1/runs/raw_jsonl_20261128/cal_f1_c_loop_20261128_171328.jsonl) 和上表 Suite D，逐一拆清楚：

### 1. SIMT：同总 KB 下，读写确实明显更慢（单核、满核都更慢）

先看铁证（均为**同总搬运量 = 32 KB/轮**或折算至每 32 KB）：

| 对比项（SIMT） | 单核稳态 `b`（Suite C / D `g=1`） | 满核 `g=56`（Suite D） | 满核有效带宽 |
| :--- | :---: | :---: | :---: |
| `W=64, 32KB 纯读`（总 32 KB） | **880 ~ 905 ns** | **1827 ns** | **1004 GB/s** |
| `W=16, 16KB 读写`（总 32 KB） | **977 ~ 983 ns** | **2255 ns（+23.4%）** | **814 GB/s** |
| `W=64, 32KB 读写`（总 64 KB，折算每 32 KB） | **931 ~ 937 ns** | **2160 ns（+18.2%）** | **850 GB/s** |

再看同 `W`、同单次块大小 `B`（Suite C 单核 `g=1`）：
- `W=16, B=16KB`（每线程 4 个 fp32，即 `I = 4`）：`carry` = `523 ns`，`store_only` = `476 ns`，`store_dep` = **`983 ns` ≈ `523 + 476`**（完全没有重叠！）。
- `W=4, B=4KB`（同样 `I = 4`）：`carry` = `482 ns`，`store_only` = `123 ns`，`store_dep` = **`905 ns`**（比 `482 + 123` 还多出 ~300 ns！）。
- 反观 `W=64, B=16KB`（`I = 2`）：`carry` = `476 ns`，`store_dep` = **`533 ns`**（几乎没变慢！）。

**背后的 3 个物理原因**：
1. **数据依赖 `load → use → store` 锁死单轮串行**：`store_dep` 必须等 `LDG` 把数据从 HBM 取回寄存器、算完 `x + 1`，才能发射 `STG`；而纯写（`store_only`）没有等待读返回的依赖，写进 write-buffer 就能立刻发下一轮（小块 `W=16, 4KB store_only` 单核甚至只要 **63 ns**）。
2. **`I >= 4` 时寄存器/指令窗口卡死，无法跨轮重叠**：SIMT 没有独立的“读 DMA 引擎 + 写 DMA 引擎”，读（LDG）和写（STG）都由同一批 warp 发射并占用同一套寄存器和记分板（scoreboard）。当每线程处理量较小（`I <= 2`）时，多 warp 轮转还能把一轮的写和另一轮的读藏起来（`W=64, 16KB`: `476 → 533 ns`）；一旦 `I >= 4`，寄存器和未完成访存槽位（outstanding MSHR）被占满，被迫退化成**“本轮读彻底返回 → 本轮写全部推完 → 再发下一轮读”**，单核读写耗时直接膨胀到纯读的 ~2 倍。
3. **满 56 核时读写混发导致总线与 L2 额外损耗（`1004 → 814~850 GB/s`）**：
   - SIMT 是细粒度 cache-line 事务穿过 L1/L2 直连 HBM。56 核同时高强度读写混发时，一方面触发 **HBM 总线读-写方向切换惩罚（tRTW / tWTR）** 和 L2 写分配/脏行驱逐（write-back eviction）；
   - 另一方面，L1/L2 的片外请求队列被读请求和写回请求共享，写回积压会反过来顶住读请求发射，导致满核有效带宽比纯读低 **15%~20%**。

### 2. SIMD：稳态循环里同总 KB 读写反而更快，只有 3 种特殊情况显得更慢

查 Suite C（`g=1`）和 Suite D（`g=56`）的同总 KB 对比：

| 对比项（SIMD） | 单核 `k=1`（非循环单次） | 单核稳态循环 `b`（Suite C `g=1`） | 满核 `g=56`（Suite D） |
| :--- | :---: | :---: | :---: |
| **总 32 KB**：`32KB 纯读` / `32KB 纯写` | `780 ns` / `550 ns` | **`390 ns` / `374 ns`** | — |
| **总 32 KB**：`16KB 读 + 16KB 写` | **`826 ns`（更慢！）** | **`285 ns`（反而快 ~27%！）** | `1227 ns` (**1495 GB/s**) |
| **总 64 KB**：`64KB 纯读` / `64KB 纯写` | `1109 ns` / `865 ns` | **`554 ns` / `596 ns`** | `2592 ns` (**1416 GB/s**) / `2395 ns` (**1532 GB/s**) |
| **总 64 KB**：`32KB 读 + 32KB 写` | **`1034 ns`** | **`361 ns`（反而快 ~35%！）** | — |
| **总 128 KB**：`64KB 读 + 64KB 写`（折算每 64 KB） | `1460 ns`（730 ns/64KB） | `1027 ns`（**514 ns/64KB**） | `4837 ns`（**2418 ns/64KB, 1518 GB/s**） |

- **为什么 SIMD 稳态循环里同总 KB 读写反而更快？**
  - 因为 Ascend SIMD 核内有**两套独立 DMA 引擎**：**MTE2（GM→UB 读）** 和 **MTE3（UB→GM 写）**。在 `<= 32 KB` 开启 UB 多缓冲的稳态循环里，第 $i$ 轮的 MTE3 写回和第 $i+1$ 轮的 MTE2 预取**完全并行重叠**！所以搬 32 KB（16KB 读 + 16KB 写）只是 1 次 16KB 读和 1 次 16KB 写并行跑，耗时接近单次 16KB（`285 ns`），比 MTE2 独自扛 32KB（`390 ns`）快得多。
  - 到满核 `g=56` 时，SIMD 大粒度 DMA 突发也能稳定打满 **1.50~1.52 TB/s**，与 64KB 纯写（`1.53 TB/s`）持平，甚至略高于 64KB 纯读（`1.42 TB/s`）。
- **那 SIMD 什么情况下会显得“读写比纯读/纯写慢”？** 只有这 3 种情况：
  1. **非循环单次操作（`k=1`）**：只有 1 轮，没有下一轮可重叠，必然 `MTE2 读 → Vector 算 → MTE3 写` 三段首尾串联（如 `16KB 读写` `k=1` 要 `826 ns`，大于 `32KB 纯读` 的 `780 ns` 和 `32KB 纯写` 的 `550 ns`）。
  2. **大块 `>= 64 KB` 失去完整双缓冲重叠**：UB 总容量装不下 `2 × (64KB 读 + 64KB 写)`，MTE2/MTE3 并行度下降，单轮耗时从 `361 ns`（32KB 读写）跳到 `1027 ns`（64KB 读写），但按每 64 KB 折算（`514 ns`）仍未慢于 64KB 纯读（`554 ns`）。
  3. **拿读写去和小块纯写（4KB/16KB `store_only`）比**：小块纯写大部分落进 L2 写缓冲就返回了（`4KB 纯写 @ g=56` 仅 `229 ns`），而带读的 `store_dep` 必须老老实实等冷数据从 HBM 读回来（`4KB 读写 @ g=56` 要 `531 ns`）。

---

## 四、“单核每轮 16 KB 怎么撞上带宽天花板”？手算过程与案例验算

### 1. Roofline 判据（一行算术）

对满 56 核并发（`g >= 56`）的稳态循环，每轮真实耗时满足：
$$t_{\text{iter}} \approx \max\!\big(t_{\text{local}},\; t_{\text{bw}}\big), \qquad t_{\text{bw}}\;(\text{ns}) = \frac{56 \times B_{\text{iter}}\;(\text{Bytes})}{\text{BW}_{\text{chip}}\;(\text{GB/s})}$$

> 单位小技巧：字节数直接除以十进制 `GB/s`，结果单位就是 **ns**（因为 $1\text{ GB/s} = 1\text{ B/ns}$）。
> 只要 **$t_{\text{bw}} > t_{\text{local}}$**，就说明已经撞上全片 HBM 带宽天花板！

### 2. 正面案例：`sb05_loop_copy_8k_g224_w16`（为什么 16 KB/轮铁定撞墙？）

取自整核守护评测 [cpp_guard_comparison.csv](guard_f1/runs/cpp_eval_simp_max/cpp_guard_comparison.csv)：
- **工况**：`g = 224`（56 核跑 4 波），循环 `k = 16` 轮，每轮 **8 KB 读 + 8 KB 写** → 单核每轮搬运量 $B_{\text{iter}} = 16\text{ KB} = 16384\text{ B}$。
- **Step 1：判撞墙（比 $t_{\text{bw}}$ 和 $t_{\text{local}}$）**
  - **SIMD**：$t_{\text{bw}} = 56 \times 16384 / 1500 \approx \mathbf{612\text{ ns/轮}}$，而单核 8KB 读写本地 $t_{\text{local}} \approx \mathbf{250\text{ ns/轮}}$（介于上表 4KB 读写 225 ns 和 16KB 读写 272 ns 之间）→ **$t_{\text{bw}}$ 是 $t_{\text{local}}$ 的 2.4 倍，死死撞墙！**
  - **SIMT（`W=16`）**：$t_{\text{bw}} = 56 \times 16384 / 850 \approx \mathbf{1079\text{ ns/轮}}$，而单核 8KB 读写本地 $t_{\text{local}} \approx \mathbf{520\text{ ns/轮}}$ → **$t_{\text{bw}}$ 是 $t_{\text{local}}$ 的 2.1 倍，同样死死撞墙！**
- **Step 2：用“总字节 ÷ 天花板”直接心算整核耗时**
  - 全片总搬运量 $= 224 \times 16 \times 16384\text{ B} = \mathbf{58.72\text{ MB}}$（十进制）
  - **SIMD 心算**：$58.72\text{ MB} / 1500\text{ GB/s} + 1.7\,\mu\text{s（启动）} = 40.8\,\mu\text{s}$（加 4 波首尾建管线 ~8 µs → 约 `49 µs`；**实测 `49.00 µs`**）
  - **SIMT 心算**：$58.72\text{ MB} / 850\text{ GB/s} + 1.7\,\mu\text{s（启动）} = \mathbf{70.8\,\mu\text{s}}$（**实测 `F=2: 70.92 µs`，`F=4: 71.38 µs`**，误差 < 0.3%，且开更大 `F` 完全无法提速！）

### 3. 反面案例：`sb04_loop_carry_4k_g224_w16`（为什么 4 KB/轮没撞墙，SIMT 能反杀？）

- **工况**：同样 `g = 224`（4 波）、`k = 16` 轮，但每轮只是 **4 KB 纯读** → $B_{\text{iter}} = 4\text{ KB} = 4096\text{ B}$。
- **Step 1：判撞墙**
  - **SIMD**：$t_{\text{bw}} = 56 \times 4096 / 1416 \approx \mathbf{162\text{ ns/轮}}$，但上表实测 SIMD 4KB 纯读单核 $t_{\text{local}} = \mathbf{219\text{ ns/轮}}$（满核叠小块开销更是 `493 ns/轮`）→ **$t_{\text{bw}} < t_{\text{local}}$，根本没摸到 HBM 天花板！**
  - **SIMT（`W=16`）**：$t_{\text{bw}} = 56 \times 4096 / 1000 \approx \mathbf{229\text{ ns/轮}}$，同样低于单核 `4KB` 本地开销（Suite C `W=16, 4KB carry` = **`423 ns/轮`**）→ **也没撞墙！**
- **Step 2：结论验算**
  - 全片总搬运量仅 $224 \times 16 \times 4096\text{ B} = \mathbf{14.68\text{ MB}}$，SIMD 实测 `26.18 µs`（有效带宽才 `600 GB/s`，连 1.4 TB/s 一半都不到）。
  - 既然没撞带宽墙，拼的就是谁能消掉多波次 + 小块发射开销：SIMT 开 `F=4` 把 4 波合并为 1 波，直接从 `31.83 µs`（`F=1`）降到 **`19.24 µs`**，反杀 SIMD 的 **`26.18 µs`**！

---

## 五、日常 3 秒速判速查表

拿到一个满核连续访存算子（`g >= 56`），直接按 **临界每轮字节数** 心算：
$$B_{\text{crit}} = \frac{t_{\text{local}} \times \text{BW}_{\text{chip}}}{56}$$

| 路线 & 访问类型 | 满核 HBM 天花板 $\text{BW}_{\text{chip}}$ | 典型小中块单核 $t_{\text{local}}$ | 撞墙临界 $B_{\text{crit}}$（每核每轮） |
| :--- | :---: | :---: | :---: |
| **SIMD 纯读** | **~1.42 TB/s** | 220 ~ 300 ns | **~6 ~ 8 KB/轮** |
| **SIMD 读写 / 纯写** | **~1.50 ~ 1.53 TB/s** | 220 ~ 300 ns | **~6 ~ 8 KB/轮** |
| **SIMT 纯读** | **~1.00 TB/s** | 400 ~ 540 ns | **~7 ~ 10 KB/轮** |
| **SIMT 读写** | **~0.81 ~ 0.85 TB/s** | 430 ~ 980 ns | **~6.5 ~ 15 KB/轮** |

### 速判口诀
1. **单核每轮总搬运（读 + 写之和） $\ge 12\text{–}16\text{ KB}$ 且 `g >= 56`**：
   - 铁定撞上全片 HBM 带宽墙。直接用 **`总字节 / 1500 GB/s`（SIMD） vs `总字节 / 850 GB/s`（SIMT 读写，纯读用 `1000 GB/s`）** 估算整核时间。
   - **SIMD 天然快 1.4× ~ 1.8×**，SIMT 开再大 `F` 也拉不回带宽墙。
2. **单核每轮总搬运 $\le 4\text{–}8\text{ KB}$**：
   - 还没撞带宽墙，瓶颈在单核本地延迟与多波次切换开销。
   - 若同时满足 **`g >= 112`（多波次）+ 循环次数较多**，SIMT 开 `F = 2/4/8` 合波隐藏延迟，很有机会反超 SIMD；若只是单波（`g <= 56`）或不循环，通常 SIMD 略快或两者接近。
3. **小 grid（`g <= 16`）**：
   - 肯定不撞全片带宽墙，拼的是**单核本地带宽**：SIMD 单核高达 `110~130 GB/s`（大块），SIMT 单核仅 `30~36 GB/s`，大中块 SIMD 明显更快；只有极小块（`<= 1~2 KB`）或带复杂动态 mask 打断 SIMD 双缓冲时，SIMT 才可能占优。

---

## 六、关键辨析：SIMD 跨 iter 流水后总数据量超过 8 KB，为何“小块循环”仍按单 iter 定义？

因为**决定是否撞上全片 HBM 带宽墙的，不是“总搬运量”，而是“稳态发射速率（字节/秒）”**。循环次数 `k` 在分子分母里会直接约掉：

$$\text{单核稳态吞吐} = \frac{k \times B_{\text{iter}}}{k \times t_{\text{iter}}} = \frac{B_{\text{iter}}}{t_{\text{iter}}}$$

1. **双缓冲（`multibuffer = 2`）确实开启了，但它不能把多轮小 DMA 合并成一条大 DMA**：
   - 对比 Suite C `SIMD 4KB carry`：单次 `k=1` 耗时 `470 ns`，稳态 `k=32` 降到 `226 ns/轮`，说明跨 iter 流水已经把 `MTE2` 搬运和 `Vector` 计算重叠了起来。
   - 但每次迭代依然要发射一条**独立的 4 KB DMA 命令**，走完一轮固定地板（Scalar 地址/循环控制 + `set_flag/wait_flag` 管线同步 + 小块 DMA 命令最小间隔）。实测 `1 KB`（`212 ns`）与 `4 KB`（`226 ns`）稳态每轮耗时几乎相同，这 **~215 ns** 是硬性的“每轮命令地板”，流水线再怎么叠也消不掉。
2. **算一笔吞吐账（同样每核总搬 64 KB）**：
   - **1 轮 × 64 KB**（`B_iter = 64 KB`）：发 1 条大突发 DMA，单核稳态 `560 ns` → **117 GB/s/核**，56 核直接打满 **1416 GB/s**。
   - **16 轮 × 4 KB**（`B_iter = 4 KB, k = 16`，总搬运同样 64 KB）：哪怕双缓冲全开，仍要受限于 `>= 219 ns/轮` 地板，单核顶天 `4096 B / 219 ns ≈ 19 GB/s/核`；满 56 核叠小块并发仲裁后 `493 ns/轮`，全片总带宽只有 **465 GB/s**——**哪怕 `k = 1000`（总数据量 4 MB/核），速率依然卡死在 465 GB/s，永远撞不到 1.42 TB/s 的 HBM 天花板**。
3. **结论**：只要编译器不会把循环里的多次小 `load` 合并成单条大 DMA，**“小块循环”必须且只能按单 iter 的有效搬运字节数 $B_{\text{iter}}$ 定义**（而不是 `k × B_iter`）。而 SIMT 开启 `F = 2/4/8`（superblock 合波）相当于把多个小块 program 拼进同一个核同时在途发请求，直接突破了 SIMD 单核“每轮 1 条小 DMA + 双缓冲深度 2”的吞吐天花板。

