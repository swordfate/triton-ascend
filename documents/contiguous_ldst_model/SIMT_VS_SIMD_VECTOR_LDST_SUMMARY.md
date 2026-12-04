# Ascend 950PR 纯向量连续访存：什么场景下 SIMT 比 SIMD 更快？（现象、机理与实测/IR 佐证汇总）

> **定位与口径**：本文档仅讨论 **纯向量连续访存**（1D flat `c1` + 2D runtime-stride `c2`，不含 `tl.dot`、间接 gather/scatter、原子与 prefix scan），基于 Ascend 950PR（56 物理 AIV 核、248 KB UB、128 MB L2）上的 7,692 条微基准标定数据、54 算子 187 路端到端 NPU Profiler 守护实测（[cpp_guard_comparison.csv](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_f1/runs/cpp_eval_simp_max/cpp_guard_comparison.csv)）以及 HIVM IR / 编译器源码核查，系统总结 **SIMT 能够反超（或打平）SIMD 的 5 类精确场景、每一类的底层硬件原因、以及超出边界后 SIMD 赢回的翻转条件**。

---

## 一、总览速查表：SIMT 占优的 5 类纯向量连续访存场景

| # | SIMT 占优（或打平）场景 | 实测领先倍率 | 一句话核心根因 | 翻转回 SIMD 的边界条件 |
|---|---|---:|---|---|
| **1** | **多波次小块循环 + 超级块 `F > 1`**（`grid >= 112`, `B <= 4 KB`，冷/热态均成立，含归约循环） | **SIMT 快 1.22× ~ 2.56×** | SIMT 用 `F=2/4/8` 将 4~8 波压成 1 波，免去多波串行延迟；SIMD 恒 `F=1` 必须跑完所有波次 | 单核块较大（`>=8 KB`）或读写打满 HBM 带宽墙（SIMD 1.5 TB/s 赢回） |
| **2** | **纯读 + 运行时半有效动态 Mask + 带 `other=` 的循环**（`dyn_mask_50`） | **SIMT 快 ~1.09×**（单核 4KB 抹平 SIMD 原 2× 优势） | SIMD 在 `scf.if (cut < BLOCK)` 内每轮执行 `PIPE_V` 清零 UB 并插 `PIPE_V→PIPE_MTE2` 屏障，打断双缓冲；SIMT 仅用寄存器 `sel` | **全 true 动态 Mask（`dyn_mask_100`）**、无 `other=`、单条无循环、或带写覆盖循环 → **SIMD 仍快 1.3× ~ 2×** |
| **3** | **低并发/小 `grid` 的 4 KB 纯写循环**（`store_only`，未触及 HBM 写带宽上限） | **SIMT 每轮快 1.8× ~ 3.4×** | SIMT `SIMT_STG` 走非阻塞 fire-and-forget 写队列（每轮仅付 `T_sus = 63 ns` 塞队列，退出才等 1 次排空）；SIMD 循环写同基址 `Y` 每轮等 MTE3 事务（`217 ns`） | 满核/多波次总写量打穿 L2 写缓冲触发背压（如 `g=56/224`）→ SIMD 1566 GB/s 反超 SIMT 620~640 GB/s |
| **4** | **小块（`<= 4 KB`）同基址多条连续 Store**（`>= 3~4` 条同指针连写） | **SIMT 快 ~1.65×**（`S4_same 4KB`） | SIMD 对同基址多 store 插 MTE3 写-写串行屏障（耗时翻 2.26×）；SIMT 无同指针 MTE3 屏障（`S4_same ≈ S4_diff`） | 异指针多写、块增大至 `16 KB`、或以读为主且仅 2 条同指针写 → SIMD 仍更快 |
| **5** | **极小块单次搬运**（`64 B ~ 512 B` 直线） | **持平 ~ 微超（`0.99× ~ 1.01×`）** | 实际传输 `<3 ns`，两端均被固定启动/往返底噪主导，SIMT 用少 warp（`W=1..4`）与 SIMD 拉平 | 块增大至 `>= 1~4 KB` 单波直线 → SIMD 凭低延迟与高单核带宽拉开 1.3× ~ 2.5× |

---

## 二、逐项深挖：现象、底层原因与实测 / IR 佐证

### 场景 1（工程收益最大）：多波次小块循环开启 Superblock `F > 1`

#### 1. 实测现象与数据证据
来自端到端 NPU Profiler 守护集 [cpp_guard_comparison.csv](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_f1/runs/cpp_eval_simp_max/cpp_guard_comparison.csv)（`AutoBlockify=True` 生产态）：

| 守护用例 | 算子规格 | SIMD（`F=1`）实测 | SIMT 最佳 `F` 实测 | 胜出倍率 |
|---|---|---:|---:|---:|
| `sb02_loop_carry_4k_g224_w4` | 4 KB 读累加，`K=16, g=224`（4 波），冷态 | `25.07 µs` | `W=4, F=4`: **`20.61 µs`** | **SIMT 快 1.22×** |
| `sb04_loop_carry_4k_g224_w16` | 4 KB 读累加，`K=16, g=224`（4 波），冷态 | `26.18 µs` | `W=16, F=4`: **`19.24 µs`** | **SIMT 快 1.36×** |
| `sb07_loop_red_max_4k_g224_w8` | 4 KB 循环归约，`K=16, g=224`（4 波），冷态 | `49.14 µs` | `W=8, F=4`: **`26.10 µs`** | **SIMT 快 1.88×** |
| `sb08_loop_hot_1k_g224_w4` | 1 KB 读累加，`K=32, g=224`（4 波），**热态 L2** | `12.07 µs` | `W=4, F=4`: **`7.52 µs`** | **SIMT 快 1.61×** |
| `e16_sb_f8_loop_1k_g448_w2` | 1 KB 读累加，`K=16, g=448`（**8 波**），冷态 | `32.16 µs` | `W=2, F=8`: **`12.56 µs`** | **SIMT 快 2.56×** |

#### 2. 底层硬件与架构原因
- **SIMD 无法跨 program 合波（恒有 `F = 1`）**：Ascend 950PR 有 **56 个物理向量核**。当单个逻辑 program 很小（`1~4 KB`）而 `grid` 很大（`224` 或 `448`）时，SIMD 每个核 1 次只接 1 个 program，单波远吃不满 HBM 带宽（属于**本地延迟主导**），被迫串行跑完 **4 波甚至 8 波**，每波都要重复付一遍完整的循环体延迟。
- **SIMT 超级块合并（`F = 2/4/8`）把波次压缩至 `1/F`**：
  - 编译器将相邻 `F` 个逻辑 program 打包到同一个物理核并发执行：
    $$R_{\text{eff}} = W \cdot F, \qquad B_{\text{core}} = F \cdot B_{\text{prog}}, \qquad g_{\text{phys}} = \lceil g_{\text{logical}} / F \rceil$$
  - **关键物理不变量**：每线程搬运量 $I = B_{\text{core}} / (128 \cdot R_{\text{eff}}) = B_{\text{prog}} / (128 \cdot W)$ **完全不变**！只要合并后的等效 warp 数 `R_eff` 没撞穿单核 `1024 / R_eff` 寄存器墙（如 `W=4, F=4 → R_eff=16`，每线程仍有 64 个 32-bit 寄存器，零溢栈），把 4~8 波压缩成 1 波后，单波耗时只小幅上涨，总耗时却因波次减少而大幅反超 SIMD！
  - 在归约循环（`sb07`）中优势进一步放大到 **1.88×**：因为 SIMD 归约本身会打断 UB 双缓冲（单核优势缩水），叠加 4 波串行更慢，而 SIMT `F=4` 直接 1 波跑完。

#### 3. 翻转回 SIMD 的边界（实测反例）
- 一旦进入 **HBM 带宽受限区**，压波次不再降总时间（芯片总搬运量 `g_phys · B_core` 守恒）：
  - `sb03_loop_copy_4k_g224_w4`（4 KB 读 + 4 KB 写，总 8 KB/轮）：SIMD **`37.58 µs`** vs SIMT `F=4` `47.30 µs`（SIMD 赢，因 SIMD 满核读写 HBM 带宽 `1506 GB/s` 远高于 SIMT `780~833 GB/s`）；
  - `sb05_loop_copy_8k_g224_w16`（8 KB 读 + 8 KB 写）：SIMD **`49.00 µs`** vs SIMT `F=2/4` `70.92 / 71.38 µs`（既撞 HBM 带宽墙，又在 `F=4, R_eff=64` 撞 16 寄存器墙）。

---

### 场景 2：纯读 + 运行时半有效动态 Mask + 带 `other=` 的循环（`dyn_mask_50`）

#### 1. 实测现象与数据证据
对比 **全 true（`dyn_mask_100`）** 与 **半有效（`dyn_mask_50`）** 的真实 NPU 数据（[cpp_guard_comparison.csv](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_f1/runs/cpp_eval_simp_max/cpp_guard_comparison.csv) & `Suite C`）：

| 测试场景 | Mask 运行时状态 | SIMD 实测 | SIMT 实测 | 结论 |
|---|---|---:|---:|---|
| `Suite C` 4KB 循环（`g=1`） | 无 mask（基准） | **`226.3 ns/轮`** | `W=16`: `423.2 ns/轮` | SIMD 快 1.87× |
| `Suite C` 4KB 循环（`g=1`） | **动态全 true（`dyn_mask_100`）** | **`226.1 ns/轮`**（零开销！） | `W=16`: `505.2 ns/轮` | **SIMD 快 2.23×** |
| `g25_loop_dyn_mask_100_16k_g56` | **动态全 true（`16KB, K=32, g=56`）** | **`23.23 µs`** | `W=16/64`: `41.17 / 30.05 µs` | **SIMD 快 1.29× ~ 1.77×** |
| `Suite C` 4KB 循环（`g=1`） | **动态 50% + `other=0`（`dyn_mask_50`）** | **`469.9 ns/轮`**（暴涨 **2.08×**！） | `W=16`: `~470 ns/轮` | SIMD 双缓冲崩溃，优势归零 |
| `g26_loop_dyn_mask_50_16k_g1` | **动态 50% + `other=0`（`16KB, K=32, g=1`）** | `19.97 µs` | `W=16`: **`18.72 µs`**；`W=64`: **`18.32 µs`** | **SIMT 反超 SIMD 1.09×！** |

#### 2. 底层硬件原因 + HIVM IR 佐证
- **已核实的真实 HIVM IR 机制**：
  - 对于 `for i in range(k): acc += tl.load(X + base, mask=lane < cut, other=0.0)`，SIMD 编译器虽然静态保留了 `hivm.multi_buffer = 2`，但在循环体内生成了运行时条件分支 **`scf.if (cut < BLOCK)`**：
    - **全 true（`cut >= BLOCK`）时**：运行时跳过该分支，不执行 UB 清零，**`PIPE_MTE2 || PIPE_V` 跨轮双缓冲流水完好无损**（故 `226.1 ns ≈ 226.3 ns`），而 SIMT 只要代码带动态谓词就要多占 ~6 个寄存器并付动态 mask 增量（`×1.12 ~ ×1.65`），所以全 true 时 SIMD 依然稳赢！
    - **半有效（`cut < BLOCK`）时**：每轮循环都会真正进入 `scf.if`，在 `hivm.hir.load`（`PIPE_MTE2`）前先用 **`PIPE_V`** 把整块 UB 缓冲区 `vf_0` 填 `0`（`linalg.fill`），并在两者之间插入 **`set_flag/wait_flag[PIPE_V → PIPE_MTE2, EVENT_ID0]`**！由于 `PIPE_V` 必须顺序执行，这把跨轮 `PIPE_MTE2 || PIPE_V` 流水强行串行化，导致 SIMD 每轮耗时直接翻倍（`226 ns → 470 ns`）。
- **SIMT 为什么不受此影响？**
  - SIMT 没有 UB 整块预清零的概念，每个线程在寄存器里直接用一条轻量级条件选择指令 `sel` 给越界 lane 赋 `other=0`，既不需要全块 `fill`，也不引入跨管线屏障打断 warp 轮换掩盖。

#### 3. 翻转回 SIMD 的边界
- **全 true 动态 Mask**：SIMD 赢（`g25` 快 1.3~1.8×）；
- **单条无循环（`K=1`）**：不存在跨轮双缓冲可被打断，16KB `dyn_50` 冷态 SIMD 仅多 `+57.5 ns` 的 `fill`（总 `551 ns`），仍远快于 SIMT（`~1280 ns`）；
- **循环内同时有写覆盖或无 `other=`**：不会触发纯读双缓冲崩溃（如 `e07`/`e08` 2L1S/4L1S 动态 mask 循环，SIMD `20.56 / 29.74 µs` 仍快于 SIMT `31.62 / 44.00 µs`）。

---

### 场景 3：低并发/小 `grid`（未触及 HBM 写带宽上限）的 4 KB 纯写循环（`store_only`）

#### 1. 实测现象与数据证据
来自 `Suite C`（[suite_c_loop.py#L61](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_c_loop.py#L61)）、`Suite A3`（[suite_a3_simt_store.py#L83](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_a3_simt_store.py#L83)）以及守护集 [cpp_guard_comparison.csv](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_f1/runs/cpp_eval_simp_max/cpp_guard_comparison.csv)：

| 测试场景 | 并发与总写量 | SIMD 实测 | SIMT 实测 | 结论 |
|---|---|---:|---:|---|
| **单核 4 KB 纯写循环**（`Suite C, g=1`） | 单核，冷态 / 热态每轮 `b` | 冷 `217.1 ns` / 热 `101.4 ns` | `W=16, I=2`: **冷/热均 `63.1 ns`**；`W=4, I=8`: `122.9 ns` | **SIMT 每轮快 1.8× ~ 3.4×！** |
| **单核 16 KB 纯写循环**（`Suite C, g=1`） | 单核，冷态每轮 `b` | **`240.5 ns`** | `W=64, I=2`: `247.5 ns`；`W=16, I=8`: `476.3 ns` | 16KB 单核打平至 SIMD 胜 |
| **多波次 4 KB 纯写循环**（`sb06, g=224, K=16`） | 满核，总写 `14.3 MB` | **`16.52 µs`** | `W=8, F=1/2/4`: `23.78 / 24.20 / 25.80 µs` | **SIMD 反超 1.44× ~ 1.56×！** |
| **满核 16/64 KB 纯写循环**（`g21 / g22, g=56`） | 满核，总写 `29 / 57 MB` | **`19.72 µs` / `38.85 µs`** | `W=16`: `55.54 / 95.15 µs`；`W=64`: `21.30 / 93.33 µs` | **SIMD 快 1.1× ~ 2.8×！** |

#### 2. 底层硬件原因（fire-and-forget 写队列 vs MTE3 同基址事务等待）
- **为什么 SIMT 最终也要写到 GM，但每轮却只要 `63 ns`？**
  - SIMT 把 **“发射写请求（`T_sus`）”** 和 **“最终等落盘（`T_comp`）”** 彻底解耦了！
  - 在循环退出（遇到 `tl.debug_barrier()` 或核结束）时，SIMT 确实必须等最后一批数据真正落盘到 GM——但这笔排空等待**只付一次**，算在循环截距 `a = T_comp - T_sus = 373 - 63 = 310 ns` 里；
  - 而在循环中间的每一轮：`W=16`（512 线程）写 4 KB 刚好每人发 **1 条 8B 非阻塞 `SIMT_STG`**，硬件只要把数据塞进片上**写合并缓冲 / L2 写请求队列**（单核发射速率 `4096 B / 63 ns ≈ 65 GB/s`），立刻算发射完毕并滑入下一轮，**不等后端 HBM 完成 Write-Allocate**！
  - **最强实测旁证**：SIMT 无 mask 的持续写 `T_sus` 在 **冷态和热态下完全一致（都是 `63 ns`）**，证明每轮测的就是片上塞写队列的速率。
- **为什么 SIMD 直线异指针能并行（`+57 ns/条`），但在纯写循环里每轮却要 `217 ns`？**
  - 看循环体 `for i in range(k): tl.store(Y + (pid*k+i)*E + lane, v + i*0.01)`：**每一轮写向的都是同一根基址指针 `Y`**（触发同基址保序约束），加上 MTE3 是粗粒度块级 DMA 事务，编译器不敢跨轮重叠发射，每轮都要等前一次 MTE3 事务完成；
  - **最强实测旁证**：SIMD 4 KB 纯写循环 **冷态 `217.1 ns` vs 热态 `101.4 ns`**，冷态每轮多出整整 **`+116 ns`** 的 HBM Write-Allocate 等待时间，直接证实 SIMD 每轮都在实打实等 MTE3 事务返回。

#### 3. 翻转回 SIMD 的边界（为什么 `g=224` 的 `sb06` 立刻反杀？）
- 单核 `g=1` 时，1 个核往写队列灌 `65 GB/s`，128 MB L2 写缓冲与 HBM 轻松接住，队列永不堵车；
- 一旦 56 个核同时并发（`g=56 / 224`），56 核瞬间把 L2 写缓冲灌爆并触发**下游背压（backpressure）**，SIMT 的非阻塞写队列被堵死，只能按 HBM 实际排空速率走——而 SIMT 小粒度 `STG` 在 `I=4/8` 下落到 HBM 只有 **`620~640 GB/s`**，远低于 SIMD 粗粒度 MTE3 突发 DMA 的 **`1565.6 GB/s`**，因此满核高总写量下 SIMD 立马反超！

---

### 场景 4：小块（`<= 4 KB`）同基址多条连续 Store（`S4_same`）

#### 1. 实测现象与数据证据
来自 `Suite B`（[suite_b_multi_access.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_b_multi_access.py)）与 `Suite C`（[suite_c_loop.py#L101-L120](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_c_loop.py#L101-L120)）：

| 测试模式（`g=1`, 冷态） | 块大小 | SIMD 实测 | SIMT `W=16` 实测 | 对比结论 |
|---|---|---:|---:|---|
| 异指针 4 写（`S4_diff`：`Y0..Y3`） | 4 KB | **`388.5 ns`** | `580.4 ns` | SIMD 快 1.49×（MTE3 异指针流水并行，后 3 条仅 `+57 ns/条`） |
| **同指针 4 写（`S4_same`：`Y+0..3B`）** | **4 KB** | `876.5 ns`（较 `S4_diff` **暴涨 2.26×**！） | **`532.5 ns`**（与 `S4_diff` 持平！） | **SIMT 反超 SIMD 1.65×！** |
| 同指针 4 写（`S4_same`） | 16 KB | **`~1070 ns`**（`4 × 268` 级） | `2331.4 ns` | 16 KB 下 SIMD 仍快 >2× |
| 循环 1 读 + 2 写（`l1s2` 异 vs 同指针） | 4 KB | 异 `234.4 ns` → 同 `431.4 ns`（涨 1.84×） | 无同指针惩罚 | SIMD 优势被大幅削弱（但整核 `e10` SIMD `8.20 µs` 仍快于 SIMT `15.18 µs`） |

#### 2. 底层硬件原因 + TTIR 识别佐证
- **SIMD 同基址 MTE3 串行屏障**：当多条 `tl.store` 追溯到同一个根指针（CostModel 在 [StagePartitioner.cpp](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/Analysis/StagePartitioner.cpp) 中用 `basePointerId` 识别），SIMD 后端为防地址别名写后写冒险，在 MTE3 之间强制插同步屏障，导致每条写都要重复付完整 MTE3 启动与完成延迟（公式 #7：`0.965 × Σ T_simd_st`）。
- **SIMT 无同基址块级屏障**：SIMT 线程级 `SIMT_STG` 逐线程进入写合并队列，不同偏移的 4 条同基址写与异基址写毫无区别（`532.5 ns ≈ 580.4 ns`），在公式 #8 里仍按 `T_comp + 3 × T_sus` 叠加（`373 + 3×63 = 562 ns`），在 4 KB 4 写下轻松反超 SIMD！

#### 3. 翻转回 SIMD 的边界
- **异指针多写**：SIMD MTE3 可并行折叠，SIMD 更快；
- **块增大到 `16 KB`**：SIMT 单条 `T_sus` 从 `63 ns` 涨到 `476 ns`（`I=8`），总量远超 SIMD；
- **以读为主且仅 2 条同指针写**（如 `g08_split2_same_4k_g1` SIMD `1.59 µs` vs SIMT `2.18 µs`）：2 条写的惩罚不足以抵消 SIMD 读侧与启动优势，通常需要 **以写为主且 `>= 3~4` 条同指针小块写** SIMT 才整核反超。

---

### 场景 5（边界打平）：极小块单次直线搬运（`64 B ~ 512 B`）

#### 1. 实测现象与数据证据
- `e01_tiny_64b_g1`（64 B copy，`g=1`）：SIMD `1.43 µs` vs SIMT `W=4` `1.45 µs`（`0.99×`，持平）；
- `e03_tiny_512b_g56`（512 B copy，`g=56`）：SIMD `2.03 µs` vs SIMT `W=4` **`2.00 µs`**（`1.01×`，微超）。

#### 2. 底层硬件原因
- `<= 512 B`（1~4 条 128B cache line）的实际传输拍数不足 `3 ns`，两端均落入固定往返/启动底噪平台（SIMD 停在公式 #1/#2 的 `t_small = 254 / 95 ns` 平台 + 整核固定边界开销 `0.82~1.70 µs`）；SIMT 只需启用 `1~4` 个活跃 warp（避免无效 warp 调度开销），整核耗时与 SIMD 基本重合。块一旦增大到 `>= 1~4 KB`，SIMD 的低延迟与高单核带宽优势重新拉开。

---

## 三、反向避坑清单：以下纯向量场景 SIMD 稳赢，不要切 SIMT

为了防止误用，把实测中 **SIMD 稳定碾压 SIMT** 的 5 条红线一并列出：

1. **满核中大块 HBM 带宽受限（`B >= 16 KB, g >= 56`）**：SIMD 满核 HBM 天花板 **1.41~1.57 TB/s** vs SIMT **0.62~1.28 TB/s**（例：`g19_loop_copy_64k_g56` SIMD **`83.69 µs`** vs SIMT `138.3~143.0 µs`，SIMD 快 **1.65×**；`g22_loop_fill_64k_g56` SIMD **`38.85 µs`** vs SIMT `93.3~95.2 µs`，SIMD 快 **2.4×**）。
2. **2D 运行时行步长（`c2`）**：SIMD 几乎零额外惩罚（`1.002× ~ 1.05×`）；SIMT 单条乘 `1.4× ~ 2.0×` 且直线 2D 满核 HBM 效率再打折 `× 0.58`（例：`Suite C` 4KB `loop_2d_c2` SIMD `226.8 ns` vs SIMT `926.5 ns`，SIMD 快 **4.1×**）。
3. **常规 `<= 32 KB` 单波次读写循环（`carry / store_dep`）**：SIMD 4 块 UB 双缓冲（`4×32KB = 128KB <= 248KB`）三级流水全开，单核快 **1.6× ~ 1.9×**。
4. **`bf16` / `int64` 大块拷贝与写操作**：实测 SIMT 在 `bf16` / `int64` 满核拷贝与 Store 上退化 `1.50× ~ 1.55×`（`fp16` 在 `W=64` 写亦触及私栈溢出退化至 `1.72×`），而 SIMD MTE2/MTE3 对所有 dtype 一视同仁。
5. **SIMT 高 Warp 撞寄存器墙（`W = 64` 且 `I >= 4` 或带动态 mask）**：每线程物理上限仅 `1024 / 64 = 16` 个 32-bit 寄存器，极易触发私栈溢出（如 `W=64, I=8` 动态 mask 单条读暴涨至 `6841.5 ns`），即使 `64 KB` 撞穿 SIMD 248 KB UB 断崖（`g17` SIMD `18.79 µs`），SIMD 依然比溢栈严重的 SIMT（`49.4~70.5 µs`）快 **2.6× ~ 3.8×**。
