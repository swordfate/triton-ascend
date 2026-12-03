# Ascend 950PR 连续访存（纯向量 + Dot 关联）完整公式参考手册

> 本文档是 [PR_DESCRIPTION_DRAFT.md](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/PR_DESCRIPTION_DRAFT.md) 第 2.2 节的完整展开版，与 C++ 实现 [ContiguousMemoryCostModel.cpp](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp) 及参数文件 [ascend_950pr_v1.json](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/profiles/contiguous_memory/ascend_950pr_v1.json) 保持 **100% 逐项一致**。
>
> **目标**：把 16 条标定公式（#1–#12 纯向量连续访存 + #13–#16 Dot 关联连续访存，外加 `F>1` 超级块映射律）逐条讲清楚——每条公式**覆盖什么场景、用哪个脚本/核函数测出来的、完整公式每一项是什么意思、冷/热态与各类 Mask 怎么处理、以及该场景下实测数据证明 SIMD 和 SIMT 到底谁更快**。

---

## 零、先懂 5 个通用概念（读公式前 2 分钟速览）

### 0.1 L1 / L2 / L3 / L4 是什么？

`L1 ~ L4` **不是四条独立公式**，而是连续访存模型的 **物理分层结构（Layer 1 ~ Layer 4）**——每一层都在上一层的基础上叠加一种真实的硬件效应（再加上 L5 超级块映射和 L6 异构算子接口，构成完整 6 层架构）：

| 层级 | 中文含义 | 解决的核心物理问题 | 对应公式编号 |
|---|---|---|---|
| **L1 (Layer 1)** | 单核单条基准层（`g=1`，单条 load 或 store） | 单核发一条连续读/写要多久？受字节数 `B`（SIMD）或 `(W, I)`（SIMT）、冷/热态、Mask、数据类型、2D 行步长影响 | #1 ~ #6 |
| **L2 (Layer 2)** | 单核直线多条组合层（`g=1`，无循环，多条 load/store） | 一个直线算子里同时有 `NL` 条读和 `NS` 条写怎么叠加？（合并、流水重叠、SIMD 同基址 store 串行屏障、SIMT 双口径写） | #7 ~ #8 |
| **L3 (Layer 3)** | 单核循环稳态层（`g=1`，`for k in range(K)`） | 循环体每迭代一轮的稳态耗时 `b` 和首尾启动截距 `a`（`T(K) = a + b·K`）：包含 SIMD 32KB/64KB UB 双缓冲断崖、归约/动态 Mask 打断双缓冲、SIMT 寄存器溢出 | #9 ~ #10 |
| **L4 (Layer 4)** | 多核并发带宽屋顶线层（`g = 2..448`） | `ga` 个物理核同时抢芯片总 HBM / L2 带宽时，耗时在“单核本地耗时 `t_local`”和“多核抢带宽时间 `ga·B / BW_chip`”之间直接取大 `max(t_local, t_bw)`，再按满核波次 `56` 核分波累加 | #11 ~ #12 |
| **L5 (Layer 5)** | SIMT 超级块 `F>1` 物理映射层 | 把 `F` 个逻辑 program 合并到 1 个物理核上跑：`R_eff = W·F`，`bytes_core = F·B`，`grid_phys = ceil(grid/F)`，直接复用 L1–L4 | §2.1 |
| **Dot D1–D4** | Dot 关联连续访存层（`tl.dot` 前后搬运） | `tl.dot` 的输入搬运 `GM→L2→L1→L0`、直写 `L0C→GM`、以及 `dot→UB→vector→GM` 后处理（SIMT 走 AIV FMA + 共享内存转置与 56KB 溢出） | #13 ~ #16 |

---

### 0.2 冷态（cold）与热态（hot）怎么判定？判不出时怎么算？

- **物理含义**：
  - **cold（冷态）**：数据不在 128 MB L2 Cache 里，每次读写都要穿透到片外 HBM 显存（真实线上首次运行大张量算子的常态，延迟高、总带宽受 HBM 限制）。
  - **hot（热态）**：数据已经驻留在芯片 128 MB L2 Cache 中（如循环内反复读同一块数据，或压测框架对同一块小张量连续 launch 100 次），延迟低 2~4×、片上聚合带宽可达 **5500 GB/s**。
- **C++ 判定逻辑**（见 [ContiguousMemoryCostModel.cpp#L1462-L1471](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L1462-L1471) 的 `inferIsCold`，**不引入任何新环境变量**）：
  - 与上游 `ascend_950pr_simd_simt_v1.json` 的 `resident_direct_memory.maximum_total_bytes = 64 MiB (67,108,864 B)` 保持完全一致：
    - **`workingSetBytes <= 64 MiB` → `hot`（L2 驻留热态，`isCold = false`）**：950PR 片上 L2 约 128 MiB，实测 `<= 48 MiB` 稳态全命中 L2，`96 MiB` 掉回冷 HBM，取中间值 64 MiB 作为驻留拐点。
    - **`workingSetBytes > 64 MiB` → `cold`（片外 HBM 冷态，`isCold = true`）**：装不进 L2，无论是否重复 launch 都必然流式穿透到 HBM。

---

### 0.3 四类 Mask 的划分与处理机制

在 TTIR 解析函数 `describeOp()`（[ContiguousMemoryCostModel.cpp#L1394-L1429](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L1394-L1429)）中，每条访存被归入 4 类 Mask 之一：

| Mask 类型 | 触发条件（TTIR 事实） | 有效字节数 `bytes` | SIMD 处理方式 | SIMT 处理方式 |
|---|---|---|---|---|
| `None` | `!access.masked`（无掩码） | `blockBytes` | 走无 mask 基准公式 | 走无 mask 基准公式 |
| `StatPart` | 静态可知部分有效（如 `offs < 128` 截半，比例 `r < 0.999`） | `round(blockBytes × r)` | 搬运按有效字节 `bytes` 计；若 `tl.load` 带 `other=`，额外叠加 `linalg.fill(blockBytes)` 填充耗时 | 按活跃 lane 有效字节 `bytes` 算 `I`，不走动态谓词惩罚 |
| `DynAllTrue` | 运行时动态 mask（如 `offs < N`），编译器静态估计全 true 或不可知比例（`r >= 0.999`） | `blockBytes` | 直线几乎无额外开销；循环中若带 `other` 且无写会触发 `simdDynFill` | 开启 `dynMask=true`：加载叠加 `dyn_delta(W, I, spillD)`，写切至 `store_comp_dyn` / `store_sus_dyn`，循环乘 `dyn_mask_b_boost` |
| `DynPart` | 运行时动态 mask 且已知部分有效（`r < 0.999`） | `round(blockBytes × r)` | 直线叠加 `linalg.fill(blockBytes)`；**循环中强制关闭 UB 双缓冲（`dbOn=false`）** | 开启 `dynMask=true`，且循环中有效字节按 `0.70 × blockBytes` 折算 |

---

### 0.4 SIMT 核心物理量：`W`、`I = bytes / (128 · W)` 与 1024 寄存器硬上限

- `W`（`num_warps`）：单个物理核上的 SIMT 线程束数。Ascend 950PR 上 **1 个 warp = 32 个线程**，总线程数 = `32 · W`。
- **`I = bytes / (128 · W)` 的物理解释（适用于所有 dtype，不限于 fp32！）**：
  - 公式先把任意数据类型（`fp32 / fp16 / bf16 / int8 / int64`）统一折算成**总字节数 `bytes = elements × elemBytes`**，再除以 `128 · W`（其中 `128 B = 32 线程 × 4 B`，以 1 个 32-bit 标量寄存器位宽 4 字节为归一化单位）。
  - 因此 **`I` 表示平均每个线程负责搬运多少个 4 字节字（即每线程搬 `4 · I` 字节）**：
    - `I = 1` → 每线程 `4 B`（1 条 32-bit `SIMT_LDG`）；
    - **`I = 2` → 每线程 `8 B`（刚好 1 条最宽 64-bit / 8B `SIMT_LDG` 指令！）**；
    - `I = 4` → 每线程 `16 B`（拆成 2 条 8B `SIMT_LDG`）；
    - `I = 8` → 每线程 `32 B`（拆成 4 条 8B `SIMT_LDG`）。
  - 举例：搬运 `16 KB = 16384 B`（无论是 `4096×fp32`、`8192×fp16` 还是 `2048×int64`），开 `W = 16`（512 线程），都有 `I = 16384 / (128 × 16) = 8`（每线程搬 32 B = 8 个 32-bit 寄存器字）。
  - 同时 `W · I = bytes / 128` 恰好等于**单核总搬运量（以 128B cache line 计）**。
- **单核 1024 寄存器硬上限**：
  - 每个 AIV 核物理寄存器总量固定，分给 `W` 个 warp 后，**每线程最多只能分到 `capRegs = 1024 / W` 个 32-bit 寄存器**：
    - `W = 16` → 64 regs/thread（绰绰有余，极少溢出）；
    - `W = 32` → 32 regs/thread（`I=8` + 动态 mask 需 ~39 regs，开始溢出私栈）；
    - `W = 64` → **仅 16 regs/thread**（连 `I=8` 无 mask 都要溢出，带动态 mask 时 `I=2` 就开始暴涨！）。

---

### 0.5 单位约定

- **公式内部全部以纳秒（`ns`）和 `GB/s`（等价于 `Bytes / ns`）计算**。在 Ascend 950PR CostModel 中，1 system cycle = 1 ns，因此在公式中 `bytes / bw_gbs` 直接得到 `ns`（例如 `16384 B / 161.3 GB/s = 101.6 ns`）。
- 整核耗时汇总表为了阅读方便，以微秒（`µs = 1000 ns`）展示。

---

## 一、纯向量连续访存公式（#1 ~ #12）

---

### 公式 #1：SIMD 单条 Load（L1，全 dtype + 1D/2D-c2 + cold/hot + mask）

#### 1. 适用场景与触发条件
- **适用范围**：
  - 模式与核数：单核（`g=1`）、SIMD 模式（AIV MTE2 通路：`GM → L2 → UB`）；
  - 数据类型：**全 dtype 通用（`fp32 / fp16 / bf16 / int8 / int64`）**——实测 SIMD MTE2 同字节数下不同 dtype 耗时一致（比率 `~1.00~1.05×`），仅依赖总字节数 `B`；
  - 布局形态：**同时覆盖 1D 扁平连续（`c1`）与 2D 运行时行步长（`c2`）**（实测 SIMD 2D-c2 相比 1D-c1 仅 `1.01~1.05×`，无额外乘子）；
  - Mask：覆盖 `None / StatPart / DynAllTrue / DynPart`；
  - 字节区间：`64 B ~ 128 KB`。
- **C++ 入口**：`simdSingle(p, /*isStore=*/false, nbytes, isCold, maskKind, blockBytes, hasOther)`（[ContiguousMemoryCostModel.cpp#L309-L332](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L309-L332)）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_a1_simd_single.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_a1_simd_single.py) → 核函数 `a1_simd_load`
- 原始实测：[cal_f1_a1_simd_20261128_165212.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/cal_f1_a1_simd_20261128_165212.jsonl)（38 拟合点，MAPE **3.30%** / MedAPE **2.58%**）
- 守护验证：[guard_contig_f1.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_f1/guard_contig_f1.py)（`g01`–`g05`, `g10`–`g12`）

#### 3. 完整展开公式与逐项含义（共 8 参数）

$$
T_{\text{simd\_ld}}(B) = T_{\text{base}}(B) + \mathbb{I}[\text{hasOther} \land \text{mask} \in \{\text{StatPart}, \text{DynPart}\}] \cdot T_{\text{fill}}(B_{\text{blk}})
$$

其中基础搬运耗时（分两段：极小块 `<= 512 B` 固定底噪，大块 `> 512 B` 为“固定启动延迟 + 字节/单核带宽”）：

$$
T_{\text{base}}(B) = \begin{cases}
t_{\text{small}}, & B \le 512\text{ B} \\
t_0 + \dfrac{B}{\text{bw}}, & B > 512\text{ B}
\end{cases}
$$

> **为什么分界线在 `512 B`？** ① 实测 `128B / 256B / 512B` 在冷态（`331.5 / 340.0 / 270.0 ns`）与热态（`98.0 / 99.5 / 104.0 ns`）均呈水平底噪平台，从 `1024 B` 起（`388.5 / 415.0 / 420.5 / 526.0 / 880.5 ns`）才进入严格线性斜率段；② 架构上，单次 MTE2 事务受固定指令下发/往返延迟主导，`<= 512 B`（1~4 条 128B cache line）的实际传输拍数仅 `< 3 ns`，完全被底噪淹没，`>= 1 KB` 才进入稳定多拍突发传输区间。

带 `other=` 的部分 Mask 填充耗时（实测 HIVM IR 证实：编译器先对整块 UB 缓冲区 `B_blk` 调用 `vf` 清零/填 `other`，再由 `hivm.hir.load` 按 `subview` 只从 GM 搬运有效字节 `B`）：

$$
T_{\text{fill}}(B_{\text{blk}}) = 37.78 + \frac{B_{\text{blk}}}{454.5} \quad (\text{ns})
$$

| 参数名（JSON 键） | 冷态 (`cold`) | 热态 (`hot`) | 物理含义 |
|---|---:|---:|---|
| `t_small_ns` | `254.0 ns` | `99.0 ns` | 极小块（64B–512B）单次 MTE2 往返底噪（冷走 HBM，热走 L2） |
| `t0_ns` | `397.06 ns` | `106.55 ns` | `>512 B` 突发读的固定流水线启动延迟 |
| `bw_gbs` | `161.3 GB/s` | `166.7 GB/s` | 单核 MTE2 边际突发读带宽（Bytes/ns） |
| `mask_fill.b0_ns` / `bw_gbs` | `37.78 ns` / `454.5 GB/s` | 同左 | UB 向量 `fill` 对整块 `B_blk` 清零的固定开销 + 片内 UB 写带宽 |

#### 4. 冷/热态与 Mask 处理
- **冷/热态**：直接切换 `cold` / `hot` 两套 `(t_small, t0, bw)`（热态启动延迟从 397 ns 降到 107 ns，快 **3.7×**）。
- **Mask（明确口径）**：
  - `None` / `DynAllTrue`：不加 `T_fill`，搬运字节 `B = blockBytes`；
  - `StatPart` / `DynPart`：**搬运仍只按有效字节 `B = blockBytes × activeRatio` 计算（不是搬全部字节！）**；若带 `other=`，额外叠加一次按完整块大小 `B_blk` 计算的 UB 清零耗时 `T_fill(B_blk)`。

#### 5. SIMD vs SIMT 实测数据对比（单核 `g=1`，`fp32`，无 Mask）

| 数据块 | 状态 | SIMD 实测耗时（整体有效带宽） | SIMT 最佳 `W` 实测耗时（有效带宽） | 速度对比结论 |
|---|---|---:|---:|---|
| 512 B | cold | **270.0 ns**（1.9 GB/s） | `W=4, I=1`: 463.2 ns（1.1 GB/s） | **SIMD 快 1.72×**（纯延迟主导） |
| 4 KB | cold | **420.5 ns**（9.7 GB/s） | `W=16, I=2`: 603.3 ns（6.8 GB/s） | **SIMD 快 1.43×** |
| 16 KB | cold | **526.0 ns**（31.1 GB/s） | `W=64, I=2`: 924.6 ns（17.7 GB/s）；`W=16, I=8`: 1173.0 ns（14.0 GB/s） | **SIMD 快 1.76× ~ 2.23×** |
| 32 KB | cold | **668.0 ns**（49.1 GB/s） | `W=64, I=4`: 1519.2 ns（21.6 GB/s） | **SIMD 快 2.27×** |
| 16 KB | hot | **211.0 ns**（77.6 GB/s） | `W=64, I=2`: 614.2 ns（26.7 GB/s） | **SIMD 快 2.91×** |
| 64 KB | hot | **510.0 ns**（128.5 GB/s，渐近边际 166.7 GB/s） | —（超单核常规 tile） | **SIMD 单核大块带宽压倒性占优** |

> **如何理解"单核 161 GB/s、延迟低 1.3~2×"**：
> - `161.3 GB/s` 是大块下的**边际斜率带宽**（每多搬 16 KB 仅多花约 `100 ns`，例如冷态从 16KB 526 ns → 32KB 668 ns → 64KB 880.5 ns）；
> - 加上冷态固定启动延迟 `397 ns` 后，总耗时在 4KB–32KB 区间比 SIMT 快 **1.4× ~ 2.3×**（热态快 **2.4× ~ 2.9×**）。

---

### 公式 #2：SIMD 单条 Store（L1，全 dtype + 1D/2D-c2 + cold/hot）

#### 1. 适用场景与触发条件
- **适用范围**：
  - 模式与核数：单核（`g=1`）、SIMD 模式（AIV MTE3 通路：`UB → L2 → GM`）；
  - 数据类型：**全 dtype 通用（`fp32 / fp16 / bf16 / int8 / int64`）**，仅依赖总字节数 `B`；
  - 布局形态：**同时覆盖 1D 扁平连续（`c1`）与 2D 运行时行步长（`c2`）**；
  - Mask：覆盖无 mask 与静态/动态部分 mask（`tl.store` 无 `other` 填充开销，直接按有效字节 `B` 计算）；
  - 字节区间：`64 B ~ 128 KB`。
- **C++ 入口**：`simdSingle(p, /*isStore=*/true, nbytes, isCold)`（[ContiguousMemoryCostModel.cpp#L309-L332](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L309-L332)）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_a1_simd_single.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_a1_simd_single.py) → 核函数 `a1_simd_store`
- 原始实测：[cal_f1_a1_simd_20261128_165212.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/cal_f1_a1_simd_20261128_165212.jsonl)（22 拟合点，MAPE **4.61%** / MedAPE **2.21%**）

#### 3. 完整展开公式与逐项含义（共 6 参数）

$$
T_{\text{simd\_st}}(B) = \begin{cases}
t_{\text{small}}, & B \le 512\text{ B} \\
t_0 + \dfrac{B}{\text{bw}}, & B > 512\text{ B}
\end{cases}
$$

| 参数名 | 冷态 (`cold`) | 热态 (`hot`) | 物理含义 |
|---|---:|---:|---|
| `t_small_ns` | `95.0 ns` | `92.0 ns` | 极小块（<=512B）写进 L2 写缓冲即可返回，冷热几乎一样快 |
| `t0_ns` | `200.5 ns` | `88.76 ns` | `>512 B` MTE3 写启动延迟（冷态因 L2 Write-Allocate 缺失比热态高 2.26×） |
| `bw_gbs` | `243.9 GB/s` | `217.4 GB/s` | 单核 MTE3 边际写带宽（发往 L2 写缓冲，比单核读更快） |

#### 4. 冷/热态（含 Store Hot 的物理含义与测法）与 Mask 处理
- **`store hot` 的物理含义与测法**（见 [ldst_common.py#L340-L375](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/experiments/common/ldst_common.py#L340-L375)）：
  - **`store cold`**：从 1 GB 显存池每次轮换一段**全新目标地址**去写，目标 cache line 不在 L2 中，触发 **L2 Write-Allocate 缺失**（需要分配新行 / 驱逐旧脏行），因此大块写启动延迟较高（`t0 = 200.5 ns`，16KB 实测 `252.0 ns`）；
  - **`store hot`**：每次 launch 反复写向**同一段固定目标地址**，目标 cache line 已常驻在 128 MB L2 Cache 中，MTE3 写命中 L2 直接覆盖返回（`t0 = 88.76 ns`，16KB 实测 `161.0 ns`）。
- **Mask**：`tl.store` 不存在 `other=` 填充，故无 `T_fill` 项；静态/动态部分 mask 直接按有效字节 `B = blockBytes × activeRatio` 计价。

#### 5. SIMD vs SIMT 实测数据对比（单核 `g=1`，`cold`，无 Mask）

| 数据块 | SIMD 实测耗时（有效带宽） | SIMT 完成口径 `T_comp` 实测（有效带宽） | 速度对比结论 |
|---|---:|---:|---|
| 4 KB | **235.5 ns**（17.4 GB/s） | `W=16, I=2`: 372.9 ns（11.0 GB/s）；`W=4, I=8`: 618.5 ns（6.6 GB/s） | **SIMD 快 1.58× ~ 2.63×** |
| 16 KB | **252.0 ns**（65.0 GB/s） | `W=64, I=2`: 623.3 ns（26.3 GB/s）；`W=16, I=8`: 983.4 ns（16.7 GB/s） | **SIMD 快 2.47× ~ 3.90×** |
| 32 KB | **325.0 ns**（100.8 GB/s） | `W=64, I=4`: 1492.2 ns（22.0 GB/s） | **SIMD 快 4.59×** |

---

### 公式 #3：SIMT 单条 Load 无 Mask（L1，全 dtype + 1D/2D-c2 + cold/hot）

#### 1. 适用场景与触发条件
- **适用范围**：
  - 模式与核数：单核（`g=1`）、SIMT 模式、任意 `W`（1–64 连续泛化）与 `I = B/(128·W)`；
  - 数据类型：**全 dtype 通用（`fp32 / fp16 / bf16 / int8 / int64`）**，通过总字节数 `B` 统一换算到 `I` 并叠加 dtype 修正；
  - 布局形态：**同时覆盖 1D 扁平连续（`c1`）与 2D 运行时行步长（`c2`）**（`c2` 叠加 `stride2d_param` 乘子）；
  - Mask：无 mask（`None`）或静态部分 mask（`StatPart`，调用前按活跃字节 `B` 计算 `I`）。
- **C++ 入口**：`simtSingle(p, SimtOpKind::Load, W, I, isCold, /*dynMask=*/false, dtype, stride2d)`（[ContiguousMemoryCostModel.cpp#L372-L499](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L372-L499)）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_a2_simt_load.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_a2_simt_load.py) → 核函数 `a2_simt_load`（1D & dtype）、`a2_simt_load_2d`（2D-c2）
- 原始实测：[cal_f1_a2_simt_load_20261128_165628.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/cal_f1_a2_simt_load_20261128_165628.jsonl)（56 主格点，MAPE **4.81%** / MedAPE **4.62%**）

#### 3. 完整展开公式与逐项含义

记 $W_c = \max(1, W)$，$I_c = \max(1, I)$，$I_{\text{cap}} = \min(I_c, 8)$：

$$
T_{\text{simt\_ld\_none}}(W, I) = \max\!\Big(50,\; c_0 + c_1 \log_2 W_c + c_2 \log_2 I_c + c_3 \cdot W_c \min(I_c, 2) + c_4 \cdot W_c \max(0, I_c - 2) + c_5 \cdot \text{spillN}\Big)
$$

其中无 mask 寄存器溢出项（反映 `1024/W` 硬上限）：

$$
\text{spillN}(W_c, I_c) = \max\!\Big(0,\; 10 + I_{\text{cap}} - \frac{1024}{W_c}\Big) \cdot 0.1 W_c
$$

> **何时触发 `spillN > 0`？** 仅当 `W = 64`（`1024/64 = 16` regs/thread）且 `I > 6`（即 `I = 8`，估算需 `10 + 8 = 18 > 16` regs）时触发，精准复现 `W=64, I=8` 的私栈溢出跳变！
> 当 `W <= 1.5` 且 `I > 8`（单 warp 超长展开）时，额外施加展开下界：`max(val, v8 + (v8/8 × 0.65)·(I - 8))`。

**拟合系数（`simt.single_param.load`）**：

| 系数 | 冷态 `none_cold` | 热态 `none_hot` | 物理含义 |
|---|---:|---:|---|
| $c_0$ | `278.46` | `152.12` | 基准往返延迟（ns） |
| $c_1$ | `42.72` | `12.91` | warp 数量对数调度/仲裁开销 |
| $c_2$ | `58.16` | `10.33` | 每线程指令数对数展开开销 |
| $c_3$ | `2.431` | `2.965` | **单条 `<=8B` `SIMT_LDG` 区间（`I<=2`）的字节斜率**（单位：`ns / 128B`，因 `W·I = bytes/128`，每线程仅发 1 条 4B/8B `LDG`） |
| $c_4$ | `4.327` | `5.387` | **多条 `8B` `SIMT_LDG` 排队吞吐受限区间（`I>2`）的字节斜率**（单位：`ns / 128B`，每线程需连发 `ceil(I/2)` 条 8B `LDG`，进入 LSU 队列与单核带宽饱和区） |
| $c_5$ | `42.15` | `-12.51` | `W=64, I=8` 寄存器溢出修正项（外层 `StageCostModels.cpp` 已屏蔽重复的 `resources.spill`，零双计） |

**附加正交乘子（直接乘在 $T_{\text{simt\_ld}}$ 上）**：
1. **数据类型乘子（`dtype_param`）**：
   - `fp32` / `int8`：`× 1.00`
   - `fp16` Load：`× 0.92`（向量化半精度更轻）
   - `bf16`（`× 1.55`）与 `int64`（`× 1.50`）：经验 `t_local` 修正系数。**实测依据**：`Suite A2` 纯读（`g=1`）下 `bf16`/`int64` 与 `fp32` 接近（`0.98~1.04×`），但在 `Suite A3` Store（`W=16` 慢 `+21%`，`W=64` 溢栈慢 `+66%`）与 `Suite F` 满核 Copy（`16KB g=56`：`fp32 4.93 µs` vs `bf16 5.62 µs (+14%)` / `int64 5.69 µs (+15%)`）上显著更慢；经 `g=56` 屋顶线取大后，对 `t_local` 乘 `1.50~1.55` 使整核预测精准匹配实测。
2. **2D 运行时行步长乘子（`stride2d_param`）**：
   - **为什么归入连续模型**：现有 `StridedShort/StridedWide` 仅覆盖编译期静态 stride；而行内连续但外层行步长运行时传入的 `strides=[?, 1]`（Q4 占 43%）在旧代码中落入 `Unknown`，故以 `isRuntimeRowContiguous()` 纳入连续模型（SIMD 无惩罚 `~1.01×`，仅 SIMT 需乘子）；
   - 若 `I <= 2`：`m2d = 1.40`；
   - 若 `I > 2`：`m2d = max(1.25, 2.05 - 0.10 · log2(W_c))`（如 `W=4 → 1.85×`，`W=16 → 1.65×`，`W=64 → 1.45×`）；
   - 若 `I > 8`：再乘 `1 + 0.045 · min(8, I - 8)`。

#### 4. 冷/热态与 Mask 处理
- 冷/热态分别取 `none_cold` / `none_hot`。
- `StatPart`（静态部分 mask）在调用前已用活跃字节 `bytes` 算 `I`，直接复用本公式；`DynAllTrue` / `DynPart` 叠加公式 #4。

#### 5. SIMD vs SIMT 实测数据对比
- 极小块（`128B–512B`）：`W=1..4` 下 SIMT 冷态 `390~463 ns` vs SIMD `254~270 ns`（差距不大，整核加上 launch 底噪后几乎打平）；
- 中大块（`4KB–32KB`）：SIMD 快 **1.4× ~ 2.3×**；若是 **`bf16` / `int64` 或 2D-c2**，SIMT 再乘 `1.5× ~ 1.85×`，SIMD 单条优势扩大到 **2.5× ~ 3.5×**（例：守护 `e11_dtype_bf16_16k_g56` SIMT W16 `5.43 µs` vs SIMD `~2.4 µs`）。

---

### 公式 #4：SIMT 单条 Load 动态 Mask（L1，cold + hot）

#### 1. 适用场景与触发条件
- **场景**：单核（`g=1`）、SIMT 模式下带**运行时动态 Mask**（`DynAllTrue` 或 `DynPart`，如 `tl.load(ptr + offs, mask=offs < N, other=0.0)`）的连续读。
- **C++ 入口**：`simtSingle(..., /*dynMask=*/true, ...)`（[ContiguousMemoryCostModel.cpp#L400-L411](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L400-L411)）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_a2_simt_load.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_a2_simt_load.py) → 核函数 `a2_simt_load`（`mask="dyn"`）
- 原始实测：[cal_f1_a2_simt_load_20261128_165628.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/cal_f1_a2_simt_load_20261128_165628.jsonl)（56 主格点，MAPE **7.83%** / MedAPE **6.77%**）

#### 3. 完整展开公式与逐项含义

在公式 #3 的无 mask 基础上，叠加动态谓词增量 $\Delta_{\text{dyn}} \ge 0$：

$$
T_{\text{simt\_ld\_dyn}}(W, I) = T_{\text{simt\_ld\_none}}(W, I) + \max\!\Big(0,\; d_0 \cdot \text{lowWI8} + d_1 \cdot \mathbb{I}[W_c \ge 32 \land I_c \ge 2] + d_2 \cdot \text{spillD} + d_3 \cdot 0.01\,\text{spillD}^2\Big)
$$

其中：
- $\text{lowWI8} = \max(0, I_{\text{cap}} - 4) \cdot \mathbb{I}[W_c \le 8]$（低 warp、高 `I` 时的逐元素谓词选择开销）；
- $\text{spillD} = \max\!\Big(0,\; 16 + I_{\text{cap}} - \dfrac{1024}{W_c}\Big) \cdot 0.1 W_c$（带动态 mask 多占约 6 个谓词/掩码寄存器，所以 `W=64` 从 **`I=1` 就达到 17 > 16**，`I=2/4/8` 时私栈溢出按平方暴涨！）。

| 系数 | 冷态 `dyn_delta_cold` | 热态 `dyn_delta_hot` | 物理含义 |
|---|---:|---:|---|
| $d_0$ | `85.53` | `29.72` | 低 warp 高 `I` 谓词增量 |
| $d_1$ | `196.63` | `143.94` | `W>=32, I>=2` 谓词寄存器压力台阶 |
| $d_2$ | `-4.28` | `3.11` | 溢出线性项 |
| $d_3$ | `102.38` | `100.74` | 溢出二次项（精准刻画 `W=64, I=8` 暴涨至 **6841.5 ns**！） |

#### 4. 冷/热态与 Mask 处理
- 只要 `maskKind` 是 `DynAllTrue` 或 `DynPart`，`dynMask` 就为 `true`。
- 关键物理发现：**SIMT 不需要像 SIMD 那样先调一条 `linalg.fill` 铺满整个 UB**，每个线程只需用一条寄存器级 `sel` 指令处理 `other=0`。

#### 5. SIMD vs SIMT 实测数据对比（单条 Load，无循环）
- **动态全 True（`offs < N` 全不越界）**：`16KB` 冷态 SIMD `518.5 ns` vs SIMT `W=16` `1287.7 ns`（SIMD 快 **2.5×**）；`W=64, I=4 (32KB)` SIMT 因 24B 私栈溢出达 `1897.7 ns`。
- **单条半有效动态 Mask 带 `other=0`（`dyn_50`）**：单条场景下**不存在双缓冲**，`16KB` 冷态 SIMD 为 `551.0 ns`（仅比无 mask 的 `493.5 ns` 多 `+57.5 ns` 的 `linalg.fill`），单条仍快于 SIMT（`W=16` 约 `~1280 ns`）；**只有在循环中（见公式 #9）**，`scf.if` 内插的 `PIPE_V(fill) → wait_flag[PIPE_V→PIPE_MTE2]` 才会打断 SIMD 跨轮流水重叠，导致整核守护 `g26_loop_dyn_mask_50` 上 SIMT（`18.32 µs`）反超 SIMD（`19.97 µs`）。

---

### 公式 #5：SIMT 单条 Store 完成口径 `T_comp`（L1，cold + hot + mask）

#### 1. 适用场景与触发条件
- **场景**：单核（`g=1`）、SIMT 模式执行单条 `tl.store` **直到数据真正写完成/可被后续读回可见**的时间（用于直线单条写、以及多条写中**最后一条写的收尾排空时间**）。
- **C++ 入口**：`simtSingle(p, SimtOpKind::StoreComp, W, I, isCold, dynMask, dtype, stride2d)`（[ContiguousMemoryCostModel.cpp#L436-L468](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L436-L468)）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_a3_simt_store.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_a3_simt_store.py) → 核函数 `a3_st_comp`、`a3_st_readback`、`a3_st_2d`
- 原始实测：[cal_f1_a3_simt_store_20261128_170243.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/cal_f1_a3_simt_store_20261128_170243.jsonl)（96 点，MAPE **8.45%** / MedAPE **6.84%**）

#### 3. 完整展开公式与逐项含义

$$
T_{\text{comp}}(W, I) = \max\!\Big(120,\; c_0 + c_1 \log_2 W_c + c_2 \log_2 I_c + c_3 \cdot W_c \min(I_c, 2) + c_4 \cdot W_c \max(0, I_c - 2) + c_5 \cdot \mathbb{I}[I_c \ge I_{\text{th}}]\Big)
$$

其中无 mask 门槛 $I_{\text{th}} = 4$，动态 mask 门槛 $I_{\text{th}} = 2$。当 `W <= 8` 且 `I > 8` 时施加展开下界：`max(val, v8 + (v8/8 × slope)·(I - 8))`（`W=1` 时 `slope=0.65`，`W=2..8` 时 `slope=0.85`）。

| 组别 | $c_0$ | $c_1$ | $c_2$ | $c_3$ | $c_4$ | $c_5$ |
|---|---:|---:|---:|---:|---:|---:|
| `none_cold` | `94.75` | `56.39` | `29.49` | `1.406` | `4.839` | `101.32` |
| `none_hot` | `114.61` | `31.89` | `-7.44` | `1.684` | `4.928` | `20.27` |
| `dyn_cold` | `103.21` | `44.77` | `26.99` | `2.608` | `6.034` | `174.70` |
| `dyn_hot` | `119.14` | `23.35` | `-35.24` | `2.109` | `6.432` | `145.49` |

**附加乘子**：
- `dtype`：`bf16 × 1.55`、`int64 × 1.50`、`fp16` Store 按 `clamp(0.92 + 0.0125 · W, 0.90, 1.75)`（精准反映 `W=64` 下 `fp16` 写触及 8B 私栈溢出变慢至 `1.72×`！）；
- `2D-c2`：Store 乘 `1.40`。

#### 4. 冷/热态与 Mask 处理
- 4 组独立系数（`none/dyn × cold/hot`）全覆盖。

#### 5. SIMD vs SIMT 实测数据对比
- 单条写完成口径 SIMD 明显更快：4KB 冷态 SIMD `235.5 ns` vs SIMT `W=16` `372.9 ns`（SIMD 快 **1.58×**）；16KB 冷态 SIMD `252.0 ns` vs SIMT `W=16` `983.4 ns`（SIMD 快 **3.90×**）。

---

### 公式 #6：SIMT 单条 Store 持续口径 `T_sus`（L1，cold + hot + mask）

#### 1. 适用场景与触发条件
- **场景**：为什么 SIMT 写需要“双口径”？因为 SIMT 写是**发射后即流水（fire-and-forget）**：连续发多条 `tl.store` 或在循环中每轮写一次时，前一条写还在去 L2/GM 的路上，下一条写已经发射了！每多加一条写增加的耗时不是 `T_comp`，而是更小的**持续发射耗时 `T_sus`**！
- **C++ 入口**：`simtSingle(p, SimtOpKind::StoreSus, ...)`（[ContiguousMemoryCostModel.cpp#L412-L435](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L412-L435)）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_a3_simt_store.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_a3_simt_store.py) → 核函数 `a3_st_sustained_loop`（测 `k=4, 16` 斜率 `(T(16)-T(4))/12`）
- 原始实测：[cal_f1_a3_simt_store_20261128_170243.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/cal_f1_a3_simt_store_20261128_170243.jsonl)（112 点，MAPE **6.26%** / MedAPE **4.40%**）

#### 3. 完整展开公式与逐项含义

直接取大（标准屋顶线形式：小块受发射底噪 `base` 限制，大块受持续写端口吞吐 `rate(I)·W·I` 限制）：

$$
T_{\text{sus}}(W, I) = \max\!\Big(\text{base}(I),\; \text{rate}(I) \cdot W_c \cdot I_c\Big)
$$

- **无 mask（`store_sus.none`，冷热几乎一致共用 3 参数）**：
  - `base = 27.679 ns`
  - `rate(I)`：在 `I <= 2` 为 `1.868 ns/(warp·word)`，`I ∈ [2, 4]` 线性过渡到 `3.561`，`I >= 4` 保持 `3.561`。
- **动态 mask（`store_sus.dyn_cold` / `dyn_hot`，各 5 参数 `[b0, b_slope, r1, r2, r4]`）**：
  - `base(I) = b0 + b_slope · max(0, I - 1)`
  - `rate(I)` 在 `I = 1, 2, 4` 之间分段线性插值（`I >= 4` 取 `r4`）：
    - `dyn_cold`: `[28.949, 6.513, 2.005, 3.272, 7.046]`
    - `dyn_hot`: `[28.459, 5.961, 1.991, 2.463, 5.006]`
- 同样叠加 #5 的 `dtype` 与 `2D-c2` 乘子。

#### 4. 冷/热态与 Mask 处理
- 无 mask 持续发射写入 L2 写缓冲队列，冷热几乎无差异；动态 mask 下冷热分别使用 `dyn_cold` / `dyn_hot`。

#### 5. SIMD vs SIMT 实测数据对比（循环纯写斜率 `store_only`，`g=1`）

| 数据块 | SIMD 循环每轮 `b`（cold / hot） | SIMT 持续发射 `T_sus` / 循环 `b`（cold） | 速度对比结论 |
|---|---:|---:|---|
| 4 KB | `217.1 ns` / `101.4 ns` | `W=16, I=2`: **`63.1 ns`**；`W=4, I=8`: **`122.9 ns`** | **4KB 持续写 SIMT 比 SIMD 快 1.8× ~ 3.4×！**（SIMT 发射即滑入下一轮，无需等 MTE3 周期） |
| 16 KB | **`240.5 ns`** / **`150.1 ns`** | `W=64, I=2`: `247.5 ns`；`W=16, I=8`: `476.3 ns` | 16KB 下 `W=64` 与 SIMD 冷态打平，热态 SIMD 快 1.7× |

---

### 公式 #7：SIMD 直线多条组合（L2，`g=1`，全 dtype + 1D/2D-c2）

#### 1. 适用场景与触发条件
- **适用范围**：
  - 模式与核数：单核（`g=1`）、SIMD 直线算子（无循环）；`grid > 1` 时把算出的单核 `T_1` 交给公式 #11（L4 多核屋顶线与分波次调度）；
  - 数据类型与布局：**全 dtype 通用（`fp32 / fp16 / bf16 / int8 / int64` 等，甚至同一算子内混用不同 dtype）**，同时覆盖 1D-c1 与 2D-c2；
  - 组合形态：同一个连续执行段内包含 `NL` 条连续 Load 和 `NS` 条连续 Store（如 `vector_add` 的 `2L+1S`、`fused_add_mul` 的 `4L+2S`、或向同一指针不同切片写多次的 `S2_same` / `S4_same`）。
- **C++ 入口**：`evaluateStageOps()` 直线 SIMD 分支（[ContiguousMemoryCostModel.cpp#L1687-L1741](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L1687-L1741)）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_b_multi_access.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_b_multi_access.py) → 核函数 `b_multi_mix`、`b_store_same_ptr`
- 原始实测：[cal_f1_b_multi_20261128_170803.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/cal_f1_b_multi_20261128_170803.jsonl)（45 点，MAPE **12.05%** / MedAPE **7.43%**）

#### 3. 完整展开公式与逐项含义（分 3 步算单核总耗时 `T_1`，共 5 个组合参数）

1. **第 1 步：把所有 Load 合并成总读耗时 $T_{\text{ld}}$**：
   $$
   T_{\text{ld}} = T_{\text{simd\_ld}}\!\left(\sum_{i=1}^{N_L} B_i\right) + (N_L - 1) \cdot 30.5 + \sum_{\text{需 fill 的读}} T_{\text{fill}}(B_{\text{blk},i})
   $$
   - **物理含义**：不能把每条 Load 单独套公式 #1 再直接相加（否则会把 `397.1 ns` 冷启动费重复算 `NL` 遍）。硬件上 MTE2 队列连续发多条读时**只交 1 次启动费**，把所有读的总字节合起来搬，每多发 1 条只多付 `30.5 ns` 发射间隔；若某几条带了部分 mask 且有 `other=`，再逐条补上 `T_fill(B_blk)`。
   - **算例（4 条 4 KB 冷读，无 mask，总字节 `16 KB`）**：`T_simd_ld(16384) + (4 - 1) × 30.5 = (397.1 + 16384/161.3) + 91.5 = 590.1 ns`（Suite B `L4S0 4KB` 实测 `555.5 ns`）。

2. **第 2 步：把所有 Store 按根指针 ID（`basePointerId`）分组，算总写耗时 $T_{\text{st}}$**：
   - **异指针组**（每条写向不同输出张量，或根指针未知 `id=0`；总字节 `B_diff`，条数 `N_diff`）：MTE3 可流水合并，**只交 1 次写启动费**，每多 1 条仅加 `12.0 ns`：
     $$
     T_{\text{st,diff}} = T_{\text{simd\_st}}(B_{\text{diff}}) + (N_{\text{diff}} - 1) \cdot 12.0
     $$
     - *算例（异指针 4 条 4 KB 冷写，总 `16 KB`）*：`(200.5 + 16384/243.9) + 3 × 12.0 = 303.7 ns`。
   - **同指针组**（某根根指针上挂了 `>= 2` 条 store，如往同一 `out_ptr` 的多段切片连写）：触发 **MTE3 内存屏障串行化**，每条都要各自交一遍写启动费（把组内每条的公式 #2 单独算完累加，再乘实测系数 `0.965`）：
     $$
     T_{\text{st,same}} = 0.965 \cdot \sum_{j \in \text{same\_group}} T_{\text{simd\_st}}(B_j)
     $$
     - *算例（同指针 4 条 4 KB 冷写）*：`0.965 × 4 × (200.5 + 4096/243.9) = 838.8 ns`（Suite B `S4_same 4KB` 实测 `876.5 ns`，比异指针贵 2 倍多）。
   - **混合情况**（既有异指针又有同指针，如写 1 次 `A` + 写 2 次 `B`）：分别算完直接相加 $T_{\text{st}} = T_{\text{st,diff}} + \sum T_{\text{st,same}}$。

3. **第 3 步：把 $T_{\text{ld}}$ 和 $T_{\text{st}}$ 合成单核总耗时 $T_1$**：
   - 仅读或仅写：$T_1 = T_{\text{ld}} + T_{\text{st}}$；
   - **依赖读写**（任意一条 store 依赖 load 的数据，如 `y = tl.load(x) + 1; tl.store(out, y)`）：必须先读再写，基本串行，store 尾段约有 `15.7%` 与前面重叠：
     $$
     T_1 = T_{\text{ld}} + 0.843 \cdot T_{\text{st}}
     $$
     - *算例（16 KB 冷态 `L1S1_dep`）*：`498.6 + 0.843 × 267.7 = 724.3 ns`（Suite B 实测 `814.5 ns`）。
   - **独立读写**（写的数据不来自读，如读 `X` 与写常量 `Y` 互不依赖）：MTE2（读）和 MTE3（写）两条硬件管线**并行执行**，耗时由慢的那条决定，再加 `10%` 轻微互相干扰：
     $$
     T_1 = \max(T_{\text{ld}}, T_{\text{st}}) + 0.10 \cdot \min(T_{\text{ld}}, T_{\text{st}})
     $$
     - *算例（16 KB 冷态 `L1S1_ind`）*：`max(498.6, 267.7) + 0.10 × 267.7 = 525.4 ns`（Suite B 实测 `532.5 ns`）。

#### 4. 冷/热态与 Mask 处理
- 所有底层 `T_simd_ld` / `T_simd_st` 自动继承当前 `isCold`；带 `other` 的部分 mask 逐条累加 `T_fill`。

#### 5. SIMD vs SIMT 实测数据对比（`g=1`，`cold`，Suite B 实测）

| 组合模式 | 块大小 | SIMD 实测 | SIMT `W=16` 实测 | 速度对比结论 |
|---|---|---:|---:|---|
| 4 读 (`L4S0`) | 4 KB / 16 KB | **555.5 ns** / **964.0 ns** | 788.3 ns / 2378.4 ns | **SIMD 快 1.42× ~ 2.47×**（多读共享一次启动） |
| 依赖读写 (`L1S1_dep`) | 4 KB / 16 KB | **695.0 ns** / **814.5 ns** | 844.3 ns / 1821.3 ns | **SIMD 快 1.21× ~ 2.24×** |
| 异指针 4 写 (`S4_diff`) | 4 KB / 16 KB | **388.5 ns** / **768.0 ns** | 580.4 ns / 2373.0 ns | **SIMD 快 1.49× ~ 3.09×** |
| **同指针 4 写 (`S4_same`)** | **4 KB** | 876.5 ns（较 `S4_diff` 翻 **2.26×**！） | **532.5 ns**（无串行，与 `S4_diff` 持平！） | **4KB 同指针多写 SIMT 反超 SIMD 1.65×！** |

---

### 公式 #8：SIMT 直线多条组合（L2，`g=1`，全 dtype + 1D/2D-c2）

#### 1. 适用场景与触发条件
- **适用范围**：
  - 模式与核数：单核（`g=1`）、SIMT 直线算子（无循环）；`grid > 1` 时把算出的单核 `T_1` 送进公式 #12（L4 SIMT 多核屋顶线与分波次调度）；若开启超级块 `F > 1` 且冷态，最后再乘直线超级块残差 `1 + 0.18 · log2(F)`；
  - 数据类型与布局：**全 dtype 通用（`fp32 / fp16 / bf16 / int8 / int64`）**，同时覆盖 1D-c1 与 2D-c2（每条 op 调底层 `simtSingle` 自动带各自 `dtype` / `2D-c2` / `mask` 修正）；
  - 组合形态：同一个连续执行段内包含 `NL` 条连续 Load 和 `NS` 条连续 Store（**不区分同指针/异指针**，因为 SIMT 无 MTE3 同指针屏障）。
- **C++ 入口**：`evaluateStageOps()` 直线 SIMT 分支（[ContiguousMemoryCostModel.cpp#L1757-L1873](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L1757-L1873)）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_b_multi_access.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_b_multi_access.py) → 核函数 `b_multi_mix`、`b_store_same_ptr`
- 原始实测：[cal_f1_b_multi_20261128_170803.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/cal_f1_b_multi_20261128_170803.jsonl)（48 点，MAPE **9.18%** / MedAPE **7.48%**）

#### 3. 完整展开公式与逐项含义（前置处理 + 分 3 步算单核总耗时 `T_1`，共 9 个组合参数）

**前置处理**：
- **有效字节 `simtEffBytes(op)`**：静态部分 mask（`StatPart`）取有效字节 `op.bytes`；其他情况取完整块 `op.blockBytes`。
- **极小块活跃 warp 截断 `effR`**：常规块直接用 `R = W · F`；若单核最大单条 op `< 512 B`（不足 4 条 128B cache line），截断活跃 warp 数 `effR = min(R, max(1, ceil(maxB / 128)))`（按 128B cache line / 向量化 4B 寄存器粒度近似，避免小块触发 `I < 1` 钳位导致总字节虚高）。

1. **第 1 步：把所有 Load 合并成总读耗时 $T_{\text{ld}}$**：
   找出字节最大的那条 load 当“主读”（用公式 #3/#4 算单条耗时 $T_{1L}$，$i_{\text{main}} = \max(1, b_{\text{main}}/(128\cdot\text{effR}))$），算等价流数 $n_{L,\text{eff}} = \sum B_i / b_{\text{main}}$，并统计远小于主块（`< 25%`）的小标量/小向量读条数 $n_{\text{small}}$（每条固定加 `20 ns`）：
   - 若 $n_{L,\text{eff}} \le 1.05$（基本只有 1 条大块读）：$T_{\text{ld}} = T_{1L} + 20 \cdot n_{\text{small}}$；
   - 若 $n_{L,\text{eff}} > 1.05$（多条大块读）：
     $$
     T_{\text{ld}} = T_{1L} \cdot \big(1 + \alpha(\text{effR}, i_{\text{main}}) \cdot (n_{L,\text{eff}} - 1)\big) + 20 \cdot n_{\text{small}}
     $$
   - **增量系数 $\alpha$ 分 4 档**（反映 SIMT 多线程束藏延迟的能力随负载和寄存器压力衰减）：
     - 常规低 `I`（`iMain < 8`）：`0.13`（藏延迟最好，多 1 条读只多花 `13%`）；
     - 常规高 `I`（`iMain >= 8`）：`0.39`（若 `effR <= 8` 且 `nlEff >= 3` 为 `0.50`）；
     - 高 warp 溢出区（`effR >= 64` 且 `iMain >= 4`）：`1.03`（每线程仅 16 regs，多流读直接打爆寄存器，完全串行）。
   - *算例（`W=16` 冷态，`L4S0` 4 条等大读，`nlEff=4`）*：
     - `4 KB`（`iMain=2` → `α=0.13`，`T_1L ≈ 580 ns`）：`580 × (1 + 0.13×3) = 806 ns`（Suite B 实测 **`788.3 ns`**）；
     - `16 KB`（`iMain=8` → `α=0.39`，`T_1L ≈ 1100 ns`）：`1100 × (1 + 0.39×3) = 2387 ns`（Suite B 实测 **`2378.4 ns`**）。

2. **第 2 步：把所有 Store 合并成总写耗时 $T_{\text{st}}$（双口径，无同指针惩罚）**：
   将所有 store 按字节**从大到小排序**，最大那条为主写 `s0`（分别算完成口径 $T_{\text{comp},0}$ 和持续发射口径 $T_{\text{sus},0}$）；其余每条写若 `< 25% · b0` 固定加 `25 ns`，否则每条只加它的持续发射耗时 $T_{\text{sus},k}$：
   $$
   T_{\text{st}} = \Big(T_{\text{sus},0} + w_{\text{drain}}(I_0)\cdot \max(0, T_{\text{comp},0} - T_{\text{sus},0}) + \sum_{k \ge 1,\text{大块}} T_{\text{sus},k} + 25 \cdot n_{\text{st,small}}\Big) \cdot M_{\text{spill}}
   $$
   - **物理含义**：主写被拆成“发射段 $T_{\text{sus},0}$ + 排空尾巴 $(T_{\text{comp},0} - T_{\text{sus},0})$”；其余大块写采用 fire-and-forget 连续发射，最后共用主写的 1 次排空尾巴（独立多写时即经典双口径式 $T_{\text{comp},0} + (N_S - 1) T_{\text{sus}}$）；
   - **排空权重 $w_{\text{drain}}$**：纯写 / 独立写为 `1.0`；依赖写（写依赖读）时 `I0 <= 2` 为 `0.55`（小写尾可与核函数收尾重叠）、`I0 >= 8` 为 `1.0`，`I0 ∈ (2, 8)` 线性过渡；
   - **溢出乘子 $M_{\text{spill}}$**：常规为 `1.0`；仅在 `effR >= 64, I0 >= 4` 且大块写 `nsBig >= 2` 时取 $1 + 0.14 \cdot (\text{nsBig} - 1)$。
   - *算例（`W=16` 冷态，4 条等大独立写 `S4_diff / S4_same`）*：
     - `4 KB`（`I0=2`，`T_comp0 ≈ 373`, `T_sus0 ≈ 63 ns`）：`373 + 3×63 = 562 ns`（实测 `S4_diff = 580.4 ns`、`S4_same = 532.5 ns`）；
     - `16 KB`（`I0=8`，`T_comp0 ≈ 983`, `T_sus0 ≈ 476 ns`）：`983 + 3×476 = 2411 ns`（实测 `S4_diff = 2373.0 ns`、`S4_same = 2331.4 ns`）。

3. **第 3 步：把 $T_{\text{ld}}$ 和 $T_{\text{st}}$ 合成单核总耗时 $T_1$**：
   - 仅读或仅写：$T_1 = T_{\text{ld}} + T_{\text{st}}$；
   - **高 warp 独立读写溢出区**（`effR >= 64, iRef >= 4, !dep`）：寄存器不够同时保活读写，被迫串行：$T_1 = (T_{\text{ld}} + T_{\text{st}}) \times 0.90$；
   - **常规依赖读写**（`dep == true`）：先读后写基本串行：$T_1 = T_{\text{ld}} + 0.92 \cdot T_{\text{st}}$（*算例 `W=16, 16KB L1S1_dep`*：`1100 + 0.92×983 = 2004 ns`，实测 `1821.3 ns`）；
   - **常规独立读写**（`dep == false`）：部分并行，但 SIMT 读写共用 LSU/warp 发射端口，干扰比 SIMD（`0.10`）大：$T_1 = \max(T_{\text{ld}}, T_{\text{st}}) + 0.35 \cdot \min(T_{\text{ld}}, T_{\text{st}})$（*算例 `W=16, 16KB L1S1_ind`*：`max(1100, 983) + 0.35×983 = 1444 ns`，实测 **`1459.5 ns`**）。

#### 4. 冷/热态与 Mask 处理
- 每条 op 各自按自身 `maskKind`、`dtype`、`isStride2D` 调 `simtSingle`；`StatPart` 用有效字节 `bytes`，其余用 `blockBytes`。

#### 5. SIMD vs SIMT 实测数据对比
- 见 #7 对照表：常规多流 SIMD 快 ~1.3~2.5×，但 **SIMT 多写完全没有同基址串行屏障**（`S4_same ≈ S4_diff`），且在 `4KB` 同指针 4 写下 SIMT `W=16` 反超 SIMD **1.65×**。

---

### 公式 #9：SIMD 循环稳态 `a + b·K`（L3，`g=1`，全 dtype + 1D/2D-c2，统一流程覆盖 9 子场景）

#### 1. 适用场景与触发条件
- **适用范围**：
  - 模式与核数：单核（`g=1`）、SIMD 模式下带 `for i in range(K)`（`K > 1`）的连续访存循环；`grid > 1` 时将算出的 `(a, b)` 送进公式 #11（L4 多核屋顶线与 56 核分波次调度）；
  - 数据类型与布局：**全 dtype 通用（`fp32 / fp16 / bf16 / int8 / int64`）**，同时覆盖 1D-c1 与 2D-c2（SIMD 循环内 2D-c2 零惩罚，比率 `1.002×`）；
  - 归约识别：`StagePartitioner.cpp#L3570` 对所有降低为 `tt.reduce` / `linalg.reduce` 的归约（`tl.sum / tl.min / tl.max / tl.argmax` 等）统一置 `hasReduction = true`（`tt.scan`、多结果归约及 `rank>=2` 复杂行归约循环在准入层单独排除给专用模型）；
  - 覆盖 9 类高频循环子场景（由 Q4TritonKernel / 100-case 扫描 + 正交硬件因子拆解确定）及其任意组合：**不是 9 套独立公式，而是下面这 1 套统一算法**。
- **C++ 入口**：`loopABG1()` SIMD 分支（[ContiguousMemoryCostModel.cpp#L536-L613](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L536-L613)）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_c_loop.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_c_loop.py) → 核函数 `c_loop_core`、`c_loop_multistream`、`c_loop_l1s2`、`c_loop_2d_c2`、`c_simd_noclk_prof`（生产态 `AutoBlockify=True` Profiler 核对 UB 双缓冲阈值）
- 原始实测：[cal_f1_c_loop_20261128_171328.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/cal_f1_c_loop_20261128_171328.jsonl)（56 点，MedAPE **6.62%**；生产态 29 路 SIMD 循环守护 MAPE **5.41%**、**93.1% <10%**）

#### 3. 完整展开公式：唯一通用计算流程（总耗时 `T(K) = a + b · K`）

输入：单条块字节 `B`、等价读流数 `n_L`、等价写流数 `n_S`，以及 4 个布尔特征：`hasStore`（有无写）、`samePtr`（多写是否同指针）、`hasRed`（有无归约）、`simdDynFill = (!hasStore) && dynMask && hasOther`（是否纯读 + 动态 mask + 带 `other`）。

**分支 0：如果循环里只有写、没有读（`isStoreOnly`，即 `n_L == 0`）**：
```text
单写斜率 b1(x) = (冷: 185.46 + x / 178.6) 或 (热: 79.87 + x / 181.8)
if 同指针多写:   b = n_S × b1(B)        # MTE3 屏障串行
else:            b = b1(n_S × B)        # 异指针合并总字节
a = 179.2 ns
→ 直接返回 (a, b)
```

**否则（只要循环里有读，令单轮总读字节 `B_tot = n_L × B`，统一走下面 2 步）**：

1. **第 1 步：算“读侧”的 `(a_ld, b_ld)`（按优先级 4 选 1）**：
   ```text
   ① if hasRed:                         # 有归约 → 双缓冲被打断，叠归约向量耗时 T_red = 210 + B/155
         b_ld = T_simd_ld(B_tot) + (n_L - 1)×30.5 + (210 + B/155) [+ T_fill(B_tot) 若 simdDynFill]
         a_ld = 106.3 (冷) / 84.2 (热)

   ② else if simdDynFill:               # 纯读 + 动态 mask + other=0 → 运行时 scf.if 串行打断双缓冲
         b_ld = T_simd_ld(B_tot) + T_fill(B_tot)
         a_ld = 30.0

   ③ else if B_tot <= 32 KB:            # 双缓冲开（4×B_tot <= 248KB UB，正常三级流水）
         b_ld = (冷: 211.35 + B_tot / 189.7) 或 (热: 53.33 + B_tot / 140.1)
         a_ld = max(25, T_simd_ld(B_tot) - 0.85 × b_ld)

   ④ else (B_tot > 32 KB):              # >=64 KB 撞穿 248KB UB → 双缓冲关 / 原地复用断崖（跳升 ~3.15×）
         b_ld = (冷: 1159.8 或 热: 831.0) × (B_tot / 65536)
         a_ld = 150.0
   ```

2. **第 2 步：若无写（`!hasStore`）直接返回 `(a_ld, b_ld)`；若有写（`hasStore == true`），再叠“写侧”**：
   ```text
   # 先算写侧单轮耗时 b_st（复用公式 #2 与公式 #7 规则）：
   if n_S == 1:            b_st = T_simd_st(B)
   else if samePtr:        b_st = n_S × T_simd_st(B)                  # 同指针串行翻倍
   else (异指针):           b_st = T_simd_st(n_S × B) + (n_S - 1)×12.0 # 异指针折叠

   # 再把 b_ld 和 b_st 合成最终 (a, b)（同样 4 选 1）：
   Ⓐ if hasRed:                         # 归约 + 写
         b = (b_ld + 0.15 × b_st) × (0.88 冷 / 1.0 热)
         a = a_ld + 0.50 × T_simd_st(B)

   Ⓑ else if samePtr and n_S >= 2:      # 同指针多写
         b = max(b_ld, b_st)                      if B_tot < 64 KB
             b_ld + (0.97 冷 / 0.37 热) × b_st    if B_tot >= 64 KB
         a = T_simd_st(B) + 0.8 × a_ld

   Ⓒ else if B_tot >= 64 KB:            # 大块 64 KB 读写（UB 不够双缓冲）
         b = 967.6                                if (冷态且 1L+1S 单流)
             b_ld + (0.97 冷 / 0.37 热) × b_st    otherwise
         a = T_simd_st(B) + 0.8 × a_ld

   Ⓓ else (常规 < 64 KB 读写，双缓冲开):
         leakW = 0      if (1L+1S 单流 或 热态)
                 0.22   if (冷态多流)
         b = max(b_ld, b_st) + leakW × b_st
         a = T_simd_st(B) + 0.8 × a_ld
   ```
   *(外层唯一特例：若循环内写完全不依赖读，即 `indep_rw`，外层会分别调一次纯读和纯写再按 `max(b_ld, b_st) + 0.15 × min(b_ld, b_st)` 合并。)*

> **真实编译器机制（已通过真实 HIVM IR 与 `AscendNPU-IR` 源码核实）**：
> 1. **`<=32KB` vs `>=64KB` 的物理根因**：Ascend 950PR 单核可用 UB 容量为 **`248 KB`（`2,031,616 bits`）**。`MarkMultiBuffer` 默认给循环内 `load`/`store` 均标 `hivm.multi_buffer = 2`，一个循环体（如 `load + acc` 或 `load + store`）双缓冲共需 `4 × B`：
>    - `B <= 32 KB`：`4 × 32 KB = 128 KB <= 248 KB` → `PlanMemory` 分配 4 块独立 UB，`PIPE_MTE2 || PIPE_V || PIPE_MTE3` 三级流水全开；
>    - `B = 64 KB`：`4 × 64 KB = 256 KB (2,097,152 bits) > 248 KB` → 撞穿 UB 上限！`loop_carry` 触发 `ub overflow` 由 `BiShengIRCompileMain.cpp:412` 回退关闭 UB 双缓冲（`disableMultiBufferOnUB = true`）；`loop_copy` 则被 `PlanMemory` 强制将读写原地复用到同一 UB 偏移（`0 / 64KB`），同步退化为 `wait_flag[PIPE_MTE3 → PIPE_MTE2]`，打断三级流水。
> 2. **半有效动态 Mask 带 `other=0` 的物理根因**：HIVM IR 证实编译器静态仍保留 `multi_buffer = 2`，但在循环内插了运行时分支 `scf.if (cut < BLOCK)`——当全 true（`dyn_mask_100`）时跳过该分支，双缓冲重叠照常生效（`226.1 ns`）；当半有效（`dyn_mask_50`）时每轮进入分支，在 `hivm.hir.load`（`PIPE_MTE2`）之前先执行 `PIPE_V` 清零 `vf_0` 并插 **`set_flag/wait_flag[PIPE_V → PIPE_MTE2, EVENT_ID0]`**，由于 `PIPE_V` 顺序执行，把跨轮 `PIPE_MTE2 || PIPE_V` 强行串行化（跳升至 `469.9 ns`）！

#### 3.1 九种子场景核心伪代码与走法对照表

| 子场景 | 最简 Triton 循环体伪代码 | 走上述流程的路径 | 冷态算例 vs Suite C 实测 |
|---|---|---|---|
| 1. `carry` | `for i: acc += tl.load(X + off)` | 第 1 步 **③**(`<=32K`) / **④**(`>=64K`)，无写返回 | 4KB `232.9` vs `226.3 ns`；64KB 跳至 `1159.8 ns` |
| 2. `store_dep` | `for i: x = tl.load(X+off); tl.store(Y+off, x+1)` | **③→Ⓓ**(`<=32K`) 或 **④→Ⓒ**(`>=64K`) | 4KB `max(232.9, 217.3)=232.9` vs `228.2 ns`（写藏在读后） |
| 3. `store_only` | `for i: tl.store(Y + off, val)` | **分支 0** 直接返回 | 4KB `208.4` vs `217.1 ns` |
| 4. `red_max` | `for i: m = tl.maximum(m, tl.max(tl.load(X+off)))` | 第 1 步 **①**，无写返回 | 16KB `498.6 + 315.7 = 814.3` vs `844.4 ns` |
| 5. `red_store` | `for i: x=load(X); m=tl.max(x); store(Y, x-m)` | 第 1 步 **① → Ⓐ** | 归约读 + `15%` 写泄露，冷态 `×0.88` |
| 6. `dyn_mask` | `for i: acc += tl.load(X+off, mask=ar<cut, other=0)` | 全 true 走 **③**；半有效纯读走 **②** | 4KB `dyn_50`: `422.5 + 46.8 = 469.3` vs **`469.9 ns`** |
| 7. `l1s2_diff/same` | `for i: x=load(X); store(Y0,x); store(Y1或Y0+B,x)` | 异指针 **③→Ⓓ**；同指针 **③→Ⓑ** | 4KB 异指针 `234.4 ns` vs 同指针 `434.6`（实测 **`431.4 ns`**） |
| 8. `multi_ld` | `for i: acc += load(X0)+load(X1)+load(X2)+load(X3)` | `B_tot = n_L·B` 代入 **③** 或 **④** | 4×4KB=`16KB` 开双缓冲 `297.7 ns`；4×16KB=`64KB` 进断崖 |
| 9. `loop_2d_c2` | `for i: acc += tl.load(X + row[:,None]*stride_m + col)` | 与 1D 完全同路径（乘子 `1.0`） | 4KB 实测 `226.8 ns` vs 1D `226.3 ns`（零惩罚） |

#### 4. 冷/热态与 Mask 处理
- 所有子分支均有独立冷/热系数；动态全 true（跳过 `scf.if`）或有写覆盖保留双缓冲，纯读带 `other` 的动态 mask 走 **②** 串行分支。

#### 5. SIMD vs SIMT 实测数据对比（`g=1` 循环每轮斜率 `b`，Suite C 实测）

| 子场景（`g=1`, `cold`） | 块大小 | SIMD 每轮 `b` | SIMT 最佳 `W` 每轮 `b` | 速度对比结论 |
|---|---:|---:|---:|---|
| 常规读累加 `carry` | 4 KB / 16 KB | **226.3 ns** / **293.5 ns** | `W=16`: 423.2 ns / `W=64`: 475.7 ns | **SIMD 双缓冲开，快 1.62× ~ 1.87×** |
| 常规读算写 `store_dep` | 4 KB / 16 KB | **228.2 ns** / **285.5 ns** | `W=16`: 434.7 ns / `W=64`: 533.2 ns | **SIMD 把写藏在双缓冲里，快 1.87× ~ 1.90×** |
| 64 KB `carry`（双缓冲关） | 64 KB | **1159.8 ns**（比 32KB 跳升 3.15×） | 整核 `g17`：SIMD **18.79 µs** vs SIMT 49.4~70.5 µs | 虽跳升 3×，但 SIMT 64KB 溢出更严重，SIMD 仍快 2.6× |
| 半有效动态 Mask (`dyn_mask_50`) | 4 KB | 469.9 ns（运行时串行，翻 2.08×） | 整核 `g26`：SIMT **18.3 µs** vs SIMD 20.0 µs | **SIMT 反超 SIMD！** |
| 2D 运行时行步长 (`loop_2d_c2`) | 4 KB / 16 KB | **226.8 ns** / **~294 ns**（零惩罚） | `W=4`: 926.5 ns / `W=16`: 958.0 ns（暴涨 ~2×） | **SIMD 快 3.2× ~ 4.1×** |
| 同指针双写 (`l1s2_same`) | 4 KB | 431.4 ns（较异指针 234.4 ns 翻 1.84×） | `W=16` 无同指针屏障 | SIMD 优势被大幅削弱 |
| **多波次小块循环（`g=224`, `F=4/8`）** | 1–4 KB | `sb02`: 25.07 µs；`sb07`: 49.14 µs；`e16`: 32.16 µs | `F=4/8`: **20.61 µs** / **26.10 µs** / **12.56 µs** | **SIMT 靠 `F>1` 削减波次全面反超 1.22× ~ 2.56×！** |

---

### 公式 #10：SIMT 循环稳态 `a + b·K`（L3，`g=1`，全 dtype + 1D/2D-c2，统一流程覆盖 9 子场景）

#### 1. 适用场景与触发条件
- **适用范围**：
  - 模式与核数：单核（`g=1`）、SIMT 模式任意 `W`（1–64）与 `I` 下的连续访存循环；超级块 `F > 1` 时传入 `W_eff = W·F`、`B_core = F·B` 直接复用；`grid > 1` 时送进公式 #12（L4 多核屋顶线与分波次调度）；
  - 数据类型与布局：**全 dtype 通用（`fp32 / fp16 / bf16 / int8 / int64`）**，同时覆盖 1D-c1 与 2D-c2；覆盖全部 9 类循环子场景及其组合（同样是 **1 套统一算法**）。
- **C++ 入口**：`loopABG1()` SIMT 分支（[ContiguousMemoryCostModel.cpp#L615-L757](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L615-L757)）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_c_loop.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_c_loop.py) → `c_loop_core`、`c_loop_multistream`、`c_loop_l1s2`、`c_loop_2d_c2`
- 原始实测：[cal_f1_c_loop_20261128_171328.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/cal_f1_c_loop_20261128_171328.jsonl)（99 点，MAPE **10.25%** / MedAPE **5.47%**；57 路 SIMT 循环守护 MAPE **7.59%** / MedAPE **6.40%**）

#### 3. 完整展开公式：唯一通用计算流程（分支 0 + 3 步）

**前置**：若为半有效动态 mask（`DynPart`），有效字节折算为 $B_{\text{eff}} = 0.70 B$，否则 $B_{\text{eff}} = B$；算出 $I = \max(1, B_{\text{eff}} / (128 W))$。

**分支 0：如果循环里只有写、没有读（`isStoreOnly`，即 `n_L == 0`）**：
```text
b = n_S × T_sus(W, I)                 # 每多跑 1 轮只付持续发射耗时 T_sus（公式 #6）
a = max(0, T_comp(W, I) - T_sus)      # 最后 1 轮等落盘的排空尾巴
→ 直接返回 (a, b)
```
- *算例（4 KB、`W=16` 冷态单写 `I=2`）*：`T_sus ≈ 63 ns`、`T_comp ≈ 373 ns` → `b = 63 ns`（Suite C 实测 **`63.1 ns`**），`a = 310 ns`。

**否则（只要循环里有读，统一走下面 3 步）**：

1. **第 1 步：算单条读循环基准 `(a_ld, b_ld)`（跨轮重叠效率 $\eta(W, I) \in [0.45, 1.0]$）**：
   $$T_{\text{ld},1} = \text{simtSingle}(\text{Load}, W, I, \text{isCold}, \text{dynMask}, \text{dtype}, \text{stride2d=false})$$
   $$\eta = \text{clamp}\!\Big(e_0 + e_1 \log_2 W + e_2 \log_2 \min(8, I) + e_3 \cdot \max(0, 14 + \min(8,I) - 1024/W),\; 0.45, 1.0\Big)$$
   $$b_{\text{ld}} = \eta \cdot T_{\text{ld},1}, \qquad a_{\text{ld}} = \max\!\big(30,\; 1.15 \cdot (1 - \eta) \cdot T_{\text{ld},1}\big)$$
   - 冷态系数 `[1.1552, -0.0998, -0.0701, +0.0763]`；热态系数 `[0.8950, -0.0732, -0.0324, +0.1295]`。
   - **物理含义**：`W`、`I` 越大，warp 轮换越能把每轮读藏在上一轮后（`η` 最小降到 `0.45`）；但一旦到 `W=64` 撞上 `1024/64=16` 寄存器墙，最后一项变正把 `η` 拉回 `1.0`（藏不住）。

2. **第 2 步：依次叠乘 5 个正交修饰器（无对应特征即跳过）**：
   - **(a) 2D-c2 修饰**：标定态按 `W = 4/16/64` 插值乘 `[1.927, 1.867, 2.297]`；生产态（`AutoBlockify=True` 向量化寻址优化）收敛为 `1 + 0.12 · (m2d - 1)`，同时乘到 `b_ld` 和 `a_ld`；
   - **(b) 多流读乘子 `ml`（`n_L >= 2`）**：有写常规流 `1 + 0.35·(n_L - 1)`；纯多读按 `W <= 8`（2流 `1.112` / 4流 `3.842`）、`W=16..32`（`1.631` / `4.053`）、`W >= 64 & n_L·I >= 12` 溢栈区（`2.051` / `8.854`）；
   - **(c) 动态 Mask 放大（无归约时）**：常规 `× 1.12`；`W >= 64, I <= 2` 为 `× 0.96`；`W >= 64, I >= 4` 溢栈区为 **`× 1.65`**；
   - **(d) 归约打断跨轮重叠（`hasRed`）**：跨轮重叠失效且叠跨 warp 归约树开销 `T_red = max(142.0, 11.7 · W)` ns → `b_ld = max(b_ld, T_ld1 · ml) + T_red`，`a_ld = max(a_ld, 120.0)`；
   - **(e) 循环寄存器溢出惩罚（`estRegs > 1024 / W`）**：估活寄存器 `estRegs = 10 + (n_L + 1 + (0 if hasStore&&!hasRed else 1))·I + 4·hasDyn + 4·hasRed`；在大 `I > 8` 或 `W >= 64` 触发溢出时，乘 `1 + slope · min(2.5, (estRegs - capRegs)/capRegs)`（`W<64` 斜率 `1.35`，`W>=64` 斜率 `0.55`）。

3. **第 3 步：若无写直接返回 `(a_ld, b_ld)`；若有写（`hasStore`），叠加上写侧**：
   - 调公式 #5/#6 算单写 `T_comp` 和 `T_sus`；
   - 主写 `b_st1` 按 `(W, I, n_L, hasRed)` 在 `T_sus` 与 `T_comp` 间加权（高 `I` 常规流 `0.98·T_sus`、小 `I<=2` 为 `T_sus + 0.35·(T_comp - T_sus)`、低 `W<=8` 高 `I>=8` 为 `0.96·T_comp`、归约+写 `W>=64` 为 `1.05·T_comp`）；
   - 其余第 `2..n_S` 条写每条加 `T_sus`（同指针循环为 `T_comp`）：$b = b_{\text{ld}} + b_{\text{st1}} + (n_S - 1) T_{\text{extra}}$，$a = a_{\text{ld}} + (0.35\sim 0.65) T_{\text{comp}}$。
   - *算例（16 KB、`W=16` 冷态 `store_dep`，`I=8`）*：`b_ld ≈ 520 ns`（`carry` 实测 `523.3 ns`）+ `0.98 × T_sus (476 ns)` ≈ **`986 ns`**（Suite C `store_dep` 实测 **`983.2 ns`**）。

#### 4. 冷/热态与 Mask 处理
- 冷/热切换 `T_simt_ld/T_comp/T_sus` 与 `eta_carry_param`；`DynPart` 既减有效字节（`×0.70`）又启 `dynMask=true` + `dynBoost`。

#### 5. SIMD vs SIMT 实测数据对比
- 见 #9 表格及 §2.1 超级块对比：单核大块 SIMD 快，但 **4KB 纯写循环、半有效动态 mask 循环、以及所有多波次小块循环开启 `F=2/4/8` 后 SIMT 全面胜出**。

---

### 公式 #11：SIMD 多核并发屋顶线与波次调度（L4，`g = 2..448`，全 dtype + 1D/2D-c2）

#### 1. 适用场景与触发条件
- **适用范围**：多核并发运行（`g >= 2`，Ascend 950PR 共 **`56` 个物理向量核**），将公式 #1/#2/#7/#9 算出的单核本地耗时 `t_g1` 推广到任意网格数 `g`（全 dtype、直线与循环通用）。
- **核心变量 `ga` 的含义**：`ga` **不是总 `grid`**，而是 **“当前这一波次里同时在线并发的活跃物理核数（`g_active`）”**，永远满足 **`1 <= ga <= 56`**（例如 `g=16` → 1 波 `ga=16`；`g=112` → 2 波各 `ga=56`；`g=97` → 满核波 `ga=56` + 尾波 `ga=41`）。
- **C++ 入口**：`oneWaveRoofline()` SIMD 分支（[ContiguousMemoryCostModel.cpp#L760-L863](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L760-L863)）及波次汇总 `#L1605-L1682` / `#L1742-L1754`。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_d_grid_bw.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_d_grid_bw.py) → 核函数 `d_grid_kernel`（测 `grid = 1, 2, 4, 8, 16, 28, 56, 112`）；多波次验证：[suite_e_multiwave.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_e_multiwave.py)；L2 热态聚合带宽标定：[suite_f_targeted.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_f_targeted.py)（`G6_hot_bw`）
- 原始实测：[cal_f1_d_grid_bw_20261128_171554.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/cal_f1_d_grid_bw_20261128_171554.jsonl)（63 点，MAPE **9.83%** / MedAPE **5.46%**）

#### 3. 完整展开公式与逐项含义（分波次 + 单波标准 Roofline 直接 `max`）

1. **多波次拆解**（直线对 `T_1` 调 1 次 `T_wave`；循环分别对 `a_1, b_1` 调 `oneWaveRoofline` 得 `T_wave(ga) = a_wave + b_wave · K`）：
   $$T_{\text{total}} = \lfloor g / 56 \rfloor \cdot T_{\text{wave}}(56) + \mathbb{I}[g \bmod 56 > 0] \cdot T_{\text{wave}}(g \bmod 56)$$
2. **单波耗时（设单波活跃核数 $g_a \in [2, 56]$，单核单次读/写字节 $r_B, w_B$，总字节 $B_{\text{tot}} = r_B + w_B$）**：
   - **热态（`!isCold`，数据已复用且整片工作集装在 128 MB L2 内，见 §0.2 `inferIsCold`）**：
     $$T_{\text{wave,hot}} = \max\!\left(t_{\text{local}} \cdot \big(1 + 0.001(g_a - 1)\big),\; \frac{g_a \cdot B_{\text{tot}}}{5500\text{ GB/s}}\right)$$
     - **左边 `t_local · (1 + 0.001(g_a - 1))`**：单核热态本地耗时叠加极轻微的片上多核 L2 仲裁/尾核尾巴（56 核时仅 `+5.5%`）；
     - **右边 `g_a · B_tot / 5500`**：`ga` 核并发竞争全片 **5500 GB/s** L2 聚合带宽上限（当前模型对 SIMD/SIMT、读/写统一采用该硬件 L2 聚合天花板，由 `Suite F G6` 与 100-case 热态多流标定）。
   - **冷态（`isCold`，打穿至片外 HBM）——标准 Roofline 直接取大（无分数次幂）**：
     $$T_{\text{wave,cold}} = \max\!\left(t_{\text{local}},\; \frac{g_a \cdot \text{effTotB}}{\text{BW}}\right)$$
     1. **片内拓扑台阶**：冷态循环、`ga >= 4` 且 `B_tot >= 32 KB` 时，`t_local *= 1.352`（实测 `g=2→4` 跨 die/环网跳变）；
     2. **片级带宽天花板 `BW`**：
        - 纯读：**`1411.5 GB/s`**；读写混合：**`1506.3 GB/s`**；
        - 纯写：芯片总写量 `chipW <= 4 MiB` 落入 L2 写缓冲按 **`3400 GB/s`**，`>= 16 MiB` 落回 HBM 按 **`1565.6 GB/s`**，`4~16 MiB` 线性过渡；
        - **非纯写小块突发效率打折**：`B_tot = 4KB / 16KB / >=32KB` 分别乘 `[0.42 (多波次 0.48), 0.96, 1.00]`（小请求打不满 HBM burst）；
     3. **`effTotB` vs `B_tot` 的区别（直线小总写量 L2 吸收折减）**：
        - 仅在 **冷态 + 直线算子 + 同时有读写** 且整片总写量 `chipW <= 16 MiB` 时生效：此时读穿透到慢速 HBM，但极小的写直接被 L2 写缓冲（`3400 GB/s`）吸收，故按带宽比折减写字节 `effTotB = r_B + w_B · wScale`（`chipW <= 4 MiB` 时 `wScale = BW / 3400 ≈ 0.44`；`chipW >= 16 MiB` 回到 `1.0`）；
        - 其他所有场景（纯读、纯写、所有循环、所有热态），`effTotB == B_tot`。
   - **算例**：
     - `16 KB store_dep` 循环 `g=56` 冷态（`B_tot = 32 KB`）：`t_local = 285.5 × 1.352 = 386 ns`，`t_bw = 56 × 32768 / 1506.3 = 1218 ns` → `max(386, 1218) = 1218 ns/轮`（Suite D 实测 **`1227.4 ns/轮`**，带宽受限）；
     - `4 KB carry` 循环 `g=4` 冷态：`t_local ≈ 233 ns`，`t_bw = 4 × 4096 / (1411.5 × 0.42) = 28 ns` → `max(233, 28) = 233 ns/轮`（本地延迟受限）。

#### 4. 冷/热态与 Mask 处理
- 热态走 `5500 GB/s` L2 屋顶线（精确命中 100-case 中 `memory_stream_l4_n2097152` 等 32/33 例！）；冷态走 HBM + L2 写缓冲分界；纯读归约循环在冷态 `g>=48, K>=8, B<=8KB` 时叠加首波爬坡 `+1800 ns`。

#### 5. SIMD vs SIMT 实测数据对比（满核 `g=56` 冷态芯片总有效带宽，Suite D 实测）

| 场景（`g=56`, `cold`） | SIMD 实测每轮 `b`（全片带宽） | SIMT `W=16` 实测每轮 `b`（全片带宽） | 速度对比结论 |
|---|---:|---:|---|
| 16 KB 纯读 (`carry`) | **778.3 ns**（**1,178.9 GB/s**） | 934.4 ns（981.9 GB/s） | **SIMD 满核吞吐高 1.20×** |
| 16 KB 读写混合 (`store_dep`) | **1,227.4 ns**（**1,495.1 GB/s**） | 2,255.3 ns（813.7 GB/s） | **SIMD 满核读写吞吐高 1.84×！** |
| 64 KB 纯读 (`carry`) | **2,592.1 ns**（**1,415.9 GB/s**） | —（约 1,075~1,280 GB/s） | **SIMD 占绝对带宽优势** |
| 64 KB 纯写 (`store_only`) | **2,395.2 ns**（**1,532.2 GB/s**） | —（约 620~1,075 GB/s） | **SIMD 满核纯写吞吐高 1.4× ~ 2.4×** |

---

### 公式 #12：SIMT 多核并发屋顶线与波次调度（L4，`g = 2..448`，全 dtype + 1D/2D-c2）

#### 1. 适用场景与触发条件
- **适用范围**：多核并发运行下的 SIMT HBM / L2 带宽屋顶线与 56 核波次调度（独立于 SIMD 的 ~1.5 TB/s，且带宽天花板随 `I = opBytes/(128·W_eff)` 衰减）。配合超级块 `F > 1` 时，物理任务块数先压缩为 **`g_phys = ceil(g / F)`**，再拆 56 核波次（每波活跃核数 `1 <= ga <= 56`）。
- **C++ 入口**：`oneWaveRoofline()` SIMT 分支（[ContiguousMemoryCostModel.cpp#L787-L863](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L787-L863)）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_d_grid_bw.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/suite_d_grid_bw.py) → `d_grid_kernel`（`mode="simt"`, `W=16/64`）
- 原始实测：[cal_f1_d_grid_bw_20261128_171554.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_f1/runs/raw_jsonl_20261128/cal_f1_d_grid_bw_20261128_171554.jsonl)（28 点，MAPE **6.79%** / MedAPE **4.59%**）

#### 3. 完整展开公式与逐项含义（与 #11 结构完全对称，均为标准 `max` Roofline）

1. **多波次拆解**：先按超级块因子算物理任务块数 $g_{\text{phys}} = \lceil g / F \rceil$，再按 56 核分波：
   $$T_{\text{total}} = \lfloor g_{\text{phys}} / 56 \rfloor \cdot T_{\text{wave}}(56) + \mathbb{I}[g_{\text{phys}} \bmod 56 > 0] \cdot T_{\text{wave}}(g_{\text{phys}} \bmod 56)$$
2. **热态**：与公式 #11 完全一致，直接用 `5500 GB/s` 片上 L2 聚合屋顶线：$T_{\text{wave,hot}} = \max\!\big(t_{\text{local}}(1 + 0.001(g_a - 1)),\; g_a B_{\text{tot}} / 5500\big)$。
3. **冷态片级 HBM 带宽 `BW(I)`**（无跨 die 拓扑台阶；按 `I ∈ {2, 4, 8}` 分段线性插值）：
   - **纯读**：`I=2 → 1100`、`I=4 → 1074.7`、`I=8 → 1020 GB/s`；若单核读 `>= 64 KB` 且低 `I`，最高可达 `1280 GB/s`；
   - **读写混合**：直线固定 `1050 GB/s`；循环按 `I=2 → 1200`、`I=4 → 833.3`、`I=8 → 780 GB/s`（`>=64 KB` 保底 `920 GB/s`）；
   - **纯写**：`I=2 → 1450`、`I=4 → 640`、`I=8 → 620 GB/s`；芯片总写量 `chipW` 在 `2~8 MiB` 区间从 L2 写缓冲 **`2400 GB/s`** 过渡至 HBM；
   - **直线读写小总写量 `effTotB` 折减**：同 #11 机制，门槛为 `chipW ∈ [0, 8 MiB]`；
   - **直线 2D-c2 HBM 突发效率打折**：乘 **`0.58`**（行间跳跃破坏 HBM 突发合并；1D 不做小块额外打折）；
4. **标准 Roofline 直接取大（无分数次幂）**：
   $$T_{\text{wave,cold}} = \max\!\left(t_{\text{local}},\; \frac{g_a \cdot \text{effTotB}}{\text{BW}}\right)$$
   - *算例（16 KB `store_dep` 循环、`W=16`、`g=56` 冷态，`I=8`）*：`BW = 780 GB/s`，`t_local ≈ 986 ns`，`t_bw = 56 × 32768 / 780 = 2352 ns` → `max(986, 2352) = 2352 ns/轮`（Suite D 实测 **`2255.3 ns/轮`**）。

#### 4. 冷/热态与 Mask 处理
- 同 #11；同时配合 `F>1` 超级块映射（见 §2.1），`g_phys = ceil(g / F)` 直接减少满核波次数（冷态 `F>1` 最后再乘残差乘子 `sbLoopMult` / `1 + 0.18·log2(F)`）。

#### 5. SIMD vs SIMT 实测数据对比
- **单波次大块带宽受限（如 `g=56, 64KB` 循环拷贝 `g19`）**：SIMD `83.69 µs` vs SIMT `138.3~143.0 µs`（**SIMD 快 1.65×**）；
- **多波次小块延迟受限（如 `g=224, 4KB` 循环 `sb02/sb04/sb07` 或 `g=448, 1KB` `e16`）**：虽然单核和满核带宽 SIMD 更高，但 SIMD 必须跑完 `4` 波（甚至 `8` 波）满核启动与循环延迟，而 **SIMT 开启 `F=4/8` 后把波次数从 4~8 波压缩成 1 波，实测全面反超 SIMD 1.22× ~ 2.56×！**

---

## 二、补充层：SIMT Superblock（`F > 1`）物理映射律（L5）

#### 1. 物理直觉与适用范围
- **什么是超级块（Superblock Factor `F > 1`）**：仅 **SIMT 模式**支持的“拼单合并”机制（SIMD 模式恒有 `F = 1`）。当单个逻辑 program 很小（如 `W=4, B=4KB`）而 `grid` 很大（如 `g=224`）时，直接 1-to-1 映射到 56 核会导致单核槽位吃不满、却要串行跑 4 波；开启 `F=2/4/8` 后，编译器把相邻 **`F` 个逻辑 program 合并打包到 1 个物理核** 上并发执行，直接把波次数压缩至 `1/F`。
- **C++ 入口**：参数代换 [ContiguousMemoryCostModel.cpp#L1507-L1533](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L1507-L1533)、循环残差 `sbLoopMult()`（[#L865-L894](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L865-L894)）、直线残差（[#L1918-L1924](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L1918-L1924)）。

#### 2. 标定测试与守护验证
- **标定脚本**：[sb01_single_equiv.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_sb/sb01_single_equiv.py)（`sb_load`, `sb_st_comp`, `sb_st_sus`）、[sb02_loop_equiv.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_sb/sb02_loop_equiv.py)（`sb_loop_core`），共 **2,250 条实测**；
- **守护验证**：[guard_sb_f.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_f1/guard_sb_f.py)（`sb01`–`sb07` 共 28 路冷态，MAPE **7.58%**，`<=15%` 达 **92.9%**）+ [guard_ext_p0p1.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_f1/guard_ext_p0p1.py)（`e16` 外推至 `F=8`，误差仅 **`-7.2%`**）。

#### 3. 两步计算流程（参数代换复用 L1–L4 + 冷态残差微调）

1. **第 1 步：3 个物理代换，直接喂回公式 #3~#6、#8、#10、#12（L1–L4 一行不用改）**：
   $$R_{\text{eff}} = W \cdot F,\qquad B_{\text{core}} = F \cdot B_{\text{prog}},\qquad g_{\text{phys}} = \lceil g_{\text{logical}} / F \rceil$$
   - **关键不变量**：每线程搬运量 $I = \dfrac{B_{\text{core}}}{128 \cdot R_{\text{eff}}} = \dfrac{F \cdot B_{\text{prog}}}{128 \cdot (W \cdot F)} = \dfrac{B_{\text{prog}}}{128 \cdot W}$ **完全不变**（每个线程干的活不变，只是单核常驻 warp 扩大 `F` 倍）。
   - **自动捕捉正反两面**：代换后 L1–L4 自动算出 **缩减波次的收益**，也自动算出 **`F` 过大的反噬**——① `R_eff = W·F` 逼近 `32/64` 撞穿 `1024/R_eff` 寄存器墙触发溢栈；② `g_phys <= 56` 已压成 1 波后再增大 `F` 只会闲置物理核；③ 总数据量守恒，顶满 HBM 带宽时无法突破屋顶线。

2. **第 2 步：冷态残差乘子（仅 SIMT、`F > 1` 且冷态时生效；热态恒为 `1.0`）**：
   - *物理原因*：第 1 步把 `F` 个 program 等价为 1 整块大连续访存，但真实硬件上 `F` 个逻辑 program 各自算地址、带边界/同步，冷态穿透到 HBM 时会有轻微的分散请求/尾延迟碎片（热态全在片上 L2，无此残差）。
   - **直线算子（`!isLoop`）**：无跨轮掩盖，碎片直接暴露：
     $$M_{\text{sl}} = 1 + 0.18 \cdot \log_2 F \qquad (\text{即 } F=2 \to 1.18\times,\; F=4 \to 1.36\times,\; F=8 \to 1.54\times)$$
   - **循环算子（`isLoop`，生产态 `AutoBlockify=True`）**：
     - `store_only`（纯写）或 `hasReduction`（归约）直接返回 **`1.0`**；
     - 其余常规读写循环按单个逻辑 program 字节数 `B_prog = B_core / F` 走“4 KB 封顶三角形斜率窗”：
       ```text
       if B_prog <= 4 KB:        slope = 0.12 × (B_prog / 4096)        # 极小块如 1KB → 0.03（F=4 仅 +6%）
       else if B_prog <= 8 KB:   slope = 0.12 × (8192 - B_prog) / 4096 # 4KB→8KB 线性归零
       else (B_prog > 8 KB):     slope = 0.0                           # >8KB 已被 HBM 带宽屋顶线压死
       M_loop = clamp(1.0 + slope × log2(F), 0.85, 1.45)
       ```
     - *(非生产标定态 `productionAutoBlockify=false` 保留基于 `B_core = 4K/16K/32K` 的旧分段斜率 `[-0.075, +0.11, +0.015]`，仅用于对齐早期微基准。)*

#### 4. 两个直观算例（什么时候赚、什么时候反噬）
- **`sb02`（`4 KB` `loop_carry`, `K=16`, `g=224`, `W=4`, 冷态）——`F=4` 完美反超 SIMD**：`F=1→2→4` 把 `g_phys` 从 `224 → 112 → 56`（4 波压成 1 波），`R_eff` 仅 `4 → 8 → 16`（零溢出），乘 `M_loop = 1.24` 后实测 **`20.61 µs`**，反超跑 4 波的 SIMD（`25.07 µs`）。
- **`sb05`（`8 KB` `loop_copy`, `K=16`, `g=224`, `W=16`, 冷态）——`F=4` 撞寄存器墙反噬**：`F=2` 时 `R_eff=32`（32 regs/thread）压成 2 波且 `M_loop=1.0`，收益明显；但 `F=4` 时 `R_eff=64`（仅 16 regs/thread）且 `B_core=32KB`，撞穿公式 #10 寄存器墙严重溢栈，模型自动判断 `F=2` 优于 `F=4`。

---

## 三、Dot 关联连续访存公式（#13 ~ #16）

### 3.0 读公式前先懂 5 个硬件背景与 TTIR 判定机制

1. **Cube vs FMA，以及片上各级缓冲（L1 / L0 / UB / SIMT 共享内存）**：
   - **FMA（Fused Multiply-Add，融合乘加）**：即普通标量/向量指令 `c = a × b + c`。
   - **SIMD 走 AIC（Cube 核）**：有专用 **Cube 矩阵脉动阵列**，一拍可算整块矩阵乘。通路为 `GM(HBM) → L2(128 MB) → L1 → L0A/L0B → Cube 阵列 → L0C → Fixpipe 直写 GM`（或经 **CV 核间交接** 进 AIV 的 UB 做后处理）。达芬奇架构典型容量：L1 ~512 KB（装 A/B 大 tile，常规 `64×64×32` 远撞不到上限）、L0A/L0B 各 ~64 KB、L0C ~128 KB。
   - **SIMT 走 AIV（向量核）**：**没有 Cube 硬件单元**，只能靠线程用普通 FMA 指令循环模拟矩阵乘。AIV 片上缓冲在 SIMD 下为 248 KB UB，在纯 SIMT 模式下划出可用共享内存/本地缓冲 **`usable_ub_bytes = 122,880 B ≈ 120 KB`**（见 [ascend_950pr_simd_simt_v1.json#L1738](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/profiles/simd_simt/ascend_950pr_simd_simt_v1.json#L1738) 与 [compiler.py#L1456](file:///d:/work_wj/contiguous-recalib/third_party/ascend/backend/compiler.py#L1456)），由单核上所有 `F` 个超级块共同瓜分。

2. **SIMT 两大独特硬件特征（以及证据来源说明）**：
   - **特征 ①：左矩阵 `A[M,K]` 读廉价可隐藏，右矩阵 `B[K,N]` 按 `BK` 行开销极大**：
     - *源码/IR 边界说明*：纯 SIMT 路线在 [compiler.py#L1439-L1483](file:///d:/work_wj/contiguous-recalib/third_party/ascend/backend/compiler.py#L1439-L1483) 绕过 `TritonToLinalg`，直接把 TTIR 交给下游 `bishengir-compile`，因此在 `ttadapter` 的 TTIR 层看不到底层共享内存转置指令。但该物理现象由 3 份硬证据共同锁定：① 上游 TritonGPU FMA lowering 源码（[TritonToTritonGPUPass.cpp#L211-L278](file:///d:/work_wj/contiguous-recalib/lib/Conversion/TritonToTritonGPU/TritonToTritonGPUPass.cpp#L211-L278) 插入 `ttg.convert_layout` 将行优先 `#blocked` 转为 `#ttg.dot_op<opIdx=0/1>`，[FMADotUtility.cpp#L137-L162](file:///d:/work_wj/contiguous-recalib/lib/Conversion/TritonGPUToLLVM/DotOpToLLVM/FMADotUtility.cpp#L137-L162) 展开沿 `k=0..BK-1` 的标量 FMA）；② 950PR 官方微基准 profile（[ascend_950pr_simd_simt_v1.json#L1999-L2039](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/profiles/simd_simt/ascend_950pr_simd_simt_v1.json#L1999-L2039)）实测 `rhs=gm`（读 `B`）净增 `+1298 cycles` 正好是 `lhs=gm`（读 `A`）`+658 cycles` 的 **2 倍**，且写出 `fma_to_row_major` 明确记录经共享内存重排与两次 barrier；③ [suite_dot_cal.py#L40-L95](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_dot/suite_dot_cal.py#L40-L95) 的 `hoist_ab / hoist_b / fresh_ab` 配对差分实测证实 `fresh_ab - hoist_b`（读 `B`）严格按 `BK` 行数线性增长（`BN=16/32/64` 每行 `14.2 / 34.3 / 41.0 ns`）。
     - *极简源码与 IR 对照*：
       ```mlir
       // TTIR（CostModel 直接分析的 IR，尚无底层布局/转置指令）
       %a = tt.load %a_ptrs : tensor<16x16x!tt.ptr<f32>>
       %b = tt.load %b_ptrs : tensor<16x16x!tt.ptr<f32>>
       %c = tt.dot %a, %b, %zero, inputPrecision = ieee : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>

       // SIMD（TritonToLinalg, TritonOpConverter.cpp#L2690-L2751）→ Cube 矩阵乘
       %c = linalg.matmul {input_precision = "ieee"} ins(%a, %b) outs(%zero)

       // SIMT/TritonGPU（TritonToTritonGPUPass.cpp#L258-L276）→ 布局转换 + 标量 FMA
       %a_dot = ttg.convert_layout %a : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #ttg.dot_op<{opIdx=0, parent=#blocked}>>
       %b_dot = ttg.convert_layout %b : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #ttg.dot_op<{opIdx=1, parent=#blocked}>>
       %c     = tt.dot %a_dot, %b_dot, %zero
       ```
   - **特征 ②：`F · (b_A + b_B + b_out) > 56 KB`（`f32/int8` 为 `64 KB`）溢出断崖的来历**：单核可用共享内存约 `120 KB`，但编译器须为 `B` 转置、`fma_to_row_major` 输出重排及双缓冲对齐预留约一半临时空间，因此当 `F` 个超级块的活跃工作集 `wsKb = F·(b_A + b_B + b_out)/1024` 超过 `56 KB`（`fp16/bf16`）或 `64 KB`（`f32/int8`）时，中间结果被迫溢写至慢速本地内存/GM，实测耗时瞬间暴涨（见下方算例 `dg12`）。

3. **TTIR 层看不到 `L0C → UB` 指令，模型怎么判断走 D2 直写还是 D3 Epilogue（CV 交接 → UB）？**
   - 靠 [StagePartitioner.cpp#L1557-L1640](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/Analysis/StagePartitioner.cpp#L1557-L1640) 的 `classifyDotStoreSource()` **从 `tt.store` 写出值反向追踪 SSA def-use 链至 `tt.dot`**（自动穿透 `scf.for` 的 `iter_arg/yield`、`tt.reshape`、`tt.trans`）：
     - 中间无任何计算 → 标为 **`Direct`** → 下游走 Fixpipe `L0C → GM`（**公式 #14 D2**）；
     - 中间仅经过 `arith.truncf / extf / tt.fp_to_fp` → 标为 **`CastOnly`** → 走 D2 + 一次性 `castF16Cv`（`+197.3 ns`）；
     - 中间经过任意 tensor 计算指令（`arith.addf / mulf / maximumf / select / math.*` 等）或 dot 后存在 `bias` 加载（`hasBiasLoad=true`，[StageRouteCostModel.cpp#L4314-L4315](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/StageRouteCostModel.cpp#L4314-L4315)）→ Cube 核无法直接计算通用向量操作，下游必然走 `AIC → CV 交接 → AIV UB → MTE3` → 标为 **`Epilogue`（公式 #15 D3）**！

4. **什么是 `f32` 的 `ieee` 与 `tf32 / hf32`？怎么从 IR 区分？**
   - 三者输入/输出内存都是 32 位 `float32`（1 符号 + 8 指数 + 23 尾数）。**`ieee`** 保留全部 23 位尾数（Cube 需多次低精度仿真拼凑，较慢）；**`tf32`（NVIDIA） / `hf32`（昇腾 HiFloat-32）** 保留 8 位指数、把尾数截短到 10 位（19-bit）直接进 Cube 硬算，长 K-loop 快近 2 倍（[TritonOpConverter.cpp#L2701-L2704](file:///d:/work_wj/contiguous-recalib/third_party/ascend/lib/TritonToLinalg/TritonOpConverter.cpp#L2701-L2704) 自动把 `TF32` 映射为 `HF32`）；SIMT AIV 核原生跑 32 位标量 FMA，故 SIMT 下 `ieee` 与 `tf32/hf32` 耗时完全一致（中位比 `1.000`）。
   - CostModel 直接在 [StagePartitioner.cpp#L458-L465](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/Analysis/StagePartitioner.cpp#L458-L465) 调 **`dot.getInputPrecision()`** 从 TTIR 的 `tt.dot` 属性读取，再由 [StageRouteCostModel.cpp#L4219-L4237](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/StageRouteCostModel.cpp#L4219-L4237) 自动切 `F32Tf32` / `F32Ieee` 参数组。

5. **#13 ~ #16 的关系与精确准入边界（`StageRouteCostModel.cpp#L4172-L4375`）**：
   - **不是 4 套独立公式，而是 1 个 Dot 算子的“三笔账单串联 + 多类型扩展”**，统一在 `ContiguousMemoryCostModel::evaluateDotLdstKernel()`（[ContiguousMemoryCostModel.cpp#L1928-L2198](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L1928-L2198)）中计算：
     $$T_{\text{total}} = \underbrace{T_{\text{launch}}}_{\text{① 启动+多核同步}} + \text{波次数} \times \Big(\underbrace{T_{\text{D1}}}_{\text{② 读 A/B + 算 Dot (\#13)}} + \underbrace{T_{\text{D2 或 D3}}}_{\text{③ 直写或后处理 (\#14/\#15)}}\Big)$$
   - | 维度 | 精确适用边界 |
     |---|---|
     | **数据类型（#16 D4）** | `fp16` / `bf16`（共用 55 参）、`f32`（`ieee` SIMD 21 参 + `tf32/hf32` SIMD 21 参 + 共用 `f32` SIMT 34 参 = 76 参）、`int8`（55 参）；`batch==1`，单核 1 个 `tl.dot`，`BM, BN, BK >= 16`（`int64` 不被 Triton `tl.dot` 支持） |
     | **是否支持 Mask？** | **不支持**（`#L4265` 凡任意 load/store 带 `masked` 或含间接/原子/归约/条件分支即退出并回退原有模型） |
     | **适用 `grid`** | 标定覆盖 **`g = 1 .. 448`**（任意 `g >= 1` 按波次外推）；唯一例外：`g=1, K=1, flops<=16384` 纯单核直写保留原 `TinyCubeRoofline` |
     | **冷态 / 热态** | 调用 `inferIsCold(dotWsBytes)` 按 `<= 64 MiB` 判热、`> 64 MiB` 判冷，并内置小工作集 L2 自动吸收斜坡（全片总读 `< 80~100 KB` 时冷态 HBM 惩罚自动衰减至 `0`） |

> **通用几何量**：$\text{flops} = 2 \cdot BM \cdot BN \cdot BK$，$b_A = BM \cdot BK \cdot \text{inElemBytes}$，$b_B = BK \cdot BN \cdot \text{inElemBytes}$，$b_{\text{out}} = BM \cdot BN \cdot \text{outElemBytes}$，$b_{\text{loop}} = n_{\text{loopA}} b_A + n_{\text{loopB}} b_B$，$b_{\text{hoist}} = n_{\text{hoistA}} b_A + n_{\text{hoistB}} b_B$，$\text{totReadMb} = g \cdot (b_{\text{hoist}} + \mathbb{I}[K>1] K b_{\text{loop}} + b_{\text{bias}}) / 2^{20}$。

### 3.1 三个真实算例一步步代入（看懂每一项怎么驱动最终 `µs`）

1. **算例 1（极小直线 `dg01`：`fp16→f32`, `16×16×16, K=1, g=224, W=4`, 热态）——为什么 SIMT `F=4` 赢？**
   - 几何量：`flops = 8192`，`bA = bB = 512 B`，`bOut = 1024 B`，`bHoist = 1024 B`。
   - **SIMD 代入**：`mcFrac=1, waveEff=4` → `T_launch = 811.6 + 3388.0 = 4199.6 ns`（占总耗时 88%！）；`T_mac = 137.9 ns`，`gmToL1(1024) = 148.2 + 1024/118.3 = 156.9 ns` → `T_D1 = 0.1 × max(137.9, 156.9) = 15.7 ns`；`T_D2 = 127.3 + 1024/349.5 = 130.2 ns` → 总计 `4199.6 + 4×(15.7 + 130.2) =` **`4.78 µs`**（NPU 实测 **`4.69 µs`**）。
   - **SIMT `F=4` 代入**：`nPhys = 224/4 = 56 → waves = 1`（4 波压 1 波）→ `T_launch = 716.5 + 917.5 + 163.8×2 = 1961.6 ns`（比 SIMD 省 `2.24 µs`！）；小块 FMA `tFma = (78.3 + 8192×0.004535)×1.970 = 227.4 ns`，`ldA(sl) = 319.8×1.30 = 415.8 ns`，`ldB(sl) = 16×14.24×0.851 = 194.0 ns` → `T_D1 = 837.2 ns`；`T_D2 = (1024/20.95)×1.36 = 66.5 ns`（`wsKb = 8 KB <= 56 KB`，零溢出）→ 总计 `1961.6 + 1×(837.2 + 66.5) =` **`2.87 µs`**（NPU 实测 **`3.05 µs`**）。

2. **算例 2（中大块循环 `dg06`：`fp16→f32`, `32×32×32, K=6, hoist_b, g=224, W=4`, 热态）——为什么 SIMD 瞬间反杀 3×？**
   - 几何量：`flops = 65536`（涨 8 倍），`bA = bB = 2048 B`，`bOut = 4096 B`。
   - **SIMD 代入**：`T_mac = 137.9 + 0.001073×(256 - 90.5) = 138.1 ns`（Cube 按 $\sqrt{\text{flops}}$ 几乎不涨！）；`gmToL1(2048) = 165.5 ns` → 每轮 `max(138.1, 165.5) = 165.5 ns`；`T_D1 = 0.25×165.5 + 6×165.5 = 1034.4 ns`；`T_D2 = 139.0 ns`；`4` 波循环体 `4693.6 ns` 减去多核同步重叠 `0.35×3388` → 总计 `4199.6 + 3507.8 =` **`7.71 µs`**（NPU 实测 **`8.08 µs`**）。
   - **SIMT `F=4` 代入**：`flops > 8192` 掉入大块 FMA 线性斜率 `tFma = (78.3 + 65536×0.023986) × 2.146 = 3541 ns/轮`！加每轮隐藏后 `ldA = 147.4 ns` 与循环外 `tHoistB = 1461 ns` → `T_D1 = 1461 + 6×(3541 + 147.4) = 23592 ns`（光 6 轮 FMA 烧掉 `21.2 µs`）；`T_D2 = 266 ns`（`wsKb = 32 KB <= 56 KB`）→ 总计 `1961.6 + 23592 + 266 =` **`25.82 µs`**（NPU 实测 **`26.29 µs`**）。

3. **算例 3（溢出断崖 `dg12`：`64×64×32, fp16→f32, K=1, g=224, F=4`）**：
   - `bA = 4 KB, bB = 4 KB, bOut = 16 KB` → `wsKb = 4×(4+4+16) = 96 KB`，超出 `56 KB` 门槛 `40 KB`；
   - 满核 `spillRate = 479.45 ns/KB` → **`T_spill = 479.45 × 40 = +19.18 µs`！** 单这一项溢出惩罚就把 `F=4` 推高至 **`36.57 µs`**（实测 `35.39 µs`），反而不如零溢出的 `F=2`（`wsKb = 48 KB`，实测 `24.28 µs`）。

---

### 公式 #13：D1 — `GM → L2 → L1 → L0 → dot` 输入搬运（直线 & K-loop）

#### 1. 适用场景与触发条件
- **场景**：单 `f16 / bf16 / f32(ieee & tf32) / int8` 无 mask 连续 `tl.dot` 的输入加载阶段，涵盖 3 种常见 IR 形态：
  - `fresh_ab`（每轮 K 都从 GM 加载新的 `A` 和 `B` 块，标准 GEMM K-loop）；
  - `hoist_b`（`B` 权重在循环外加载一次，循环内只读 `A`）；
  - `hoist_ab`（`A, B` 都在循环外加载，或 `K=1` 直线单次点乘）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_dot_cal.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_dot/suite_dot_cal.py) → 核函数 `k_d1_hoist_ab`、`k_d1_hoist_b`、`k_d1_fresh_ab`（756 条 NPU Profiler 实测）
- 拟合脚本与产物：[fit_dot_ldst_model.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_dot/fit_dot_ldst_model.py) → [fitted_dot_ldst_v1.json](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_dot/fitted_dot_ldst_v1.json)
- 独立守护：[guard_dot_ldst.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_dot/guard_dot_ldst.py) → `dg01`–`dg07`（热态 **28/28 全部 <10%**）

#### 3. 完整展开公式与逐项含义

**(A) SIMD（AIC Cube + MTE2→L1 流水重叠）**：
- 多核比例 `mcFrac = (g <= 1) ? 0 : min(1, (g-1)/27)`，`coreLoad = (g <= 1) ? 0 : min(1, g/56)`；
- 冷态 HBM 生效斜坡 `coldHbm = cold · clamp((totReadMb - 0.08)/0.80, 0, 1)`（总读量 `<80 KB` 即使标冷态也能被 L2 吸收），`coldEff = cold·(1 - mcFrac) + coldHbm·mcFrac`；
- **启动 + AIC 多核核组同步**：
  $$T_{\text{launch}} = (811.6\text{ 热} / 766.5\text{ 冷}) + \text{mcFrac} \cdot (3388.0 + \text{coldHbm}\cdot 100.8) \quad (\text{ns})$$
  > **关键洞察**：AIC 多核同步一上来就要 **+3.39 µs**！这是小 tile `16×16×16` 下 SIMD 输给 SIMT 的根本原因。
- **单轮 Cube MAC 计算时间**：
  $$T_{\text{mac}} = \big(59.21 + \text{mcFrac}\cdot 78.72\big) + 0.001073 \cdot \max\!\big(0, \sqrt{\text{flops}} - \sqrt{8192}\big)$$
- **单次 `GM→L1` 搬运时间 `gmToL1Cost(nbytes)`**：
  - 延迟 `lat` 在单核（热 `45.4` / 冷 `153.9 ns`）与满核（热 `148.2` / 冷 `309.7 ns`）之间按 `mcFrac` 插值；
  - 等价每波带宽 `bw` 在单核 `190 GB/s` 与满核（热 `118.3 B/ns ≈ 6.6 TB/s L2`，冷 `30.0 B/ns ≈ 1.7 TB/s HBM`）之间按 `coreLoad` 插值；
  - $\text{gmToL1Cost}(B) = \text{lat} + B / \text{bw}$。
- **D1 单波总耗时**（MTE2 搬运与 Cube MAC 并行取大！）：
  - `K > 1`：$T_{\text{D1}} = 0.25 \cdot \text{gmToL1}(b_{\text{hoist}}) + K \cdot \max(T_{\text{mac}}, \text{gmToL1}(b_{\text{loop}}))$；
  - `K = 1`：$T_{\text{D1}} = (1 - 0.90\,\text{mcFrac})\cdot\max(T_{\text{mac}}, \text{gmToL1}(b_{\text{hoist}})) + 116.82\cdot \text{coldEff}\cdot\text{mcFrac}$。

**(B) SIMT（AIV 向量核 FMA + 非对称 A/B 加载）**：
- 物理任务块 `nPhys = ceil(g/F)`，波次 `waves = max(1, ceil(nPhys/56))`，活跃核 `cAct = min(56, nPhys)`，`mcFrac = min(1, cAct/28)`；
- 冷态满核斜坡 `coldMcRamp = sqrt(cAct/56) · clamp((totReadMb - 0.10)/0.70, 0, 1)`，多 warp 隐藏 `wColdHide = 1 / sqrt(max(1, W/4))`；
- **启动耗时**（比 AIC 便宜得多！）：
  $$T_{\text{launch}} = (716.5\text{ 热} / 702.6\text{ 冷}) + 917.5 \cdot \text{mcFrac} + 163.8 \cdot \log_2 F \quad (\text{ns})$$
- **FMA 向量矩阵乘耗时 `tFma`**：
  - `flops <= 8192`（16×16×16）：`78.28 + 0.004535 · flops`；
  - `flops > 8192`：`78.28 + 0.023986 · flops · (1 + 0.1494 · max(0, BN/BM - 1))`（`>=200K flops` 乘 `0.80` 向量化红利）；
  - 超级块缩放 `fFmaScale`：`F=2` 乘 `1 + predBlend·(0.122 + 0.062·tileLog)`，`F>=4` 乘 `(1 + predBlend·(0.970 + 0.088·tileLog)) · max(1, F/4)`，其中 `predBlend = 0.45 + 0.55·min(1, g/F)`、`tileLog = max(0, log2(max(256, BM·BN)/256))`；
  - Warp 并发收益：`wScale = 1 / (1 + 0.1019 · log2(W/4))`。
- **非对称加载 `A`（连续可隐藏）vs `B`（按 K 行跨步加载 + 共享内存转置）**：
  - `ldA`：`((80.89 + bA/3.57)·hide + cold·coldMcRamp·wColdHide·80.0) · (1 + 0.25·log2F) · max(1, F/4)`（大 flops 下 `hide = 0.15~0.35`，几乎全被 FMA 盖住）；
  - `ldB`：`BK · perKrow(BN) · bkUnroll · fSc · coldMult`，其中按 `BN=16/32/64` 每 K 行转置耗时 `perKrow = 14.24 / 34.30 / 41.03 ns`，`bkUnroll = 1 + 0.22·clamp((BK-16)/16, 0, 1)`，冷态 `coldMult` 在满核最高放大至 `3.38×`（直线 `2.70×`）！
- **D1 单波总耗时**：`K > 1` 时 `tHoist + K · (tFma + [ldA] + [ldB])`；`K = 1` 时 `tFma + slAHide·319.8·wColdHide·... + ldB(sl)`。

#### 4. 冷/热态与 Mask 处理
- 冷/热由 `inferIsCold(dotWsBytes)` 统一按 `<= 64 MiB` 判热、`> 64 MiB` 判冷（无环境变量开关），并带小工作集自动 L2 吸收斜坡（`totReadMb < 0.08~0.10 MB` 自动衰减冷态惩罚）。当前 Dot 模型仅认领无 mask 连续点乘（带 mask 边界检查自动回退原有模型）。

#### 5. SIMD vs SIMT 实测数据对比（独立 Dot 守护实测，热态 `g=224`）

| 守护用例 | 形状与循环 | SIMD 实测 | SIMT `F=1 / F=2 / F=4` 实测 | 胜出方与原因 |
|---|---|---:|---:|---|
| `dg01_sl_16x16x16_g224` | `16×16×16, K=1` | 4.691 µs | 4.472 / 3.407 / **3.054 µs** | **SIMT `F=4` 快 1.54×**（免除 AIC `3.39 µs` 多核同步！） |
| `dg02_sl_32x32x32_g224` | `32×32×32, K=1` | **4.720 µs** | 15.987 / 8.887 / 7.109 µs | **SIMD 快 1.51× ~ 3.39×**（Cube 算力瞬间反超） |
| `dg03_sl_64x32x32_g224` | `64×32×32, K=1` | **5.078 µs** | 23.510 / 16.227 / 12.058 µs | **SIMD 快 2.37× ~ 4.63×** |
| `dg05_kloop8_16x16x16_g224` | `16×16×16, K=8` | **7.862 µs** | 19.437 / 11.003 / 8.380 µs | **SIMD 快 1.07× ~ 2.47×**（K-loop 摊薄 AIC 同步费） |
| `dg06_kloop6_32x32x32_hoistb` | `32×32×32, K=6` | **8.083 µs** | 46.167 / 31.913 / 26.288 µs | **SIMD 快 3.25× ~ 5.71×** |

---

### 公式 #14：D2 — `dot → GM` 直写（单写 / 双写 / `f16` 转换 / SIMT 56KB 溢出）

#### 1. 适用场景与触发条件
- **场景**：`tl.dot` 的累加结果直接写回 GM（无向量后处理），包含 3 种形态：`Direct` 单写 `f32`、双写 `st2_f32`（`nStores=2`）、以及纯 `f32→f16` 类型转换写（`isCastF16=true`）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_dot_cal.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_dot/suite_dot_cal.py) → `k_d2_st1_f32`、`k_d2_st2_f32`、`k_d2_st1_f16`（360 条实测）
- 独立守护：[guard_dot_ldst.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_dot/guard_dot_ldst.py) → `dg04`, `dg08`, `dg12`（热态 **12/12 全部 <10%**）

#### 3. 完整展开公式与逐项含义

**(A) SIMD（Fixpipe `L0C → GM`）**：
$$
T_{\text{st,one}} = 127.27 + \frac{b_{\text{out}}}{349.53} \quad (\text{ns})
$$
$$
T_{\text{D2,wave}} = n_{\text{stores}} \cdot T_{\text{st,one}} \cdot (1 + 0.25 \cdot \text{coldEff})
$$
- 若输出需要 `f32 → f16` cast（`isCastF16`），整核额外加一次性 CV 转换开销 `+197.32 ns`。
- 波次折算：`g <= 1` 取 `1.0`，`2 <= g <= 28` 取 `0.55`（半片并发隐藏），`g > 28` 取 `ceil(g/56)`。

**(B) SIMT（AIV `fma_to_row_major → GM` + 56 KB 共享内存/UB 溢出断崖）**：
- 单条写出耗时：
  $$T_{\text{st,one}} = \frac{b_{\text{out}}}{20.95} \cdot (1 + 0.18 \log_2 F) \cdot \max(1, F/4) \cdot (1 + 0.20 \cdot \text{cold} \cdot \text{coldMcRamp})$$
- **多写复用布局转换**：`nStores` 条写仅增 `1 + 0.15·(nStores - 1)`（因为 `fma_to_row_major` 重排只做一次！）；
- **核心发现：56 KB 共享内存/UB 溢出断崖**：
  $$\text{wsKb} = \frac{F \cdot (b_A + b_B + b_{\text{out}})}{1024},\qquad \text{spillExcess} = \max(0,\; \text{wsKb} - 56.0)$$
  $$T_{\text{spill}} = \text{spillRate}(c_{\text{act}}) \cdot \text{spillExcess} \cdot \big(1 + 0.55(n_{\text{stores}} - 1)\big) \cdot (1 + 0.12\cdot\text{cold})$$
  其中 `spillRate` 在单核 `83.43 ns/KB` 与满核 `479.45 ns/KB` 之间随活跃核数 `cAct ∈ [14, 56]` 线性过渡！

#### 4. 冷/热态与 Mask 处理
- SIMD Fixpipe 冷态写惩罚 `+25%`，SIMT 冷态写惩罚 `+20%`、溢出冷态 `+12%`。无 mask。

#### 5. SIMD vs SIMT 实测数据对比（独立 Dot 守护实测，热态 `g=224`）

| 守护用例 | 关键物理现象 | SIMD 实测 | SIMT `F=1 / F=2 / F=4` 实测 | 对比结论 |
|---|---|---:|---:|---|
| `dg08_d2_dual_store_32x32x32` | 双写 `st2_f32` | **5.216 µs** | 13.972 / 9.233 / 7.476 µs | **SIMD Fixpipe 快 1.43× ~ 2.68×** |
| `dg04_sl_64x64x32_f16out` | `f16` 写，SIMT `F=4` 工作集 **64 KB**（仅溢 8 KB） | **4.759 µs** | 30.013 / 21.494 / 20.678 µs | **SIMD 快 4.35× ~ 6.31×**；SIMT `F=4` 仍略快于 `F=2` |
| **`dg12_sl_64x64x32_f32out`** | **`f32` 写，SIMT `F=4` 工作集 96 KB（溢 40 KB！）** | **4.993 µs** | 32.824 / **24.281** / **35.392 µs** | **SIMD 快 4.86× ~ 7.09×**；SIMT `F=4` 因 56KB 溢出反比 `F=2` **暴涨 +45.8%**，模型精准命中（预测 36.57 µs，误差 `+3.34%`）！ |

---

### 公式 #15：D3 — `dot → UB → vector → GM` Epilogue 后处理

#### 1. 适用场景与触发条件
- **场景**：`tl.dot` 的结果不直接写 GM，而是先做向量后处理（如 `alpha * acc + beta`、`tl.maximum(acc, 0)` ReLU、或加 1D `bias` 向量 + ReLU）再写回 GM（`isEpilogue = true`，可选 `hasBiasLoad = true`）。

#### 2. 标定测试脚本与核函数路径
- 标定脚本：[suite_dot_cal.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_dot/suite_dot_cal.py) → `k_d3_epi_muladd`、`k_d3_epi_relu`、`k_d3_epi_bias_relu`、`k_d3_kloop_epi_bias`（416 条实测）
- 独立守护：[guard_dot_ldst.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_dot/guard_dot_ldst.py) → `dg09`, `dg10`, `dg11`（热态 **11/12 <10%**，唯一 1 例仅差 39 ns）

#### 3. 完整展开公式与逐项含义

**(A) SIMD（Cube AIC → CV 交接 → AIV UB 向量计算 → MTE3 写出）**：
$$
T_{\text{D3,wave}} = \left(T_{\text{st,one}} + \min\!\left(1, \frac{b_{\text{out}}}{4096}\right)\cdot 118.76 + \frac{b_{\text{out}}}{500.0}\right) \cdot (1 + 0.15\cdot\text{coldEff}) + T_{\text{bias}}
$$
- 若含 1D `bias` 读取（`hasBiasLoad`）：
  $$T_{\text{bias}} = \frac{b_{\text{bias}}}{\text{bw}_{\text{bias}}} \cdot \big(1 + \text{coldEff}\cdot(0.6775 - 1)\big)$$
  其中 `bw_bias` 在单核为 `160 GB/s`，满核热态 `95 GB/s`，满核冷态 `26 GB/s`。

**(B) SIMT（纯 AIV 寄存器融合，零 CV 交接！）**：
- **直线 epilogue 红利**：结果本来就在 AIV 寄存器里，融合向量操作不仅**零 CV 交接**，还能省去一次临时布局重排（`epi_hot_credit = 104.75 ns`）：
  $$T_{\text{D3,wave}} = \max\!\Big(0,\; T_{\text{D2,wave}} - \mathbb{I}[K \le 1] \cdot 104.75 \cdot (1 + 0.3\cdot\text{tileLog}) \cdot (1 + 0.65\log_2 F)\Big) + T_{\text{bias}}$$
- **溢出减免**：epilogue 逐行融合消费，使 `T_spill` 缩减为 `0.25×`（无 bias）或 `0.50×`（有 bias）；
- **`bias` 读取**：$T_{\text{bias}} = \dfrac{b_{\text{bias}}}{\text{bw}_{\text{bi}}} \cdot (1 + 0.05\log_2 F)$（热 `11.25`，冷满核 `18.49 B/ns`）；
- **大 tile（`BM·BN >= 1024`）K-loop + epilogue 寄存器档位修正**：在 K-loop 每轮 `tIter` 上乘 `1.127`（`F=2`，8-warp 寄存器压力跳变）或 `0.940`（`F=1/4`）；直线 epilogue 下 `ldB` 冷态放大打折 `0.543`。

#### 4. 冷/热态与 Mask 处理
- 冷/热态分别按 `coldEff` / `coldMcRamp` 平滑缩放；无 mask。

#### 5. SIMD vs SIMT 实测数据对比（独立 Dot 守护实测，热态 `g=224`）

| 守护用例 | 场景 | SIMD 实测 | SIMT `F=1 / F=2 / F=4` 实测 | 胜出方与原因 |
|---|---|---:|---:|---|
| **`dg11_d3_epi_bias_16x16x16`** | `16×16×16` bias+ReLU | 4.796 µs | 4.252 / 3.258 / **2.600 µs** | **SIMT `F=4` 快 SIMD 1.84×！**（既免 AIC 多核启动又免 CV 交接！） |
| `dg09_d3_epi_relu_32x32x32` | `32×32×32` ReLU | **4.968 µs** | 13.763 / 9.016 / 6.939 µs | **SIMD 快 1.40× ~ 2.77×** |
| `dg10_d3_kloop4_bias_relu` | `32×32×32, K=4` bias+ReLU | **7.588 µs** | 50.701 / 34.050 / 20.618 µs | **SIMD 快 2.72× ~ 6.68×** |

---

### 公式 #16：D4 — Dot 多数据类型扩展（`bf16` / `f32 (ieee & tf32)` / `int8`、`grid = 1..448`、`W = 4..16`）

#### 1. 适用场景与触发条件
- **适用范围**：将公式 #13–#15 的统一物理结构扩展至 Triton-Ascend 全部合法连续 `tl.dot` 输入数据类型（`fp16`、`bf16`、`f32` 含 `ieee`/`tf32(hf32)`、`int8`），以及任意 `grid`（`1..448`）与 `W`（`4..16`）；`int64` 不被 Triton `tl.dot` 规范支持。
- **C++ 准入**：[StageRouteCostModel.cpp#L4205-L4235](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/StageRouteCostModel.cpp#L4205-L4235) 根据 `shapeKey` 中的 `lhsTy / rhsTy / inputPrecision` 自动选择对应参数组（`F16 / F32Ieee / F32Tf32 / Int8`）及 `inElemBytes ∈ {2, 4, 1}`。

#### 2. 标定测试脚本与核函数路径
- `bf16` / `grid` / `W`：[suite_dot_cal.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_dot/suite_dot_cal.py)（D4，266 条实测）；守护 [guard_dot_ldst.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_dot/guard_dot_ldst.py)（`dg07`）。
- `f32`（`ieee` & `tf32`）& `int8`：[suite_dot_cal_f32_i8.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_dot/suite_dot_cal_f32_i8.py)（2,248 条 NPU Profiler 实测，存档于 [cal_dot_f32_i8_v1.jsonl](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_dot/runs/cal_dot_f32_i8_v1.jsonl)）；拟合脚本 [fit_dot_f32_i8_model.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_dot/fit_dot_f32_i8_model.py) → [fitted_dot_f32_i8_v3.json](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/calibration_dot/fitted_dot_f32_i8_v3.json)；独立 16 算子 64 路守护 [guard_dot_f32_i8.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_dot/guard_dot_f32_i8.py)。

#### 3. 各数据类型物理规律与关键差异
1. **`bf16` vs `fp16`**（0 额外参数）：SIMD 与 SIMT 实测耗时比稳定在 `0.99 ~ 1.02`，完全共用 #13–#15 同一套 55 参数（`bf16` 热态 SIMD **2.59%**、SIMT **4.51%**）。
2. **`f32`（`ieee` vs `tf32/hf32`，`inElemBytes = 4`）**：
   - **SIMT 侧完全一致（共用一套 34 参 `f32_simt`）**：548 对实测 `f32_tf32 / f32_ieee` 中位比值 **`1.000`**（AIV 核原生执行 fp32 FMA，不受 `inputPrecision` 影响）；
   - **SIMD Cube 侧显著分化**：`f32_ieee` 的 Cube 仿真乘加斜率 `mac_sqrt_flop = 0.791` 远高于 `f32_tf32`（`hf32`）的 `0.168`（长 K-loop 下 `tf32` 快至 **`~1.9×`**），故 SIMD 区分 `f32_ieee_simd`（MAPE **6.61%**）与 `f32_tf32_simd`（MAPE **6.80%**）；
   - **SIMT 小块与溢出门槛**：`BM <= 16 && BK <= 16`（含 `16×16×16` 与 `16×32×16`）走小块 FMA 分支；共享内存/UB 溢出门槛为物理 **`64 KB`**（`64×64×32 f32` 在 `F=2` 恰好 `64 KB` 零溢出 `24.32 µs`，`F=4` 达 `128 KB` 暴涨至 `64.13 µs`，而纯 `epi_relu` 零溢出仅 `24.55 µs`）。
3. **`int8`（`i8 × i8 → i32` 及反量化 `f32` epilogue，`inElemBytes = 1`）**：
   - **SIMD Cube 侧**：`mac_sqrt_flop = 0.0209`（接近 `fp16` 峰值 Cube 吞吐），`i8_simd` 拟合 MAPE **8.01%**（热态 **5.85%**）；
   - **SIMT 侧**：同样遵循 `BM <= 16 && BK <= 16` 与 **`64 KB`** 溢出门槛（`64×64×32 i8 F=4` 工作集 `80 KB` 触发溢出至 `57.16 µs`，而 `epi_relu` 仅 `22.45 µs`），`i8_simt` 拟合 MAPE **7.76%**（热态 **6.45%**）。
4. **Warp 数 `W` 与 `grid` 缩放**：SIMT FMA 耗时除以 `1 + fmaWGain · max(0, log2(W / 4))`，冷态隐藏乘 `1 / sqrt(max(1, W / 4))`；SIMD 按 `waveEff`、SIMT 按 `ceil(ceil(g/F)/56)` 跨波累加。

#### 4. 端到端 C++ 守护实测对比（`bf16` / `f32` / `int8`）
- **`bf16`（`dg07_kloop8_bf16_32x32x32_g112`）**：SIMD **`6.414 µs`**（`-3.23%`）vs SIMT `F=1/2/4` `55.44 / 29.54 / 41.34 µs`（SIMD 快 **4.6× ~ 8.6×**）；
- **`f32`（8 算子 31 合法路，[guard_dot_f32_i8.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_dot/guard_dot_f32_i8.py)）**：
  - 热态从基线 **0/31（0.0%），MAPE 44.2%** 提升至 **30/31（96.8%）`<10%`，MAPE 3.42%，MedAPE 2.99%**；冷态 **28/31（90.3%）`<10%`，MAPE 4.88%**；
  - 选路拐点：`16×16×16` 直线下 **SIMT `F=4`（2.77 µs）快 SIMD（4.75 µs）1.71×**；`>=32×32×32` 或 K-loop 下 **SIMD 快 1.4× ~ 5.8×**；
- **`int8`（8 算子 32 路，[guard_dot_f32_i8.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/guard_dot/guard_dot_f32_i8.py)）**：
  - 热态从基线 **2/32（6.2%），MAPE 47.4%** 提升至 **24/32（75.0%）`<10%`，MAPE 5.68%，MedAPE 4.06%**；冷态 **MAPE 9.50%**；
  - 选路拐点：`16×16×32` 直线下 **SIMT `F=4`（3.71 µs）快 SIMD（4.45 µs）1.20×**；`>=32×32×32` 或 K-loop 下 **SIMD 快 1.4× ~ 10.5×**；
- **16 算子选路 Regret**：热态与冷态均达到 **0.00%（16/16 全部精确命中实测最优路线）**！

---

## 四、全局选路总结：什么时候 SIMD 快，什么时候 SIMT 快？

| 访存场景 | 更快路线 | 典型倍率与核心硬件原因 |
|---|---|---|
| 纯向量单条 / 常规多流 Load & Store（`g=1` 或单波次） | **SIMD** | 单核 MTE2/MTE3 延迟低 1.4~2.5×，大块边际带宽 161~244 GB/s |
| 纯向量满核大块（`>=16KB`, `g=56`）带宽受限 | **SIMD** | 满核 HBM 带宽 1.4~1.5 TB/s vs SIMT 0.85~1.28 TB/s（快 **1.2~1.8×**） |
| 2D 运行时行步长（`c2`）或 `bf16`/`int64` 纯向量访存 | **SIMD** | SIMD 几乎零额外惩罚；SIMT 乘 `1.4~2.0×` 且 2D HBM 效率仅 `0.58×` |
| **纯向量多波次小块循环（`g>=112, B<=4KB`）** | **SIMT (`F=2/4/8`)** | 超级块将波次数从 4~8 波压到 1 波，**反超 SIMD 1.22× ~ 2.56×** |
| **低并发/小 `grid`（未触及 HBM 写带宽上限）的 4KB 纯写循环 / 同基址多写 / 半有效动态 Mask 带 `other` 纯读循环** | **SIMT** | SIMT 无同指针 MTE3 串行、无 `linalg.fill` 打断双缓冲、小块写持续发射 `T_sus` 极快（反超 **1.1~3.4×**；注：全 true 动态 Mask 及满核高总写量纯写循环仍为 SIMD 更快） |
| **Dot 极小块直线（`16×16×16, K=1`，含 bias+ReLU epilogue）** | **SIMT (`F=4`)** | 免除 AIC `3.39 µs` 多核同步与 CV 交接，**反超 SIMD 1.54× ~ 1.84×** |
| **Dot 中大块（`>=32×32×32`）或任何 K-loop（`K>=4`）** | **SIMD (Cube)** | Cube 算力 + MTE2 流水重叠 + Fixpipe 写出压倒性占优，**快 SIMT 1.5× ~ 15×** |
