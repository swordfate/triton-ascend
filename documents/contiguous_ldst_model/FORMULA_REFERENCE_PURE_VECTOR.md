# Ascend 950PR 纯向量连续访存完整公式参考手册

> 本文档是 [PR_DESCRIPTION_PURE_VECTOR.md](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/PR_DESCRIPTION_PURE_VECTOR.md) 第 2.2 节的完整展开版，与 C++ 实现 [ContiguousMemoryCostModel.cpp](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp) 及参数文件 [ascend_950pr_v1.json](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/profiles/contiguous_memory/ascend_950pr_v1.json) 保持 **100% 逐项一致**。
>
> **目标**：把 12 条纯向量连续访存标定公式（#1–#12，外加 L5 `F>1` 超级块映射律）逐条讲清楚——每条公式**覆盖什么场景、用哪个脚本/核函数测出来的、完整公式每一项是什么意思、冷/热态与各类 Mask 怎么处理、以及该场景下实测数据证明 SIMD 和 SIMT 到底谁更快**。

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
| **L5 (Layer 5)** | SIMT 超级块 `F>1` 物理映射层 | 把 `F` 个逻辑 program 合并到 1 个物理核上跑：`R_eff = W·F`，`bytes_core = F·B`，`grid_phys = ceil(grid/F)`，直接复用 L1–L4 | 第二章 |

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
T_{\text{simd\\_ld}}(B) = T_{\text{base}}(B) + \mathbb{I}[\text{hasOther} \land \text{mask} \in \{\text{StatPart}, \text{DynPart}\}] \cdot T_{\text{fill}}(B_{\text{blk}})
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
T_{\text{simd\\_st}}(B) = \begin{cases}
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
T_{\text{simt\\_ld\\_none}}(W, I) = \max\!\Big(50,\; c_0 + c_1 \log_2 W_c + c_2 \log_2 I_c + c_3 \cdot W_c \min(I_c, 2) + c_4 \cdot W_c \max(0, I_c - 2) + c_5 \cdot \text{spillN}\Big)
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

**附加正交乘子（直接乘在 $T_{\text{simt\\_ld}}$ 上）**：
1. **数据类型乘子（`dtype_param`）**：
   - 经 950PR 自然态实测核对，纯连续无类型转换访存下 `fp32 / fp16 / bf16 / int8 / int64` 在同字节数搬运上完全由字节量主导（`~1.00±0.02×`），因此默认参数表中 5 种 dtype 乘子统一为 **`1.0`**（保留 `dtype_param` 接口便于后续扩展非对齐/转换场景）。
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
T_{\text{simt\\_ld\\_dyn}}(W, I) = T_{\text{simt\\_ld\\_none}}(W, I) + \max\!\Big(0,\; d_0 \cdot \text{lowWI8} + d_1 \cdot \mathbb{I}[W_c \ge 32 \land I_c \ge 2] + d_2 \cdot \text{spillD} + d_3 \cdot 0.01\,\text{spillD}^2\Big)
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
   T_{\text{ld}} = T_{\text{simd\\_ld}}\!\left(\sum_{i=1}^{N_L} B_i\right) + (N_L - 1) \cdot 30.5 + \sum_{\text{需 fill 的读}} T_{\text{fill}}(B_{\text{blk},i})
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
     T_{\text{st,same}} = 0.965 \cdot \sum_{j \in \text{same\\_group}} T_{\text{simd\\_st}}(B_j)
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
- 见 #9 表格及第二章 超级块对比：单核大块 SIMD 快，但 **4KB 纯写循环、半有效动态 mask 循环、以及所有多波次小块循环开启 `F=2/4/8` 后 SIMT 全面胜出**。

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
     $$T_{\text{wave,hot}} = \max\!\left(t_{\text{local}} \cdot \big(1 + 0.001(g_a - 1)\big),\; \frac{g_a \cdot B_{\text{tot}}}{\text{BW}_{\text{L2}}(B_{\text{op}})}\right)$$
     - **左边 `t_local · (1 + 0.001(g_a - 1))`**：单核热态本地耗时叠加极轻微的片上多核 L2 仲裁/尾核尾巴（56 核时仅 `+5.5%`）；
     - **右边 `g_a · B_tot / BW_L2`**：SIMD 片上 56 核 L2 聚合带宽上限为 **`8000 GB/s`**（大块 `>=8 KB` 硬件实测 `~7.8–8.0 TB/s`），小块 `<=4 KB` 突发效率折减至 **`5500 GB/s`**（`4KB→8KB` 按 `0.6875→1.0` 线性过渡，镜像冷态 `bw_eff_4k` 机制）；SIMT 片上 L2 聚合屋顶线为 **`5500 GB/s`**。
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
- 同 #11；同时配合 `F>1` 超级块映射（见第二章），`g_phys = ceil(g / F)` 直接减少满核波次数（冷态 `F>1` 最后再乘残差乘子 `sbLoopMult` / `1 + 0.18·log2(F)`）。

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

## 二·附、补充层：SIMT 非对齐向量化退化公式（#13，Mode 1 & Mode 2）

#### 1. 适用场景与触发条件
- **物理机制**：Ascend 950PR 的 SIMD（`copy_gm_to_ubuf_align_v2`）对非 32B 对齐 GM 几乎免疫（`<5%`），但 **SIMT 路径严格依赖 TTIR 静态可证的 `tt.divisibility`**（指针以字节计、整数以元素计）。一旦整核 mask 上界 `N % 16 != 0`（如 `offs < N` 仅最后 1 个 block 有尾块）或张量基址切片（如 `Y[1:]`）破坏 16B 对齐，编译器将把 **100% 整核**退化为 `1B/2B/4B` 标量 `SIMT_LDG/STG`，导致 `int8/fp16` 暴涨 **2.8×–17.9×**。
- **C++ 入口**：
  - 静态对齐粒度推导：`inferSimtAlignmentBytes()`（[StagePartitioner.cpp#L1832-L2465](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/Analysis/StagePartitioner.cpp#L1832-L2465)）
  - 退化惩罚计算：`simtOpAlignPenaltyNs()`（[ContiguousMemoryCostModel.cpp#L524-L600](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L524-L600)）与 `evaluateStageOps()` 并行屋顶线融合（[#L1510-L1516](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L1510-L1516)、[#L1634-L1647](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L1634-L1647)、[#L1879-L1885](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L1879-L1885)）
  - 参数表：[ascend_950pr_v1.json](file:///d:/work_wj/contiguous-recalib/third_party/ascend/costmodel/profiles/contiguous_memory/ascend_950pr_v1.json) `"simt.align_param"`
- **标定与守护**：331 点专项标定（[cal_simt_align.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/alignment_investigation/scripts/cal_simt_align.py)）+ 10 用例 40 路自然态守护（[guard_simt_align_4route.py](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/alignment_investigation/scripts/guard_simt_align_4route.py)），**`40/40 < 10%`**、**MAPE `4.81%`**、**选路 Regret `0.00%`**；完整调研与实测表见 [ALIGNMENT_INVESTIGATION_REPORT.md](file:///d:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/alignment_investigation/ALIGNMENT_INVESTIGATION_REPORT.md)。

#### 2. 完整公式与参数表

对每条 SIMT 连续访存操作 `op`，记 `ptrVb = clamp(simtPtrVecBytes, 1, 16)`、`maskVb = clamp(simtMaskVecBytes, 1, 16)`，有效向量化宽度 $v_{\text{eff}} = \min(\text{ptrVb},\; \text{maskVb})$，每线程整块字节数 $\text{bpt} = \dfrac{B_{\text{block}}}{32 \cdot W_{\text{base}}}$，单 program 活跃 warp 标量指令数 $\text{warpInsts} = \dfrac{B_{\text{active}}}{32 \cdot v_{\text{eff}}}$：

- **免罚条件（零扰动保证）**：若 $v_{\text{eff}} \ge 8$（8B/16B 宽访存已满足）或 $\text{bpt} \le v_{\text{eff}}$（每线程原本数据量已不超过 $v_{\text{eff}}$），则退化量严格为 **`0.0`**。
- **Mode 1（Mask 驱动非对齐：`maskVb < ptrVb`）**：
  $$\Delta T_{\text{align}} = \text{warpInsts} \cdot \text{clamp}(\text{bpt},\; 4,\; 16) \cdot c_{\text{mode1}}(v_{\text{eff}})$$
  - *物理含义*：`TritonGPUCoalesce` 先按对齐指针保留每线程连续 `bpt` 字节的线程布局，随后 `ConvertTritonAscendGPUToLLVM` 被 `getMaskAlignment(mask)` 砍到 `vec = 1`，导致同一 warp 相邻线程地址跨步 `bpt` 字节（破坏 warp 合并），产生随 `clamp(bpt, 4, 16)` 放大的非合并扇出开销；
  - `store`：`mask_store_c = [0.985, 1.084, 0.086]`（对应 `1B / 2B / 4B`）；当 `1B` 且为动态 mask 时取 `mask_store_1b_dyn_c = 1.15`；
  - `load`：`mask_load_c = [0.185, 0.063, 0.062]`（对应 `1B / 2B / 4B`）。
- **Mode 2（指针驱动非对齐：`ptrVb <= maskVb`，如切片 `Y[1:]` 或运行期非 16 对齐行步长）**：
  $$\Delta T_{\text{align}} = \text{warpInsts} \cdot c_{\text{mode2}}(v_{\text{eff}})$$
  - *物理含义*：`TritonGPUCoalesce` 直接按指针 `divisibility` 将 `sizePerThread` 缩成 `1`，同一 warp 相邻线程仍保持连续合并访问（故无 `bpt` 扇出因子）；
  - `store`：`ptr_store_c = [5.15, 5.95, 0.00]`（对应 `1B / 2B / 4B`）；
  - `load`：`ptr_load_c = [2.40, 1.40, 0.00]`（对应 `1B / 2B / 4B`）；当 `1B` 且 `bpt >= 16` 时系数跃升至 `ptr_load_1b_spill_c = 11.50`（刻画单线程拆出 $\ge 16$ 条 1B 标量 load 引发的寄存器压力）。
- **2D-c2 互斥保护**：当 $v_{\text{eff}} < 8$ 时关闭普通 `isStride2D` 乘子，避免与标量化退化双计。
- **超级块与冷态 Roofline 融合**：
  - 物理核聚合退化量 $\text{alignCoreNs} = F \cdot \sum_{\text{op}} \Delta T_{\text{align}}(\text{op})$（`loop_sb_log2f_slope = 0.0`，无额外 `F` 乘子）；
  - **必须在 `oneWaveRoofline(...)` 之前合入单核本地耗时**（循环：`b1Eff = b1·M_loop + alignCoreNs`；直线：`t1Eff = t1·M_sl + alignCoreNs`），使标量发射延迟在冷态下与 HBM 带宽屋顶线自然并行重叠。

---

## 三、全局选路总结：什么时候 SIMD 快，什么时候 SIMT 快？

| 访存场景 | 更快路线 | 典型倍率与核心硬件原因 |
|---|---|---|
| 纯向量单条 / 常规多流 Load & Store（`g=1` 或单波次 `g<=56`） | **SIMD** | 单核 MTE2/MTE3 延迟低 1.4~2.5×，大块边际带宽 161~244 GB/s；SIMT 单波开 `F>1` 反而空置物理核 |
| 纯向量满核大块 Load（`>=16KB`）或 读写混合（Copy）带宽受限 | **SIMD** | 冷态满核 HBM 带宽：SIMD 纯读 `1.42~1.54 TB/s` / 读写 `1.50~1.52 TB/s` vs SIMT 纯读 `~1.00~1.08 TB/s` / 读写 `~0.81~0.85 TB/s`（SIMD 快 **1.3~1.8×**） |
| 纯向量满核大块纯写（`fp32 >=32KB`、`fp16/int8 >=16KB`，或常规 `W=4` 下 `>=4KB`） | **SIMD** | SIMT 单线程发射 `>=2` 条 `STG` 落入 `~630~665 GB/s` 半速档，SIMD 达 `1.53~1.57 TB/s`（快 **2.3~2.8×**） |
| **满核中块 `fp32` 纯写（`B <= 16KB`）且调大 `W` 使 `st_cnt == 1`**（如 `8K W=32`、`16K W=64`） | **SIMT 追平 SIMD** | 每线程恰好 1 条 `STG.b64`（`bpt <= 8 B`），真写穿 HBM 达 **`1.48~1.53 TB/s`**，追平 SIMD（`8KB` 甚至反超） |
| 2D 运行时行步长（`c2`）或非 16B 对齐（`int8/fp16` `tt.divisibility` 失效） | **SIMD** | SIMD 几乎免疫；SIMT 2D-c2 乘 `1.4~2.0×`（HBM 效率 `0.58×`），非对齐标量化劣化 **2.8~17.9×** |
| **多波次（`g >= 112`）小中块纯读（`<=8KB`）与小块纯写（`<=2KB`）** | **SIMT (`F=2/4/8/16`)** | 超级块将波次数压缩至 `1/F` 并以高常驻 warp 掩盖读延迟（Load 分界 `8 KB`、Store 分界 `2 KB`），**反超 SIMD 1.3× ~ 10×** |
| **低并发/小 `grid`（未触及 HBM 写上限）的 4KB 纯写循环 / 同基址多写 / 半有效动态 Mask 带 `other` 纯读循环** | **SIMT** | SIMT 无同指针 MTE3 串行、无 `linalg.fill` 打断双缓冲、小块写持续发射 `T_sus` 极快（反超 **1.1~3.4×**） |

---

### 3.1 冷态真 HBM（56 核满载、`> 128 MiB L2`）带宽全貌与 SIMT 追平条件

平时简说的“SIMD `~1.5 TB/s` vs SIMT `~1.0 TB/s`（读）/ `~0.85 TB/s`（读写）”与“SIMT 纯写高速档可追平 SIMD `1.5 TB/s`”**完全不矛盾**，二者对应不同的访问模式与 `STG` 指令条数：

| 访问模式（冷态真 HBM，56 核满载） | SIMD 满核真 HBM 实测 | SIMT 满核真 HBM 实测 | SIMT 能否追平 SIMD？ |
|---|---:|---:|---|
| **纯读（`Load`）** | `1.42 ~ 1.54 TB/s` | **`1.00 ~ 1.08 TB/s`**（大 Grid `W4 F4 @ 32 KB` 实测 `1.05 TB/s`） | **不能**（始终差 ~1.3~1.5×） |
| **读写混合（`Load + Store`）** | `1.50 ~ 1.52 TB/s` | **`0.81 ~ 0.85 TB/s`**（低 `I=2` 最高 `~1.2 TB/s`） | **不能**（始终差 1.3~1.8×） |
| **纯写（`Store only`）** | `1.53 ~ 1.57 TB/s` | • **`st_cnt == 1`（`fp32, bpt <= 8 B`）：`1.48 ~ 1.53 TB/s`**<br>• **`st_cnt >= 2`（`fp32 bpt >= 16 B` 或 `fp16/int8 bpt >= 8 B`）：`0.55 ~ 0.66 TB/s`** | **仅限纯写且 `st_cnt == 1` 时追平！** 其余全落后 2.3~2.8× |

**“总数据量大（`> 260 MB` 写穿 HBM）”与“单块 `B` 大”的精确区分**：
- SIMT 纯写进入高速档的物理条件是**编译后单线程仅发 1 条全局写指令（`st_cnt == 1`）**：
  $$\text{bpt} = \frac{B}{32 \cdot W}, \qquad \text{st\_cnt} = \left\lceil \frac{\text{bpt}}{w_{\max}(\text{dtype})} \right\rceil$$
  其中当前 BiShengIR SIMT 后端的最大打包写宽度为 **`fp32`: $w_{\max} = 8\text{ B}$ (`STG.b64`)**、**`fp16 / int8`: $w_{\max} = 4\text{ B}$ (`STG.b32`)**。
- 因硬件 `num_warps` 上限为 **`W_max = 64`**（2,048 线程/核），高速档存在物理单块上限 $B_{\max}^{\text{fast}} = 2048 \times w_{\max}(\text{dtype})$：**`fp32` 为 `16 KB`，`fp16 / int8` 为 `8 KB`**。
- **调大 `superblock_factor (F)` 无法替代调大 `W`**：因为 $bpt = \frac{F \cdot B}{32 \cdot (W \cdot F)} = \frac{B}{32 \cdot W}$ 会把 `F` 约掉，不改变 `st_cnt`（例：`8 KB @ 293.6 MB` 同为 32 warps/核，`W=4, F=8` 仅 `652 GB/s`，`W=32, F=1` 达 `1,516 GB/s`）。

| 单块大小 `B`（总写均 `> 260 MB` 真 HBM） | 常规默认 **`W = 4`**（任意 `F = 1..16`） | 放开调大 **`W` 到 `64`**（`fp32` 纯写） | 放开调大 **`W` 到 `64`**（`fp16 / int8` 纯写） |
|---|---|---|---|
| **小块 `<= 2 KB`** | **SIMT 赢** | **SIMT 赢**（`1 KB W=4` 达 `1.23 TB/s`） | **SIMT 赢** |
| **中块 `4 KB ~ 16 KB`** | **SIMD 赢**（`W=4` 进不了高速档，锁死 `650 GB/s`） | **SIMT 进高速档追平 SIMD！**<br>（`8K W=32` / `16K W=64` 达 **`1.51~1.53 TB/s`**） | `16 KB` 开满 `W=64` 仍是 `2×STG.b32`（`654 GB/s`）→ **SIMD 赢 2.4×** |
| **大块 `>= 32 KB`** | **SIMD 赢 2.4×** | **SIMD 赢 2.4×**<br>（开满 `W=64` 仍 `2×STG.b64` → **`645 GB/s`** vs SIMD `1.55 TB/s`） | **SIMD 赢 2.4~2.8×** |

---

### 3.2 多波次大 Grid 实测数据与分界线验证（`32 B ~ 64 KB`，官方无插桩 Profiler）

> 完整实验方法、脚本、原始 JSON 数据、`clock64 + debug_barrier` 对照及 C++ 修复方案见专项报告：[simt_store_stg_width_investigation/SIMT_STORE_STG_WIDTH_REPORT.md](simt_store_stg_width_investigation/SIMT_STORE_STG_WIDTH_REPORT.md)。

#### 1. 大 Grid Cold Load（`W = 4`, `grid = 4,480..64,512`, `GB/s` 与每 56 核波摊销 `ns/w56`）

> **实测分界线 = `8 KB`**：`<= 8 KB` 全部由 **SIMT + 大 `F`** 胜出（快 1.3× ~ 9.2×），`>= 16 KB` 全部由 **SIMD** 胜出（最高 `1,539 GB/s` vs SIMT `1,053 GB/s`）；与现网公式预测分界线（直线 `4~8 KB`、循环精确 `8 KB`）高度一致。

| `B` | `grid` (waves) | 总读量 | SIMD `GB/s` (`ns/w56`) | SIMT `W4 F1` | SIMT `W4 F2` | SIMT `W4 F4` | SIMT `W4 F8` | SIMT `W4 F16` | 胜者 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 32 B | 64512 (1152) | 2.1 MB | 4.9 (`363.2`) | 9.6 (`186.1`) | 12.6 (`141.9`) | 16.2 (`110.7`) | 31.2 (`57.5`) | **45.3** (`39.6`) | **SIMT** |
| 64 B | 64512 (1152) | 4.1 MB | 9.8 (`364.9`) | 13.9 (`258.5`) | 16.5 (`217.3`) | 31.5 (`113.6`) | 57.6 (`62.2`) | **81.6** (`43.9`) | **SIMT** |
| 128 B | 64512 (1152) | 8.3 MB | 19.7 (`363.7`) | 17.4 (`411.1`) | 31.6 (`226.9`) | 59.5 (`120.5`) | 92.9 (`77.2`) | **123.3** (`58.1`) | **SIMT** |
| 256 B | 64512 (1152) | 16.5 MB | 38.7 (`370.8`) | 27.0 (`530.9`) | 48.4 (`296.1`) | 75.6 (`189.7`) | 121.2 (`118.3`) | **151.5** (`94.6`) | **SIMT** |
| 512 B | 64512 (1152) | 33.0 MB | 72.9 (`393.2`) | 48.1 (`596.2`) | 82.4 (`348.0`) | 140.6 (`204.0`) | 217.4 (`131.9`) | **281.7** (`101.8`) | **SIMT** |
| 1 KB | 64512 (1152) | 66.1 MB | 120.8 (`474.9`) | 85.3 (`672.2`) | 155.7 (`368.4`) | 254.8 (`225.1`) | 388.5 (`147.6`) | **485.0** (`118.2`) | **SIMT** |
| 2 KB | 64512 (1152) | 132.1 MB | 225.7 (`508.1`) | 158.0 (`725.8`) | 274.3 (`418.1`) | 453.9 (`252.7`) | 609.2 (`188.3`) | **655.4** (`175.0`) | **SIMT** |
| 4 KB | 64512 (1152) | 264.2 MB | 416.6 (`550.6`) | 269.9 (`850.0`) | 485.0 (`473.0`) | 723.9 (`316.9`) | 807.8 (`283.9`) | **819.8** (`279.8`) | **SIMT** |
| 8 KB | 35840 (640) | 293.6 MB | 732.8 (`626.1`) | 437.4 (`1048.8`) | 765.3 (`599.5`) | 880.9 (`520.8`) | **984.6** (`465.9`) | 863.8 (`531.1`) | **SIMT** |
| 16 KB | 17920 (320) | 293.6 MB | **1139.8** (`805.0`) | 493.4 (`1859.6`) | 738.1 (`1243.2`) | 899.1 (`1020.5`) | 907.9 (`1010.6`) | 815.1 (`1125.7`) | **SIMD** |
| 32 KB | 8960 (160) | 293.6 MB | **1379.4** (`1330.3`) | 450.1 (`4076.8`) | 782.4 (`2345.3`) | **1052.5** (`1743.5`) | 858.1 (`2138.5`) | 782.8 (`2344.2`) | **SIMD** |
| 64 KB | 4480 (80) | 293.6 MB | **1538.5** (`2385.4`) | 629.8 (`5827.0`) | 917.6 (`3999.8`) | 919.1 (`3993.3`) | 894.4 (`4103.4`) | 698.5 (`5253.9`) | **SIMD** |

#### 2. 大 Grid Cold Store（固定 `W = 4`, `grid = 4,480..64,512`, `GB/s` 与 `ns/w56`）

> **`W = 4` 下实测分界线 = `2 KB`**（比 Load 低 4 倍，因为 SIMD 写延迟比读低一半，且 SIMT `W=4` 从 `2 KB` 起跨入 `I >= 4` 的 `~650 GB/s` 半速档）；与现网循环模型分界线（`2 KB`）完全一致。

| `B` | `grid` (waves) | 总写量 | 区域 | SIMD `GB/s` (`ns/w56`) | SIMT `W4 F1` | SIMT `W4 F2` | SIMT `W4 F4` | SIMT `W4 F8` | SIMT `W4 F16` | 胜者 (`W=4`) |
|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|
| 32 B | 64512 (1152) | 2.1 MB | L2内 | 1.7* (`min 6.9`) | 31.6 (`56.7`) | 51.2 (`35.0`) | 42.8 (`41.8`) | **92.4** (`19.4`) | 87.5 (`20.5`) | **SIMT** |
| 64 B | 64512 (1152) | 4.1 MB | L2内 | 19.9 (`180.2`) | 63.3 (`56.6`) | 102.8 (`34.9`) | 164.0 (`21.9`) | **185.8** (`19.3`) | 175.3 (`20.4`) | **SIMT** |
| 128 B | 64512 (1152) | 8.3 MB | L2内 | 52.0 (`137.7`) | 97.8 (`73.3`) | 205.4 (`34.9`) | 328.7 (`21.8`) | **371.0** (`19.3`) | 349.0 (`20.5`) | **SIMT** |
| 256 B | 64512 (1152) | 16.5 MB | L2内 | 103.9 (`138.0`) | 194.8 (`73.6`) | 217.5* (`min 347`) | 639.4 (`22.4`) | **726.9** (`19.7`) | 702.9 (`20.4`) | **SIMT** |
| 512 B | 64512 (1152) | 33.0 MB | L2内 | 73.7* (`min 205`) | 173.5* (`min 403`) | 764.4 (`37.5`) | 1186.9 (`24.2`) | **1193.7** (`24.0`) | 1181.3 (`24.3`) | **SIMT** |
| 1 KB | 64512 (1152) | 66.1 MB | L2内 | 282.5 (`203.0`) | 1196.8 (`47.9`) | **1282.6** (`44.7`) | 1222.4 (`46.9`) | 1207.8 (`47.5`) | 1228.6 (`46.7`) | **SIMT** |
| **2 KB** | 64512 (1152) | **132.1 MB** | **真HBM** | 531.1 (`216.0`) | **678.1** (`169.1`) | 674.0 (`170.2`) | 665.8 (`172.3`) | 654.1 (`175.3`) | 669.7 (`171.3`) | **SIMT** |
| **4 KB** | 64512 (1152) | **264.2 MB** | **真HBM** | **1028.2** (`223.1`) | 677.3 (`338.7`) | 676.8 (`338.9`) | 659.7 (`347.7`) | 659.3 (`347.9`) | 659.2 (`348.0`) | **SIMD** |
| **8 KB** | 35840 (640) | **293.6 MB** | **真HBM** | 348.9† (`min 375`) | 659.9 (`695.2`) | 496.5* (`min 667`) | 579.1* (`min 705`) | 652.1 (`703.5`) | 642.9 (`713.6`) | — |
| **16 KB** | 17920 (320) | **293.6 MB** | **真HBM** | **1572.6** (`583.4`) | 663.0 (`1384.0`) | 654.5 (`1401.8`) | 650.5 (`1410.5`) | 652.7 (`1405.7`) | 642.2 (`1428.7`) | **SIMD** |
| **32 KB** | 8960 (160) | **293.6 MB** | **真HBM** | **1550.6** (`1183.4`) | 102.0* (`min 773`) | 654.9 (`2801.9`) | 647.7 (`2833.0`) | 649.3 (`2826.2`) | 656.9 (`2793.4`) | **SIMD** |
| **64 KB** | 4480 (80) | **293.6 MB** | **真HBM** | 946.8* (`min 1208`) | 661.7 (`5546.1`) | 650.8 (`5639.4`) | 647.4 (`5668.8`) | 639.8 (`5735.8`) | 664.4 (`5523.9`) | **SIMD** |

#### 3. SIMT 纯写放开 `W = 4..64` 及 `fp32 / fp16 / int8` 正交实测（全部 `275~294 MB > 2× L2` 真写 HBM）

| `dtype` | `B` | `W` | `bpt` (`I`) | `ept` | `llvm-objdump -d` 真实 `STG` 指令 | 实测 `BW_avg` (`BW_min`) | 档位 |
|---|---:|---:|---:|---:|---|---:|---|
| `fp32` | 1 KB | 4 / 8 | 8 B (`2`) / 4 B (`1`) | 2 / 1 | `1 × STG.b64` / `1 × STG.b32` | **`1,231.8`** / `1,060.0` GB/s | 高速档 |
| `fp32` | 8 KB | 4 / 8 / 16 | 64 / 32 / 16 B (`16/8/4`) | 16 / 8 / 4 | `>= 2 × STG.b64` | `663.1` / `658.8` / `630.0` GB/s | 半速档 |
| **`fp32`** | **8 KB** | **32 / 64** | **8 B (`2`) / 4 B (`1`)** | **2 / 1** | **`1 × STG.b64` / `1 × STG.b32`** | **`1,533.4`** / **`1,482.5`** GB/s | **追平 SIMD！** |
| `fp32` | 16 KB | 8 / 16 / 32 | 64 / 32 / 16 B (`16/8/4`) | 16 / 8 / 4 | `>= 2 × STG.b64` | `658.1` / `639.5` / `628.5` GB/s | 半速档 |
| **`fp32`** | **16 KB** | **64** | **8 B (`2`)** | **2** | **`1 × STG.b64`** | **`1,513.3`** (`1,533.4`) GB/s | **追平 SIMD！** |
| `fp32` | 32 KB | 4 / 16 / 32 / **64** | 256..16 B (`64..4`) | 64..4 | `>= 2 × STG.b64`（`W` 已到顶） | `658.9` / `644.5` / `636.7` / **`644.6`** GB/s | 永锁半速 |
| `fp16` | 8 KB | 16 / **32** / 64 | 16 / **8** / 4 B (`4/2/1`) | 8 / 4 / 2 | `4×` / **`2×`** / `1× STG.b32` | `554.4` / **`651.7`** / `882.4`* GB/s | `bpt=8B` 仍半速 |
| `int8` | 8 KB | 16 / **32** / 64 | 16 / **8** / 4 B (`4/2/1`) | 16 / 8 / 4 | `4×` / **`2×`** / `1× STG.b32` | `548.4` / **`651.4`** / `778.9`* GB/s | `bpt=8B` 仍半速 |
| `fp16` | 16 KB | 32 / **64** | 16 / **8 B** (`4/2`) | 8 / 4 | `4×` / **`2× STG.b32`** | `566.7` / **`653.9`** GB/s | 永锁半速 |
| `int8` | 16 KB | 32 / **64** | 16 / **8 B** (`4/2`) | 16 / 8 | `4×` / **`2× STG.b32`** | `558.4` / **`655.1`** GB/s | 永锁半速 |

*(注：`*` 处 `fp16/int8 @ 8KB W=64` 虽已降为 `1 × STG.b32`，但因测试核内 `(pid % 17)` 在 64-warp 循环中生成额外取模与打包指令而受限于 ALU 发射，详情及后续 CostModel 按 `dtype` 细化 `st_cnt` 的改造计划见 [SIMT_STORE_STG_WIDTH_REPORT.md](simt_store_stg_width_investigation/SIMT_STORE_STG_WIDTH_REPORT.md)。)*
