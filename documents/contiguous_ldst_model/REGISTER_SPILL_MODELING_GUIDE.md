# 连续访存模型中的寄存器溢出（Register Spill）观测与建模说明

> 本文档说明在连续访存代价模型中：**如何从编译器直接观测真实寄存器溢出**、**如何验证多出的耗时确由溢出而非基础公式误差引起**，以及**溢出的“灰盒（白盒物理结构 + 数据拟合）”建模与拟合全流程**。

---

## 一、编译器在哪里打印寄存器用量与私栈大小？（机制与自查方法）

### 1. 触发时机与机制
- **阶段**：**编译时（Compile-time）**，具体是在 `bishengir-compile` 调用底层 **CCEC（LLVM 后端代码生成与寄存器分配完成）** 之后输出到子进程的 `stdout / stderr`。
  - 它**不是**运行时（runtime）输出，也**不是** AscendNPU-IR / MLIR 文本里的 IR 属性，而是后端寄存器分配器（RegAlloc）分配完物理寄存器并确定私栈帧大小后打印的**函数资源统计摘要**。
- **是否需要环境变量**：**不需要任何环境变量**。
- **触发选项**：Triton-Ascend 编译器前端 [compiler.py#L500-L507](../../third_party/ascend/backend/compiler.py#L500-L507)（以及调用处 `L2140-L2141`、`L2880-L2881`）在拼接 `bishengir-compile` 参数时，**默认就会透传 `--cce-res-usage` 给底层 CCEC**：
  ```bash
  bishengir-compile <input.mlir> ... --append-bisheng-options="... --cce-res-usage"
  ```
- **编译器原始输出格式**：
  - **SIMT kernel**（例如 Suite A2 的 `W=64, I=8, dyn`）：
    ```text
    [BISHENG] SIMT VF Function properties for a2_simt_load_vf_simt_simt_entry: Stack size: 104 bytes, Used register number: 16
    ```
  - **SIMD kernel**（例如 Suite D 的 `d_grid_kernel`）：
    ```text
    [BISHENG] SIMD VF Function properties for d_grid_kernel_outlined_vf_0.vector.thread: Stack size: 0 bytes, VReg number: 2, MaskReg(PReg) number: 1
    ```
  其中 `Stack size > 0` 即表示物理寄存器不够用，编译器把超出的活跃值溢写到了**私栈（private/local memory）**，在最终机器码里会产生额外的私栈写/读指令（`STK` / `LDK`）。

### 2. 标定框架如何采集，以及平时如何自己查看
- **标定脚本采集方式**：平时直接跑 Triton 时，`bishengir-compile` 子进程的 `stdout/stderr` 被 `compiler.py` 内部捕获，默认不刷屏。我们的测量框架 [ldst_common.py#L163-L202](experiments/common/ldst_common.py#L163-L202) 给 `subprocess.run` 挂了轻量钩子 `_hooked_run`，拦截 `bishengir*` 子进程输出，再用正则（[ldst_common.py#L65](experiments/common/ldst_common.py#L65)）：
  ```python
  SIMT_RES = re.compile(r"Stack size:\s*(\d+)\s*bytes,\s*Used register number:\s*(\d+)")
  ```
  提取 `stack_bytes` 和 `used_regs`，随每条实测耗时一并写入标定 JSONL 日志。
- **平时自己排查某个 kernel 是否溢出的 3 种方法**：
  1. **最直接（读 Triton 编译产物 `metadata`）**：[compiler.py#L510-L540](../../third_party/ascend/backend/compiler.py#L510-L540) 已经自动解析了上述输出，编译完后直接看 `compiled.metadata["backend_function_resources"]` 和 `compiled.metadata["backend_max_stack_size_bytes"]`。
  2. **手工跑 `bishengir-compile`**：命令里带上 `--append-bisheng-options="--cce-res-usage"`，终端就会直接打印 `[BISHENG] ... Stack size: ...`。
  3. **反汇编看具体溢出指令（`LDK` / `STK`）**：用随 `bishengir-compile` 一起安装的 vendor LLVM `objdump` 反汇编二进制（[compiler.py#L543-L657](../../third_party/ascend/backend/compiler.py#L543-L657) 已封装 `_publish_backend_private_stack_disassembly`，可直接统计循环内外的静态 `LDK`/`STK` 指令数）。

---

## 二、怎么确认多出来的时间就是“寄存器溢出”，而不是基础项没算对？

结论来自**编译器实报 `stack_bytes` 与实测耗时的严格一一对应**，共 3 组对照铁证：

### 铁证 1：硬件红线 `1024 / W` 一撞就跳（单算子对照）
Ascend 950PR 每个 Vector Core 的 SIMT 物理寄存器池总量固定，分到每个线程的硬件上限为 **`1024 / W` 个寄存器**（`W = num_warps`：`W=16 → 64`，`W=32 → 32`，`W=64 → 16`）。

看 Suite A2（[cal_f1_a2_simt_load_20261128_165628.jsonl](calibration_f1/runs/raw_jsonl_20261128/cal_f1_a2_simt_load_20261128_165628.jsonl)，`pass_idx = 2`）所有 `I = 8` 点的编译器实报值与耗时：

| 配置（均为每线程 `I = 8` 个 fp32） | 物理上限 `1024/W` | 编译器实报 `regs`（无 mask / `dyn`） | 编译器实报 `stack`（无 mask / `dyn`） | 无 mask 耗时 | 带 `dyn` mask 耗时 | 增量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `W=16, I=8`（16 KB） | 64 | `20` / `40` | **`0 B`** / **`0 B`** | 1,173.0 ns | 1,287.7 ns | 仅 **+114.7 ns** |
| `W=32, I=8`（32 KB） | 32 | `20` / **`32`（顶死）** | `0 B` / **`20 B`** | 1,764.5 ns | 2,298.5 ns | 跳涨 **+534.0 ns** |
| `W=64, I=8`（64 KB） | 16 | **`16`** / **`16`（顶死）** | **`8 B`** / **`104 B`** | 3,221.7 ns | **6,841.5 ns** | 暴涨 **+3,619.8 ns** |

- `W=16` 上 `dyn` mask 实际需要 40 个寄存器（`< 64`），`stack = 0 B`，只比无 mask 多 `115 ns`；
- 到 `W=32`（上限 32），`regs` 被顶死在 `32`，开始吐出 `stack = 20 B`，差值立刻拉大到 `+534 ns`；
- 到 `W=64`（上限 16），`dyn` mask 溢到 `stack = 104 B`，耗时从 `3,222 ns` 直接核爆到 **`6,842 ns`**！

### 铁证 2：Cold vs Hot 排除法（排除 HBM 访存算错的可能）
对比 `W=64, I=8, dyn`（`stack = 104 B`）在冷 HBM 与热 L2 下的实测耗时：
- **Cold（打 HBM）**：**`6,841.5 ns`**
- **Hot（全命中 L2）**：**`6,999.4 ns`**（全在 L2 里竟然一纳秒都没变快！）
- 而无溢出的 `W=64, I=4, none`（`stack = 0 B`）从 cold 到 hot 明显加速。这彻底排除了“HBM 访存没算准”的猜想——多出来的 `3,600+ ns` 就是每线程 `104 B × 64 warps` 的私栈溢写/重读把核卡死了。

### 铁证 3：多算子行为反转对照（Suite B）
看 [cal_f1_b_multi_20261128_170803.jsonl](calibration_f1/runs/raw_jsonl_20261128/cal_f1_b_multi_20261128_170803.jsonl) 同一套多算子代码在 `W=16`（无溢出）与 `W=64`（溢出）下的对比：

| 变体 | `W=16, 16KB`（上限 64 regs） | `W=64, 32KB`（上限 16 regs） |
| :--- | :--- | :--- |
| `L1S0`（1 读） | `regs=22, stack=0B` → **1,099.5 ns** (1.00×) | `regs=16, stack=0B` → **1,826.4 ns** (1.00×) |
| `L2S0`（2 读） | `regs=30, stack=0B` → **1,625.4 ns** (1.48×) | `regs=16, stack=16B` → **2,725.5 ns** (1.49×) |
| `L4S0`（4 读） | `regs=44, stack=0B` → **2,378.4 ns** (**2.16×**，靠重叠赚回近一半) | `regs=16, stack=64B` → **7,479.3 ns** (**4.10×**，比纯线性还慢！) |
| `L2S2_dep`（2 读 + 2 依赖写） | `regs=28, stack=0B` → **2,535.9 ns** | `regs=16, stack=16B` → **4,853.2 ns** |
| `L2S2_ind`（2 读 + 2 独立写） | `regs=32, stack=0B` → **2,349.9 ns**（**快于 `dep`**） | `regs=16, stack=40B` → **5,786.7 ns**（**反超 `dep` 慢了 +934 ns！**） |

如果基础访存模型算错了，绝不可能出现 `W=16` 上 `L2S2_ind < L2S2_dep`、而到了 `stack` 暴涨（`16B → 40B`）的 `W=64` 上突然反转成 `L2S2_ind > L2S2_dep` 的现象。

---

## 三、溢出量估算与时间拟合方法：白盒还是黑盒？

准确定义是：**灰盒建模 = 白盒物理门槛与溢出量结构 + 分阶段实测数据拟合耗时斜率**。

### 1. 为什么 CostModel 阶段必须“估算溢出量”，不能直接读 `stack_bytes`？
因为 CostModel 运行在 **编译后端寄存器分配之前**（本身就是用来指导选择 SIMD/SIMT、`W` 和 `F` 的），所以拿不到后端最终的 `Stack size`。因此必须基于架构硬约束构造白盒估算：

1. **单算子 SIMT Load**（[fit_f1_model.py#L181-L195](calibration_f1/fit_f1_model.py#L181-L195)、[ContiguousMemoryCostModel.cpp#L388-L409](../../third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L388-L409)）：
   - 物理上限：$C_{\text{reg}}(W) = \dfrac{1024}{W}$。
   - 需求估算（对照编译器实报 `used_regs` 总结）：
     - 无 mask：$\text{est\_regs} \approx 10 + I$（如 `I=8` 时估算 `18`，实测 `W=1..32` 恰好是 `20 regs`）；
     - 带动态 mask：$\text{est\_regs} \approx 16 + I$（mask 谓词与 `other` 选择额外占寄存器）。
   - 核级溢出总量代理指标（乘以并发 warp 数 $W$，因为 $W$ 个 warp 的溢写同时争用核内私栈通路）：
     $$\text{spill} = \max\!\left(0,\; \text{est\_regs} - \frac{1024}{W}\right) \times W \times 0.1$$
2. **SIMT 循环路径**（[ContiguousMemoryCostModel.cpp#L700-L713](../../third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L700-L713)）：
   - 同样基于 `capRegs = 1024 / W`，按循环内 `I`、归约、多 load、mask 估计 `estRegs`，溢出惩罚按超额比例 `(estRegs - capRegs) / capRegs` 乘性放大单轮耗时 `bLd`。
3. **SIMT 多算子并存 `W=64`**（[ContiguousMemoryCostModel.cpp#L1833-L1897](../../third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L1833-L1897)）：
   - `W=64`（16 regs/thread）多 load 并发失去重叠退化为近线性叠加（`load_alpha_w64_spill = 1.03`），多 store 与独立读写叠加对应的溢出退化系数（`w64_multi_store_spill_per_op = 0.14`、`w64_indep_spill_mult = 0.90`）。
4. **Dot 关联连续访存路径**（[ContiguousMemoryCostModel.cpp#L2169-L2191](../../third_party/ascend/costmodel/lib/AscendModel/RouteModel/Models/ContiguousMemoryCostModel.cpp#L2169-L2191)）：
   - 按片上工作集超出容量阈值（`56 KB` / `64 KB`）的超额量 `wsKb - spillThreshKb` 乘以单核/满核斜率计算 `tSpill`。

### 2. 如何确定“溢出每多 1 单位，时间加多少 ns”？（隔离拟合）
在 [fit_f1_model.py#L1598-L1620](calibration_f1/fit_f1_model.py#L1598-L1620) 中采用**零污染的隔离拟合策略**：
1. **无溢出点（`stack_bytes == 0`）**：上述 `spill` 表达式严格为 `0`，因此基础访存系数（`log2(W)`、`log2(I)`、`W*I` 等）完全由无溢出点锚定，**绝不会被溢出点拉偏**。
2. **溢出点（`stack_bytes > 0`）**：超出基础预测的增量由溢出项吸收：
   - 无 mask 轻微溢出（如 `W=64, I=8, none` 的 `stack = 8B`）：线性项 `c[5] * spill_n`；
   - 带动态 mask 严重溢出（如 `W=64, I=8, dyn` 溢到 `104 B`）：线性 + 二次项 `d[2] * spill_d + d[3] * spill_d^2`，专门抓住严重溢出时私栈访问拥堵的非线性雪崩。

### 3. 优势与客观局限
- **优势**：物理门槛 `1024 / W` 精确硬编码，绝大多数不溢出场景下溢出项严格为 `0` 零干扰；一旦真正跨过红线（如 `W=64` 溢到 `24B~104B` 导致性能劣化 2×~4×），模型能可靠识别并让路由器避开深坑。
- **局限**：由于模型运行在后端寄存器分配之前，`est_regs` 是基于算子静态特征的近似值，无法精确预测 BiShengIR 后端因特定指令调度或重物质化（rematerialization）省下/多用的 2~4 个寄存器；因此在刚好踩在 `1024 / W` 边缘（`stack = 4B~8B`）的少数点上可能存在几百 ns 的边界误差。
  - 补充：如果某路由流程已经完成了候选方案的试编译，[compiler.py#L728-L760](../../third_party/ascend/backend/compiler.py#L728-L760) 还提供了基于后端真实 `stack_size_bytes` 和 `LDK/STK` 反汇编统计的二次校验机制（`_select_backend_resource_aware_factor`）来兜底边缘悬崖。
