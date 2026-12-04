# S0：怎么跑的、各轮清单

**冒烟、噪声地板与冷热**

脚本：`../s00_smoke.py`、`../s00_residency.py`　设计与判据：`../DESIGN.md`　结论：[`CONCLUSIONS.md`](CONCLUSIONS.md)

两个脚本共用这个目录。**S0-a** `s00_smoke.py`：先确认测量链路可信（时钟补丁、标频的窗口 / profiler 比值、load 与 store 两次标频一致），并给出 launch 间的噪声地板。**S0-b** `s00_residency.py`：同一副 kernel，只差数据在不在 L2，量出冷 / 热的比值。

## 怎么跑的

```bash
# 37 上（容器里）
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=~/bishengir-install/bin:$PATH
export LD_LIBRARY_PATH=~/bishengir-install/lib:${LD_LIBRARY_PATH:-}
export ASCEND_RT_VISIBLE_DEVICES=2          # 37 只能用 0~3；用之前先 npu-smi info 看一眼有没有别的进程
cd /root/work/loadstore_078/contiguous_ldst_model/experiments
```

当时是按下面的形式启动的（`/root/work/ldst_runs/run_one.sh`：先设上面的环境，再 `timeout 3000 python -u <脚本> <参数>`，日志开头和结尾各记一行 START / END）：

```bash
python -u s00_basics/s00_smoke.py --out-dir <输出目录>       # S0-a，只测一遍
python -u s00_basics/s00_residency.py --out-dir <输出目录>       # S0-b，只测一遍
```

常用的变体：

```bash
python s00_basics/s00_residency.py --grids 1 56 --out-dir <输出目录>     # 加上满波（grid=56）下的冷热
python s00_basics/s00_smoke.py --grids 1 56 --out-dir <输出目录>
```

耗时：完整取值一次运行约 1~2 分钟（看遍数和取值）。

测量的协议（所有实验相同，细节见 [../../README.md](../../README.md)）：

- 每个格子：5 次预热 launch（丢掉）+ 10 次测量 launch；数据不在 L2（每次 launch 在 1GB 的数据池里换一段）；
  单位 ns，取每程序窗口的 ppmax（各次 launch 取中位，再在各程序上取最大）。
- 遍数：只测一遍（这两个脚本不做多遍）。
- **报告里的数 = 各遍（不含含编译的第 0 遍）`ppmax_ns` 的中位**，在每个运行目录的 `cells.md` / `cells.csv` 里。
  取中位而不是最小：共享卡上别的进程会成片地拖慢 launch，三遍里有一遍被干扰，中位那遍仍然是干净的。
- simt：每一遍用这一遍自己标出的 rate 把 CLOCK64 的 ticks 换算成 ns；simd：SYS_CNT，1 tick = 1 ns。
- 判据的阈值 12%（噪声地板的 2 倍）。

## 各轮清单

| 运行目录 | 时间（2026-11-27） | 卡 | 遍数 | 骨架 | 状态 | 备注 |
|---|---|---|---|---|---|---|
| [`smoke_run_20261127_1016/`](smoke_run_20261127_1016/) | 10:16:46 ~ 10:17:25 | 2 | 2 | A | 作废 | 第 1 轮。旧骨架：store 的 kernel 带 anchor |
| [`residency_run_20261127_1017/`](residency_run_20261127_1017/) | 10:17:26 ~ 10:19:16 | 2 | 2 | A | 作废 | 第 1 轮。旧骨架：store 的 kernel 带 anchor，store 的行作废 |
| [`smoke_run_20261127_1115/`](smoke_run_20261127_1115/) | 11:15:15 ~ 11:16:16 | 2 | 2 | B | 参考 | 第 3 轮 |
| [`residency_run_20261127_1116/`](residency_run_20261127_1116/) | 11:16:17 ~ 11:17:44 | 2 | 2 | B | 参考 | 第 3 轮。有效 |
| [`smoke_run_20261127_1251/`](smoke_run_20261127_1251/) | 12:51:00 ~ 12:52:00 | 2 | 4 | C | **有效** | 第 4 轮。噪声地板与链路检查，结论取自此 |
| [`residency_run_20261127_1252/`](residency_run_20261127_1252/) | 12:52:11 ~ 12:54:28 | 2 | 4 | C | **有效** | 第 4 轮。结论取自此 |

骨架代号：

| 代号 | 读钟之后 | TIME 槽 | 说明 |
|---|---|---|---|
| A | t0 和 t1 都在窗口之后才存 | 每程序 2 个 | 第 1 轮的代码。store 的 kernel 还带 `anchor`（对整个 tile 的归约，编出来落在计时窗口里） |
| B | 同上 | 每程序 2 个 | 去掉了 anchor。simt 下编译器会把 t0 下沉到窗口内的访存之后（只影响"load 之后还有 store"的 kernel） |
| C | 读完 t0 立刻存进 TIME | 每程序 2 个 | 修正了 t0 下沉。多程序（grid > 1）时各程序的 t0 挤在同几条 cache line 上，窗口被抬高 |
| D | 读完 t0 立刻存进 TIME | 每程序 16 个（独占一条 cache line） | **当前代码**。之后的改动只涉及分析打印，不影响测量 |


**当前代码和当时运行时的代码的差别**：当前的脚本和当时运行时的脚本只差一处：kernel 里存 t0 / t1 的位置从 `TIME + pid * 2` 改成了 `TIME + pid * 16`（骨架 C → D）。这个实验只在 grid=1 下测，单程序没有 cache line 上的争用，结果不受影响。当前共享模块里另外几处改动（分析时各遍取中位的格子键、标频下限校验）只影响打印，不影响测量。

## 每个运行目录里有什么

| 文件 | 内容 |
|---|---|
| `meta.json` | 开始 / 结束时间、主机、卡、命令、遍数、骨架代号、是否有效、备注 |
| `run.log` | 脚本的完整输出（去掉了登录时打印的环境横幅）。跑完后脚本自己打印的分析表在最后面 |
| `results/*.jsonl` | **原始结果**。第一行是 `_header`（主机、时间、遍数）和 `rates`（每次标频的结果）；之后每个变体的每一遍一行，带逐次 launch 的 ticks |
| `cells.md` | 逐格子表：各遍的 ns 和中位、取自第几遍、逐 launch 的 p25 / 最小、私栈 / 寄存器、窗口内的操作 |
| `cells.csv` | 同一张表的 CSV，`pandas.read_csv` 直接读 |
| `compile_records.jsonl` | 每次编译的命令、标志、bishengir 的输出（溢出检查用） |

## 再拿出来分析

```bash
python common/summarize_run.py s00_basics/runs --cells                         # 这个实验的所有运行，逐个汇总
python common/summarize_run.py s00_basics/runs/smoke_run_20261127_1251 --cells            # 结论取自的那一轮
python common/summarize_run.py s00_basics/runs/smoke_run_20261127_1251 --compare s00_basics/runs/residency_run_20261127_1116   # 两轮逐格子比较
```

```python
import pandas as pd
df = pd.read_csv("s00_basics/runs/smoke_run_20261127_1251/cells.csv")   # 每个格子一行：med_ns 是各遍的中位，ns_by_pass 是各遍的值
```

## 重新跑

```bash
python s00_basics/s00_smoke.py --out-dir <输出目录>
python s00_basics/s00_residency.py --out-dir <输出目录>
```

## 以后有了新的运行，怎么归档进来

```bash
# 在 37 的 experiments 目录下；--name 用开始时间，--harness 用当时的骨架代号
python common/archive_run.py pack --src <服务器上的输出目录> --dest s00_basics/runs \
    --name run_YYYYMMDD_HHMM --label valid --harness D --note "备注"
```

归档之后把本文件上面的清单加一行；`CONCLUSIONS.md` 里的数如果变了也要改。
