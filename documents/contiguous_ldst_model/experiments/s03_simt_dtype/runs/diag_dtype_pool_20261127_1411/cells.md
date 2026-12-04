# diag_dtype_pool_20261127_1411：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `dtype=bf16 bytes=4096 num_warps=8` | dtype=bf16 bytes=4096 num_warps=8 | p1=362.2 → **362.2** | 第 1 遍 | - / - |  | - |
| `dtype=bf16 bytes=4096 num_warps=16` | dtype=bf16 bytes=4096 num_warps=16 | p1=349.6 → **349.6** | 第 1 遍 | - / - |  | - |
| `dtype=bf16 bytes=16384 num_warps=8` | dtype=bf16 bytes=16384 num_warps=8 | p1=964.8 → **964.8** | 第 1 遍 | - / - |  | - |
| `dtype=bf16 bytes=16384 num_warps=16` | dtype=bf16 bytes=16384 num_warps=16 | p1=955.6 → **955.6** | 第 1 遍 | - / - |  | - |
| `dtype=fp16 bytes=4096 num_warps=8` | dtype=fp16 bytes=4096 num_warps=8 | p1=580.3 → **580.3** | 第 1 遍 | - / - |  | - |
| `dtype=fp16 bytes=4096 num_warps=16` | dtype=fp16 bytes=4096 num_warps=16 | p1=553.6 → **553.6** | 第 1 遍 | - / - |  | - |
| `dtype=fp16 bytes=16384 num_warps=8` | dtype=fp16 bytes=16384 num_warps=8 | p1=839.9 → **839.9** | 第 1 遍 | - / - |  | - |
| `dtype=fp16 bytes=16384 num_warps=16` | dtype=fp16 bytes=16384 num_warps=16 | p1=843.5 → **843.5** | 第 1 遍 | - / - |  | - |
