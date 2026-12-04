# diag_rate_20261127_card1：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `rt_load/256B` | mode=simd op=load bytes=256 grid=1 num_warps=4 factor=1 | p1=2905.0 → **2905.0** | 第 1 遍 | 2638 / 2188 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `rt_load/4096B` | mode=simd op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=5498.5 → **5498.5** | 第 1 遍 | 5012 / 4068 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `rt_store/256B` | mode=simd op=store bytes=256 grid=1 num_warps=4 factor=1 | p1=939.0 → **939.0** | 第 1 遍 | 99 / 90 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `rt_store/4096B` | mode=simd op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=1932.0 → **1932.0** | 第 1 遍 | 1854 / 1657 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
