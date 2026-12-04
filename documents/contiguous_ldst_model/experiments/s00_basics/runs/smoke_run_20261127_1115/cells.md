# smoke_run_20261127_1115：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `simd/load/g1` | mode=simd op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=397.0 → **397.0** | 第 1 遍 | 379 / 369 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/store/g1` | mode=simd op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=219.5 → **219.5** | 第 1 遍 | 213 / 200 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/load/g1` | mode=simt op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=628.9 → **628.9** | 第 1 遍 | 617 / 277 | 0 / 20 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/store/g1` | mode=simt op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=539.6 → **539.6** | 第 1 遍 | 519 / 506 | 0 / 23 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
