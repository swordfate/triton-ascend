# smoke_run_20261127_1251：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `simd/load/g1` | mode=simd op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=414.5 → **414.5** | 第 1 遍 | 400 / 389 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simd/store/g1` | mode=simd op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=226.0 → **226.0** | 第 1 遍 | 224 / 208 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simt/load/g1` | mode=simt op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=619.4 → **619.4** | 第 1 遍 | 612 / 591 | 0 / 20 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simt/store/g1` | mode=simt op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=612.2 → **612.2** | 第 1 遍 | 593 / 559 | 0 / 24 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
