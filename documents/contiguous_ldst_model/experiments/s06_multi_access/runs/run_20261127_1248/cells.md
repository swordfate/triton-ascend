# run_20261127_1248：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `simt/4096B/L0S1` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=0 NS=1 | p1=613.5;p2=606.7;p3=604.7 → **606.7** | 第 2 遍 | 592 / 587 | 0 / 16 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simt/4096B/L1S0` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=1 NS=0 | p1=573.2;p2=566.6;p3=583.4 → **573.2** | 第 1 遍 | 570 / 546 | 0 / 22 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load,arith.addf |
| `simt/4096B/L1S1` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=1 NS=1 | p1=1343.7;p2=1380.0;p3=1359.4 → **1359.4** | 第 3 遍 | 1336 / 1291 | 0 / 20 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load,arith.addf |
| `simt/4096B/L2S0` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=2 NS=0 | p1=648.2;p2=647.5;p3=666.0 → **648.2** | 第 1 遍 | 643 / 637 | 0 / 30 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load,arith.addf |
| `simt/4096B/L2S1` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=2 NS=1 | p1=1527.1;p2=1512.9;p3=1473.0 → **1512.9** | 第 2 遍 | 1491 / 1459 | 0 / 24 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load,arith.addf |
| `simt/4096B/L4S0` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=4 NS=0 | p1=1425.3;p2=1436.2;p3=1424.3 → **1425.3** | 第 1 遍 | 1392 / 1363 | 0 / 44 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load,arith.addf |
| `simt/4096B/L4S1` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=4 NS=1 | p1=1957.2;p2=1981.6;p3=1955.0 → **1957.2** | 第 1 遍 | 1953 / 1924 | 0 / 36 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load,arith.addf |
