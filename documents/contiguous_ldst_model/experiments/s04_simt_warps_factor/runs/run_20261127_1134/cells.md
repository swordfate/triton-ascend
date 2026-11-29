# run_20261127_1134：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `R4/W4_F1_E128` | mode=simt group=4 grid=56 num_warps=4 factor=1 W=4 F=1 E=128 I=1 | p1=472.4 → **472.4** | 第 1 遍 | 500 / 493 | 0 / 14 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `R4/W2_F2_E64` | mode=simt group=4 grid=112 num_warps=2 factor=2 W=2 F=2 E=64 I=1 | p1=463.5 → **463.5** | 第 1 遍 | 496 / 486 | 0 / 16 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `R4/W1_F4_E32` | mode=simt group=4 grid=224 num_warps=1 factor=4 W=1 F=4 E=32 I=1 | p1=473.7 → **473.7** | 第 1 遍 | 499 / 488 | 0 / 16 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `R8/W8_F1_E512` | mode=simt group=8 grid=56 num_warps=8 factor=1 W=8 F=1 E=512 I=2 | p1=549.7 → **549.7** | 第 1 遍 | 610 / 559 | 0 / 14 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `R8/W4_F2_E256` | mode=simt group=8 grid=112 num_warps=4 factor=2 W=4 F=2 E=256 I=2 | p1=531.6 → **531.6** | 第 1 遍 | 613 / 575 | 0 / 16 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `R8/W2_F4_E128` | mode=simt group=8 grid=224 num_warps=2 factor=4 W=2 F=4 E=128 I=2 | p1=541.5 → **541.5** | 第 1 遍 | 647 / 582 | 0 / 16 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `R16/W16_F1_E2048` | mode=simt group=16 grid=56 num_warps=16 factor=1 W=16 F=1 E=2048 I=4 | p1=924.1 → **924.1** | 第 1 遍 | 1049 / 961 | 0 / 16 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `R16/W8_F2_E1024` | mode=simt group=16 grid=112 num_warps=8 factor=2 W=8 F=2 E=1024 I=4 | p1=910.5 → **910.5** | 第 1 遍 | 1064 / 960 | 0 / 18 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `R16/W4_F4_E512` | mode=simt group=16 grid=224 num_warps=4 factor=4 W=4 F=4 E=512 I=4 | p1=946.4 → **946.4** | 第 1 遍 | 1154 / 960 | 0 / 18 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `R32/W32_F1_E8192` | mode=simt group=32 grid=56 num_warps=32 factor=1 W=32 F=1 E=8192 I=8 | p1=2951.8 → **2951.8** | 第 1 遍 | 3342 / 3024 | 0 / 22 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `R32/W16_F2_E4096` | mode=simt group=32 grid=112 num_warps=16 factor=2 W=16 F=2 E=4096 I=8 | p1=3999.5 → **3999.5** | 第 1 遍 | 4259 / 3984 | 0 / 22 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `R32/W8_F4_E2048` | mode=simt group=32 grid=224 num_warps=8 factor=4 W=8 F=4 E=2048 I=8 | p1=3244.6 → **3244.6** | 第 1 遍 | 3149 / 3043 | 0 / 22 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
