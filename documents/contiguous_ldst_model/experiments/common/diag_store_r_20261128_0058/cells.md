# diag_store_r_20261128_0058：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `R4/W1_F4_E32` | mode=simt bytes=128 group=R4 grid=224 num_warps=1 factor=4 W=1 F=4 E=32 I=1 | p1=54.8;p2=54.7;p3=54.3 → **54.7** | 第 2 遍 | 55 / 55 | 0 / 14 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `R4/W2_F2_E64` | mode=simt bytes=256 group=R4 grid=112 num_warps=2 factor=2 W=2 F=2 E=64 I=1 | p1=280.3;p2=285.7;p3=280.7 → **280.7** | 第 3 遍 | 305 / 294 | 0 / 14 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `R4/W4_F1_E128` | mode=simt bytes=512 group=R4 grid=56 num_warps=4 factor=1 W=4 F=1 E=128 I=1 | p1=277.9;p2=276.3;p3=276.8 → **276.8** | 第 3 遍 | 308 / 297 | 0 / 14 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `R8/W2_F4_E128` | mode=simt bytes=512 group=R8 grid=224 num_warps=2 factor=4 W=2 F=4 E=128 I=2 | p1=334.2;p2=333.7;p3=336.8 → **334.2** | 第 1 遍 | 350 / 342 | 0 / 17 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `R8/W4_F2_E256` | mode=simt bytes=1024 group=R8 grid=112 num_warps=4 factor=2 W=4 F=2 E=256 I=2 | p1=338.8;p2=334.6;p3=334.3 → **334.6** | 第 2 遍 | 350 / 346 | 0 / 16 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `R8/W8_F1_E512` | mode=simt bytes=2048 group=R8 grid=56 num_warps=8 factor=1 W=8 F=1 E=512 I=2 | p1=331.5;p2=331.9;p3=328.6 → **331.5** | 第 1 遍 | 351 / 348 | 0 / 16 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `R16/W4_F4_E512` | mode=simt bytes=2048 group=R16 grid=224 num_warps=4 factor=4 W=4 F=4 E=512 I=4 | p1=808.8;p2=903.0;p3=847.2 → **847.2** | 第 3 遍 | 1005 / 927 | 0 / 19 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `R16/W8_F2_E1024` | mode=simt bytes=4096 group=R16 grid=112 num_warps=8 factor=2 W=8 F=2 E=1024 I=4 | p1=782.0;p2=866.9;p3=811.6 → **811.6** | 第 3 遍 | 917 / 885 | 0 / 19 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `R16/W16_F1_E2048` | mode=simt bytes=8192 group=R16 grid=56 num_warps=16 factor=1 W=16 F=1 E=2048 I=4 | p1=809.4;p2=876.0;p3=833.3 → **833.3** | 第 3 遍 | 932 / 889 | 0 / 18 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `R32/W8_F4_E2048` | mode=simt bytes=8192 group=R32 grid=224 num_warps=8 factor=4 W=8 F=4 E=2048 I=8 | p1=2119.5;p2=3112.6;p3=2625.3 → **2625.3** | 第 3 遍 | 2578 / 2384 | 0 / 24 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `R32/W16_F2_E4096` | mode=simt bytes=16384 group=R32 grid=112 num_warps=16 factor=2 W=16 F=2 E=4096 I=8 | p1=2226.6;p2=3215.8;p3=2815.0 → **2815.0** | 第 3 遍 | 3039 / 2928 | 0 / 20 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `R32/W32_F1_E8192` | mode=simt bytes=32768 group=R32 grid=56 num_warps=32 factor=1 W=32 F=1 E=8192 I=8 | p1=2931.9;p2=3136.0;p3=2893.3 → **2931.9** | 第 1 遍 | 2836 / 2776 | 0 / 21 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
