# run_20261127_1356：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `R4/W4_F1_E128` | mode=simt group=4 grid=56 num_warps=4 factor=1 W=4 F=1 E=128 I=1 | p1=461.9;p2=472.2;p3=471.9 → **471.9** | 第 3 遍 | 510 / 500 | 0 / 15 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `R4/W2_F2_E64` | mode=simt group=4 grid=112 num_warps=2 factor=2 W=2 F=2 E=64 I=1 | p1=465.6;p2=461.0;p3=467.7 → **465.6** | 第 1 遍 | 487 / 485 | 0 / 14 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `R4/W1_F4_E32` | mode=simt group=4 grid=224 num_warps=1 factor=4 W=1 F=4 E=32 I=1 | p1=470.1;p2=469.4;p3=481.6 → **470.1** | 第 1 遍 | 518 / 497 | 0 / 14 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `R8/W8_F1_E512` | mode=simt group=8 grid=56 num_warps=8 factor=1 W=8 F=1 E=512 I=2 | p1=520.6;p2=515.7;p3=526.4 → **520.6** | 第 1 遍 | 578 / 567 | 0 / 15 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `R8/W4_F2_E256` | mode=simt group=8 grid=112 num_warps=4 factor=2 W=4 F=2 E=256 I=2 | p1=519.1;p2=512.3;p3=536.1 → **519.1** | 第 1 遍 | 596 / 566 | 0 / 14 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `R8/W2_F4_E128` | mode=simt group=8 grid=224 num_warps=2 factor=4 W=2 F=4 E=128 I=2 | p1=524.5;p2=538.9;p3=559.7 → **538.9** | 第 2 遍 | 590 / 584 | 0 / 14 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `R16/W16_F1_E2048` | mode=simt group=16 grid=56 num_warps=16 factor=1 W=16 F=1 E=2048 I=4 | p1=896.2;p2=906.8;p3=956.5 → **906.8** | 第 2 遍 | 965 / 923 | 0 / 16 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `R16/W8_F2_E1024` | mode=simt group=16 grid=112 num_warps=8 factor=2 W=8 F=2 E=1024 I=4 | p1=946.4;p2=981.2;p3=1001.3 → **981.2** | 第 2 遍 | 1058 / 1018 | 0 / 16 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `R16/W4_F4_E512` | mode=simt group=16 grid=224 num_warps=4 factor=4 W=4 F=4 E=512 I=4 | p1=938.5;p2=922.9;p3=1061.5 → **938.5** | 第 1 遍 | 983 / 970 | 0 / 16 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `R32/W32_F1_E8192` | mode=simt group=32 grid=56 num_warps=32 factor=1 W=32 F=1 E=8192 I=8 | p1=3338.1;p2=3342.5;p3=3525.1 → **3342.5** | 第 2 遍 | 3446 / 3253 | 0 / 20 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `R32/W16_F2_E4096` | mode=simt group=32 grid=112 num_warps=16 factor=2 W=16 F=2 E=4096 I=8 | p1=2742.1;p2=2852.2;p3=2934.0 → **2852.2** | 第 2 遍 | 3134 / 3017 | 0 / 22 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `R32/W8_F4_E2048` | mode=simt group=32 grid=224 num_warps=8 factor=4 W=8 F=4 E=2048 I=8 | p1=2544.6;p2=2598.8;p3=3127.4 → **2598.8** | 第 2 遍 | 2837 / 2679 | 0 / 20 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
