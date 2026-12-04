# run_20261127_1152：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `simd/g1/1024B/load_ref` | mode=simd op=load bytes=1024 kind=load_ref grid=1 num_warps=4 factor=1 elements=256 | p1=411.0 → **411.0** | 第 1 遍 | 382 / 372 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/g1/1024B/load_ref_hot` | mode=simd op=load bytes=1024 kind=load_ref_hot grid=1 num_warps=4 factor=1 elements=256 | p1=115.5 → **115.5** | 第 1 遍 | 112 / 107 |  | tt.elementwise_inline_asm,tt.load |
| `simd/g1/4096B/load_ref` | mode=simd op=load bytes=4096 kind=load_ref grid=1 num_warps=4 factor=1 elements=1024 | p1=444.0 → **444.0** | 第 1 遍 | 409 / 404 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/g1/4096B/load_ref_hot` | mode=simd op=load bytes=4096 kind=load_ref_hot grid=1 num_warps=4 factor=1 elements=1024 | p1=130.0 → **130.0** | 第 1 遍 | 129 / 124 |  | tt.elementwise_inline_asm,tt.load |
| `simd/g1/16384B/load_ref` | mode=simd op=load bytes=16384 kind=load_ref grid=1 num_warps=4 factor=1 elements=4096 | p1=513.5 → **513.5** | 第 1 遍 | 486 / 459 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/g1/16384B/load_ref_hot` | mode=simd op=load bytes=16384 kind=load_ref_hot grid=1 num_warps=4 factor=1 elements=4096 | p1=186.0 → **186.0** | 第 1 遍 | 183 / 181 |  | tt.elementwise_inline_asm,tt.load |
| `simd/g1/1024B/issue` | mode=simd op=store bytes=1024 kind=issue grid=1 num_warps=4 factor=1 elements=256 | p1=196.5 → **196.5** | 第 1 遍 | 193 / 186 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/g1/1024B/readback` | mode=simd op=store bytes=1024 kind=readback grid=1 num_warps=4 factor=1 elements=256 | p1=315.5 → **315.5** | 第 1 遍 | 302 / 296 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store,tt.load |
| `simd/g1/1024B/sustained` | mode=simd op=store bytes=1024 kind=sustained grid=1 num_warps=4 factor=1 elements=256 | p1=1608.0 → **1608.0** | 第 1 遍 | 1591 / 1560 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/g1/4096B/issue` | mode=simd op=store bytes=4096 kind=issue grid=1 num_warps=4 factor=1 elements=1024 | p1=228.0 → **228.0** | 第 1 遍 | 227 / 210 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/g1/4096B/readback` | mode=simd op=store bytes=4096 kind=readback grid=1 num_warps=4 factor=1 elements=1024 | p1=340.0 → **340.0** | 第 1 遍 | 324 / 317 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store,tt.load |
| `simd/g1/4096B/sustained` | mode=simd op=store bytes=4096 kind=sustained grid=1 num_warps=4 factor=1 elements=1024 | p1=1737.5 → **1737.5** | 第 1 遍 | 1684 / 1675 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/g1/16384B/issue` | mode=simd op=store bytes=16384 kind=issue grid=1 num_warps=4 factor=1 elements=4096 | p1=241.0 → **241.0** | 第 1 遍 | 236 / 234 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/g1/16384B/readback` | mode=simd op=store bytes=16384 kind=readback grid=1 num_warps=4 factor=1 elements=4096 | p1=440.0 → **440.0** | 第 1 遍 | 430 / 418 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store,tt.load |
| `simd/g1/16384B/sustained` | mode=simd op=store bytes=16384 kind=sustained grid=1 num_warps=4 factor=1 elements=4096 | p1=1922.5 → **1922.5** | 第 1 遍 | 1909 / 1889 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W4/g1/1024B/load_ref` | mode=simt op=load bytes=1024 kind=load_ref grid=1 num_warps=4 factor=1 I=2.0 elements=256 | p1=482.7 → **482.7** | 第 1 遍 | 470 / 457 | 0 / 14 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/W4/g1/1024B/load_ref_hot` | mode=simt op=load bytes=1024 kind=load_ref_hot grid=1 num_warps=4 factor=1 I=2.0 elements=256 | p1=60.3 → **60.3** | 第 1 遍 | 60 / 60 | 0 / 18 | tt.elementwise_inline_asm,tt.load |
| `simt/W4/g1/4096B/load_ref` | mode=simt op=load bytes=4096 kind=load_ref grid=1 num_warps=4 factor=1 I=8.0 elements=1024 | p1=622.3 → **622.3** | 第 1 遍 | 612 / 608 | 0 / 20 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/W16/g1/4096B/load_ref` | mode=simt op=load bytes=4096 kind=load_ref grid=1 num_warps=16 factor=1 I=2.0 elements=1024 | p1=587.6 → **587.6** | 第 1 遍 | 581 / 568 | 0 / 14 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/W4/g1/4096B/load_ref_hot` | mode=simt op=load bytes=4096 kind=load_ref_hot grid=1 num_warps=4 factor=1 I=8.0 elements=1024 | p1=288.2 → **288.2** | 第 1 遍 | 288 / 286 | 0 / 30 | tt.elementwise_inline_asm,tt.load |
| `simt/W16/g1/4096B/load_ref_hot` | mode=simt op=load bytes=4096 kind=load_ref_hot grid=1 num_warps=16 factor=1 I=2.0 elements=1024 | p1=155.0 → **155.0** | 第 1 遍 | 155 / 155 | 0 / 18 | tt.elementwise_inline_asm,tt.load |
| `simt/W16/g1/16384B/load_ref` | mode=simt op=load bytes=16384 kind=load_ref grid=1 num_warps=16 factor=1 I=8.0 elements=4096 | p1=1080.0 → **1080.0** | 第 1 遍 | 1061 / 1058 | 0 / 22 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/W16/g1/16384B/load_ref_hot` | mode=simt op=load bytes=16384 kind=load_ref_hot grid=1 num_warps=16 factor=1 I=8.0 elements=4096 | p1=1225.0 → **1225.0** | 第 1 遍 | 1125 / 1118 | 0 / 30 | tt.elementwise_inline_asm,tt.load |
| `simt/W4/g1/1024B/issue` | mode=simt op=store bytes=1024 kind=issue grid=1 num_warps=4 factor=1 I=2.0 elements=256 | p1=264.4 → **264.4** | 第 1 遍 | 260 / 235 | 0 / 15 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W4/g1/1024B/readback` | mode=simt op=store bytes=1024 kind=readback grid=1 num_warps=4 factor=1 I=2.0 elements=256 | p1=266.2 → **266.2** | 第 1 遍 | 265 / 262 | 0 / 18 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store,tt.load |
| `simt/W4/g1/1024B/sustained` | mode=simt op=store bytes=1024 kind=sustained grid=1 num_warps=4 factor=1 I=2.0 elements=256 | p1=317.8 → **317.8** | 第 1 遍 | 306 / 294 | 0 / 42 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W4/g1/4096B/issue` | mode=simt op=store bytes=4096 kind=issue grid=1 num_warps=4 factor=1 I=8.0 elements=1024 | p1=532.1 → **532.1** | 第 1 遍 | 520 / 481 | 0 / 23 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W16/g1/4096B/issue` | mode=simt op=store bytes=4096 kind=issue grid=1 num_warps=16 factor=1 I=2.0 elements=1024 | p1=291.2 → **291.2** | 第 1 遍 | 285 / 281 | 0 / 15 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W4/g1/4096B/readback` | mode=simt op=store bytes=4096 kind=readback grid=1 num_warps=4 factor=1 I=8.0 elements=1024 | p1=668.7 → **668.7** | 第 1 遍 | 655 / 633 | 0 / 24 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store,tt.load |
| `simt/W16/g1/4096B/readback` | mode=simt op=store bytes=4096 kind=readback grid=1 num_warps=16 factor=1 I=2.0 elements=1024 | p1=385.9 → **385.9** | 第 1 遍 | 379 / 353 | 0 / 18 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store,tt.load |
| `simt/W4/g1/4096B/sustained` | mode=simt op=store bytes=4096 kind=sustained grid=1 num_warps=4 factor=1 I=8.0 elements=1024 | p1=528.8 → **528.8** | 第 1 遍 | 520 / 502 | 0 / 44 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W16/g1/4096B/sustained` | mode=simt op=store bytes=4096 kind=sustained grid=1 num_warps=16 factor=1 I=2.0 elements=1024 | p1=637.4 → **637.4** | 第 1 遍 | 633 / 628 | 0 / 42 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W16/g1/16384B/issue` | mode=simt op=store bytes=16384 kind=issue grid=1 num_warps=16 factor=1 I=8.0 elements=4096 | p1=718.2 → **718.2** | 第 1 遍 | 679 / 673 | 0 / 19 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W16/g1/16384B/readback` | mode=simt op=store bytes=16384 kind=readback grid=1 num_warps=16 factor=1 I=8.0 elements=4096 | p1=1052.8 → **1052.8** | 第 1 遍 | 1034 / 993 | 0 / 26 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store,tt.load |
| `simt/W16/g1/16384B/sustained` | mode=simt op=store bytes=16384 kind=sustained grid=1 num_warps=16 factor=1 I=8.0 elements=4096 | p1=908.1 → **908.1** | 第 1 遍 | 827 / 762 | 0 / 42 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
