# residency_run_20261127_1252：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `simd/W4/load/1024B/cold` | mode=simd op=load bytes=1024 grid=1 num_warps=4 factor=1 | p1=405.5 → **405.5** | 第 1 遍 | 391 / 381 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simd/W4/load/1024B/hot` | mode=simd op=load bytes=1024 grid=1 num_warps=4 factor=1 | p1=131.0 → **131.0** | 第 1 遍 | 131 / 130 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simd/W4/load/4096B/cold` | mode=simd op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=405.0 → **405.0** | 第 1 遍 | 400 / 399 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simd/W4/load/4096B/hot` | mode=simd op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=141.0 → **141.0** | 第 1 遍 | 141 / 140 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simd/W4/load/16384B/cold` | mode=simd op=load bytes=16384 grid=1 num_warps=4 factor=1 | p1=503.0 → **503.0** | 第 1 遍 | 468 / 461 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simd/W4/load/16384B/hot` | mode=simd op=load bytes=16384 grid=1 num_warps=4 factor=1 | p1=198.0 → **198.0** | 第 1 遍 | 198 / 197 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simd/W4/load/65536B/cold` | mode=simd op=load bytes=65536 grid=1 num_warps=4 factor=1 | p1=766.0 → **766.0** | 第 1 遍 | 755 / 751 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simd/W4/load/65536B/hot` | mode=simd op=load bytes=65536 grid=1 num_warps=4 factor=1 | p1=488.0 → **488.0** | 第 1 遍 | 488 / 487 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simd/W4/load/131072B/cold` | mode=simd op=load bytes=131072 grid=1 num_warps=4 factor=1 | p1=1173.5 → **1173.5** | 第 1 遍 | 1154 / 1139 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simd/W4/load/131072B/hot` | mode=simd op=load bytes=131072 grid=1 num_warps=4 factor=1 | p1=884.0 → **884.0** | 第 1 遍 | 883 / 882 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simd/W4/store/1024B/cold` | mode=simd op=store bytes=1024 grid=1 num_warps=4 factor=1 | p1=221.0 → **221.0** | 第 1 遍 | 211 / 205 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simd/W4/store/1024B/hot` | mode=simd op=store bytes=1024 grid=1 num_warps=4 factor=1 | p1=110.0 → **110.0** | 第 1 遍 | 109 / 109 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simd/W4/store/4096B/cold` | mode=simd op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=236.5 → **236.5** | 第 1 遍 | 233 / 226 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simd/W4/store/4096B/hot` | mode=simd op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=119.5 → **119.5** | 第 1 遍 | 119 / 119 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simd/W4/store/16384B/cold` | mode=simd op=store bytes=16384 grid=1 num_warps=4 factor=1 | p1=250.0 → **250.0** | 第 1 遍 | 244 / 242 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simd/W4/store/16384B/hot` | mode=simd op=store bytes=16384 grid=1 num_warps=4 factor=1 | p1=172.0 → **172.0** | 第 1 遍 | 172 / 171 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simd/W4/store/65536B/cold` | mode=simd op=store bytes=65536 grid=1 num_warps=4 factor=1 | p1=484.5 → **484.5** | 第 1 遍 | 482 / 479 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simd/W4/store/65536B/hot` | mode=simd op=store bytes=65536 grid=1 num_warps=4 factor=1 | p1=403.0 → **403.0** | 第 1 遍 | 403 / 402 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simd/W4/store/131072B/cold` | mode=simd op=store bytes=131072 grid=1 num_warps=4 factor=1 | p1=809.0 → **809.0** | 第 1 遍 | 805 / 804 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simd/W4/store/131072B/hot` | mode=simd op=store bytes=131072 grid=1 num_warps=4 factor=1 | p1=715.0 → **715.0** | 第 1 遍 | 714 / 714 |  | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simt/W4/load/1024B/cold` | mode=simt op=load bytes=1024 grid=1 num_warps=4 factor=1 | p1=476.3 → **476.3** | 第 1 遍 | 466 / 426 | 0 / 15 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simt/W4/load/1024B/hot` | mode=simt op=load bytes=1024 grid=1 num_warps=4 factor=1 | p1=228.1 → **228.1** | 第 1 遍 | 228 / 227 | 0 / 15 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simt/W4/load/4096B/cold` | mode=simt op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=622.9 → **622.9** | 第 1 遍 | 619 / 617 | 0 / 20 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simt/W4/load/4096B/hot` | mode=simt op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=355.6 → **355.6** | 第 1 遍 | 355 / 353 | 0 / 20 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simt/W16/load/4096B/cold` | mode=simt op=load bytes=4096 grid=1 num_warps=16 factor=1 | p1=610.4 → **610.4** | 第 1 遍 | 608 / 602 | 0 / 15 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simt/W16/load/4096B/hot` | mode=simt op=load bytes=4096 grid=1 num_warps=16 factor=1 | p1=349.2 → **349.2** | 第 1 遍 | 349 / 347 | 0 / 15 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simt/W16/load/16384B/cold` | mode=simt op=load bytes=16384 grid=1 num_warps=16 factor=1 | p1=1190.2 → **1190.2** | 第 1 遍 | 1180 / 1176 | 0 / 20 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simt/W16/load/16384B/hot` | mode=simt op=load bytes=16384 grid=1 num_warps=16 factor=1 | p1=966.0 → **966.0** | 第 1 遍 | 965 / 960 | 0 / 20 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat,tt.load |
| `simt/W4/store/1024B/cold` | mode=simt op=store bytes=1024 grid=1 num_warps=4 factor=1 | p1=304.2 → **304.2** | 第 1 遍 | 291 / 280 | 0 / 16 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simt/W4/store/1024B/hot` | mode=simt op=store bytes=1024 grid=1 num_warps=4 factor=1 | p1=192.8 → **192.8** | 第 1 遍 | 192 / 192 | 0 / 16 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simt/W4/store/4096B/cold` | mode=simt op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=622.0 → **622.0** | 第 1 遍 | 596 / 585 | 0 / 24 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simt/W4/store/4096B/hot` | mode=simt op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=360.1 → **360.1** | 第 1 遍 | 358 / 352 | 0 / 24 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simt/W16/store/4096B/cold` | mode=simt op=store bytes=4096 grid=1 num_warps=16 factor=1 | p1=380.2 → **380.2** | 第 1 遍 | 375 / 364 | 0 / 16 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simt/W16/store/4096B/hot` | mode=simt op=store bytes=4096 grid=1 num_warps=16 factor=1 | p1=271.6 → **271.6** | 第 1 遍 | 269 / 268 | 0 / 16 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simt/W16/store/16384B/cold` | mode=simt op=store bytes=16384 grid=1 num_warps=16 factor=1 | p1=950.5 → **950.5** | 第 1 遍 | 931 / 923 | 0 / 21 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
| `simt/W16/store/16384B/hot` | mode=simt op=store bytes=16384 grid=1 num_warps=16 factor=1 | p1=727.2 → **727.2** | 第 1 遍 | 721 / 714 | 0 / 21 | tt.elementwise_inline_asm,arith.muli,tt.addptr,tt.store,tt.splat |
