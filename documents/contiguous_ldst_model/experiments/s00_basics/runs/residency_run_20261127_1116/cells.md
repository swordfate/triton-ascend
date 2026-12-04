# residency_run_20261127_1116：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `simd/W4/load/1024B/cold` | mode=simd op=load bytes=1024 grid=1 num_warps=4 factor=1 | p1=414.0 → **414.0** | 第 1 遍 | 395 / 368 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/W4/load/1024B/hot` | mode=simd op=load bytes=1024 grid=1 num_warps=4 factor=1 | p1=122.0 → **122.0** | 第 1 遍 | 122 / 122 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/W4/load/4096B/cold` | mode=simd op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=407.5 → **407.5** | 第 1 遍 | 390 / 372 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/W4/load/4096B/hot` | mode=simd op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=126.0 → **126.0** | 第 1 遍 | 125 / 125 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/W4/load/16384B/cold` | mode=simd op=load bytes=16384 grid=1 num_warps=4 factor=1 | p1=469.0 → **469.0** | 第 1 遍 | 464 / 446 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/W4/load/16384B/hot` | mode=simd op=load bytes=16384 grid=1 num_warps=4 factor=1 | p1=187.0 → **187.0** | 第 1 遍 | 186 / 185 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/W4/load/65536B/cold` | mode=simd op=load bytes=65536 grid=1 num_warps=4 factor=1 | p1=820.5 → **820.5** | 第 1 遍 | 792 / 760 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/W4/load/65536B/hot` | mode=simd op=load bytes=65536 grid=1 num_warps=4 factor=1 | p1=485.0 → **485.0** | 第 1 遍 | 485 / 484 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/W4/load/131072B/cold` | mode=simd op=load bytes=131072 grid=1 num_warps=4 factor=1 | p1=1238.5 → **1238.5** | 第 1 遍 | 1199 / 1186 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/W4/load/131072B/hot` | mode=simd op=load bytes=131072 grid=1 num_warps=4 factor=1 | p1=884.5 → **884.5** | 第 1 遍 | 883 / 883 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simd/W4/store/1024B/cold` | mode=simd op=store bytes=1024 grid=1 num_warps=4 factor=1 | p1=223.0 → **223.0** | 第 1 遍 | 219 / 201 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/W4/store/1024B/hot` | mode=simd op=store bytes=1024 grid=1 num_warps=4 factor=1 | p1=100.5 → **100.5** | 第 1 遍 | 100 / 100 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/W4/store/4096B/cold` | mode=simd op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=229.0 → **229.0** | 第 1 遍 | 224 / 219 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/W4/store/4096B/hot` | mode=simd op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=102.0 → **102.0** | 第 1 遍 | 102 / 102 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/W4/store/16384B/cold` | mode=simd op=store bytes=16384 grid=1 num_warps=4 factor=1 | p1=234.0 → **234.0** | 第 1 遍 | 233 / 230 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/W4/store/16384B/hot` | mode=simd op=store bytes=16384 grid=1 num_warps=4 factor=1 | p1=156.0 → **156.0** | 第 1 遍 | 156 / 155 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/W4/store/65536B/cold` | mode=simd op=store bytes=65536 grid=1 num_warps=4 factor=1 | p1=481.0 → **481.0** | 第 1 遍 | 477 / 473 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/W4/store/65536B/hot` | mode=simd op=store bytes=65536 grid=1 num_warps=4 factor=1 | p1=386.5 → **386.5** | 第 1 遍 | 386 / 386 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/W4/store/131072B/cold` | mode=simd op=store bytes=131072 grid=1 num_warps=4 factor=1 | p1=788.0 → **788.0** | 第 1 遍 | 785 / 777 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simd/W4/store/131072B/hot` | mode=simd op=store bytes=131072 grid=1 num_warps=4 factor=1 | p1=697.0 → **697.0** | 第 1 遍 | 696 / 696 |  | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W4/load/1024B/cold` | mode=simt op=load bytes=1024 grid=1 num_warps=4 factor=1 | p1=481.4 → **481.4** | 第 1 遍 | 467 / 425 | 0 / 14 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/W4/load/1024B/hot` | mode=simt op=load bytes=1024 grid=1 num_warps=4 factor=1 | p1=225.0 → **225.0** | 第 1 遍 | 224 / 223 | 0 / 14 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/W4/load/4096B/cold` | mode=simt op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=606.2 → **606.2** | 第 1 遍 | 602 / 596 | 0 / 20 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/W4/load/4096B/hot` | mode=simt op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=349.8 → **349.8** | 第 1 遍 | 349 / 347 | 0 / 20 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/W16/load/4096B/cold` | mode=simt op=load bytes=4096 grid=1 num_warps=16 factor=1 | p1=586.3 → **586.3** | 第 1 遍 | 582 / 562 | 0 / 14 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/W16/load/4096B/hot` | mode=simt op=load bytes=4096 grid=1 num_warps=16 factor=1 | p1=316.9 → **316.9** | 第 1 遍 | 317 / 313 | 0 / 14 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/W16/load/16384B/cold` | mode=simt op=load bytes=16384 grid=1 num_warps=16 factor=1 | p1=1077.9 → **1077.9** | 第 1 遍 | 1066 / 1059 | 0 / 22 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/W16/load/16384B/hot` | mode=simt op=load bytes=16384 grid=1 num_warps=16 factor=1 | p1=840.0 → **840.0** | 第 1 遍 | 839 / 838 | 0 / 22 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.load |
| `simt/W4/store/1024B/cold` | mode=simt op=store bytes=1024 grid=1 num_warps=4 factor=1 | p1=271.8 → **271.8** | 第 1 遍 | 261 / 253 | 0 / 15 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W4/store/1024B/hot` | mode=simt op=store bytes=1024 grid=1 num_warps=4 factor=1 | p1=165.4 → **165.4** | 第 1 遍 | 160 / 156 | 0 / 15 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W4/store/4096B/cold` | mode=simt op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=531.9 → **531.9** | 第 1 遍 | 525 / 498 | 0 / 23 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W4/store/4096B/hot` | mode=simt op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=250.4 → **250.4** | 第 1 遍 | 244 / 239 | 0 / 23 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W16/store/4096B/cold` | mode=simt op=store bytes=4096 grid=1 num_warps=16 factor=1 | p1=294.8 → **294.8** | 第 1 遍 | 287 / 285 | 0 / 15 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W16/store/4096B/hot` | mode=simt op=store bytes=4096 grid=1 num_warps=16 factor=1 | p1=178.1 → **178.1** | 第 1 遍 | 177 / 171 | 0 / 15 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W16/store/16384B/cold` | mode=simt op=store bytes=16384 grid=1 num_warps=16 factor=1 | p1=744.7 → **744.7** | 第 1 遍 | 732 / 702 | 0 / 19 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
| `simt/W16/store/16384B/hot` | mode=simt op=store bytes=16384 grid=1 num_warps=16 factor=1 | p1=475.0 → **475.0** | 第 1 遍 | 472 / 467 | 0 / 19 | tt.elementwise_inline_asm,tt.splat,tt.addptr,tt.store |
