# run_20261127_1034：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `simd/load/1024B/g1` | mode=simd op=load bytes=1024 grid=1 num_warps=0 factor=1 I=None elements=256 | p1=406.0 → **406.0** | 第 1 遍 | 376 / 371 |  | - |
| `simd/load/1024B/g2` | mode=simd op=load bytes=1024 grid=2 num_warps=0 factor=1 I=None elements=256 | p1=390.0 → **390.0** | 第 1 遍 | 390 / 387 |  | - |
| `simd/load/1024B/g4` | mode=simd op=load bytes=1024 grid=4 num_warps=0 factor=1 I=None elements=256 | p1=382.5 → **382.5** | 第 1 遍 | 385 / 383 |  | - |
| `simd/load/1024B/g8` | mode=simd op=load bytes=1024 grid=8 num_warps=0 factor=1 I=None elements=256 | p1=392.5 → **392.5** | 第 1 遍 | 393 / 391 |  | - |
| `simd/load/1024B/g16` | mode=simd op=load bytes=1024 grid=16 num_warps=0 factor=1 I=None elements=256 | p1=409.0 → **409.0** | 第 1 遍 | 424 / 418 |  | - |
| `simd/load/1024B/g28` | mode=simd op=load bytes=1024 grid=28 num_warps=0 factor=1 I=None elements=256 | p1=395.5 → **395.5** | 第 1 遍 | 429 / 418 |  | - |
| `simd/load/1024B/g56` | mode=simd op=load bytes=1024 grid=56 num_warps=0 factor=1 I=None elements=256 | p1=416.5 → **416.5** | 第 1 遍 | 453 / 434 |  | - |
| `simd/load/4096B/g1` | mode=simd op=load bytes=4096 grid=1 num_warps=0 factor=1 I=None elements=1024 | p1=400.5 → **400.5** | 第 1 遍 | 393 / 381 |  | - |
| `simd/load/4096B/g2` | mode=simd op=load bytes=4096 grid=2 num_warps=0 factor=1 I=None elements=1024 | p1=407.0 → **407.0** | 第 1 遍 | 411 / 387 |  | - |
| `simd/load/4096B/g4` | mode=simd op=load bytes=4096 grid=4 num_warps=0 factor=1 I=None elements=1024 | p1=426.5 → **426.5** | 第 1 遍 | 433 / 426 |  | - |
| `simd/load/4096B/g8` | mode=simd op=load bytes=4096 grid=8 num_warps=0 factor=1 I=None elements=1024 | p1=415.0 → **415.0** | 第 1 遍 | 442 / 415 |  | - |
| `simd/load/4096B/g16` | mode=simd op=load bytes=4096 grid=16 num_warps=0 factor=1 I=None elements=1024 | p1=436.0 → **436.0** | 第 1 遍 | 463 / 422 |  | - |
| `simd/load/4096B/g28` | mode=simd op=load bytes=4096 grid=28 num_warps=0 factor=1 I=None elements=1024 | p1=430.0 → **430.0** | 第 1 遍 | 485 / 432 |  | - |
| `simd/load/4096B/g56` | mode=simd op=load bytes=4096 grid=56 num_warps=0 factor=1 I=None elements=1024 | p1=450.0 → **450.0** | 第 1 遍 | 556 / 458 |  | - |
| `simd/load/16384B/g1` | mode=simd op=load bytes=16384 grid=1 num_warps=0 factor=1 I=None elements=4096 | p1=468.0 → **468.0** | 第 1 遍 | 453 / 444 |  | - |
| `simd/load/16384B/g2` | mode=simd op=load bytes=16384 grid=2 num_warps=0 factor=1 I=None elements=4096 | p1=498.5 → **498.5** | 第 1 遍 | 501 / 487 |  | - |
| `simd/load/16384B/g4` | mode=simd op=load bytes=16384 grid=4 num_warps=0 factor=1 I=None elements=4096 | p1=534.5 → **534.5** | 第 1 遍 | 548 / 531 |  | - |
| `simd/load/16384B/g8` | mode=simd op=load bytes=16384 grid=8 num_warps=0 factor=1 I=None elements=4096 | p1=552.5 → **552.5** | 第 1 遍 | 602 / 552 |  | - |
| `simd/load/16384B/g16` | mode=simd op=load bytes=16384 grid=16 num_warps=0 factor=1 I=None elements=4096 | p1=588.0 → **588.0** | 第 1 遍 | 615 / 590 |  | - |
| `simd/load/16384B/g28` | mode=simd op=load bytes=16384 grid=28 num_warps=0 factor=1 I=None elements=4096 | p1=596.0 → **596.0** | 第 1 遍 | 661 / 565 |  | - |
| `simd/load/16384B/g56` | mode=simd op=load bytes=16384 grid=56 num_warps=0 factor=1 I=None elements=4096 | p1=690.0 → **690.0** | 第 1 遍 | 701 / 677 |  | - |
| `simd/load/65536B/g1` | mode=simd op=load bytes=65536 grid=1 num_warps=0 factor=1 I=None elements=16384 | p1=764.5 → **764.5** | 第 1 遍 | 745 / 739 |  | - |
| `simd/load/65536B/g2` | mode=simd op=load bytes=65536 grid=2 num_warps=0 factor=1 I=None elements=16384 | p1=782.5 → **782.5** | 第 1 遍 | 774 / 746 |  | - |
| `simd/load/65536B/g4` | mode=simd op=load bytes=65536 grid=4 num_warps=0 factor=1 I=None elements=16384 | p1=1216.5 → **1216.5** | 第 1 遍 | 1219 / 1185 |  | - |
| `simd/load/65536B/g8` | mode=simd op=load bytes=65536 grid=8 num_warps=0 factor=1 I=None elements=16384 | p1=1258.5 → **1258.5** | 第 1 遍 | 1299 / 1288 |  | - |
| `simd/load/65536B/g16` | mode=simd op=load bytes=65536 grid=16 num_warps=0 factor=1 I=None elements=16384 | p1=1675.0 → **1675.0** | 第 1 遍 | 1729 / 1625 |  | - |
| `simd/load/65536B/g28` | mode=simd op=load bytes=65536 grid=28 num_warps=0 factor=1 I=None elements=16384 | p1=2397.0 → **2397.0** | 第 1 遍 | 2578 / 2338 |  | - |
| `simd/load/65536B/g56` | mode=simd op=load bytes=65536 grid=56 num_warps=0 factor=1 I=None elements=16384 | p1=3793.5 → **3793.5** | 第 1 遍 | 4043 / 3153 |  | - |
| `simd/load/131072B/g1` | mode=simd op=load bytes=131072 grid=1 num_warps=0 factor=1 I=None elements=32768 | p1=1215.0 → **1215.0** | 第 1 遍 | 1193 / 1161 |  | - |
| `simd/load/131072B/g2` | mode=simd op=load bytes=131072 grid=2 num_warps=0 factor=1 I=None elements=32768 | p1=1269.0 → **1269.0** | 第 1 遍 | 1271 / 1265 |  | - |
| `simd/load/131072B/g4` | mode=simd op=load bytes=131072 grid=4 num_warps=0 factor=1 I=None elements=32768 | p1=2062.5 → **2062.5** | 第 1 遍 | 2061 / 2017 |  | - |
| `simd/load/131072B/g8` | mode=simd op=load bytes=131072 grid=8 num_warps=0 factor=1 I=None elements=32768 | p1=2361.0 → **2361.0** | 第 1 遍 | 2414 / 2178 |  | - |
| `simd/load/131072B/g16` | mode=simd op=load bytes=131072 grid=16 num_warps=0 factor=1 I=None elements=32768 | p1=3428.5 → **3428.5** | 第 1 遍 | 3482 / 3244 |  | - |
| `simd/load/131072B/g28` | mode=simd op=load bytes=131072 grid=28 num_warps=0 factor=1 I=None elements=32768 | p1=4303.0 → **4303.0** | 第 1 遍 | 4219 / 3967 |  | - |
| `simd/load/131072B/g56` | mode=simd op=load bytes=131072 grid=56 num_warps=0 factor=1 I=None elements=32768 | p1=7439.5 → **7439.5** | 第 1 遍 | 7838 / 6932 |  | - |
| `simd/store/1024B/g1` | mode=simd op=store bytes=1024 grid=1 num_warps=0 factor=1 I=None elements=256 | p1=318.0 → **318.0** | 第 1 遍 | 310 / 301 |  | - |
| `simd/store/1024B/g2` | mode=simd op=store bytes=1024 grid=2 num_warps=0 factor=1 I=None elements=256 | p1=326.5 → **326.5** | 第 1 遍 | 322 / 313 |  | - |
| `simd/store/1024B/g4` | mode=simd op=store bytes=1024 grid=4 num_warps=0 factor=1 I=None elements=256 | p1=334.5 → **334.5** | 第 1 遍 | 327 / 322 |  | - |
| `simd/store/1024B/g8` | mode=simd op=store bytes=1024 grid=8 num_warps=0 factor=1 I=None elements=256 | p1=338.5 → **338.5** | 第 1 遍 | 341 / 332 |  | - |
| `simd/store/1024B/g16` | mode=simd op=store bytes=1024 grid=16 num_warps=0 factor=1 I=None elements=256 | p1=334.0 → **334.0** | 第 1 遍 | 339 / 335 |  | - |
| `simd/store/1024B/g28` | mode=simd op=store bytes=1024 grid=28 num_warps=0 factor=1 I=None elements=256 | p1=337.0 → **337.0** | 第 1 遍 | 357 / 346 |  | - |
| `simd/store/1024B/g56` | mode=simd op=store bytes=1024 grid=56 num_warps=0 factor=1 I=None elements=256 | p1=344.5 → **344.5** | 第 1 遍 | 361 / 359 |  | - |
| `simd/store/4096B/g1` | mode=simd op=store bytes=4096 grid=1 num_warps=0 factor=1 I=None elements=1024 | p1=406.5 → **406.5** | 第 1 遍 | 402 / 386 |  | - |
| `simd/store/4096B/g2` | mode=simd op=store bytes=4096 grid=2 num_warps=0 factor=1 I=None elements=1024 | p1=412.0 → **412.0** | 第 1 遍 | 408 / 406 |  | - |
| `simd/store/4096B/g4` | mode=simd op=store bytes=4096 grid=4 num_warps=0 factor=1 I=None elements=1024 | p1=423.5 → **423.5** | 第 1 遍 | 426 / 420 |  | - |
| `simd/store/4096B/g8` | mode=simd op=store bytes=4096 grid=8 num_warps=0 factor=1 I=None elements=1024 | p1=429.5 → **429.5** | 第 1 遍 | 436 / 426 |  | - |
| `simd/store/4096B/g16` | mode=simd op=store bytes=4096 grid=16 num_warps=0 factor=1 I=None elements=1024 | p1=420.5 → **420.5** | 第 1 遍 | 424 / 420 |  | - |
| `simd/store/4096B/g28` | mode=simd op=store bytes=4096 grid=28 num_warps=0 factor=1 I=None elements=1024 | p1=426.0 → **426.0** | 第 1 遍 | 437 / 430 |  | - |
| `simd/store/4096B/g56` | mode=simd op=store bytes=4096 grid=56 num_warps=0 factor=1 I=None elements=1024 | p1=432.0 → **432.0** | 第 1 遍 | 448 / 444 |  | - |
| `simd/store/16384B/g1` | mode=simd op=store bytes=16384 grid=1 num_warps=0 factor=1 I=None elements=4096 | p1=673.5 → **673.5** | 第 1 遍 | 664 / 661 |  | - |
| `simd/store/16384B/g2` | mode=simd op=store bytes=16384 grid=2 num_warps=0 factor=1 I=None elements=4096 | p1=675.0 → **675.0** | 第 1 遍 | 676 / 670 |  | - |
| `simd/store/16384B/g4` | mode=simd op=store bytes=16384 grid=4 num_warps=0 factor=1 I=None elements=4096 | p1=710.0 → **710.0** | 第 1 遍 | 710 / 697 |  | - |
| `simd/store/16384B/g8` | mode=simd op=store bytes=16384 grid=8 num_warps=0 factor=1 I=None elements=4096 | p1=727.0 → **727.0** | 第 1 遍 | 725 / 711 |  | - |
| `simd/store/16384B/g16` | mode=simd op=store bytes=16384 grid=16 num_warps=0 factor=1 I=None elements=4096 | p1=719.5 → **719.5** | 第 1 遍 | 725 / 717 |  | - |
| `simd/store/16384B/g28` | mode=simd op=store bytes=16384 grid=28 num_warps=0 factor=1 I=None elements=4096 | p1=738.0 → **738.0** | 第 1 遍 | 739 / 733 |  | - |
| `simd/store/16384B/g56` | mode=simd op=store bytes=16384 grid=56 num_warps=0 factor=1 I=None elements=4096 | p1=750.0 → **750.0** | 第 1 遍 | 841 / 712 |  | - |
| `simd/store/65536B/g1` | mode=simd op=store bytes=65536 grid=1 num_warps=0 factor=1 I=None elements=16384 | p1=2206.5 → **2206.5** | 第 1 遍 | 2184 / 2179 |  | - |
| `simd/store/65536B/g2` | mode=simd op=store bytes=65536 grid=2 num_warps=0 factor=1 I=None elements=16384 | p1=2186.0 → **2186.0** | 第 1 遍 | 2203 / 2195 |  | - |
| `simd/store/65536B/g4` | mode=simd op=store bytes=65536 grid=4 num_warps=0 factor=1 I=None elements=16384 | p1=2503.0 → **2503.0** | 第 1 遍 | 2513 / 2504 |  | - |
| `simd/store/65536B/g8` | mode=simd op=store bytes=65536 grid=8 num_warps=0 factor=1 I=None elements=16384 | p1=2523.5 → **2523.5** | 第 1 遍 | 2514 / 2505 |  | - |
| `simd/store/65536B/g16` | mode=simd op=store bytes=65536 grid=16 num_warps=0 factor=1 I=None elements=16384 | p1=2531.0 → **2531.0** | 第 1 遍 | 2548 / 2545 |  | - |
| `simd/store/65536B/g28` | mode=simd op=store bytes=65536 grid=28 num_warps=0 factor=1 I=None elements=16384 | p1=2639.5 → **2639.5** | 第 1 遍 | 2696 / 2691 |  | - |
| `simd/store/65536B/g56` | mode=simd op=store bytes=65536 grid=56 num_warps=0 factor=1 I=None elements=16384 | p1=3095.0 → **3095.0** | 第 1 遍 | 3265 / 2943 |  | - |
| `simd/store/131072B/g1` | mode=simd op=store bytes=131072 grid=1 num_warps=0 factor=1 I=None elements=32768 | p1=4145.5 → **4145.5** | 第 1 遍 | 4105 / 4088 |  | - |
| `simd/store/131072B/g2` | mode=simd op=store bytes=131072 grid=2 num_warps=0 factor=1 I=None elements=32768 | p1=4172.5 → **4172.5** | 第 1 遍 | 4130 / 4115 |  | - |
| `simd/store/131072B/g4` | mode=simd op=store bytes=131072 grid=4 num_warps=0 factor=1 I=None elements=32768 | p1=4834.5 → **4834.5** | 第 1 遍 | 4809 / 4794 |  | - |
| `simd/store/131072B/g8` | mode=simd op=store bytes=131072 grid=8 num_warps=0 factor=1 I=None elements=32768 | p1=4842.0 → **4842.0** | 第 1 遍 | 4847 / 4846 |  | - |
| `simd/store/131072B/g16` | mode=simd op=store bytes=131072 grid=16 num_warps=0 factor=1 I=None elements=32768 | p1=4852.5 → **4852.5** | 第 1 遍 | 4881 / 4875 |  | - |
| `simd/store/131072B/g28` | mode=simd op=store bytes=131072 grid=28 num_warps=0 factor=1 I=None elements=32768 | p1=5153.5 → **5153.5** | 第 1 遍 | 5199 / 5111 |  | - |
| `simd/store/131072B/g56` | mode=simd op=store bytes=131072 grid=56 num_warps=0 factor=1 I=None elements=32768 | p1=7016.0 → **7016.0** | 第 1 遍 | 7030 / 6682 |  | - |
| `simt/W4/load/1024B/g1` | mode=simt op=load bytes=1024 grid=1 num_warps=4 factor=1 I=2 elements=256 | p1=480.0 → **480.0** | 第 1 遍 | 456 / 424 | 0 / 14 | - |
| `simt/W4/load/4096B/g1` | mode=simt op=load bytes=4096 grid=1 num_warps=4 factor=1 I=8 elements=1024 | p1=621.6 → **621.6** | 第 1 遍 | 613 / 608 | 0 / 20 | - |
| `simt/W16/load/4096B/g1` | mode=simt op=load bytes=4096 grid=1 num_warps=16 factor=1 I=2 elements=1024 | p1=590.4 → **590.4** | 第 1 遍 | 584 / 577 | 0 / 14 | - |
| `simt/W16/load/16384B/g1` | mode=simt op=load bytes=16384 grid=1 num_warps=16 factor=1 I=8 elements=4096 | p1=1086.1 → **1086.1** | 第 1 遍 | 1080 / 1073 | 0 / 22 | - |
| `simt/W4/store/1024B/g1` | mode=simt op=store bytes=1024 grid=1 num_warps=4 factor=1 I=2 elements=256 | p1=365.3 → **365.3** | 第 1 遍 | 350 / 339 | 0 / 28 | - |
| `simt/W4/store/4096B/g1` | mode=simt op=store bytes=4096 grid=1 num_warps=4 factor=1 I=8 elements=1024 | p1=686.7 → **686.7** | 第 1 遍 | 675 / 643 | 0 / 42 | - |
| `simt/W16/store/4096B/g1` | mode=simt op=store bytes=4096 grid=1 num_warps=16 factor=1 I=2 elements=1024 | p1=514.8 → **514.8** | 第 1 遍 | 513 / 501 | 0 / 28 | - |
| `simt/W16/store/16384B/g1` | mode=simt op=store bytes=16384 grid=1 num_warps=16 factor=1 I=8 elements=4096 | p1=1076.7 → **1076.7** | 第 1 遍 | 1066 / 1060 | 0 / 38 | - |
