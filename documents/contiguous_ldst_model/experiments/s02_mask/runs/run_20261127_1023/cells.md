# run_20261127_1023：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `M/simd/g1/load/b256_dyn` | mode=simd op=load bytes=256 group=M mask=dyn kind=dyn grid=1 num_warps=None factor=1 n_valid=64 block=64 elements=64 | p1=345.5 → **345.5** | 第 1 遍 | 343 / 337 |  | - |
| `M/simd/g1/load/b256_dyn_other` | mode=simd op=load bytes=256 group=M mask=dyn_other kind=dyn grid=1 num_warps=None factor=1 n_valid=64 block=64 elements=64 | p1=227.0 → **227.0** | 第 1 遍 | 220 / 213 |  | - |
| `M/simd/g1/load/b256_none` | mode=simd op=load bytes=256 group=M mask=none kind=none grid=1 num_warps=None factor=1 n_valid=64 block=64 elements=64 | p1=345.0 → **345.0** | 第 1 遍 | 333 / 327 |  | - |
| `M/simd/g1/load/b256_stat_full` | mode=simd op=load bytes=256 group=M mask=stat_full kind=stat grid=1 num_warps=None factor=1 n_valid=64 block=64 elements=64 | p1=220.5 → **220.5** | 第 1 遍 | 214 / 208 |  | - |
| `M/simd/g1/load/b256_stat_part` | mode=simd op=load bytes=256 group=M mask=stat_part kind=stat grid=1 num_warps=None factor=1 n_valid=32 block=64 elements=64 | p1=258.0 → **258.0** | 第 1 遍 | 249 / 245 |  | - |
| `M/simd/g1/load/b1024_dyn` | mode=simd op=load bytes=1024 group=M mask=dyn kind=dyn grid=1 num_warps=None factor=1 n_valid=256 block=256 elements=256 | p1=378.5 → **378.5** | 第 1 遍 | 376 / 358 |  | - |
| `M/simd/g1/load/b1024_dyn_other` | mode=simd op=load bytes=1024 group=M mask=dyn_other kind=dyn grid=1 num_warps=None factor=1 n_valid=256 block=256 elements=256 | p1=381.5 → **381.5** | 第 1 遍 | 377 / 364 |  | - |
| `M/simd/g1/load/b1024_none` | mode=simd op=load bytes=1024 group=M mask=none kind=none grid=1 num_warps=None factor=1 n_valid=256 block=256 elements=256 | p1=382.5 → **382.5** | 第 1 遍 | 367 / 361 |  | - |
| `M/simd/g1/load/b1024_stat_full` | mode=simd op=load bytes=1024 group=M mask=stat_full kind=stat grid=1 num_warps=None factor=1 n_valid=256 block=256 elements=256 | p1=395.5 → **395.5** | 第 1 遍 | 380 / 375 |  | - |
| `M/simd/g1/load/b1024_stat_part` | mode=simd op=load bytes=1024 group=M mask=stat_part kind=stat grid=1 num_warps=None factor=1 n_valid=128 block=256 elements=256 | p1=285.5 → **285.5** | 第 1 遍 | 280 / 274 |  | - |
| `X/simd/g1/load/b2048_none` | mode=simd op=load bytes=2048 group=X mask=none kind=none grid=1 num_warps=None factor=1 n_valid=512 block=512 elements=512 | p1=379.5 → **379.5** | 第 1 遍 | 366 / 361 |  | - |
| `M/simd/g1/load/b4096_dyn` | mode=simd op=load bytes=4096 group=M mask=dyn kind=dyn grid=1 num_warps=None factor=1 n_valid=1024 block=1024 elements=1024 | p1=417.5 → **417.5** | 第 1 遍 | 400 / 394 |  | - |
| `M/simd/g1/load/b4096_dyn_other` | mode=simd op=load bytes=4096 group=M mask=dyn_other kind=dyn grid=1 num_warps=None factor=1 n_valid=1024 block=1024 elements=1024 | p1=417.0 → **417.0** | 第 1 遍 | 400 / 387 |  | - |
| `M/simd/g1/load/b4096_none` | mode=simd op=load bytes=4096 group=M mask=none kind=none grid=1 num_warps=None factor=1 n_valid=1024 block=1024 elements=1024 | p1=404.5 → **404.5** | 第 1 遍 | 391 / 389 |  | - |
| `M/simd/g1/load/b4096_stat_full` | mode=simd op=load bytes=4096 group=M mask=stat_full kind=stat grid=1 num_warps=None factor=1 n_valid=1024 block=1024 elements=1024 | p1=394.0 → **394.0** | 第 1 遍 | 388 / 381 |  | - |
| `M/simd/g1/load/b4096_stat_part` | mode=simd op=load bytes=4096 group=M mask=stat_part kind=stat grid=1 num_warps=None factor=1 n_valid=512 block=1024 elements=1024 | p1=426.5 → **426.5** | 第 1 遍 | 415 / 410 |  | - |
| `X/simd/g1/load/b4096_none` | mode=simd op=load bytes=4096 group=X mask=none kind=none grid=1 num_warps=None factor=1 n_valid=1024 block=1024 elements=1024 | p1=410.0 → **410.0** | 第 1 遍 | 386 / 376 |  | - |
| `M/simd/g1/load/b16384_dyn` | mode=simd op=load bytes=16384 group=M mask=dyn kind=dyn grid=1 num_warps=None factor=1 n_valid=4096 block=4096 elements=4096 | p1=487.0 → **487.0** | 第 1 遍 | 465 / 456 |  | - |
| `M/simd/g1/load/b16384_dyn_other` | mode=simd op=load bytes=16384 group=M mask=dyn_other kind=dyn grid=1 num_warps=None factor=1 n_valid=4096 block=4096 elements=4096 | p1=499.0 → **499.0** | 第 1 遍 | 482 / 465 |  | - |
| `M/simd/g1/load/b16384_none` | mode=simd op=load bytes=16384 group=M mask=none kind=none grid=1 num_warps=None factor=1 n_valid=4096 block=4096 elements=4096 | p1=461.5 → **461.5** | 第 1 遍 | 454 / 436 |  | - |
| `M/simd/g1/load/b16384_stat_full` | mode=simd op=load bytes=16384 group=M mask=stat_full kind=stat grid=1 num_warps=None factor=1 n_valid=4096 block=4096 elements=4096 | p1=484.5 → **484.5** | 第 1 遍 | 465 / 451 |  | - |
| `M/simd/g1/load/b16384_stat_part` | mode=simd op=load bytes=16384 group=M mask=stat_part kind=stat grid=1 num_warps=None factor=1 n_valid=2048 block=4096 elements=4096 | p1=506.0 → **506.0** | 第 1 遍 | 484 / 471 |  | - |
| `X/simd/g1/load/b16384_stat_part4` | mode=simd op=load bytes=16384 group=X mask=stat_part4 kind=stat grid=1 num_warps=None factor=1 n_valid=1024 block=4096 elements=4096 | p1=500.0 → **500.0** | 第 1 遍 | 499 / 477 |  | - |
| `M/simd/g1/store/b256_dyn` | mode=simd op=store bytes=256 group=M mask=dyn kind=dyn grid=1 num_warps=None factor=1 n_valid=64 block=64 elements=64 | p1=211.0 → **211.0** | 第 1 遍 | 158 / 151 |  | - |
| `M/simd/g1/store/b256_none` | mode=simd op=store bytes=256 group=M mask=none kind=none grid=1 num_warps=None factor=1 n_valid=64 block=64 elements=64 | p1=222.5 → **222.5** | 第 1 遍 | 174 / 165 |  | - |
| `M/simd/g1/store/b256_stat_full` | mode=simd op=store bytes=256 group=M mask=stat_full kind=stat grid=1 num_warps=None factor=1 n_valid=64 block=64 elements=64 | p1=228.5 → **228.5** | 第 1 遍 | 178 / 164 |  | - |
| `M/simd/g1/store/b256_stat_part` | mode=simd op=store bytes=256 group=M mask=stat_part kind=stat grid=1 num_warps=None factor=1 n_valid=32 block=64 elements=64 | p1=221.5 → **221.5** | 第 1 遍 | 166 / 160 |  | - |
| `M/simd/g1/store/b1024_dyn` | mode=simd op=store bytes=1024 group=M mask=dyn kind=dyn grid=1 num_warps=None factor=1 n_valid=256 block=256 elements=256 | p1=315.0 → **315.0** | 第 1 遍 | 308 / 299 |  | - |
| `M/simd/g1/store/b1024_none` | mode=simd op=store bytes=1024 group=M mask=none kind=none grid=1 num_warps=None factor=1 n_valid=256 block=256 elements=256 | p1=312.5 → **312.5** | 第 1 遍 | 310 / 303 |  | - |
| `M/simd/g1/store/b1024_stat_full` | mode=simd op=store bytes=1024 group=M mask=stat_full kind=stat grid=1 num_warps=None factor=1 n_valid=256 block=256 elements=256 | p1=337.5 → **337.5** | 第 1 遍 | 325 / 308 |  | - |
| `M/simd/g1/store/b1024_stat_part` | mode=simd op=store bytes=1024 group=M mask=stat_part kind=stat grid=1 num_warps=None factor=1 n_valid=128 block=256 elements=256 | p1=207.5 → **207.5** | 第 1 遍 | 200 / 193 |  | - |
| `X/simd/g1/store/b2048_none` | mode=simd op=store bytes=2048 group=X mask=none kind=none grid=1 num_warps=None factor=1 n_valid=512 block=512 elements=512 | p1=344.0 → **344.0** | 第 1 遍 | 333 / 324 |  | - |
| `M/simd/g1/store/b4096_dyn` | mode=simd op=store bytes=4096 group=M mask=dyn kind=dyn grid=1 num_warps=None factor=1 n_valid=1024 block=1024 elements=1024 | p1=405.0 → **405.0** | 第 1 遍 | 398 / 387 |  | - |
| `M/simd/g1/store/b4096_none` | mode=simd op=store bytes=4096 group=M mask=none kind=none grid=1 num_warps=None factor=1 n_valid=1024 block=1024 elements=1024 | p1=411.5 → **411.5** | 第 1 遍 | 397 / 393 |  | - |
| `M/simd/g1/store/b4096_stat_full` | mode=simd op=store bytes=4096 group=M mask=stat_full kind=stat grid=1 num_warps=None factor=1 n_valid=1024 block=1024 elements=1024 | p1=411.5 → **411.5** | 第 1 遍 | 395 / 392 |  | - |
| `M/simd/g1/store/b4096_stat_part` | mode=simd op=store bytes=4096 group=M mask=stat_part kind=stat grid=1 num_warps=None factor=1 n_valid=512 block=1024 elements=1024 | p1=404.0 → **404.0** | 第 1 遍 | 402 / 394 |  | - |
| `X/simd/g1/store/b4096_none` | mode=simd op=store bytes=4096 group=X mask=none kind=none grid=1 num_warps=None factor=1 n_valid=1024 block=1024 elements=1024 | p1=422.5 → **422.5** | 第 1 遍 | 417 / 402 |  | - |
| `M/simd/g1/store/b16384_dyn` | mode=simd op=store bytes=16384 group=M mask=dyn kind=dyn grid=1 num_warps=None factor=1 n_valid=4096 block=4096 elements=4096 | p1=664.0 → **664.0** | 第 1 遍 | 658 / 656 |  | - |
| `M/simd/g1/store/b16384_none` | mode=simd op=store bytes=16384 group=M mask=none kind=none grid=1 num_warps=None factor=1 n_valid=4096 block=4096 elements=4096 | p1=682.5 → **682.5** | 第 1 遍 | 673 / 665 |  | - |
| `M/simd/g1/store/b16384_stat_full` | mode=simd op=store bytes=16384 group=M mask=stat_full kind=stat grid=1 num_warps=None factor=1 n_valid=4096 block=4096 elements=4096 | p1=674.5 → **674.5** | 第 1 遍 | 668 / 664 |  | - |
| `M/simd/g1/store/b16384_stat_part` | mode=simd op=store bytes=16384 group=M mask=stat_part kind=stat grid=1 num_warps=None factor=1 n_valid=2048 block=4096 elements=4096 | p1=658.0 → **658.0** | 第 1 遍 | 653 / 651 |  | - |
| `X/simd/g1/store/b16384_stat_part4` | mode=simd op=store bytes=16384 group=X mask=stat_part4 kind=stat grid=1 num_warps=None factor=1 n_valid=1024 block=4096 elements=4096 | p1=655.5 → **655.5** | 第 1 遍 | 649 / 649 |  | - |
| `M/simt/g1/store/b1024_stat_full` | mode=simt op=store bytes=1024 group=M mask=stat_full kind=stat grid=1 num_warps=4 factor=1 I=2 n_valid=256 block=256 elements=256 | p1=348.7 → **348.7** | 第 1 遍 | 347 / 331 | 0 / 28 | - |
| `M/simt/g1/store/b1024_stat_part` | mode=simt op=store bytes=1024 group=M mask=stat_part kind=stat grid=1 num_warps=4 factor=1 I=2 n_valid=128 block=256 elements=256 | p1=358.9 → **358.9** | 第 1 遍 | 350 / 335 | 0 / 28 | - |
| `X/simt/g1/store/b2048_none` | mode=simt op=store bytes=2048 group=X mask=none kind=none grid=1 num_warps=4 factor=1 I=4 n_valid=512 block=512 elements=512 | p1=631.8 → **631.8** | 第 1 遍 | 605 / 587 | 0 / 32 | - |
| `M/simt/g1/store/b4096_dyn` | mode=simt op=store bytes=4096 group=M mask=dyn kind=dyn grid=1 num_warps=4 factor=1 I=8 n_valid=1024 block=1024 elements=1024 | p1=722.4 → **722.4** | 第 1 遍 | 714 / 647 | 0 / 43 | - |
| `M/simt/g1/store/b4096_none` | mode=simt op=store bytes=4096 group=M mask=none kind=none grid=1 num_warps=4 factor=1 I=8 n_valid=1024 block=1024 elements=1024 | p1=675.1 → **675.1** | 第 1 遍 | 646 / 613 | 0 / 42 | - |
| `M/simt/g1/store/b4096_stat_full` | mode=simt op=store bytes=4096 group=M mask=stat_full kind=stat grid=1 num_warps=4 factor=1 I=8 n_valid=1024 block=1024 elements=1024 | p1=660.1 → **660.1** | 第 1 遍 | 631 / 614 | 0 / 42 | - |
| `M/simt/g1/store/b4096_stat_part` | mode=simt op=store bytes=4096 group=M mask=stat_part kind=stat grid=1 num_warps=4 factor=1 I=8 n_valid=512 block=1024 elements=1024 | p1=636.3 → **636.3** | 第 1 遍 | 608 / 573 | 0 / 36 | - |
| `X/simt/g1/store/b4096_none` | mode=simt op=store bytes=4096 group=X mask=none kind=none grid=1 num_warps=16 factor=1 I=2 n_valid=1024 block=1024 elements=1024 | p1=515.6 → **515.6** | 第 1 遍 | 511 / 497 | 0 / 28 | - |
| `M/simt/g1/store/b16384_dyn` | mode=simt op=store bytes=16384 group=M mask=dyn kind=dyn grid=1 num_warps=16 factor=1 I=8 n_valid=4096 block=4096 elements=4096 | p1=1512.6 → **1512.6** | 第 1 遍 | 1478 / 1406 | 0 / 43 | - |
| `M/simt/g1/store/b16384_none` | mode=simt op=store bytes=16384 group=M mask=none kind=none grid=1 num_warps=16 factor=1 I=8 n_valid=4096 block=4096 elements=4096 | p1=1114.2 → **1114.2** | 第 1 遍 | 1105 / 1088 | 0 / 38 | - |
| `M/simt/g1/store/b16384_stat_full` | mode=simt op=store bytes=16384 group=M mask=stat_full kind=stat grid=1 num_warps=16 factor=1 I=8 n_valid=4096 block=4096 elements=4096 | p1=1101.5 → **1101.5** | 第 1 遍 | 1079 / 1060 | 0 / 38 | - |
| `M/simt/g1/store/b16384_stat_part` | mode=simt op=store bytes=16384 group=M mask=stat_part kind=stat grid=1 num_warps=16 factor=1 I=8 n_valid=2048 block=4096 elements=4096 | p1=847.3 → **847.3** | 第 1 遍 | 834 / 827 | 0 / 36 | - |
| `X/simt/g1/store/b16384_stat_part4` | mode=simt op=store bytes=16384 group=X mask=stat_part4 kind=stat grid=1 num_warps=16 factor=1 I=8 n_valid=1024 block=4096 elements=4096 | p1=779.2 → **779.2** | 第 1 遍 | 698 / 680 | 0 / 36 | - |
