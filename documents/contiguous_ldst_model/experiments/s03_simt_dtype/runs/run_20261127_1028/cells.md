# run_20261127_1028：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `A/g1/load/e512_bf16_w2` | mode=simt op=load dtype=bf16 bytes=1024 group=A grid=1 num_warps=2 factor=1 I=8 elements=512 | p1=482.8 → **482.8** | 第 1 遍 | 473 / 455 | 0 / 16 | - |
| `A/g1/load/e2048_bf16_w8` | mode=simt op=load dtype=bf16 bytes=4096 group=A grid=1 num_warps=8 factor=1 I=8 elements=2048 | p1=623.0 → **623.0** | 第 1 遍 | 611 / 606 | 0 / 16 | - |
| `A/g1/load/e8192_bf16_w16` | mode=simt op=load dtype=bf16 bytes=16384 group=A grid=1 num_warps=16 factor=1 I=16 elements=8192 | p1=1086.4 → **1086.4** | 第 1 遍 | 1064 / 1060 | 0 / 22 | - |
| `B/g1/load/e128_fp16_w4` | mode=simt op=load dtype=fp16 bytes=256 group=B grid=1 num_warps=4 factor=1 I=1 elements=128 | p1=396.0 → **396.0** | 第 1 遍 | 387 / 376 | 0 / 14 | - |
| `B/g1/load/e256_fp16_w4` | mode=simt op=load dtype=fp16 bytes=512 group=B grid=1 num_warps=4 factor=1 I=2 elements=256 | p1=433.4 → **433.4** | 第 1 遍 | 431 / 414 | 0 / 16 | - |
| `A/g1/load/e512_fp16_w2` | mode=simt op=load dtype=fp16 bytes=1024 group=A grid=1 num_warps=2 factor=1 I=8 elements=512 | p1=472.0 → **472.0** | 第 1 遍 | 464 / 423 | 0 / 18 | - |
| `B/g1/load/e512_fp16_w4` | mode=simt op=load dtype=fp16 bytes=1024 group=B grid=1 num_warps=4 factor=1 I=4 elements=512 | p1=451.4 → **451.4** | 第 1 遍 | 447 / 444 | 0 / 16 | - |
| `B/g1/load/e1024_fp16_w4` | mode=simt op=load dtype=fp16 bytes=2048 group=B grid=1 num_warps=4 factor=1 I=8 elements=1024 | p1=504.1 → **504.1** | 第 1 遍 | 497 / 479 | 0 / 18 | - |
| `A/g1/load/e2048_fp16_w8` | mode=simt op=load dtype=fp16 bytes=4096 group=A grid=1 num_warps=8 factor=1 I=8 elements=2048 | p1=555.1 → **555.1** | 第 1 遍 | 534 / 525 | 0 / 18 | - |
| `A/g1/load/e8192_fp16_w16` | mode=simt op=load dtype=fp16 bytes=16384 group=A grid=1 num_warps=16 factor=1 I=16 elements=8192 | p1=826.3 → **826.3** | 第 1 遍 | 818 / 815 | 0 / 24 | - |
| `B/g1/load/e128_fp32_w4` | mode=simt op=load dtype=fp32 bytes=512 group=B grid=1 num_warps=4 factor=1 I=1 elements=128 | p1=471.2 → **471.2** | 第 1 遍 | 466 / 450 | 0 / 14 | - |
| `A/g1/load/e256_fp32_w2` | mode=simt op=load dtype=fp32 bytes=1024 group=A grid=1 num_warps=2 factor=1 I=4 elements=256 | p1=469.8 → **469.8** | 第 1 遍 | 457 / 429 | 0 / 16 | - |
| `B/g1/load/e256_fp32_w4` | mode=simt op=load dtype=fp32 bytes=1024 group=B grid=1 num_warps=4 factor=1 I=2 elements=256 | p1=493.8 → **493.8** | 第 1 遍 | 478 / 474 | 0 / 14 | - |
| `B/g1/load/e512_fp32_w4` | mode=simt op=load dtype=fp32 bytes=2048 group=B grid=1 num_warps=4 factor=1 I=4 elements=512 | p1=534.3 → **534.3** | 第 1 遍 | 525 / 506 | 0 / 16 | - |
| `A/g1/load/e1024_fp32_w8` | mode=simt op=load dtype=fp32 bytes=4096 group=A grid=1 num_warps=8 factor=1 I=4 elements=1024 | p1=611.2 → **611.2** | 第 1 遍 | 599 / 591 | 0 / 16 | - |
| `B/g1/load/e1024_fp32_w4` | mode=simt op=load dtype=fp32 bytes=4096 group=B grid=1 num_warps=4 factor=1 I=8 elements=1024 | p1=625.7 → **625.7** | 第 1 遍 | 609 / 600 | 0 / 20 | - |
| `A/g1/load/e4096_fp32_w16` | mode=simt op=load dtype=fp32 bytes=16384 group=A grid=1 num_warps=16 factor=1 I=8 elements=4096 | p1=1090.9 → **1090.9** | 第 1 遍 | 1077 / 1066 | 0 / 22 | - |
| `B/g1/load/e128_int8_w4` | mode=simt op=load dtype=int8 bytes=128 group=B grid=1 num_warps=4 factor=1 I=1 elements=128 | p1=401.5 → **401.5** | 第 1 遍 | 396 / 381 | 0 / 16 | - |
| `B/g1/load/e256_int8_w4` | mode=simt op=load dtype=int8 bytes=256 group=B grid=1 num_warps=4 factor=1 I=2 elements=256 | p1=390.2 → **390.2** | 第 1 遍 | 388 / 377 | 0 / 16 | - |
| `B/g1/load/e512_int8_w4` | mode=simt op=load dtype=int8 bytes=512 group=B grid=1 num_warps=4 factor=1 I=4 elements=512 | p1=452.0 → **452.0** | 第 1 遍 | 403 / 350 | 0 / 16 | - |
| `A/g1/load/e1024_int8_w2` | mode=simt op=load dtype=int8 bytes=1024 group=A grid=1 num_warps=2 factor=1 I=16 elements=1024 | p1=484.6 → **484.6** | 第 1 遍 | 476 / 463 | 0 / 18 | - |
| `B/g1/load/e1024_int8_w4` | mode=simt op=load dtype=int8 bytes=1024 group=B grid=1 num_warps=4 factor=1 I=8 elements=1024 | p1=472.1 → **472.1** | 第 1 遍 | 456 / 427 | 0 / 16 | - |
| `A/g1/load/e4096_int8_w8` | mode=simt op=load dtype=int8 bytes=4096 group=A grid=1 num_warps=8 factor=1 I=16 elements=4096 | p1=647.1 → **647.1** | 第 1 遍 | 636 / 624 | 0 / 18 | - |
| `A/g1/load/e16384_int8_w16` | mode=simt op=load dtype=int8 bytes=16384 group=A grid=1 num_warps=16 factor=1 I=32 elements=16384 | p1=1253.2 → **1253.2** | 第 1 遍 | 1237 / 1233 | 0 / 22 | - |
| `A/g1/load/e128_int64_w2` | mode=simt op=load dtype=int64 bytes=1024 group=A grid=1 num_warps=2 factor=1 I=2 elements=128 | p1=481.0 → **481.0** | 第 1 遍 | 471 / 463 | 0 / 16 | - |
| `B/g1/load/e128_int64_w4` | mode=simt op=load dtype=int64 bytes=1024 group=B grid=1 num_warps=4 factor=1 I=1 elements=128 | p1=494.1 → **494.1** | 第 1 遍 | 475 / 454 | 0 / 14 | - |
| `B/g1/load/e256_int64_w4` | mode=simt op=load dtype=int64 bytes=2048 group=B grid=1 num_warps=4 factor=1 I=2 elements=256 | p1=537.6 → **537.6** | 第 1 遍 | 529 / 513 | 0 / 16 | - |
| `A/g1/load/e512_int64_w8` | mode=simt op=load dtype=int64 bytes=4096 group=A grid=1 num_warps=8 factor=1 I=2 elements=512 | p1=630.8 → **630.8** | 第 1 遍 | 600 / 599 | 0 / 16 | - |
| `B/g1/load/e512_int64_w4` | mode=simt op=load dtype=int64 bytes=4096 group=B grid=1 num_warps=4 factor=1 I=4 elements=512 | p1=616.8 → **616.8** | 第 1 遍 | 609 / 601 | 0 / 20 | - |
| `B/g1/load/e1024_int64_w4` | mode=simt op=load dtype=int64 bytes=8192 group=B grid=1 num_warps=4 factor=1 I=8 elements=1024 | p1=838.9 → **838.9** | 第 1 遍 | 793 / 786 | 0 / 28 | - |
| `A/g1/load/e2048_int64_w16` | mode=simt op=load dtype=int64 bytes=16384 group=A grid=1 num_warps=16 factor=1 I=4 elements=2048 | p1=1071.3 → **1071.3** | 第 1 遍 | 1064 / 1047 | 0 / 22 | - |
| `A/g1/store/e512_bf16_w2` | mode=simt op=store dtype=bf16 bytes=1024 group=A grid=1 num_warps=2 factor=1 I=8 elements=512 | p1=522.3 → **522.3** | 第 1 遍 | 491 / 476 | 0 / 40 | - |
| `A/g1/store/e2048_bf16_w8` | mode=simt op=store dtype=bf16 bytes=4096 group=A grid=1 num_warps=8 factor=1 I=8 elements=2048 | p1=677.6 → **677.6** | 第 1 遍 | 658 / 638 | 0 / 40 | - |
| `A/g1/store/e8192_bf16_w16` | mode=simt op=store dtype=bf16 bytes=16384 group=A grid=1 num_warps=16 factor=1 I=16 elements=8192 | p1=1405.8 → **1405.8** | 第 1 遍 | 1379 / 1370 | 0 / 51 | - |
| `B/g1/store/e128_fp16_w4` | mode=simt op=store dtype=fp16 bytes=256 group=B grid=1 num_warps=4 factor=1 I=1 elements=128 | p1=341.8 → **341.8** | 第 1 遍 | 235 / 230 | 0 / 24 | - |
| `B/g1/store/e256_fp16_w4` | mode=simt op=store dtype=fp16 bytes=512 group=B grid=1 num_warps=4 factor=1 I=2 elements=256 | p1=290.9 → **290.9** | 第 1 遍 | 239 / 227 | 0 / 28 | - |
| `A/g1/store/e512_fp16_w2` | mode=simt op=store dtype=fp16 bytes=1024 group=A grid=1 num_warps=2 factor=1 I=8 elements=512 | p1=537.7 → **537.7** | 第 1 遍 | 504 / 482 | 0 / 40 | - |
| `B/g1/store/e512_fp16_w4` | mode=simt op=store dtype=fp16 bytes=1024 group=B grid=1 num_warps=4 factor=1 I=4 elements=512 | p1=549.2 → **549.2** | 第 1 遍 | 521 / 503 | 0 / 32 | - |
| `B/g1/store/e1024_fp16_w4` | mode=simt op=store dtype=fp16 bytes=2048 group=B grid=1 num_warps=4 factor=1 I=8 elements=1024 | p1=577.2 → **577.2** | 第 1 遍 | 553 / 526 | 0 / 40 | - |
| `A/g1/store/e2048_fp16_w8` | mode=simt op=store dtype=fp16 bytes=4096 group=A grid=1 num_warps=8 factor=1 I=8 elements=2048 | p1=677.6 → **677.6** | 第 1 遍 | 664 / 649 | 0 / 40 | - |
| `A/g1/store/e8192_fp16_w16` | mode=simt op=store dtype=fp16 bytes=16384 group=A grid=1 num_warps=16 factor=1 I=16 elements=8192 | p1=1445.5 → **1445.5** | 第 1 遍 | 1428 / 1420 | 0 / 56 | - |
| `B/g1/store/e128_fp32_w4` | mode=simt op=store dtype=fp32 bytes=512 group=B grid=1 num_warps=4 factor=1 I=1 elements=128 | p1=291.8 → **291.8** | 第 1 遍 | 247 / 225 | 0 / 24 | - |
| `A/g1/store/e256_fp32_w2` | mode=simt op=store dtype=fp32 bytes=1024 group=A grid=1 num_warps=2 factor=1 I=4 elements=256 | p1=470.4 → **470.4** | 第 1 遍 | 464 / 452 | 0 / 32 | - |
| `B/g1/store/e256_fp32_w4` | mode=simt op=store dtype=fp32 bytes=1024 group=B grid=1 num_warps=4 factor=1 I=2 elements=256 | p1=372.5 → **372.5** | 第 1 遍 | 364 / 350 | 0 / 28 | - |
| `B/g1/store/e512_fp32_w4` | mode=simt op=store dtype=fp32 bytes=2048 group=B grid=1 num_warps=4 factor=1 I=4 elements=512 | p1=656.4 → **656.4** | 第 1 遍 | 630 / 597 | 0 / 32 | - |
| `A/g1/store/e1024_fp32_w8` | mode=simt op=store dtype=fp32 bytes=4096 group=A grid=1 num_warps=8 factor=1 I=4 elements=1024 | p1=673.1 → **673.1** | 第 1 遍 | 660 / 650 | 0 / 32 | - |
| `B/g1/store/e1024_fp32_w4` | mode=simt op=store dtype=fp32 bytes=4096 group=B grid=1 num_warps=4 factor=1 I=8 elements=1024 | p1=673.8 → **673.8** | 第 1 遍 | 666 / 646 | 0 / 42 | - |
| `A/g1/store/e4096_fp32_w16` | mode=simt op=store dtype=fp32 bytes=16384 group=A grid=1 num_warps=16 factor=1 I=8 elements=4096 | p1=1104.4 → **1104.4** | 第 1 遍 | 1086 / 1051 | 0 / 38 | - |
| `B/g1/store/e128_int8_w4` | mode=simt op=store dtype=int8 bytes=128 group=B grid=1 num_warps=4 factor=1 I=1 elements=128 | p1=166.6 → **166.6** | 第 1 遍 | 108 / 104 | 0 / 14 | - |
| `B/g1/store/e256_int8_w4` | mode=simt op=store dtype=int8 bytes=256 group=B grid=1 num_warps=4 factor=1 I=2 elements=256 | p1=242.8 → **242.8** | 第 1 遍 | 133 / 120 | 0 / 14 | - |
| `B/g1/store/e512_int8_w4` | mode=simt op=store dtype=int8 bytes=512 group=B grid=1 num_warps=4 factor=1 I=4 elements=512 | p1=196.5 → **196.5** | 第 1 遍 | 140 / 130 | 0 / 14 | - |
| `A/g1/store/e1024_int8_w2` | mode=simt op=store dtype=int8 bytes=1024 group=A grid=1 num_warps=2 factor=1 I=16 elements=1024 | p1=373.9 → **373.9** | 第 1 遍 | 366 / 361 | 0 / 24 | - |
| `B/g1/store/e1024_int8_w4` | mode=simt op=store dtype=int8 bytes=1024 group=B grid=1 num_warps=4 factor=1 I=8 elements=1024 | p1=267.1 → **267.1** | 第 1 遍 | 261 / 258 | 0 / 17 | - |
| `A/g1/store/e4096_int8_w8` | mode=simt op=store dtype=int8 bytes=4096 group=A grid=1 num_warps=8 factor=1 I=16 elements=4096 | p1=540.6 → **540.6** | 第 1 遍 | 483 / 470 | 0 / 24 | - |
| `A/g1/store/e16384_int8_w16` | mode=simt op=store dtype=int8 bytes=16384 group=A grid=1 num_warps=16 factor=1 I=32 elements=16384 | p1=768.5 → **768.5** | 第 1 遍 | 753 / 721 | 0 / 19 | - |
| `A/g1/store/e128_int64_w2` | mode=simt op=store dtype=int64 bytes=1024 group=A grid=1 num_warps=2 factor=1 I=2 elements=128 | p1=410.1 → **410.1** | 第 1 遍 | 378 / 356 | 0 / 16 | - |
| `B/g1/store/e128_int64_w4` | mode=simt op=store dtype=int64 bytes=1024 group=B grid=1 num_warps=4 factor=1 I=1 elements=128 | p1=276.6 → **276.6** | 第 1 遍 | 265 / 258 | 0 / 13 | - |
| `B/g1/store/e256_int64_w4` | mode=simt op=store dtype=int64 bytes=2048 group=B grid=1 num_warps=4 factor=1 I=2 elements=256 | p1=532.1 → **532.1** | 第 1 遍 | 517 / 501 | 0 / 16 | - |
| `A/g1/store/e512_int64_w8` | mode=simt op=store dtype=int64 bytes=4096 group=A grid=1 num_warps=8 factor=1 I=2 elements=512 | p1=552.4 → **552.4** | 第 1 遍 | 524 / 504 | 0 / 16 | - |
| `B/g1/store/e512_int64_w4` | mode=simt op=store dtype=int64 bytes=4096 group=B grid=1 num_warps=4 factor=1 I=4 elements=512 | p1=516.3 → **516.3** | 第 1 遍 | 506 / 489 | 0 / 20 | - |
| `B/g1/store/e1024_int64_w4` | mode=simt op=store dtype=int64 bytes=8192 group=B grid=1 num_warps=4 factor=1 I=8 elements=1024 | p1=590.0 → **590.0** | 第 1 遍 | 567 / 551 | 0 / 30 | - |
| `A/g1/store/e2048_int64_w16` | mode=simt op=store dtype=int64 bytes=16384 group=A grid=1 num_warps=16 factor=1 I=4 elements=2048 | p1=763.4 → **763.4** | 第 1 遍 | 742 / 734 | 0 / 18 | - |
