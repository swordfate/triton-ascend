# run_20261127_1036：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `simd/1024B/L0S1` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=0 NS=1 | p1=204.5 → **204.5** | 第 1 遍 | 200 / 191 |  | - |
| `simd/1024B/L0S2` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=0 NS=2 | p1=209.5 → **209.5** | 第 1 遍 | 206 / 194 |  | - |
| `simd/1024B/L0S3` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=0 NS=3 | p1=213.0 → **213.0** | 第 1 遍 | 207 / 196 |  | - |
| `simd/1024B/L0S4` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=0 NS=4 | p1=224.5 → **224.5** | 第 1 遍 | 219 / 202 |  | - |
| `simd/1024B/L1S0` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=1 NS=0 | p1=412.0 → **412.0** | 第 1 遍 | 389 / 366 |  | - |
| `simd/1024B/L1S1` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=1 NS=1 | p1=660.0 → **660.0** | 第 1 遍 | 638 / 599 |  | - |
| `simd/1024B/L1S2` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=1 NS=2 | p1=650.0 → **650.0** | 第 1 遍 | 627 / 600 |  | - |
| `simd/1024B/L1S3` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=1 NS=3 | p1=667.0 → **667.0** | 第 1 遍 | 635 / 618 |  | - |
| `simd/1024B/L1S4` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=1 NS=4 | p1=693.0 → **693.0** | 第 1 遍 | 664 / 636 |  | - |
| `simd/1024B/L2S0` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=2 NS=0 | p1=460.0 → **460.0** | 第 1 遍 | 432 / 418 |  | - |
| `simd/1024B/L2S1` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=2 NS=1 | p1=661.5 → **661.5** | 第 1 遍 | 654 / 598 |  | - |
| `simd/1024B/L2S2` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=2 NS=2 | p1=693.0 → **693.0** | 第 1 遍 | 676 / 637 |  | - |
| `simd/1024B/L2S3` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=2 NS=3 | p1=686.5 → **686.5** | 第 1 遍 | 671 / 639 |  | - |
| `simd/1024B/L2S4` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=2 NS=4 | p1=707.5 → **707.5** | 第 1 遍 | 669 / 648 |  | - |
| `simd/1024B/L3S0` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=3 NS=0 | p1=461.0 → **461.0** | 第 1 遍 | 452 / 417 |  | - |
| `simd/1024B/L3S1` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=3 NS=1 | p1=660.5 → **660.5** | 第 1 遍 | 655 / 611 |  | - |
| `simd/1024B/L3S2` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=3 NS=2 | p1=684.5 → **684.5** | 第 1 遍 | 667 / 626 |  | - |
| `simd/1024B/L3S3` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=3 NS=3 | p1=690.0 → **690.0** | 第 1 遍 | 661 / 638 |  | - |
| `simd/1024B/L3S4` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=3 NS=4 | p1=697.5 → **697.5** | 第 1 遍 | 686 / 668 |  | - |
| `simd/1024B/L4S0` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=4 NS=0 | p1=468.5 → **468.5** | 第 1 遍 | 454 / 443 |  | - |
| `simd/1024B/L4S1` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=4 NS=1 | p1=677.5 → **677.5** | 第 1 遍 | 639 / 635 |  | - |
| `simd/1024B/L4S2` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=4 NS=2 | p1=705.0 → **705.0** | 第 1 遍 | 670 / 651 |  | - |
| `simd/1024B/L4S3` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=4 NS=3 | p1=693.5 → **693.5** | 第 1 遍 | 676 / 655 |  | - |
| `simd/1024B/L4S4` | mode=simd bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=4 NS=4 | p1=726.0 → **726.0** | 第 1 遍 | 701 / 670 |  | - |
| `simd/4096B/L0S1` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=0 NS=1 | p1=226.0 → **226.0** | 第 1 遍 | 210 / 200 |  | - |
| `simd/4096B/L0S2` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=0 NS=2 | p1=239.0 → **239.0** | 第 1 遍 | 224 / 216 |  | - |
| `simd/4096B/L0S3` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=0 NS=3 | p1=235.5 → **235.5** | 第 1 遍 | 230 / 226 |  | - |
| `simd/4096B/L0S4` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=0 NS=4 | p1=247.0 → **247.0** | 第 1 遍 | 238 / 234 |  | - |
| `simd/4096B/L1S0` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=1 NS=0 | p1=414.0 → **414.0** | 第 1 遍 | 396 / 387 |  | - |
| `simd/4096B/L1S1` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=1 NS=1 | p1=698.5 → **698.5** | 第 1 遍 | 686 / 631 |  | - |
| `simd/4096B/L1S2` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=1 NS=2 | p1=702.0 → **702.0** | 第 1 遍 | 687 / 645 |  | - |
| `simd/4096B/L1S3` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=1 NS=3 | p1=740.5 → **740.5** | 第 1 遍 | 712 / 694 |  | - |
| `simd/4096B/L1S4` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=1 NS=4 | p1=735.0 → **735.0** | 第 1 遍 | 728 / 716 |  | - |
| `simd/4096B/L2S0` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=2 NS=0 | p1=477.5 → **477.5** | 第 1 遍 | 468 / 446 |  | - |
| `simd/4096B/L2S1` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=2 NS=1 | p1=713.5 → **713.5** | 第 1 遍 | 699 / 690 |  | - |
| `simd/4096B/L2S2` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=2 NS=2 | p1=747.5 → **747.5** | 第 1 遍 | 730 / 711 |  | - |
| `simd/4096B/L2S3` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=2 NS=3 | p1=761.0 → **761.0** | 第 1 遍 | 740 / 724 |  | - |
| `simd/4096B/L2S4` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=2 NS=4 | p1=807.0 → **807.0** | 第 1 遍 | 775 / 758 |  | - |
| `simd/4096B/L3S0` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=3 NS=0 | p1=540.5 → **540.5** | 第 1 遍 | 520 / 505 |  | - |
| `simd/4096B/L3S1` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=3 NS=1 | p1=768.0 → **768.0** | 第 1 遍 | 741 / 704 |  | - |
| `simd/4096B/L3S2` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=3 NS=2 | p1=790.5 → **790.5** | 第 1 遍 | 767 / 751 |  | - |
| `simd/4096B/L3S3` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=3 NS=3 | p1=802.5 → **802.5** | 第 1 遍 | 777 / 752 |  | - |
| `simd/4096B/L3S4` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=3 NS=4 | p1=806.0 → **806.0** | 第 1 遍 | 788 / 784 |  | - |
| `simd/4096B/L4S0` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=4 NS=0 | p1=568.5 → **568.5** | 第 1 遍 | 537 / 515 |  | - |
| `simd/4096B/L4S1` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=4 NS=1 | p1=778.0 → **778.0** | 第 1 遍 | 763 / 743 |  | - |
| `simd/4096B/L4S2` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=4 NS=2 | p1=802.0 → **802.0** | 第 1 遍 | 785 / 757 |  | - |
| `simd/4096B/L4S3` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=4 NS=3 | p1=826.5 → **826.5** | 第 1 遍 | 798 / 787 |  | - |
| `simd/4096B/L4S4` | mode=simd bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=4 NS=4 | p1=857.0 → **857.0** | 第 1 遍 | 822 / 801 |  | - |
| `simt/1024B/L0S1` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=0 NS=1 | p1=269.6 → **269.6** | 第 1 遍 | 267 / 254 | 0 / 15 | - |
| `simt/1024B/L0S2` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=0 NS=2 | p1=283.2 → **283.2** | 第 1 遍 | 265 / 258 | 0 / 17 | - |
| `simt/1024B/L0S3` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=0 NS=3 | p1=292.3 → **292.3** | 第 1 遍 | 284 / 275 | 0 / 20 | - |
| `simt/1024B/L0S4` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=0 NS=4 | p1=294.1 → **294.1** | 第 1 遍 | 287 / 278 | 0 / 24 | - |
| `simt/1024B/L1S0` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=1 NS=0 | p1=466.3 → **466.3** | 第 1 遍 | 462 / 419 | 0 / 16 | - |
| `simt/1024B/L1S1` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=1 NS=1 | p1=308.6 → **308.6** | 第 1 遍 | 287 / 281 | 0 / 14 | - |
| `simt/1024B/L1S2` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=1 NS=2 | p1=312.9 → **312.9** | 第 1 遍 | 286 / 263 | 0 / 18 | - |
| `simt/1024B/L1S3` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=1 NS=3 | p1=302.0 → **302.0** | 第 1 遍 | 266 / 249 | 0 / 22 | - |
| `simt/1024B/L1S4` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=1 NS=4 | p1=278.1 → **278.1** | 第 1 遍 | 272 / 269 | 0 / 26 | - |
| `simt/1024B/L2S0` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=2 NS=0 | p1=494.4 → **494.4** | 第 1 遍 | 493 / 482 | 0 / 18 | - |
| `simt/1024B/L2S1` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=2 NS=1 | p1=270.5 → **270.5** | 第 1 遍 | 254 / 241 | 0 / 15 | - |
| `simt/1024B/L2S2` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=2 NS=2 | p1=279.3 → **279.3** | 第 1 遍 | 269 / 249 | 0 / 18 | - |
| `simt/1024B/L2S3` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=2 NS=3 | p1=302.6 → **302.6** | 第 1 遍 | 287 / 259 | 0 / 22 | - |
| `simt/1024B/L2S4` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=2 NS=4 | p1=292.9 → **292.9** | 第 1 遍 | 289 / 264 | 0 / 26 | - |
| `simt/1024B/L3S0` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=3 NS=0 | p1=515.0 → **515.0** | 第 1 遍 | 505 / 497 | 0 / 19 | - |
| `simt/1024B/L3S1` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=3 NS=1 | p1=276.8 → **276.8** | 第 1 遍 | 271 / 260 | 0 / 17 | - |
| `simt/1024B/L3S2` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=3 NS=2 | p1=277.5 → **277.5** | 第 1 遍 | 266 / 255 | 0 / 19 | - |
| `simt/1024B/L3S3` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=3 NS=3 | p1=292.3 → **292.3** | 第 1 遍 | 279 / 269 | 0 / 22 | - |
| `simt/1024B/L3S4` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=3 NS=4 | p1=298.6 → **298.6** | 第 1 遍 | 283 / 261 | 0 / 26 | - |
| `simt/1024B/L4S0` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=4 NS=0 | p1=537.7 → **537.7** | 第 1 遍 | 529 / 523 | 0 / 21 | - |
| `simt/1024B/L4S1` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=4 NS=1 | p1=268.4 → **268.4** | 第 1 遍 | 263 / 251 | 0 / 19 | - |
| `simt/1024B/L4S2` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=4 NS=2 | p1=281.1 → **281.1** | 第 1 遍 | 264 / 257 | 0 / 21 | - |
| `simt/1024B/L4S3` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=4 NS=3 | p1=283.5 → **283.5** | 第 1 遍 | 271 / 259 | 0 / 23 | - |
| `simt/1024B/L4S4` | mode=simt bytes=1024 grid=1 num_warps=4 factor=1 elements=256 NL=4 NS=4 | p1=275.0 → **275.0** | 第 1 遍 | 271 / 260 | 0 / 26 | - |
| `simt/4096B/L0S1` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=0 NS=1 | p1=567.9 → **567.9** | 第 1 遍 | 546 / 543 | 0 / 15 | - |
| `simt/4096B/L0S2` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=0 NS=2 | p1=526.8 → **526.8** | 第 1 遍 | 500 / 481 | 0 / 17 | - |
| `simt/4096B/L0S3` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=0 NS=3 | p1=584.6 → **584.6** | 第 1 遍 | 571 / 544 | 0 / 20 | - |
| `simt/4096B/L0S4` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=0 NS=4 | p1=638.1 → **638.1** | 第 1 遍 | 621 / 600 | 0 / 24 | - |
| `simt/4096B/L1S0` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=1 NS=0 | p1=616.9 → **616.9** | 第 1 遍 | 606 / 600 | 0 / 22 | - |
| `simt/4096B/L1S1` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=1 NS=1 | p1=492.3 → **492.3** | 第 1 遍 | 461 / 419 | 0 / 18 | - |
| `simt/4096B/L1S2` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=1 NS=2 | p1=626.3 → **626.3** | 第 1 遍 | 575 / 560 | 0 / 28 | - |
| `simt/4096B/L1S3` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=1 NS=3 | p1=623.9 → **623.9** | 第 1 遍 | 555 / 493 | 0 / 30 | - |
| `simt/4096B/L1S4` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=1 NS=4 | p1=740.4 → **740.4** | 第 1 遍 | 598 / 583 | 0 / 35 | - |
| `simt/4096B/L2S0` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=2 NS=0 | p1=722.2 → **722.2** | 第 1 遍 | 716 / 690 | 0 / 30 | - |
| `simt/4096B/L2S1` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=2 NS=1 | p1=503.5 → **503.5** | 第 1 遍 | 461 / 452 | 0 / 23 | - |
| `simt/4096B/L2S2` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=2 NS=2 | p1=531.6 → **531.6** | 第 1 遍 | 510 / 503 | 0 / 28 | - |
| `simt/4096B/L2S3` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=2 NS=3 | p1=623.0 → **623.0** | 第 1 遍 | 584 / 556 | 0 / 30 | - |
| `simt/4096B/L2S4` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=2 NS=4 | p1=715.3 → **715.3** | 第 1 遍 | 660 / 635 | 0 / 34 | - |
| `simt/4096B/L3S0` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=3 NS=0 | p1=1181.5 → **1181.5** | 第 1 遍 | 1162 / 1155 | 0 / 37 | - |
| `simt/4096B/L3S1` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=3 NS=1 | p1=499.8 → **499.8** | 第 1 遍 | 491 / 467 | 0 / 29 | - |
| `simt/4096B/L3S2` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=3 NS=2 | p1=556.7 → **556.7** | 第 1 遍 | 523 / 511 | 0 / 32 | - |
| `simt/4096B/L3S3` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=3 NS=3 | p1=598.5 → **598.5** | 第 1 遍 | 588 / 583 | 0 / 31 | - |
| `simt/4096B/L3S4` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=3 NS=4 | p1=721.6 → **721.6** | 第 1 遍 | 681 / 660 | 0 / 37 | - |
| `simt/4096B/L4S0` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=4 NS=0 | p1=1231.7 → **1231.7** | 第 1 遍 | 1227 / 1197 | 0 / 45 | - |
| `simt/4096B/L4S1` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=4 NS=1 | p1=611.8 → **611.8** | 第 1 遍 | 469 / 408 | 0 / 35 | - |
| `simt/4096B/L4S2` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=4 NS=2 | p1=663.2 → **663.2** | 第 1 遍 | 517 / 464 | 0 / 36 | - |
| `simt/4096B/L4S3` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=4 NS=3 | p1=754.3 → **754.3** | 第 1 遍 | 618 / 589 | 0 / 36 | - |
| `simt/4096B/L4S4` | mode=simt bytes=4096 grid=1 num_warps=4 factor=1 elements=1024 NL=4 NS=4 | p1=766.1 → **766.1** | 第 1 遍 | 721 / 511 | 0 / 36 | - |
