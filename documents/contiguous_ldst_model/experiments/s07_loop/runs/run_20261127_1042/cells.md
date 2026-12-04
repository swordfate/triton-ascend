# run_20261127_1042：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `simd/g1/carry/plain` | mode=simd bytes=4096 variant=carry grid=1 num_warps=4 factor=1 k=1 elements=1024 addr=plain | p1=490.0 → **490.0** | 第 1 遍 | 451 / 437 |  | - |
| `simd/g1/carry/plain` | mode=simd bytes=4096 variant=carry grid=1 num_warps=4 factor=1 k=2 elements=1024 addr=plain | p1=508.0 → **508.0** | 第 1 遍 | 491 / 473 |  | - |
| `simd/g1/carry/plain` | mode=simd bytes=4096 variant=carry grid=1 num_warps=4 factor=1 k=4 elements=1024 addr=plain | p1=997.0 → **997.0** | 第 1 遍 | 980 / 929 |  | - |
| `simd/g1/carry/plain` | mode=simd bytes=4096 variant=carry grid=1 num_warps=4 factor=1 k=8 elements=1024 addr=plain | p1=1917.0 → **1917.0** | 第 1 遍 | 1884 / 1784 |  | - |
| `simd/g1/carry/plain` | mode=simd bytes=4096 variant=carry grid=1 num_warps=4 factor=1 k=16 elements=1024 addr=plain | p1=3748.5 → **3748.5** | 第 1 遍 | 3691 / 3578 |  | - |
| `simd/g1/carry/plain` | mode=simd bytes=4096 variant=carry grid=1 num_warps=4 factor=1 k=32 elements=1024 addr=plain | p1=7485.5 → **7485.5** | 第 1 遍 | 7383 / 7319 |  | - |
| `simd/g1/carry/plain` | mode=simd bytes=4096 variant=carry grid=1 num_warps=4 factor=1 k=64 elements=1024 addr=plain | p1=14951.0 → **14951.0** | 第 1 遍 | 14855 / 14695 |  | - |
| `simd/g1/nomem/plain` | mode=simd bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 k=1 elements=1024 addr=plain | p1=3.0 → **3.0** | 第 1 遍 | 3 / 3 |  | - |
| `simd/g1/nomem/plain` | mode=simd bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 k=2 elements=1024 addr=plain | p1=3.0 → **3.0** | 第 1 遍 | 3 / 3 |  | - |
| `simd/g1/nomem/plain` | mode=simd bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 k=4 elements=1024 addr=plain | p1=3.0 → **3.0** | 第 1 遍 | 3 / 3 |  | - |
| `simd/g1/nomem/plain` | mode=simd bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 k=8 elements=1024 addr=plain | p1=3.0 → **3.0** | 第 1 遍 | 3 / 3 |  | - |
| `simd/g1/nomem/plain` | mode=simd bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 k=16 elements=1024 addr=plain | p1=3.0 → **3.0** | 第 1 遍 | 3 / 3 |  | - |
| `simd/g1/nomem/plain` | mode=simd bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 k=32 elements=1024 addr=plain | p1=3.0 → **3.0** | 第 1 遍 | 3 / 3 |  | - |
| `simd/g1/nomem/plain` | mode=simd bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 k=64 elements=1024 addr=plain | p1=3.0 → **3.0** | 第 1 遍 | 3 / 3 |  | - |
| `simd/g1/pure/plain` | mode=simd bytes=4096 variant=pure grid=1 num_warps=4 factor=1 k=1 elements=1024 addr=plain | p1=410.5 → **410.5** | 第 1 遍 | 396 / 384 |  | - |
| `simd/g1/pure/plain` | mode=simd bytes=4096 variant=pure grid=1 num_warps=4 factor=1 k=2 elements=1024 addr=plain | p1=826.0 → **826.0** | 第 1 遍 | 802 / 774 |  | - |
| `simd/g1/pure/plain` | mode=simd bytes=4096 variant=pure grid=1 num_warps=4 factor=1 k=4 elements=1024 addr=plain | p1=1662.5 → **1662.5** | 第 1 遍 | 1587 / 1562 |  | - |
| `simd/g1/pure/plain` | mode=simd bytes=4096 variant=pure grid=1 num_warps=4 factor=1 k=8 elements=1024 addr=plain | p1=3298.5 → **3298.5** | 第 1 遍 | 3242 / 3086 |  | - |
| `simd/g1/pure/plain` | mode=simd bytes=4096 variant=pure grid=1 num_warps=4 factor=1 k=16 elements=1024 addr=plain | p1=6623.5 → **6623.5** | 第 1 遍 | 6467 / 6454 |  | - |
| `simd/g1/pure/plain` | mode=simd bytes=4096 variant=pure grid=1 num_warps=4 factor=1 k=32 elements=1024 addr=plain | p1=13133.0 → **13133.0** | 第 1 遍 | 13102 / 13013 |  | - |
| `simd/g1/pure/plain` | mode=simd bytes=4096 variant=pure grid=1 num_warps=4 factor=1 k=64 elements=1024 addr=plain | p1=26269.0 → **26269.0** | 第 1 遍 | 26119 / 25929 |  | - |
| `simd/g1/scalar/plain` | mode=simd bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 k=1 elements=1024 addr=plain | p1=709.0 → **709.0** | 第 1 遍 | 696 / 660 |  | - |
| `simd/g1/scalar/plain` | mode=simd bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 k=2 elements=1024 addr=plain | p1=1269.5 → **1269.5** | 第 1 遍 | 1232 / 1217 |  | - |
| `simd/g1/scalar/plain` | mode=simd bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 k=4 elements=1024 addr=plain | p1=2502.5 → **2502.5** | 第 1 遍 | 2437 / 2328 |  | - |
| `simd/g1/scalar/plain` | mode=simd bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 k=8 elements=1024 addr=plain | p1=4838.5 → **4838.5** | 第 1 遍 | 4637 / 4556 |  | - |
| `simd/g1/scalar/plain` | mode=simd bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 k=16 elements=1024 addr=plain | p1=9277.0 → **9277.0** | 第 1 遍 | 9233 / 9175 |  | - |
| `simd/g1/scalar/plain` | mode=simd bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 k=32 elements=1024 addr=plain | p1=18710.0 → **18710.0** | 第 1 遍 | 18584 / 18524 |  | - |
| `simd/g1/scalar/plain` | mode=simd bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 k=64 elements=1024 addr=plain | p1=37452.0 → **37452.0** | 第 1 遍 | 37346 / 37283 |  | - |
| `simd/g1/store/plain` | mode=simd bytes=4096 variant=store grid=1 num_warps=4 factor=1 k=1 elements=1024 addr=plain | p1=696.5 → **696.5** | 第 1 遍 | 656 / 637 |  | - |
| `simd/g1/store/plain` | mode=simd bytes=4096 variant=store grid=1 num_warps=4 factor=1 k=2 elements=1024 addr=plain | p1=888.5 → **888.5** | 第 1 遍 | 858 / 854 |  | - |
| `simd/g1/store/plain` | mode=simd bytes=4096 variant=store grid=1 num_warps=4 factor=1 k=4 elements=1024 addr=plain | p1=1351.5 → **1351.5** | 第 1 遍 | 1327 / 1300 |  | - |
| `simd/g1/store/plain` | mode=simd bytes=4096 variant=store grid=1 num_warps=4 factor=1 k=8 elements=1024 addr=plain | p1=2279.0 → **2279.0** | 第 1 遍 | 2215 / 2168 |  | - |
| `simd/g1/store/plain` | mode=simd bytes=4096 variant=store grid=1 num_warps=4 factor=1 k=16 elements=1024 addr=plain | p1=4184.0 → **4184.0** | 第 1 遍 | 4121 / 4109 |  | - |
| `simd/g1/store/plain` | mode=simd bytes=4096 variant=store grid=1 num_warps=4 factor=1 k=32 elements=1024 addr=plain | p1=7738.5 → **7738.5** | 第 1 遍 | 7696 / 7610 |  | - |
| `simd/g1/store/plain` | mode=simd bytes=4096 variant=store grid=1 num_warps=4 factor=1 k=64 elements=1024 addr=plain | p1=15357.0 → **15357.0** | 第 1 遍 | 15014 / 14850 |  | - |
| `simd/g1/use/plain` | mode=simd bytes=4096 variant=use grid=1 num_warps=4 factor=1 k=1 elements=1024 addr=plain | p1=457.5 → **457.5** | 第 1 遍 | 451 / 437 |  | - |
| `simd/g1/use/plain` | mode=simd bytes=4096 variant=use grid=1 num_warps=4 factor=1 k=2 elements=1024 addr=plain | p1=514.5 → **514.5** | 第 1 遍 | 501 / 469 |  | - |
| `simd/g1/use/plain` | mode=simd bytes=4096 variant=use grid=1 num_warps=4 factor=1 k=4 elements=1024 addr=plain | p1=979.0 → **979.0** | 第 1 遍 | 948 / 926 |  | - |
| `simd/g1/use/plain` | mode=simd bytes=4096 variant=use grid=1 num_warps=4 factor=1 k=8 elements=1024 addr=plain | p1=1874.0 → **1874.0** | 第 1 遍 | 1862 / 1812 |  | - |
| `simd/g1/use/plain` | mode=simd bytes=4096 variant=use grid=1 num_warps=4 factor=1 k=16 elements=1024 addr=plain | p1=3786.0 → **3786.0** | 第 1 遍 | 3720 / 3669 |  | - |
| `simd/g1/use/plain` | mode=simd bytes=4096 variant=use grid=1 num_warps=4 factor=1 k=32 elements=1024 addr=plain | p1=7557.0 → **7557.0** | 第 1 遍 | 7410 / 7277 |  | - |
| `simd/g1/use/plain` | mode=simd bytes=4096 variant=use grid=1 num_warps=4 factor=1 k=64 elements=1024 addr=plain | p1=14759.0 → **14759.0** | 第 1 遍 | 14681 / 14649 |  | - |
| `simt/W4/g1/carry/plain` | mode=simt bytes=4096 variant=carry grid=1 num_warps=4 factor=1 I=8 k=1 elements=1024 addr=plain | p1=666.4 → **666.4** | 第 1 遍 | 656 / 640 | 0 / 36 | - |
| `simt/W4/g1/carry/plain` | mode=simt bytes=4096 variant=carry grid=1 num_warps=4 factor=1 I=8 k=2 elements=1024 addr=plain | p1=1202.3 → **1202.3** | 第 1 遍 | 1177 / 1155 | 0 / 36 | - |
| `simt/W4/g1/carry/plain` | mode=simt bytes=4096 variant=carry grid=1 num_warps=4 factor=1 I=8 k=4 elements=1024 addr=plain | p1=2168.9 → **2168.9** | 第 1 遍 | 2130 / 2082 | 0 / 36 | - |
| `simt/W4/g1/carry/plain` | mode=simt bytes=4096 variant=carry grid=1 num_warps=4 factor=1 I=8 k=8 elements=1024 addr=plain | p1=4074.8 → **4074.8** | 第 1 遍 | 4021 / 4006 | 0 / 36 | - |
| `simt/W4/g1/carry/plain` | mode=simt bytes=4096 variant=carry grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 addr=plain | p1=7858.6 → **7858.6** | 第 1 遍 | 7769 / 7665 | 0 / 36 | - |
| `simt/W4/g1/carry/plain` | mode=simt bytes=4096 variant=carry grid=1 num_warps=4 factor=1 I=8 k=32 elements=1024 addr=plain | p1=15371.5 → **15371.5** | 第 1 遍 | 15251 / 15219 | 0 / 36 | - |
| `simt/W4/g1/carry/plain` | mode=simt bytes=4096 variant=carry grid=1 num_warps=4 factor=1 I=8 k=64 elements=1024 addr=plain | p1=30524.5 → **30524.5** | 第 1 遍 | 30455 / 30300 | 0 / 36 | - |
| `simt/W4/g1/nomem/plain` | mode=simt bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 I=8 k=1 elements=1024 addr=plain | p1=95.1 → **95.1** | 第 1 遍 | 95 / 95 | 0 / 14 | - |
| `simt/W4/g1/nomem/plain` | mode=simt bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 I=8 k=2 elements=1024 addr=plain | p1=95.1 → **95.1** | 第 1 遍 | 95 / 95 | 0 / 14 | - |
| `simt/W4/g1/nomem/plain` | mode=simt bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 I=8 k=4 elements=1024 addr=plain | p1=95.1 → **95.1** | 第 1 遍 | 95 / 95 | 0 / 14 | - |
| `simt/W4/g1/nomem/plain` | mode=simt bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 I=8 k=8 elements=1024 addr=plain | p1=95.1 → **95.1** | 第 1 遍 | 95 / 95 | 0 / 14 | - |
| `simt/W4/g1/nomem/plain` | mode=simt bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 addr=plain | p1=95.1 → **95.1** | 第 1 遍 | 95 / 95 | 0 / 14 | - |
| `simt/W4/g1/nomem/plain` | mode=simt bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 I=8 k=32 elements=1024 addr=plain | p1=95.1 → **95.1** | 第 1 遍 | 95 / 95 | 0 / 14 | - |
| `simt/W4/g1/nomem/plain` | mode=simt bytes=4096 variant=nomem grid=1 num_warps=4 factor=1 I=8 k=64 elements=1024 addr=plain | p1=95.1 → **95.1** | 第 1 遍 | 95 / 95 | 0 / 14 | - |
| `simt/W4/g1/pure/plain` | mode=simt bytes=4096 variant=pure grid=1 num_warps=4 factor=1 I=8 k=1 elements=1024 addr=plain | p1=649.1 → **649.1** | 第 1 遍 | 638 / 627 | 0 / 24 | - |
| `simt/W4/g1/pure/plain` | mode=simt bytes=4096 variant=pure grid=1 num_warps=4 factor=1 I=8 k=2 elements=1024 addr=plain | p1=644.3 → **644.3** | 第 1 遍 | 634 / 626 | 0 / 24 | - |
| `simt/W4/g1/pure/plain` | mode=simt bytes=4096 variant=pure grid=1 num_warps=4 factor=1 I=8 k=4 elements=1024 addr=plain | p1=639.5 → **639.5** | 第 1 遍 | 633 / 624 | 0 / 24 | - |
| `simt/W4/g1/pure/plain` | mode=simt bytes=4096 variant=pure grid=1 num_warps=4 factor=1 I=8 k=8 elements=1024 addr=plain | p1=644.0 → **644.0** | 第 1 遍 | 640 / 623 | 0 / 24 | - |
| `simt/W4/g1/pure/plain` | mode=simt bytes=4096 variant=pure grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 addr=plain | p1=643.7 → **643.7** | 第 1 遍 | 631 / 626 | 0 / 24 | - |
| `simt/W4/g1/pure/plain` | mode=simt bytes=4096 variant=pure grid=1 num_warps=4 factor=1 I=8 k=32 elements=1024 addr=plain | p1=642.2 → **642.2** | 第 1 遍 | 632 / 621 | 0 / 24 | - |
| `simt/W4/g1/pure/plain` | mode=simt bytes=4096 variant=pure grid=1 num_warps=4 factor=1 I=8 k=64 elements=1024 addr=plain | p1=647.9 → **647.9** | 第 1 遍 | 645 / 632 | 0 / 24 | - |
| `simt/W4/g1/scalar/plain` | mode=simt bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 I=8 k=1 elements=1024 addr=plain | p1=775.5 → **775.5** | 第 1 遍 | 767 / 763 | 0 / 33 | - |
| `simt/W4/g1/scalar/plain` | mode=simt bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 I=8 k=2 elements=1024 addr=plain | p1=1510.0 → **1510.0** | 第 1 遍 | 1484 / 1472 | 0 / 33 | - |
| `simt/W4/g1/scalar/plain` | mode=simt bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 I=8 k=4 elements=1024 addr=plain | p1=3017.6 → **3017.6** | 第 1 遍 | 2947 / 2922 | 0 / 33 | - |
| `simt/W4/g1/scalar/plain` | mode=simt bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 I=8 k=8 elements=1024 addr=plain | p1=5922.0 → **5922.0** | 第 1 遍 | 5882 / 5838 | 0 / 33 | - |
| `simt/W4/g1/scalar/plain` | mode=simt bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 addr=plain | p1=11721.9 → **11721.9** | 第 1 遍 | 11630 / 11565 | 0 / 33 | - |
| `simt/W4/g1/scalar/plain` | mode=simt bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 I=8 k=32 elements=1024 addr=plain | p1=23394.2 → **23394.2** | 第 1 遍 | 23385 / 23266 | 0 / 33 | - |
| `simt/W4/g1/scalar/plain` | mode=simt bytes=4096 variant=scalar grid=1 num_warps=4 factor=1 I=8 k=64 elements=1024 addr=plain | p1=46910.2 → **46910.2** | 第 1 遍 | 46842 / 46409 | 0 / 33 | - |
| `simt/W4/g1/store/plain` | mode=simt bytes=4096 variant=store grid=1 num_warps=4 factor=1 I=8 k=1 elements=1024 addr=plain | p1=1454.9 → **1454.9** | 第 1 遍 | 1415 / 1393 | 0 / 30 | - |
| `simt/W4/g1/store/plain` | mode=simt bytes=4096 variant=store grid=1 num_warps=4 factor=1 I=8 k=2 elements=1024 addr=plain | p1=2403.6 → **2403.6** | 第 1 遍 | 2335 / 2318 | 0 / 30 | - |
| `simt/W4/g1/store/plain` | mode=simt bytes=4096 variant=store grid=1 num_warps=4 factor=1 I=8 k=4 elements=1024 addr=plain | p1=4197.8 → **4197.8** | 第 1 遍 | 4142 / 3923 | 0 / 30 | - |
| `simt/W4/g1/store/plain` | mode=simt bytes=4096 variant=store grid=1 num_warps=4 factor=1 I=8 k=8 elements=1024 addr=plain | p1=7849.5 → **7849.5** | 第 1 遍 | 7608 / 7384 | 0 / 30 | - |
| `simt/W4/g1/store/plain` | mode=simt bytes=4096 variant=store grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 addr=plain | p1=14823.5 → **14823.5** | 第 1 遍 | 14743 / 14682 | 0 / 30 | - |
| `simt/W4/g1/store/plain` | mode=simt bytes=4096 variant=store grid=1 num_warps=4 factor=1 I=8 k=32 elements=1024 addr=plain | p1=29443.1 → **29443.1** | 第 1 遍 | 29364 / 29327 | 0 / 30 | - |
| `simt/W4/g1/store/plain` | mode=simt bytes=4096 variant=store grid=1 num_warps=4 factor=1 I=8 k=64 elements=1024 addr=plain | p1=58205.9 → **58205.9** | 第 1 遍 | 57896 / 57775 | 0 / 30 | - |
| `simt/W4/g1/use/plain` | mode=simt bytes=4096 variant=use grid=1 num_warps=4 factor=1 I=8 k=1 elements=1024 addr=plain | p1=645.8 → **645.8** | 第 1 遍 | 639 / 636 | 0 / 24 | - |
| `simt/W4/g1/use/plain` | mode=simt bytes=4096 variant=use grid=1 num_warps=4 factor=1 I=8 k=2 elements=1024 addr=plain | p1=647.6 → **647.6** | 第 1 遍 | 637 / 631 | 0 / 24 | - |
| `simt/W4/g1/use/plain` | mode=simt bytes=4096 variant=use grid=1 num_warps=4 factor=1 I=8 k=4 elements=1024 addr=plain | p1=643.7 → **643.7** | 第 1 遍 | 636 / 626 | 0 / 24 | - |
| `simt/W4/g1/use/plain` | mode=simt bytes=4096 variant=use grid=1 num_warps=4 factor=1 I=8 k=8 elements=1024 addr=plain | p1=646.1 → **646.1** | 第 1 遍 | 636 / 623 | 0 / 24 | - |
| `simt/W4/g1/use/plain` | mode=simt bytes=4096 variant=use grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 addr=plain | p1=641.6 → **641.6** | 第 1 遍 | 635 / 626 | 0 / 24 | - |
| `simt/W4/g1/use/plain` | mode=simt bytes=4096 variant=use grid=1 num_warps=4 factor=1 I=8 k=32 elements=1024 addr=plain | p1=646.1 → **646.1** | 第 1 遍 | 630 / 622 | 0 / 24 | - |
| `simt/W4/g1/use/plain` | mode=simt bytes=4096 variant=use grid=1 num_warps=4 factor=1 I=8 k=64 elements=1024 addr=plain | p1=654.0 → **654.0** | 第 1 遍 | 648 / 643 | 0 / 24 | - |
