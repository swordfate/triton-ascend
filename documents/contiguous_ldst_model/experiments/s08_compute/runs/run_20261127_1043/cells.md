# run_20261127_1043：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `simd/g1/compute_only/C0` | mode=simd bytes=4096 kind=compute_only grid=1 num_warps=4 factor=1 k=16 elements=1024 C=0 | p1=2693.0 → **2693.0** | 第 1 遍 | 2693 / 2691 |  | - |
| `simd/g1/compute_only/C1` | mode=simd bytes=4096 kind=compute_only grid=1 num_warps=4 factor=1 k=16 elements=1024 C=1 | p1=2692.0 → **2692.0** | 第 1 遍 | 2692 / 2690 |  | - |
| `simd/g1/compute_only/C4` | mode=simd bytes=4096 kind=compute_only grid=1 num_warps=4 factor=1 k=16 elements=1024 C=4 | p1=3505.5 → **3505.5** | 第 1 遍 | 3504 / 3502 |  | - |
| `simd/g1/compute_only/C16` | mode=simd bytes=4096 kind=compute_only grid=1 num_warps=4 factor=1 k=16 elements=1024 C=16 | p1=7351.0 → **7351.0** | 第 1 遍 | 7349 / 7345 |  | - |
| `simd/g1/compute_only/C64` | mode=simd bytes=4096 kind=compute_only grid=1 num_warps=4 factor=1 k=16 elements=1024 C=64 | p1=22538.0 → **22538.0** | 第 1 遍 | 22535 / 22526 |  | - |
| `simd/g1/full/C0` | mode=simd bytes=4096 kind=full grid=1 num_warps=4 factor=1 k=16 elements=1024 C=0 | p1=8735.0 → **8735.0** | 第 1 遍 | 8635 / 8603 |  | - |
| `simd/g1/full/C1` | mode=simd bytes=4096 kind=full grid=1 num_warps=4 factor=1 k=16 elements=1024 C=1 | p1=8737.0 → **8737.0** | 第 1 遍 | 8661 / 8651 |  | - |
| `simd/g1/full/C4` | mode=simd bytes=4096 kind=full grid=1 num_warps=4 factor=1 k=16 elements=1024 C=4 | p1=9368.5 → **9368.5** | 第 1 遍 | 9344 / 9221 |  | - |
| `simd/g1/full/C16` | mode=simd bytes=4096 kind=full grid=1 num_warps=4 factor=1 k=16 elements=1024 C=16 | p1=13250.0 → **13250.0** | 第 1 遍 | 13169 / 12992 |  | - |
| `simd/g1/full/C64` | mode=simd bytes=4096 kind=full grid=1 num_warps=4 factor=1 k=16 elements=1024 C=64 | p1=28369.5 → **28369.5** | 第 1 遍 | 28261 / 28229 |  | - |
| `simd/g1/load_only/C0` | mode=simd bytes=4096 kind=load_only grid=1 num_warps=4 factor=1 k=16 elements=1024 C=0 | p1=8822.5 → **8822.5** | 第 1 遍 | 8807 / 8600 |  | - |
| `simt/W4/g1/compute_only/C0` | mode=simt bytes=4096 kind=compute_only grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 C=0 | p1=47.7 → **47.7** | 第 1 遍 | 48 / 48 | 0 / 31 | - |
| `simt/W4/g1/compute_only/C1` | mode=simt bytes=4096 kind=compute_only grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 C=1 | p1=47.7 → **47.7** | 第 1 遍 | 48 / 48 | 0 / 31 | - |
| `simt/W4/g1/compute_only/C4` | mode=simt bytes=4096 kind=compute_only grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 C=4 | p1=47.7 → **47.7** | 第 1 遍 | 48 / 48 | 0 / 41 | - |
| `simt/W4/g1/compute_only/C16` | mode=simt bytes=4096 kind=compute_only grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 C=16 | p1=47.7 → **47.7** | 第 1 遍 | 48 / 48 | 0 / 57 | - |
| `simt/W4/g1/compute_only/C64` | mode=simt bytes=4096 kind=compute_only grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 C=64 | p1=44.7 → **44.7** | 第 1 遍 | 45 / 45 | 0 / 105 | - |
| `simt/W4/g1/full/C0` | mode=simt bytes=4096 kind=full grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 C=0 | p1=11740.4 → **11740.4** | 第 1 遍 | 11694 / 11638 | 0 / 32 | - |
| `simt/W4/g1/full/C1` | mode=simt bytes=4096 kind=full grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 C=1 | p1=11889.2 → **11889.2** | 第 1 遍 | 11760 / 11661 | 0 / 33 | - |
| `simt/W4/g1/full/C4` | mode=simt bytes=4096 kind=full grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 C=4 | p1=12166.6 → **12166.6** | 第 1 遍 | 12109 / 11993 | 0 / 40 | - |
| `simt/W4/g1/full/C16` | mode=simt bytes=4096 kind=full grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 C=16 | p1=13532.4 → **13532.4** | 第 1 遍 | 13425 / 13260 | 0 / 55 | - |
| `simt/W4/g1/full/C64` | mode=simt bytes=4096 kind=full grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 C=64 | p1=22231.6 → **22231.6** | 第 1 遍 | 22147 / 22049 | 0 / 102 | - |
| `simt/W4/g1/load_only/C0` | mode=simt bytes=4096 kind=load_only grid=1 num_warps=4 factor=1 I=8 k=16 elements=1024 C=0 | p1=11694.2 → **11694.2** | 第 1 遍 | 11604 / 11565 | 0 / 32 | - |
