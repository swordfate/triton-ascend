# run_20261127_1045：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `simd/g1/1024B/load_ref` | mode=simd op=load bytes=1024 kind=load_ref grid=1 num_warps=4 factor=1 elements=256 | p1=373.0 → **373.0** | 第 1 遍 | 371 / 350 |  | - |
| `simd/g1/1024B/load_ref_hot` | mode=simd op=load bytes=1024 kind=load_ref_hot grid=1 num_warps=4 factor=1 elements=256 | p1=202.0 → **202.0** | 第 1 遍 | 199 / 195 |  | - |
| `simd/g1/4096B/load_ref` | mode=simd op=load bytes=4096 kind=load_ref grid=1 num_warps=4 factor=1 elements=1024 | p1=401.0 → **401.0** | 第 1 遍 | 394 / 384 |  | - |
| `simd/g1/4096B/load_ref_hot` | mode=simd op=load bytes=4096 kind=load_ref_hot grid=1 num_warps=4 factor=1 elements=1024 | p1=264.5 → **264.5** | 第 1 遍 | 258 / 257 |  | - |
| `simd/g1/16384B/load_ref` | mode=simd op=load bytes=16384 kind=load_ref grid=1 num_warps=4 factor=1 elements=4096 | p1=487.0 → **487.0** | 第 1 遍 | 467 / 441 |  | - |
| `simd/g1/16384B/load_ref_hot` | mode=simd op=load bytes=16384 kind=load_ref_hot grid=1 num_warps=4 factor=1 elements=4096 | p1=489.0 → **489.0** | 第 1 遍 | 482 / 481 |  | - |
| `simd/g1/1024B/issue` | mode=simd op=store bytes=1024 kind=issue grid=1 num_warps=4 factor=1 elements=256 | p1=329.5 → **329.5** | 第 1 遍 | 319 / 312 |  | - |
| `simd/g1/1024B/readback` | mode=simd op=store bytes=1024 kind=readback grid=1 num_warps=4 factor=1 elements=256 | p1=443.0 → **443.0** | 第 1 遍 | 420 / 414 |  | - |
| `simd/g1/1024B/sustained` | mode=simd op=store bytes=1024 kind=sustained grid=1 num_warps=4 factor=1 elements=256 | p1=1707.5 → **1707.5** | 第 1 遍 | 1665 / 1617 |  | - |
| `simd/g1/4096B/issue` | mode=simd op=store bytes=4096 kind=issue grid=1 num_warps=4 factor=1 elements=1024 | p1=414.0 → **414.0** | 第 1 遍 | 402 / 399 |  | - |
| `simd/g1/4096B/readback` | mode=simd op=store bytes=4096 kind=readback grid=1 num_warps=4 factor=1 elements=1024 | p1=534.0 → **534.0** | 第 1 遍 | 506 / 503 |  | - |
| `simd/g1/4096B/sustained` | mode=simd op=store bytes=4096 kind=sustained grid=1 num_warps=4 factor=1 elements=1024 | p1=1891.5 → **1891.5** | 第 1 遍 | 1851 / 1835 |  | - |
| `simd/g1/16384B/issue` | mode=simd op=store bytes=16384 kind=issue grid=1 num_warps=4 factor=1 elements=4096 | p1=673.5 → **673.5** | 第 1 遍 | 668 / 664 |  | - |
| `simd/g1/16384B/readback` | mode=simd op=store bytes=16384 kind=readback grid=1 num_warps=4 factor=1 elements=4096 | p1=868.0 → **868.0** | 第 1 遍 | 861 / 861 |  | - |
| `simd/g1/16384B/sustained` | mode=simd op=store bytes=16384 kind=sustained grid=1 num_warps=4 factor=1 elements=4096 | p1=2318.5 → **2318.5** | 第 1 遍 | 2316 / 2299 |  | - |
| `simt/W4/g1/1024B/load_ref` | mode=simt op=load bytes=1024 kind=load_ref grid=1 num_warps=4 factor=1 I=2.0 elements=256 | p1=473.9 → **473.9** | 第 1 遍 | 468 / 460 | 0 / 14 | - |
| `simt/W4/g1/1024B/load_ref_hot` | mode=simt op=load bytes=1024 kind=load_ref_hot grid=1 num_warps=4 factor=1 I=2.0 elements=256 | p1=159.3 → **159.3** | 第 1 遍 | 159 / 159 | 0 / 31 | - |
| `simt/W4/g1/4096B/load_ref` | mode=simt op=load bytes=4096 kind=load_ref grid=1 num_warps=4 factor=1 I=8.0 elements=1024 | p1=610.8 → **610.8** | 第 1 遍 | 603 / 590 | 0 / 20 | - |
| `simt/W16/g1/4096B/load_ref` | mode=simt op=load bytes=4096 kind=load_ref grid=1 num_warps=16 factor=1 I=2.0 elements=1024 | p1=579.9 → **579.9** | 第 1 遍 | 578 / 573 | 0 / 14 | - |
| `simt/W4/g1/4096B/load_ref_hot` | mode=simt op=load bytes=4096 kind=load_ref_hot grid=1 num_warps=4 factor=1 I=8.0 elements=1024 | p1=384.6 → **384.6** | 第 1 遍 | 384 / 383 | 0 / 42 | - |
| `simt/W16/g1/4096B/load_ref_hot` | mode=simt op=load bytes=4096 kind=load_ref_hot grid=1 num_warps=16 factor=1 I=2.0 elements=1024 | p1=296.2 → **296.2** | 第 1 遍 | 296 / 296 | 0 / 31 | - |
| `simt/W16/g1/16384B/load_ref` | mode=simt op=load bytes=16384 kind=load_ref grid=1 num_warps=16 factor=1 I=8.0 elements=4096 | p1=1085.7 → **1085.7** | 第 1 遍 | 1076 / 1066 | 0 / 22 | - |
| `simt/W16/g1/16384B/load_ref_hot` | mode=simt op=load bytes=16384 kind=load_ref_hot grid=1 num_warps=16 factor=1 I=8.0 elements=4096 | p1=1359.1 → **1359.1** | 第 1 遍 | 964 / 952 | 0 / 40 | - |
| `simt/W4/g1/1024B/issue` | mode=simt op=store bytes=1024 kind=issue grid=1 num_warps=4 factor=1 I=2.0 elements=256 | p1=371.3 → **371.3** | 第 1 遍 | 349 / 339 | 0 / 28 | - |
| `simt/W4/g1/1024B/readback` | mode=simt op=store bytes=1024 kind=readback grid=1 num_warps=4 factor=1 I=2.0 elements=256 | p1=376.4 → **376.4** | 第 1 遍 | 373 / 351 | 0 / 30 | - |
| `simt/W4/g1/1024B/sustained` | mode=simt op=store bytes=1024 kind=sustained grid=1 num_warps=4 factor=1 I=2.0 elements=256 | p1=488.8 → **488.8** | 第 1 遍 | 482 / 469 | 0 / 56 | - |
| `simt/W4/g1/4096B/issue` | mode=simt op=store bytes=4096 kind=issue grid=1 num_warps=4 factor=1 I=8.0 elements=1024 | p1=669.3 → **669.3** | 第 1 遍 | 661 / 634 | 0 / 42 | - |
| `simt/W16/g1/4096B/issue` | mode=simt op=store bytes=4096 kind=issue grid=1 num_warps=16 factor=1 I=2.0 elements=1024 | p1=518.1 → **518.1** | 第 1 遍 | 514 / 509 | 0 / 28 | - |
| `simt/W4/g1/4096B/readback` | mode=simt op=store bytes=4096 kind=readback grid=1 num_warps=4 factor=1 I=8.0 elements=1024 | p1=716.2 → **716.2** | 第 1 遍 | 705 / 695 | 0 / 46 | - |
| `simt/W16/g1/4096B/readback` | mode=simt op=store bytes=4096 kind=readback grid=1 num_warps=16 factor=1 I=2.0 elements=1024 | p1=545.7 → **545.7** | 第 1 遍 | 544 / 542 | 0 / 30 | - |
| `simt/W4/g1/4096B/sustained` | mode=simt op=store bytes=4096 kind=sustained grid=1 num_warps=4 factor=1 I=8.0 elements=1024 | p1=1556.9 → **1556.9** | 第 1 遍 | 1534 / 1516 | 0 / 64 | - |
| `simt/W16/g1/4096B/sustained` | mode=simt op=store bytes=4096 kind=sustained grid=1 num_warps=16 factor=1 I=2.0 elements=1024 | p1=969.4 → **969.4** | 第 1 遍 | 967 / 955 | 0 / 56 | - |
| `simt/W16/g1/16384B/issue` | mode=simt op=store bytes=16384 kind=issue grid=1 num_warps=16 factor=1 I=8.0 elements=4096 | p1=1103.2 → **1103.2** | 第 1 遍 | 1072 / 1045 | 0 / 38 | - |
| `simt/W16/g1/16384B/readback` | mode=simt op=store bytes=16384 kind=readback grid=1 num_warps=16 factor=1 I=8.0 elements=4096 | p1=1397.3 → **1397.3** | 第 1 遍 | 1335 / 1253 | 0 / 46 | - |
| `simt/W16/g1/16384B/sustained` | mode=simt op=store bytes=16384 kind=sustained grid=1 num_warps=16 factor=1 I=8.0 elements=4096 | p1=4535.9 → **4535.9** | 第 1 遍 | 4526 / 4506 | 0 / 60 | - |
