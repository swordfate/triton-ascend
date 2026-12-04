# residency_run_20261127_1017：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `simd/W4/load/1024B/cold` | mode=simd op=load bytes=1024 grid=1 num_warps=4 factor=1 | p1=407.5 → **407.5** | 第 1 遍 | 383 / 363 |  | - |
| `simd/W4/load/1024B/hot` | mode=simd op=load bytes=1024 grid=1 num_warps=4 factor=1 | p1=123.0 → **123.0** | 第 1 遍 | 123 / 123 |  | - |
| `simd/W4/load/4096B/cold` | mode=simd op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=415.0 → **415.0** | 第 1 遍 | 393 / 390 |  | - |
| `simd/W4/load/4096B/hot` | mode=simd op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=134.0 → **134.0** | 第 1 遍 | 133 / 133 |  | - |
| `simd/W4/load/16384B/cold` | mode=simd op=load bytes=16384 grid=1 num_warps=4 factor=1 | p1=502.0 → **502.0** | 第 1 遍 | 488 / 483 |  | - |
| `simd/W4/load/16384B/hot` | mode=simd op=load bytes=16384 grid=1 num_warps=4 factor=1 | p1=187.5 → **187.5** | 第 1 遍 | 186 / 186 |  | - |
| `simd/W4/load/65536B/cold` | mode=simd op=load bytes=65536 grid=1 num_warps=4 factor=1 | p1=792.5 → **792.5** | 第 1 遍 | 784 / 770 |  | - |
| `simd/W4/load/65536B/hot` | mode=simd op=load bytes=65536 grid=1 num_warps=4 factor=1 | p1=482.0 → **482.0** | 第 1 遍 | 481 / 480 |  | - |
| `simd/W4/load/131072B/cold` | mode=simd op=load bytes=131072 grid=1 num_warps=4 factor=1 | p1=1222.5 → **1222.5** | 第 1 遍 | 1192 / 1184 |  | - |
| `simd/W4/load/131072B/hot` | mode=simd op=load bytes=131072 grid=1 num_warps=4 factor=1 | p1=877.0 → **877.0** | 第 1 遍 | 877 / 876 |  | - |
| `simd/W4/store/1024B/cold` | mode=simd op=store bytes=1024 grid=1 num_warps=4 factor=1 | p1=328.0 → **328.0** | 第 1 遍 | 325 / 316 |  | - |
| `simd/W4/store/1024B/hot` | mode=simd op=store bytes=1024 grid=1 num_warps=4 factor=1 | p1=220.0 → **220.0** | 第 1 遍 | 219 / 219 |  | - |
| `simd/W4/store/4096B/cold` | mode=simd op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=424.0 → **424.0** | 第 1 遍 | 414 / 410 |  | - |
| `simd/W4/store/4096B/hot` | mode=simd op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=303.0 → **303.0** | 第 1 遍 | 298 / 297 |  | - |
| `simd/W4/store/16384B/cold` | mode=simd op=store bytes=16384 grid=1 num_warps=4 factor=1 | p1=689.0 → **689.0** | 第 1 遍 | 682 / 680 |  | - |
| `simd/W4/store/16384B/hot` | mode=simd op=store bytes=16384 grid=1 num_warps=4 factor=1 | p1=610.0 → **610.0** | 第 1 遍 | 609 / 608 |  | - |
| `simd/W4/store/65536B/cold` | mode=simd op=store bytes=65536 grid=1 num_warps=4 factor=1 | p1=2208.5 → **2208.5** | 第 1 遍 | 2174 / 2168 |  | - |
| `simd/W4/store/65536B/hot` | mode=simd op=store bytes=65536 grid=1 num_warps=4 factor=1 | p1=2138.5 → **2138.5** | 第 1 遍 | 2091 / 2088 |  | - |
| `simd/W4/store/131072B/cold` | mode=simd op=store bytes=131072 grid=1 num_warps=4 factor=1 | p1=4158.5 → **4158.5** | 第 1 遍 | 4131 / 4123 |  | - |
| `simd/W4/store/131072B/hot` | mode=simd op=store bytes=131072 grid=1 num_warps=4 factor=1 | p1=4099.5 → **4099.5** | 第 1 遍 | 4050 / 4049 |  | - |
| `simt/W4/load/1024B/cold` | mode=simt op=load bytes=1024 grid=1 num_warps=4 factor=1 | p1=476.5 → **476.5** | 第 1 遍 | 471 / 451 | 0 / 14 | - |
| `simt/W4/load/1024B/hot` | mode=simt op=load bytes=1024 grid=1 num_warps=4 factor=1 | p1=225.1 → **225.1** | 第 1 遍 | 224 / 215 | 0 / 14 | - |
| `simt/W4/load/4096B/cold` | mode=simt op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=609.9 → **609.9** | 第 1 遍 | 606 / 600 | 0 / 20 | - |
| `simt/W4/load/4096B/hot` | mode=simt op=load bytes=4096 grid=1 num_warps=4 factor=1 | p1=353.3 → **353.3** | 第 1 遍 | 352 / 352 | 0 / 20 | - |
| `simt/W16/load/4096B/cold` | mode=simt op=load bytes=4096 grid=1 num_warps=16 factor=1 | p1=588.1 → **588.1** | 第 1 遍 | 583 / 573 | 0 / 14 | - |
| `simt/W16/load/4096B/hot` | mode=simt op=load bytes=4096 grid=1 num_warps=16 factor=1 | p1=322.5 → **322.5** | 第 1 遍 | 322 / 256 | 0 / 14 | - |
| `simt/W16/load/16384B/cold` | mode=simt op=load bytes=16384 grid=1 num_warps=16 factor=1 | p1=1067.6 → **1067.6** | 第 1 遍 | 1062 / 1056 | 0 / 22 | - |
| `simt/W16/load/16384B/hot` | mode=simt op=load bytes=16384 grid=1 num_warps=16 factor=1 | p1=844.3 → **844.3** | 第 1 遍 | 843 / 843 | 0 / 22 | - |
| `simt/W4/store/1024B/cold` | mode=simt op=store bytes=1024 grid=1 num_warps=4 factor=1 | p1=369.1 → **369.1** | 第 1 遍 | 354 / 335 | 0 / 28 | - |
| `simt/W4/store/1024B/hot` | mode=simt op=store bytes=1024 grid=1 num_warps=4 factor=1 | p1=267.1 → **267.1** | 第 1 遍 | 264 / 263 | 0 / 28 | - |
| `simt/W4/store/4096B/cold` | mode=simt op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=674.9 → **674.9** | 第 1 遍 | 664 / 652 | 0 / 42 | - |
| `simt/W4/store/4096B/hot` | mode=simt op=store bytes=4096 grid=1 num_warps=4 factor=1 | p1=418.7 → **418.7** | 第 1 遍 | 417 / 416 | 0 / 42 | - |
| `simt/W16/store/4096B/cold` | mode=simt op=store bytes=4096 grid=1 num_warps=16 factor=1 | p1=524.3 → **524.3** | 第 1 遍 | 519 / 517 | 0 / 28 | - |
| `simt/W16/store/4096B/hot` | mode=simt op=store bytes=4096 grid=1 num_warps=16 factor=1 | p1=411.7 → **411.7** | 第 1 遍 | 410 / 409 | 0 / 28 | - |
| `simt/W16/store/16384B/cold` | mode=simt op=store bytes=16384 grid=1 num_warps=16 factor=1 | p1=1111.2 → **1111.2** | 第 1 遍 | 1086 / 1062 | 0 / 38 | - |
| `simt/W16/store/16384B/hot` | mode=simt op=store bytes=16384 grid=1 num_warps=16 factor=1 | p1=842.8 → **842.8** | 第 1 遍 | 835 / 714 | 0 / 38 | - |
