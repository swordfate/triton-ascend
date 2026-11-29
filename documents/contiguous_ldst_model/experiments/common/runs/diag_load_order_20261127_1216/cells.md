# diag_load_order_20261127_1216：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `mode=simd bytes=1024 name=load/chain(idx->block) num_warps=4` | mode=simd bytes=1024 name=load/chain(idx->block) num_warps=4 | p1=447.5 → **447.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=load/pinned-to-t0 num_warps=4` | mode=simd bytes=1024 name=load/pinned-to-t0 num_warps=4 | p1=410.0 → **410.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=load/plain num_warps=4` | mode=simd bytes=1024 name=load/plain num_warps=4 | p1=426.0 → **426.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S0/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L1S0/pinned num_warps=4 | p1=380.5 → **380.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S0/plain num_warps=4` | mode=simd bytes=1024 name=multi_L1S0/plain num_warps=4 | p1=429.0 → **429.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S1/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L1S1/pinned num_warps=4 | p1=626.0 → **626.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S1/plain num_warps=4` | mode=simd bytes=1024 name=multi_L1S1/plain num_warps=4 | p1=613.5 → **613.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S0/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L2S0/pinned num_warps=4 | p1=455.0 → **455.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S0/plain num_warps=4` | mode=simd bytes=1024 name=multi_L2S0/plain num_warps=4 | p1=429.5 → **429.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S1/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L2S1/pinned num_warps=4 | p1=650.5 → **650.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S1/plain num_warps=4` | mode=simd bytes=1024 name=multi_L2S1/plain num_warps=4 | p1=626.5 → **626.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=load/chain(idx->block) num_warps=4` | mode=simd bytes=4096 name=load/chain(idx->block) num_warps=4 | p1=489.5 → **489.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=load/pinned-to-t0 num_warps=4` | mode=simd bytes=4096 name=load/pinned-to-t0 num_warps=4 | p1=446.5 → **446.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=load/plain num_warps=4` | mode=simd bytes=4096 name=load/plain num_warps=4 | p1=423.0 → **423.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S0/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L1S0/pinned num_warps=4 | p1=422.0 → **422.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S0/plain num_warps=4` | mode=simd bytes=4096 name=multi_L1S0/plain num_warps=4 | p1=408.5 → **408.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S1/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L1S1/pinned num_warps=4 | p1=681.5 → **681.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S1/plain num_warps=4` | mode=simd bytes=4096 name=multi_L1S1/plain num_warps=4 | p1=669.5 → **669.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S0/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L2S0/pinned num_warps=4 | p1=482.0 → **482.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S0/plain num_warps=4` | mode=simd bytes=4096 name=multi_L2S0/plain num_warps=4 | p1=464.0 → **464.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S1/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L2S1/pinned num_warps=4 | p1=736.5 → **736.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S1/plain num_warps=4` | mode=simd bytes=4096 name=multi_L2S1/plain num_warps=4 | p1=700.5 → **700.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=load/chain(idx->block) num_warps=4` | mode=simt bytes=1024 name=load/chain(idx->block) num_warps=4 | p1=578.4 → **578.4** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=load/pinned-to-t0 num_warps=4` | mode=simt bytes=1024 name=load/pinned-to-t0 num_warps=4 | p1=499.3 → **499.3** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=load/plain num_warps=4` | mode=simt bytes=1024 name=load/plain num_warps=4 | p1=490.1 → **490.1** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S0/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L1S0/pinned num_warps=4 | p1=497.1 → **497.1** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S0/plain num_warps=4` | mode=simt bytes=1024 name=multi_L1S0/plain num_warps=4 | p1=469.5 → **469.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S1/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L1S1/pinned num_warps=4 | p1=736.3 → **736.3** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S1/plain num_warps=4` | mode=simt bytes=1024 name=multi_L1S1/plain num_warps=4 | p1=426.2 → **426.2** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S0/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L2S0/pinned num_warps=4 | p1=516.0 → **516.0** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S0/plain num_warps=4` | mode=simt bytes=1024 name=multi_L2S0/plain num_warps=4 | p1=500.5 → **500.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S1/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L2S1/pinned num_warps=4 | p1=766.7 → **766.7** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S1/plain num_warps=4` | mode=simt bytes=1024 name=multi_L2S1/plain num_warps=4 | p1=276.0 → **276.0** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=load/chain(idx->block) num_warps=4` | mode=simt bytes=4096 name=load/chain(idx->block) num_warps=4 | p1=715.5 → **715.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=load/pinned-to-t0 num_warps=4` | mode=simt bytes=4096 name=load/pinned-to-t0 num_warps=4 | p1=634.8 → **634.8** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=load/plain num_warps=4` | mode=simt bytes=4096 name=load/plain num_warps=4 | p1=606.9 → **606.9** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S0/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L1S0/pinned num_warps=4 | p1=631.5 → **631.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S0/plain num_warps=4` | mode=simt bytes=4096 name=multi_L1S0/plain num_warps=4 | p1=599.6 → **599.6** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S1/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L1S1/pinned num_warps=4 | p1=1453.5 → **1453.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S1/plain num_warps=4` | mode=simt bytes=4096 name=multi_L1S1/plain num_warps=4 | p1=559.4 → **559.4** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S0/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L2S0/pinned num_warps=4 | p1=726.9 → **726.9** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S0/plain num_warps=4` | mode=simt bytes=4096 name=multi_L2S0/plain num_warps=4 | p1=702.3 → **702.3** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S1/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L2S1/pinned num_warps=4 | p1=1566.9 → **1566.9** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S1/plain num_warps=4` | mode=simt bytes=4096 name=multi_L2S1/plain num_warps=4 | p1=542.9 → **542.9** | 第 1 遍 | - / - |  | - |
