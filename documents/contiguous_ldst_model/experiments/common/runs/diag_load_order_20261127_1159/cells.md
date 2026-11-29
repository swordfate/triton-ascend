# diag_load_order_20261127_1159：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `mode=simd bytes=1024 name=load/chain(idx->block) num_warps=4` | mode=simd bytes=1024 name=load/chain(idx->block) num_warps=4 | p1=484.5 → **484.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=load/pinned-to-t0 num_warps=4` | mode=simd bytes=1024 name=load/pinned-to-t0 num_warps=4 | p1=409.0 → **409.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=load/plain num_warps=4` | mode=simd bytes=1024 name=load/plain num_warps=4 | p1=375.0 → **375.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S0/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L1S0/pinned num_warps=4 | p1=383.0 → **383.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S0/plain num_warps=4` | mode=simd bytes=1024 name=multi_L1S0/plain num_warps=4 | p1=392.0 → **392.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S1/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L1S1/pinned num_warps=4 | p1=630.0 → **630.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S1/plain num_warps=4` | mode=simd bytes=1024 name=multi_L1S1/plain num_warps=4 | p1=632.0 → **632.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S0/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L2S0/pinned num_warps=4 | p1=3070.5 → **3070.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S0/plain num_warps=4` | mode=simd bytes=1024 name=multi_L2S0/plain num_warps=4 | p1=429.5 → **429.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S1/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L2S1/pinned num_warps=4 | p1=627.0 → **627.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S1/plain num_warps=4` | mode=simd bytes=1024 name=multi_L2S1/plain num_warps=4 | p1=674.0 → **674.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=load/chain(idx->block) num_warps=4` | mode=simd bytes=4096 name=load/chain(idx->block) num_warps=4 | p1=488.5 → **488.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=load/pinned-to-t0 num_warps=4` | mode=simd bytes=4096 name=load/pinned-to-t0 num_warps=4 | p1=399.0 → **399.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=load/plain num_warps=4` | mode=simd bytes=4096 name=load/plain num_warps=4 | p1=405.5 → **405.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S0/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L1S0/pinned num_warps=4 | p1=423.5 → **423.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S0/plain num_warps=4` | mode=simd bytes=4096 name=multi_L1S0/plain num_warps=4 | p1=426.0 → **426.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S1/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L1S1/pinned num_warps=4 | p1=690.0 → **690.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S1/plain num_warps=4` | mode=simd bytes=4096 name=multi_L1S1/plain num_warps=4 | p1=654.5 → **654.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S0/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L2S0/pinned num_warps=4 | p1=501.5 → **501.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S0/plain num_warps=4` | mode=simd bytes=4096 name=multi_L2S0/plain num_warps=4 | p1=455.5 → **455.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S1/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L2S1/pinned num_warps=4 | p1=718.0 → **718.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S1/plain num_warps=4` | mode=simd bytes=4096 name=multi_L2S1/plain num_warps=4 | p1=725.0 → **725.0** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=load/chain(idx->block) num_warps=4` | mode=simt bytes=1024 name=load/chain(idx->block) num_warps=4 | p1=590.6 → **590.6** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=load/pinned-to-t0 num_warps=4` | mode=simt bytes=1024 name=load/pinned-to-t0 num_warps=4 | p1=511.3 → **511.3** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=load/plain num_warps=4` | mode=simt bytes=1024 name=load/plain num_warps=4 | p1=491.7 → **491.7** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S0/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L1S0/pinned num_warps=4 | p1=482.0 → **482.0** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S0/plain num_warps=4` | mode=simt bytes=1024 name=multi_L1S0/plain num_warps=4 | p1=459.4 → **459.4** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S1/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L1S1/pinned num_warps=4 | p1=751.1 → **751.1** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S1/plain num_warps=4` | mode=simt bytes=1024 name=multi_L1S1/plain num_warps=4 | p1=420.5 → **420.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S0/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L2S0/pinned num_warps=4 | p1=520.3 → **520.3** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S0/plain num_warps=4` | mode=simt bytes=1024 name=multi_L2S0/plain num_warps=4 | p1=500.4 → **500.4** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S1/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L2S1/pinned num_warps=4 | p1=773.7 → **773.7** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S1/plain num_warps=4` | mode=simt bytes=1024 name=multi_L2S1/plain num_warps=4 | p1=273.9 → **273.9** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=load/chain(idx->block) num_warps=4` | mode=simt bytes=4096 name=load/chain(idx->block) num_warps=4 | p1=748.3 → **748.3** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=load/pinned-to-t0 num_warps=4` | mode=simt bytes=4096 name=load/pinned-to-t0 num_warps=4 | p1=1099.9 → **1099.9** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=load/plain num_warps=4` | mode=simt bytes=4096 name=load/plain num_warps=4 | p1=609.1 → **609.1** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S0/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L1S0/pinned num_warps=4 | p1=659.9 → **659.9** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S0/plain num_warps=4` | mode=simt bytes=4096 name=multi_L1S0/plain num_warps=4 | p1=622.5 → **622.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S1/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L1S1/pinned num_warps=4 | p1=1516.5 → **1516.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S1/plain num_warps=4` | mode=simt bytes=4096 name=multi_L1S1/plain num_warps=4 | p1=555.9 → **555.9** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S0/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L2S0/pinned num_warps=4 | p1=1238.5 → **1238.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S0/plain num_warps=4` | mode=simt bytes=4096 name=multi_L2S0/plain num_warps=4 | p1=725.5 → **725.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S1/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L2S1/pinned num_warps=4 | p1=1654.8 → **1654.8** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S1/plain num_warps=4` | mode=simt bytes=4096 name=multi_L2S1/plain num_warps=4 | p1=541.9 → **541.9** | 第 1 遍 | - / - |  | - |
