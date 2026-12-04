# diag_load_order_20261127_1237_simd：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `mode=simd bytes=1024 name=load/chain(idx->block) num_warps=4` | mode=simd bytes=1024 name=load/chain(idx->block) num_warps=4 | p1=439.5 → **439.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=load/pinned-to-t0 num_warps=4` | mode=simd bytes=1024 name=load/pinned-to-t0 num_warps=4 | p1=424.0 → **424.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=load/plain num_warps=4` | mode=simd bytes=1024 name=load/plain num_warps=4 | p1=407.0 → **407.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=load/t0-stored-first num_warps=4` | mode=simd bytes=1024 name=load/t0-stored-first num_warps=4 | p1=387.5 → **387.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L0S1/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L0S1/pinned num_warps=4 | p1=207.0 → **207.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L0S1/plain num_warps=4` | mode=simd bytes=1024 name=multi_L0S1/plain num_warps=4 | p1=216.0 → **216.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L0S1/t0-stored-first num_warps=4` | mode=simd bytes=1024 name=multi_L0S1/t0-stored-first num_warps=4 | p1=211.0 → **211.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L0S1/t0first+pinned num_warps=4` | mode=simd bytes=1024 name=multi_L0S1/t0first+pinned num_warps=4 | p1=213.0 → **213.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S0/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L1S0/pinned num_warps=4 | p1=410.0 → **410.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S0/plain num_warps=4` | mode=simd bytes=1024 name=multi_L1S0/plain num_warps=4 | p1=401.0 → **401.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S0/t0-stored-first num_warps=4` | mode=simd bytes=1024 name=multi_L1S0/t0-stored-first num_warps=4 | p1=415.5 → **415.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S0/t0first+pinned num_warps=4` | mode=simd bytes=1024 name=multi_L1S0/t0first+pinned num_warps=4 | p1=400.5 → **400.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S1/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L1S1/pinned num_warps=4 | p1=630.5 → **630.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S1/plain num_warps=4` | mode=simd bytes=1024 name=multi_L1S1/plain num_warps=4 | p1=623.0 → **623.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S1/t0-stored-first num_warps=4` | mode=simd bytes=1024 name=multi_L1S1/t0-stored-first num_warps=4 | p1=616.0 → **616.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L1S1/t0first+pinned num_warps=4` | mode=simd bytes=1024 name=multi_L1S1/t0first+pinned num_warps=4 | p1=690.5 → **690.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S0/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L2S0/pinned num_warps=4 | p1=458.5 → **458.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S0/plain num_warps=4` | mode=simd bytes=1024 name=multi_L2S0/plain num_warps=4 | p1=468.0 → **468.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S0/t0-stored-first num_warps=4` | mode=simd bytes=1024 name=multi_L2S0/t0-stored-first num_warps=4 | p1=448.0 → **448.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S0/t0first+pinned num_warps=4` | mode=simd bytes=1024 name=multi_L2S0/t0first+pinned num_warps=4 | p1=454.5 → **454.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S1/pinned num_warps=4` | mode=simd bytes=1024 name=multi_L2S1/pinned num_warps=4 | p1=682.5 → **682.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S1/plain num_warps=4` | mode=simd bytes=1024 name=multi_L2S1/plain num_warps=4 | p1=662.0 → **662.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S1/t0-stored-first num_warps=4` | mode=simd bytes=1024 name=multi_L2S1/t0-stored-first num_warps=4 | p1=630.5 → **630.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=1024 name=multi_L2S1/t0first+pinned num_warps=4` | mode=simd bytes=1024 name=multi_L2S1/t0first+pinned num_warps=4 | p1=651.0 → **651.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=load/chain(idx->block) num_warps=4` | mode=simd bytes=4096 name=load/chain(idx->block) num_warps=4 | p1=459.5 → **459.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=load/pinned-to-t0 num_warps=4` | mode=simd bytes=4096 name=load/pinned-to-t0 num_warps=4 | p1=394.5 → **394.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=load/plain num_warps=4` | mode=simd bytes=4096 name=load/plain num_warps=4 | p1=410.0 → **410.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=load/t0-stored-first num_warps=4` | mode=simd bytes=4096 name=load/t0-stored-first num_warps=4 | p1=408.5 → **408.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L0S1/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L0S1/pinned num_warps=4 | p1=220.0 → **220.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L0S1/plain num_warps=4` | mode=simd bytes=4096 name=multi_L0S1/plain num_warps=4 | p1=223.0 → **223.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L0S1/t0-stored-first num_warps=4` | mode=simd bytes=4096 name=multi_L0S1/t0-stored-first num_warps=4 | p1=225.0 → **225.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L0S1/t0first+pinned num_warps=4` | mode=simd bytes=4096 name=multi_L0S1/t0first+pinned num_warps=4 | p1=219.5 → **219.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S0/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L1S0/pinned num_warps=4 | p1=404.5 → **404.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S0/plain num_warps=4` | mode=simd bytes=4096 name=multi_L1S0/plain num_warps=4 | p1=414.5 → **414.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S0/t0-stored-first num_warps=4` | mode=simd bytes=4096 name=multi_L1S0/t0-stored-first num_warps=4 | p1=413.5 → **413.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S0/t0first+pinned num_warps=4` | mode=simd bytes=4096 name=multi_L1S0/t0first+pinned num_warps=4 | p1=428.5 → **428.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S1/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L1S1/pinned num_warps=4 | p1=682.0 → **682.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S1/plain num_warps=4` | mode=simd bytes=4096 name=multi_L1S1/plain num_warps=4 | p1=665.0 → **665.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S1/t0-stored-first num_warps=4` | mode=simd bytes=4096 name=multi_L1S1/t0-stored-first num_warps=4 | p1=688.0 → **688.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L1S1/t0first+pinned num_warps=4` | mode=simd bytes=4096 name=multi_L1S1/t0first+pinned num_warps=4 | p1=702.0 → **702.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S0/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L2S0/pinned num_warps=4 | p1=489.5 → **489.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S0/plain num_warps=4` | mode=simd bytes=4096 name=multi_L2S0/plain num_warps=4 | p1=475.5 → **475.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S0/t0-stored-first num_warps=4` | mode=simd bytes=4096 name=multi_L2S0/t0-stored-first num_warps=4 | p1=463.5 → **463.5** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S0/t0first+pinned num_warps=4` | mode=simd bytes=4096 name=multi_L2S0/t0first+pinned num_warps=4 | p1=467.0 → **467.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S1/pinned num_warps=4` | mode=simd bytes=4096 name=multi_L2S1/pinned num_warps=4 | p1=727.0 → **727.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S1/plain num_warps=4` | mode=simd bytes=4096 name=multi_L2S1/plain num_warps=4 | p1=692.0 → **692.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S1/t0-stored-first num_warps=4` | mode=simd bytes=4096 name=multi_L2S1/t0-stored-first num_warps=4 | p1=722.0 → **722.0** | 第 1 遍 | - / - |  | - |
| `mode=simd bytes=4096 name=multi_L2S1/t0first+pinned num_warps=4` | mode=simd bytes=4096 name=multi_L2S1/t0first+pinned num_warps=4 | p1=701.5 → **701.5** | 第 1 遍 | - / - |  | - |
