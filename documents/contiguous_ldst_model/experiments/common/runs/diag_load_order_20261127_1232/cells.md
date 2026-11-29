# diag_load_order_20261127_1232：逐格子表

各遍的值取 ppmax ns（每程序窗口在各次 launch 上取中位，再在各程序上取最大）；中位 = 各遍（不含含编译的第 0 遍）的中位。simt 的格子用该遍自己的 rate 换算。

| 格子（tag） | 标识字段 | 各遍 ns（从小到大）→ 中位 | 取自第几遍 | 逐 launch 的 p25 / 最小 | 私栈 / 寄存器 | 窗口内的操作 |
|---|---|---|---|---|---|---|
| `mode=simt bytes=1024 name=load/chain(idx->block) num_warps=4` | mode=simt bytes=1024 name=load/chain(idx->block) num_warps=4 | p1=568.8 → **568.8** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=load/pinned-to-t0 num_warps=4` | mode=simt bytes=1024 name=load/pinned-to-t0 num_warps=4 | p1=488.7 → **488.7** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=load/plain num_warps=4` | mode=simt bytes=1024 name=load/plain num_warps=4 | p1=484.7 → **484.7** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=load/t0-stored-first num_warps=4` | mode=simt bytes=1024 name=load/t0-stored-first num_warps=4 | p1=480.8 → **480.8** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L0S1/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L0S1/pinned num_warps=4 | p1=269.1 → **269.1** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L0S1/plain num_warps=4` | mode=simt bytes=1024 name=multi_L0S1/plain num_warps=4 | p1=270.0 → **270.0** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L0S1/t0-stored-first num_warps=4` | mode=simt bytes=1024 name=multi_L0S1/t0-stored-first num_warps=4 | p1=300.3 → **300.3** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L0S1/t0first+pinned num_warps=4` | mode=simt bytes=1024 name=multi_L0S1/t0first+pinned num_warps=4 | p1=319.3 → **319.3** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S0/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L1S0/pinned num_warps=4 | p1=492.6 → **492.6** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S0/plain num_warps=4` | mode=simt bytes=1024 name=multi_L1S0/plain num_warps=4 | p1=470.5 → **470.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S0/t0-stored-first num_warps=4` | mode=simt bytes=1024 name=multi_L1S0/t0-stored-first num_warps=4 | p1=512.0 → **512.0** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S0/t0first+pinned num_warps=4` | mode=simt bytes=1024 name=multi_L1S0/t0first+pinned num_warps=4 | p1=461.5 → **461.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S1/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L1S1/pinned num_warps=4 | p1=717.6 → **717.6** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S1/plain num_warps=4` | mode=simt bytes=1024 name=multi_L1S1/plain num_warps=4 | p1=433.0 → **433.0** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S1/t0-stored-first num_warps=4` | mode=simt bytes=1024 name=multi_L1S1/t0-stored-first num_warps=4 | p1=702.8 → **702.8** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L1S1/t0first+pinned num_warps=4` | mode=simt bytes=1024 name=multi_L1S1/t0first+pinned num_warps=4 | p1=737.2 → **737.2** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S0/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L2S0/pinned num_warps=4 | p1=515.9 → **515.9** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S0/plain num_warps=4` | mode=simt bytes=1024 name=multi_L2S0/plain num_warps=4 | p1=500.2 → **500.2** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S0/t0-stored-first num_warps=4` | mode=simt bytes=1024 name=multi_L2S0/t0-stored-first num_warps=4 | p1=508.6 → **508.6** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S0/t0first+pinned num_warps=4` | mode=simt bytes=1024 name=multi_L2S0/t0first+pinned num_warps=4 | p1=509.5 → **509.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S1/pinned num_warps=4` | mode=simt bytes=1024 name=multi_L2S1/pinned num_warps=4 | p1=768.7 → **768.7** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S1/plain num_warps=4` | mode=simt bytes=1024 name=multi_L2S1/plain num_warps=4 | p1=282.1 → **282.1** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S1/t0-stored-first num_warps=4` | mode=simt bytes=1024 name=multi_L2S1/t0-stored-first num_warps=4 | p1=716.4 → **716.4** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=1024 name=multi_L2S1/t0first+pinned num_warps=4` | mode=simt bytes=1024 name=multi_L2S1/t0first+pinned num_warps=4 | p1=760.5 → **760.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=load/chain(idx->block) num_warps=4` | mode=simt bytes=4096 name=load/chain(idx->block) num_warps=4 | p1=717.9 → **717.9** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=load/pinned-to-t0 num_warps=4` | mode=simt bytes=4096 name=load/pinned-to-t0 num_warps=4 | p1=638.8 → **638.8** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=load/plain num_warps=4` | mode=simt bytes=4096 name=load/plain num_warps=4 | p1=608.4 → **608.4** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=load/t0-stored-first num_warps=4` | mode=simt bytes=4096 name=load/t0-stored-first num_warps=4 | p1=609.6 → **609.6** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L0S1/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L0S1/pinned num_warps=4 | p1=678.8 → **678.8** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L0S1/plain num_warps=4` | mode=simt bytes=4096 name=multi_L0S1/plain num_warps=4 | p1=633.4 → **633.4** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L0S1/t0-stored-first num_warps=4` | mode=simt bytes=4096 name=multi_L0S1/t0-stored-first num_warps=4 | p1=681.5 → **681.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L0S1/t0first+pinned num_warps=4` | mode=simt bytes=4096 name=multi_L0S1/t0first+pinned num_warps=4 | p1=683.3 → **683.3** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S0/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L1S0/pinned num_warps=4 | p1=633.4 → **633.4** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S0/plain num_warps=4` | mode=simt bytes=4096 name=multi_L1S0/plain num_warps=4 | p1=626.5 → **626.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S0/t0-stored-first num_warps=4` | mode=simt bytes=4096 name=multi_L1S0/t0-stored-first num_warps=4 | p1=560.6 → **560.6** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S0/t0first+pinned num_warps=4` | mode=simt bytes=4096 name=multi_L1S0/t0first+pinned num_warps=4 | p1=619.2 → **619.2** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S1/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L1S1/pinned num_warps=4 | p1=1451.5 → **1451.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S1/plain num_warps=4` | mode=simt bytes=4096 name=multi_L1S1/plain num_warps=4 | p1=602.1 → **602.1** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S1/t0-stored-first num_warps=4` | mode=simt bytes=4096 name=multi_L1S1/t0-stored-first num_warps=4 | p1=1419.0 → **1419.0** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L1S1/t0first+pinned num_warps=4` | mode=simt bytes=4096 name=multi_L1S1/t0first+pinned num_warps=4 | p1=1445.5 → **1445.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S0/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L2S0/pinned num_warps=4 | p1=749.5 → **749.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S0/plain num_warps=4` | mode=simt bytes=4096 name=multi_L2S0/plain num_warps=4 | p1=695.7 → **695.7** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S0/t0-stored-first num_warps=4` | mode=simt bytes=4096 name=multi_L2S0/t0-stored-first num_warps=4 | p1=671.0 → **671.0** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S0/t0first+pinned num_warps=4` | mode=simt bytes=4096 name=multi_L2S0/t0first+pinned num_warps=4 | p1=711.3 → **711.3** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S1/pinned num_warps=4` | mode=simt bytes=4096 name=multi_L2S1/pinned num_warps=4 | p1=1585.4 → **1585.4** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S1/plain num_warps=4` | mode=simt bytes=4096 name=multi_L2S1/plain num_warps=4 | p1=523.5 → **523.5** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S1/t0-stored-first num_warps=4` | mode=simt bytes=4096 name=multi_L2S1/t0-stored-first num_warps=4 | p1=1499.0 → **1499.0** | 第 1 遍 | - / - |  | - |
| `mode=simt bytes=4096 name=multi_L2S1/t0first+pinned num_warps=4` | mode=simt bytes=4096 name=multi_L2S1/t0first+pinned num_warps=4 | p1=1570.6 → **1570.6** | 第 1 遍 | - / - |  | - |
