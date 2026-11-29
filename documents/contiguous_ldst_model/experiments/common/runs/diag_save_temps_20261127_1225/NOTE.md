# 这次运行的说明

这次是从会话里直接用 python 启动的（没有经过 `run_one.sh`），所以没有 `run.log`。
下面是从当时的会话输出里摘出来的命令和关键结果。时间 2026-11-27 12:25，37 的卡 1（只编译，不启动，卡的状态无关）。

## 命令

```bash
cd /root/work/loadstore_078/contiguous_ldst_model/experiments
timeout 900 python -u common/diag_save_temps.py --out-dir /root/work/ldst_runs/diag_20261127/save_temps
```

默认的三个 case：L1S0（窗口里 1 条 load）、L1S1（1 条 load 后 1 条 store）、L2S1（2 条 load 后 1 条 store），
都是 simt、`compile_mode="simt_only"`。脚本把交给 bishengir 的 TTIR 存下来，再用 `--save-temps` 重新编一遍。

## 文件

- `temps/simt__L1S0/temps/module.hivm.opt.mlir`：只有 load 的 kernel 的最后一层 IR。窗口里的顺序是
  `sync_threads → clock64 → load → fadd → sync_threads`，第一次读钟在原位。
- `temps/simt__L1S1/temps/module.hivm.opt.mlir`：load 之后有 store 的 kernel。顺序是
  `sync_threads → load → fadd → store → clock64 → sync_threads`——**第一次读钟被排到了 load 和 store 之后**，
  和第二次读钟只隔一个 `sync_threads`。
- `temps/simt__L2S1/temps/module.hivm.opt.mlir`：同 L1S1，两次 load 之后是 store，再是 clock64。
- `temps/<case>/kernel.patched.ttir.mlir`：交给 bishengir 的 TTIR（时钟占位符已换成 `ascend_dpx.clock64`）。
  在这一层读钟仍在最前面（`gpu.barrier` 之后第一个操作）。所以下沉发生在 bishengir 内部，TTIR 里看不到。

## 当时的输出（编译结果）

```
simt__L1S0: rc=0  Used register number: 16
simt__L1S1: rc=0  Used register number: 18
simt__L2S1: rc=0  Used register number: 19
```

结论见 `../../../../FINDINGS.md` §11.1 第 3 条；对照的数在 `../diag_load_order_20261127_1216/` 和 `../diag_load_order_20261127_1232/`。
