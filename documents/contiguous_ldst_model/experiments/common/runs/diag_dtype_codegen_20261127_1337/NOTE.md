# 这次运行的说明

这次是从会话里直接用 python 启动的（没有经过 `run_one.sh`），所以没有 `run.log`。
下面是从当时的会话输出里摘出来的命令和结果（每组的访存指令各留第一条）。时间 2026-11-27 13:37，37 的卡 1（只编译，不启动，卡的状态无关）。

## 命令

```bash
cd /root/work/loadstore_078/contiguous_ldst_model/experiments
timeout 600 python -u common/diag_dtype_codegen.py --out-dir /root/work/ldst_runs/diag_20261127/dt
```

默认：`--num-warps 16`、`--bytes 16384`、`--ops load store`，`compile_mode="simt_only"`，grid=1，五种 dtype。

## 当时的输出

```
load  int8  I=32 : 对数据的访存指令 10 条；向量形状计数 {'1xi64': 2, '8xi8': 4, '2xi32': 4}
        %81 = llvm.load %78 : !llvm.ptr<1> -> vector<8xi8>
load  fp16  I=16 : 对数据的访存指令 10 条；向量形状计数 {'1xi64': 2, '4xf16': 4, '2xi32': 4}
        %73 = llvm.load %70 : !llvm.ptr<1> -> vector<4xf16>
load  bf16  I=16 : 对数据的访存指令 10 条；向量形状计数 {'1xi64': 2, '4xbf16': 4, '2xi32': 4}
        %73 = llvm.load %70 : !llvm.ptr<1> -> vector<4xbf16>
load  fp32  I=8  : 对数据的访存指令 10 条；向量形状计数 {'1xi64': 2, '2xf32': 4, '2xi32': 4}
        %69 = llvm.load %66 : !llvm.ptr<1> -> vector<2xf32>
load  int64 I=4  : 对数据的访存指令 10 条；向量形状计数 {'1xi64': 10}
        %68 = llvm.load %65 : !llvm.ptr<1> -> vector<1xi64>
store int8  I=32 : 对数据的访存指令 6 条；向量形状计数 {'1xi64': 2, '2xi32': 4}
store fp16  I=16 : 对数据的访存指令 6 条；向量形状计数 {'1xi64': 2, '2xi32': 4}
store bf16  I=16 : 对数据的访存指令 6 条；向量形状计数 {'1xi64': 2, '2xi32': 4}
store fp32  I=8  : 对数据的访存指令 6 条；向量形状计数 {'1xi64': 2, '2xi32': 4}
store int64 I=4  : 对数据的访存指令 6 条；向量形状计数 {'1xi64': 6}
```

（"10 条"里 4 条是对数据的 load、4 条是把值存进 OUT、2 条是 TIME；"6 条"是 4 条数据 store 加 2 条 TIME。）

## 文件

- `temps/load__<dtype>/temps/module.hivm.opt.mlir`、`temps/store__<dtype>/temps/module.hivm.opt.mlir`：最后一层 IR。
  fp16 与 bf16 的 load kernel 各 259 行，去掉 SSA 编号后逐行对比，**只在元素类型上不同**
  （`vector<4xf16>` 对 `vector<4xbf16>`），没有多出来的指令。所以两者时间的差别不在这一层，在更底层的指令选择或硬件执行上。
- `temps/<op>__<dtype>/kernel.patched.ttir.mlir`：交给 bishengir 的 TTIR。

结论见 `../../../../FINDINGS.md` §11.3 的 S3。
