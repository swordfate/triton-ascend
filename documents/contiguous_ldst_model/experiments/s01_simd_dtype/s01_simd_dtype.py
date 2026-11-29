"""S1 —— simd 下 dtype 能否并入字节数（Ascend 950PR / triton-ascend，mode = simd）。

问题：simd 用 MTE（DMA）搬数据。每次访问的总字节数相同时，时间是否与 dtype 无关？
用静态 mask 做出来的"非 2 的幂有效字节数"，是否落在同一条字节曲线上？

变体表（与 DESIGN.md §2 一致）。三个组共用下面同一副骨架，被比较的两行之间只有一处
intended 差别：

  | 组   | op    | 变体                                                | 与对照的唯一差别            | 说明 |
  |------|-------|-----------------------------------------------------|-----------------------------|------|
  | A    | load  | bytes x dtype，N_VALID = 0（无 mask）                | dtype（itemsize 1/2/2/4/8） | 元素数 = bytes / itemsize = BLOCK |
  | A    | store | bytes x dtype，N_VALID = 0（无 mask）                | dtype（itemsize 1/2/2/4/8） | v = (offs + 1).to(元素类型)，在第一个 barrier 之前算好 |
  | Bref | load  | fp32，BLOCK = 不小于 N_VALID 的最小 2 的幂，N_VALID = 0 | 无（它是 B 的对照）   | 与紧随其后的 B 点 BLOCK 相同 |
  | Bref | store | 同上                                                 | 无（它是 B 的对照）          | 同上 |
  | B    | load  | fp32，BLOCK 同上，N_VALID = N                        | 窗口内的 load 多了静态 mask  | x = tl.load(X + offs, mask=m) |
  | B    | store | fp32，BLOCK 同上，N_VALID = N                        | 窗口内的 store 多了静态 mask | tl.store(D + offs, v, mask=m) |

  对照关系：A 组内部比 dtype（同 bytes）；B 对 Bref（同 dtype、同 BLOCK、时间上相邻）；
  B 的有效字节（N_VALID x 4）对 fp32 无 mask 的 2 的幂曲线（线性内插）。

窗口骨架（load；store 把窗口内的 load 换成 tl.store(D + offs, v[, mask=m])，没有 sink）：

      pid = tl.program_id(0)
      offs_local = tl.arange(0, BLOCK)
      offs = pid * BLOCK + offs_local              # 窗口前：地址
      [m = offs_local < N_VALID]                   # 窗口前：只在 N_VALID > 0 时存在（编译期开关）
      [v = (offs + 1).to(元素类型)]                # 窗口前：只在 store 里存在
      tl.debug_barrier()
      t0 = clk()
      tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
      x = tl.load(X + offs[, mask=m])              # 被测操作
      tl.debug_barrier()
      t1 = clk()
      tl.store(OUT + offs, x)                      # 窗口外的 sink，三个组逐字相同
      tl.store(TIME + pid * 16 + 1, t1)

默认取值：bytes {256, 1024, 4096, 16384, 65536} x dtype {int8, fp16, bf16, fp32, int64}
          x op {load, store}；N_VALID {37, 105, 781, 4625, 12000} x op；grid 默认 1（--grids）。
          共 64 个编译变体（A 50、B 10、Bref 新增 4，其余 Bref 复用 A 的二进制）。
--quick  ：bytes {1024, 16384}，N_VALID {781}。共 24 个编译变体。
--passes ：通用参数，默认 2 遍。第 1 遍边编译边测、只作参考；结论只用最后一遍（pass_idx 最大）。
--dry-run：只编译不启动，不打印分析。

运行：python s01_simd_dtype/s01_simd_dtype.py [--grids 1 56] [--quick] [--dump-ir]
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

EXP = "s01_simd_dtype"
MODE = "simd"
OPS = ("load", "store")
DTYPES = ("int8", "fp16", "bf16", "fp32", "int64")
ITEMSIZE = {"int8": 1, "fp16": 2, "bf16": 2, "fp32": 4, "int64": 8}
FP32_BYTES = 4
BYTES_FULL = (256, 1024, 4096, 16384, 65536)
BYTES_QUICK = (1024, 16384)
NVALID_FULL = (37, 105, 781, 4625, 12000)
NVALID_QUICK = (781,)
SIMD_TILE_MAX = 128 * 1024
SPREAD_MAX = 0.05      # 判据阈值：同字节数下跨 dtype 的极差 (max - min) / mean < 5%
STATUS_MARK = {"skipped_precheck": "skip", "error": "err", "compile_error": "cerr", "compiled": "comp"}


# --------------------------------------------------------------------------
# kernel。尺寸和开关全部走 constexpr 参数：jit 函数里不能引用模块级的普通全局量。
# N_VALID = 0 表示不带 mask（A、Bref 组）；N_VALID > 0 表示带静态 mask（B 组）。
# --------------------------------------------------------------------------
@triton.jit
def s01_load(X, OUT, TIME, BLOCK: tl.constexpr, N_VALID: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local              # 窗口前：地址
    if N_VALID > 0:                              # 编译期开关：N_VALID = 0 时不生成任何 mask 代码
        m = offs_local < N_VALID                 # 窗口前：静态 mask
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    if N_VALID > 0:
        x = tl.load(X + offs, mask=m)            # 被测 load（B 组）
    else:
        x = tl.load(X + offs)                    # 被测 load（A、Bref 组）
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)                      # 窗口外的 sink，三个组逐字相同
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def s01_store(D, TIME, BLOCK: tl.constexpr, N_VALID: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local              # 窗口前：地址
    v = (offs + 1).to(D.dtype.element_ty)        # 窗口前（第一个 barrier 之前）：要写的值
    if N_VALID > 0:
        m = offs_local < N_VALID                 # 窗口前：静态 mask
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    if N_VALID > 0:
        tl.store(D + offs, v, mask=m)            # 被测 store（B 组）
    else:
        tl.store(D + offs, v)                    # 被测 store（A、Bref 组）
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


# --------------------------------------------------------------------------
# 配置表
# --------------------------------------------------------------------------
def build_configs(args):
    """配置表按"对照组在时间上相邻"排序：A 组同 bytes 的 5 个 dtype 连着跑；
    B 组每个 N_VALID 先跑它的对照 Bref，再跑带 mask 的 B。"""
    bytes_list = BYTES_QUICK if args.quick else BYTES_FULL
    nvalid_list = NVALID_QUICK if args.quick else NVALID_FULL
    cfgs = []
    for op in OPS:
        for nb in bytes_list:
            for name in DTYPES:
                assert nb % ITEMSIZE[name] == 0, (nb, name)
                block = nb // ITEMSIZE[name]
                assert block & (block - 1) == 0, block
                cfgs.append(dict(group="A", op=op, dtype=name, block=block, n_valid=0))
        for nv in nvalid_list:
            blk = H.next_pow2(nv)
            cfgs.append(dict(group="Bref", op=op, dtype="fp32", block=blk, n_valid=0))
            cfgs.append(dict(group="B", op=op, dtype="fp32", block=blk, n_valid=nv))
    return cfgs


def n_compiles(cfgs):
    """要编译的不同变体数：(op, dtype, BLOCK, N_VALID) 相同的配置共用一个二进制。"""
    return len({(c["op"], c["dtype"], c["block"], c["n_valid"]) for c in cfgs})


def args_load(grid, block, dtype):
    def make_args(time_buf, sl):
        x = sl.get(grid * block, dtype)
        o = sl.get(grid * block, dtype)
        return (x, o, time_buf)
    return make_args


def args_store(grid, block, dtype):
    def make_args(time_buf, sl):
        d = sl.get(grid * block, dtype)
        return (d, time_buf)
    return make_args


def skip_row(tag, meta, grid, reason, status="skipped_precheck"):
    """预检不过的行（不编译、不测量）。status 用 skipped_precheck，H.finish 不把它算作 error。"""
    row = dict(meta)
    row.update(status=status, tag=tag, reason=reason, grid=grid)
    print("[SKIP] %s: %s" % (tag, reason), flush=True)
    return row


def measure(run, grid, c, p):
    """跑一个配置，返回结果行（ok / error / skipped_precheck）。"""
    name, block, nv = c["dtype"], c["block"], c["n_valid"]
    itemsize = ITEMSIZE[name]
    meta = dict(mode=MODE, group=c["group"], op=c["op"], dtype=name, block=block, elements=block,
                itemsize=itemsize, bytes=block * itemsize, n_valid=nv,
                eff_bytes=(nv if nv > 0 else block) * itemsize, pass_idx=p)
    tag = "%s/%s/blk%d_%s_nv%d" % (c["group"], c["op"], block, name, nv)
    if block * itemsize > SIMD_TILE_MAX:
        return skip_row(tag, meta, grid, "simd tile %d B > %d B" % (block * itemsize, SIMD_TILE_MAX))
    cexpr = {"BLOCK": block, "N_VALID": nv}
    if c["op"] == "load":
        return run.run(s01_load, args_load(grid, block, H.dtype_of(name)), tag, constexpr=cexpr, **meta)
    return run.run(s01_store, args_store(grid, block, H.dtype_of(name)), tag, constexpr=cexpr, **meta)


# --------------------------------------------------------------------------
# 分析用的小工具
# --------------------------------------------------------------------------
def find(rows, **key):
    """按键取最后一条匹配的行（不论状态）；没有则返回 None。"""
    hit = None
    for r in rows:
        if all(r.get(k) == v for k, v in key.items()):
            hit = r
    return hit


def spilled(r):
    """bishengir 报告的私栈 stack_bytes > 0：值被甩到私栈（寄存器溢出），不是干净的访存探针。
    这是唯一的溢出判据；simd 行不报告这个数（None），不算溢出。"""
    return r is not None and (r.get("stack_bytes") or 0) > 0


def val(r, key="ppmax_ns"):
    """ok 行的数值字段（寄存器溢出到私栈但能跑的行也算）。缺行、预检跳过、出错、只编译的行返回 None。"""
    if r is not None and r.get("status") == "ok":
        return r.get(key)
    return None


def show(x, nd=1, w=11):
    """表格单元：数值右对齐；None 显示为 -。"""
    if x is None:
        return "-".rjust(w)
    return ("{:>%d.%df}" % (w, nd)).format(x)


def show_row(r, key="ppmax_ns", nd=1, w=11):
    """表格单元：干净的 ok 行显示数值；溢出行标 SPILL；其它行显示状态记号。"""
    if r is None:
        return "-".rjust(w)
    if r.get("status") != "ok":
        return STATUS_MARK.get(r.get("status"), "?").rjust(w)
    return show(r.get(key), nd, w)


def spread_pct(vals):
    """(max - min) / mean，单位 %；有效值不足两个时返回 None。"""
    v = [x for x in vals if x is not None]
    if len(v) < 2:
        return None
    return 100.0 * (max(v) - min(v)) / (sum(v) / len(v))


def ratio(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def devpct(x, w=9, nd=2):
    """比值相对 1 的偏离，带符号百分数；None 显示为 -。"""
    if x is None:
        return "-".rjust(w)
    return ("{:>+%d.%df}%%" % (w, nd)).format(100.0 * (x - 1.0))


def interp(curve, x):
    """在 fp32 无 mask 的 2 的幂曲线上按字节线性内插（T ≈ a + b·bytes 时线性内插是精确的）。
    x 落在曲线的 [min, max] 之外时返回 None。"""
    ks = sorted(curve)
    for lo, hi in zip(ks, ks[1:]):
        if lo <= x <= hi:
            return curve[lo] + (curve[hi] - curve[lo]) * (x - lo) / float(hi - lo)
    return None


def classify(r_block, r_eff):
    """一个静态 mask 点更像哪个参照：按补齐的 BLOCK 计、按有效字节计、都像、都不像。"""
    if r_block is None:
        return "n/a"
    on_block = abs(r_block - 1.0) < SPREAD_MAX
    on_eff = r_eff is not None and abs(r_eff - 1.0) < SPREAD_MAX
    if on_block and on_eff:
        return "both"
    if on_block:
        return "padded-block"
    if on_eff:
        return "eff-bytes"
    return "neither"


def res_cell(r, w=11):
    """资源单元：bishengir 报告的 stack_bytes / used_regs；stack_bytes > 0 即寄存器溢出，标 SPILL。"""
    if r is None:
        return "-".rjust(w)
    if r.get("status") != "ok":
        return STATUS_MARK.get(r.get("status"), "?").rjust(w)
    st, rg = r.get("stack_bytes"), r.get("used_regs")
    if st is None:
        return "-".rjust(w)
    if st > 0:
        return ("SPILL(%s)/%s" % (st, rg)).rjust(w)
    return ("%s/%s" % (st, rg)).rjust(w)


def compile_report(rows):
    """各状态的行数、bishengir 输出里疑似溢出的行、stack_bytes > 0 的行（dry-run 与正式运行都打印）。"""
    n = {}
    for r in rows:
        n[str(r.get("status"))] = n.get(str(r.get("status")), 0) + 1
    print("\n== rows by status: " + "  ".join("%s=%d" % (k, v) for k, v in sorted(n.items())), flush=True)
    hits = [r for r in rows if r.get("resource_hits")]
    print("== rows with resource keyword hits: %d" % len(hits))
    for r in hits[:6]:
        print("  %s: %s" % (r.get("tag"), r.get("resource_hits")))
    sp = [r for r in rows if (r.get("stack_bytes") or 0) > 0]
    print("== rows with stack_bytes > 0 (register spill): %d" % len(sp))
    for r in sp[:20]:
        print("  %s stack_bytes=%s used_regs=%s" % (r.get("tag"), r.get("stack_bytes"), r.get("used_regs")))


def sanity(rows):
    """最后一遍 ok 行的自检：simd 下不应走纯 simt 编译，时钟占位符不应被补丁。"""
    ok = [r for r in rows if r.get("status") == "ok"]
    bad = [r for r in ok if r.get("mode") != MODE or r.get("pure_simt") or r.get("clock_patched")]
    if bad:
        print("[WARN] %d ok rows were not compiled as plain simd:" % len(bad))
        for r in bad[:8]:
            print("   %s pure_simt=%s clock_patched=%s" % (r.get("tag"), r.get("pure_simt"), r.get("clock_patched")))
    else:
        print("sanity: %d ok rows in the last pass, all compiled as plain simd "
              "(pure_simt=False, clock_patched=0)" % len(ok))
    sp = [r for r in ok if spilled(r)]
    n_rep = len([r for r in ok if r.get("stack_bytes") is not None])
    if sp:
        print("[NOTE] SPILL: %d of %d ok rows in the last pass have stack_bytes > 0; they are kept"
              "in every spread, ratio and verdict; the resource table shows the private-stack bytes:" % (len(sp), n_rep))
        for r in sp[:12]:
            print("   %s stack_bytes=%s used_regs=%s" % (r.get("tag"), r.get("stack_bytes"), r.get("used_regs")))
    else:
        print("spill check: 0 of %d ok rows spilled (%d report stack_bytes, the rest are simd rows)"
              % (len(ok), n_rep))


def resource_table(rows, grid, op, block_of, row_labels, cols):
    """与时间表同布局的资源表：每个单元是 stack_bytes / used_regs。"""
    print("{:>8s}".format("bytes") + "".join("{:>12s}".format(c) for c in cols) + "   (stack_bytes/used_regs)")
    for lab in row_labels:
        line = "{:>8s}".format(str(lab))
        for c in cols:
            line += res_cell(find(rows, grid=grid, op=op, **block_of(c, lab)), 12)
        print(line)


# --------------------------------------------------------------------------
# 分析
# --------------------------------------------------------------------------
def table_a(rows, grid, op, bytes_list):
    """[A] bytes x dtype 的 ppmax ns 表。返回 (grid, op, bytes, spread%)，只含 5 个 dtype 都 ok 的行。"""
    print("\n[A] ppmax ns, bytes x dtype, grid=%d op=%s; spread = (max - min) / mean across dtypes" % (grid, op))
    print("{:>8s}".format("bytes") + "".join("{:>11s}".format(d) for d in DTYPES) + "{:>9s}".format("spread%"))
    out = []
    for nb in bytes_list:
        vals, line = [], "{:>8d}".format(nb)
        for d in DTYPES:
            r = find(rows, grid=grid, group="A", op=op, dtype=d, block=nb // ITEMSIZE[d])
            vals.append(val(r))
            line += show_row(r)
        s = spread_pct(vals)
        line += show(s, 2, 9)
        print(line)
        if s is not None and all(v is not None for v in vals):
            out.append((grid, op, nb, s))

    def block_of(d, nb):
        return dict(group="A", dtype=d, block=nb // ITEMSIZE[d])

    resource_table(rows, grid, op, block_of, bytes_list, DTYPES)
    return out


def table_b(rows, grid, op, nvalid_list):
    """[B] 静态 mask：被测时间对同 BLOCK 的无 mask（Bref）、对 2 的幂曲线的有效字节内插。
    返回 [(grid, op, N_VALID, class), ...]。"""
    # fp32 无 mask 的 2 的幂曲线 bytes -> ns。行序是 A 在前、Bref 在后，同字节数时 Bref 覆盖 A
    # （Bref 与对应的 B 点在时间上相邻，取它更稳）
    curve = {}
    for r in rows:
        if (r.get("status") == "ok" and r.get("grid") == grid and r.get("op") == op
                and r.get("dtype") == "fp32" and r.get("n_valid") == 0):
            curve[r["bytes"]] = r["ppmax_ns"]
    pts = []
    for nv in nvalid_list:
        blk = H.next_pow2(nv)
        rm = find(rows, grid=grid, group="B", op=op, dtype="fp32", block=blk, n_valid=nv)
        ru = find(rows, grid=grid, group="Bref", op=op, dtype="fp32", block=blk, n_valid=0)
        ra = find(rows, grid=grid, group="A", op=op, dtype="fp32", block=blk, n_valid=0)
        r_block = ratio(val(rm), val(ru))
        it = interp(curve, nv * FP32_BYTES)
        r_eff = ratio(val(rm), it)
        pts.append(dict(nv=nv, blk=blk, rm=rm, ru=ru, ra=ra, r_block=r_block, it=it, r_eff=r_eff,
                        cls=classify(r_block, r_eff)))

    print("\n[B] static mask, fp32: masked (B) vs unmasked with the same BLOCK (Bref); grid=%d op=%s" % (grid, op))
    print("{:>7s} {:>6s} {:>10s} | {:>11s} {:>11s} {:>10s} | {:>11s} {:>8s}".format(
        "N_VALID", "BLOCK", "eff_bytes", "masked_ns", "unmasked_ns", "r_block", "A_row_ns", "A/Bref"))
    for p in pts:
        print("{:>7d} {:>6d} {:>10d} | {} {} {} | {} {}".format(
            p["nv"], p["blk"], p["nv"] * FP32_BYTES, show_row(p["rm"]), show_row(p["ru"]),
            devpct(p["r_block"]), show_row(p["ra"]), devpct(ratio(val(p["ru"]), val(p["ra"])), 8)))
    print("  r_block = masked / unmasked(Bref) - 1;  A/Bref = the same compiled variant measured in "
          "group A and again as Bref (repeatability)")
    for p in pts:
        print("{:>7s} {:>6s} {:>10s} | {} {}   {}".format(
            "stack/reg", "", "", res_cell(p["rm"]), res_cell(p["ru"]), res_cell(p["ra"])))

    print("\n[B] masked time vs the fp32 no-mask power-of-two curve (linear interp in bytes); grid=%d op=%s"
          % (grid, op))
    print("  pow2 curve bytes:ns -> " + "  ".join("%d:%.1f" % (k, curve[k]) for k in sorted(curve)))
    print("{:>7s} {:>6s} {:>10s} | {:>11s} {:>10s}  {}".format(
        "N_VALID", "BLOCK", "eff_bytes", "interp_ns", "r_eff", "class"))
    for p in pts:
        print("{:>7d} {:>6d} {:>10d} | {} {}  {}".format(
            p["nv"], p["blk"], p["nv"] * FP32_BYTES, show(p["it"]), devpct(p["r_eff"]), p["cls"]))
    print("  r_eff = masked / interp(effective bytes) - 1;  class: both = within threshold of both "
          "references, padded-block / eff-bytes = only that one, neither = a step")
    return [(grid, op, p["nv"], p["cls"]) for p in pts]


def analyze(all_rows, args, last):
    rows = [r for r in all_rows if r.get("pass_idx") == last]      # 只用最后一遍
    bytes_list = BYTES_QUICK if args.quick else BYTES_FULL
    nvalid_list = NVALID_QUICK if args.quick else NVALID_FULL
    sanity(rows)
    worst, classes = [], []
    for g in args.grids:
        for op in OPS:
            worst += table_a(rows, g, op, bytes_list)
        for op in OPS:
            classes += table_b(rows, g, op, nvalid_list)

    thr = 100 * SPREAD_MAX
    print("\n== verdict (threshold %.0f%%)" % thr)
    bad_a = [x for x in worst if x[3] >= thr]
    if not worst:
        print("A: no cell with all %d dtypes ok -> no conclusion" % len(DTYPES))
    elif bad_a:
        print("A: dtype does NOT fold into bytes: %d of %d cells over threshold, worst spread %.2f%%"
              % (len(bad_a), len(worst), max(x[3] for x in worst)))
        for x in bad_a[:10]:
            print("   grid=%d op=%s bytes=%d spread=%.2f%%" % x)
    else:
        print("A: dtype folds into bytes: worst spread %.2f%% over %d cells" % (max(x[3] for x in worst), len(worst)))

    n_cls = {}
    for _, _, _, cls in classes:
        n_cls[cls] = n_cls.get(cls, 0) + 1
    print("B: static-mask points by class: %s" % sorted(n_cls.items()))
    if not classes:
        print("B: no complete point -> no conclusion")
    elif n_cls.get("neither"):
        print("B: STEP - %d masked point(s) match neither the padded block nor the effective bytes"
              % n_cls["neither"])
    elif n_cls.get("n/a"):
        print("B: incomplete - %d point(s) have no measured reference" % n_cls["n/a"])
    else:
        print("B: no step - every point is within %.0f%% of at least one reference" % thr)


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="S1: does dtype fold into bytes in simd mode"))
    ap.add_argument("--grids", type=int, nargs="+", default=[1], help="grids to run (default: 1)")
    args = ap.parse_args()
    for name in DTYPES:
        assert torch.tensor([], dtype=H.dtype_of(name)).element_size() == ITEMSIZE[name], name
    ctx = H.begin(args, EXP)
    cfgs = build_configs(args)
    print("configs=%d per pass  distinct compiled variants=%d  grids=%s  passes=%d"
          % (len(cfgs), n_compiles(cfgs), args.grids, ctx["passes"]), flush=True)
    rows = []
    for p in range(ctx["passes"]):
        for g in args.grids:
            run = H.Runner(MODE, grid=g, n_launch=args.n_launch, warmup=args.warmup,
                           residency=args.residency, exp=EXP)
            for c in cfgs:
                rows.append(measure(run, g, c, p))
    compile_report(rows)
    if ctx["dry_run"]:
        return H.finish(ctx, rows, rates=[])
    try:
        analyze(H.best_rows(rows, ctx["passes"]), args, ctx["passes"] - 1)
    except Exception:
        # 分析出错不能丢掉已经测到的原始行：打印堆栈后照常落盘
        print("[WARN] analysis failed; raw rows are still saved", flush=True)
        traceback.print_exc()
    return H.finish(ctx, rows, rates=[])


if __name__ == "__main__":
    sys.exit(main())
