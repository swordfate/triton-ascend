"""S3 —— simt 下 dtype 怎么起作用（Ascend 950PR / triton-ascend，mode = simt_only）。

问题：simt 下，时间是由"每线程元素数 I"决定，还是由"一条 warp 级访存指令覆盖多少字节"决定？
两个网格从两个方向看同一件事：
  B 组（同 I）：I 相同、dtype 不同，字节量就不同。若各 dtype 的 ticks 接近，时间只看 I。
  A 组（同字节）：字节量相同、dtype 不同，I 就不同。若时间只看 I，int8（元素多、I 大）应明显慢于 fp32。

变体表（与 DESIGN.md §2 一致）。load、store 各一个 jit 函数，所有变体共用同一副骨架，
不带任何开关；变体之间只差 dtype（来自张量类型）和 BLOCK：

  | 组 | op    | 变体                                   | 对照                        | 说明 |
  | A  | load  | bytes x dtype（同字节量下比 dtype）     | 同 bytes 内比 dtype          | 元素数 = bytes / itemsize；同 bytes 的所有 dtype 用同一个 num_warps |
  | A  | store | 同上                                    | 同上                        | v = (offs + 1).to(元素类型)，在第一个 barrier 之前算好 |
  | B  | load  | I x dtype（同 I 下比 dtype）             | 同 I 内比 dtype              | 元素数 = I × 32 × num_warps；num_warps 取 --num-warps |
  | B  | store | 同上                                    | 同上                        | 同 A 的 store |

窗口骨架（load；store 把窗口内的 load 换成 tl.store(D + offs, v)，没有 sink）：

      pid = tl.program_id(0)
      offs = pid * BLOCK + tl.arange(0, BLOCK)    # 窗口前：地址
      [v = (offs + 1).to(D.dtype.element_ty)]     # 窗口前：只在 store 里
      tl.debug_barrier()
      t0 = clk()                                  # 窗口里只有读钟和被测的那一条访存
      tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
      x = tl.load(X + offs)                       # 被测操作
      tl.debug_barrier()
      t1 = clk()
      tl.store(OUT + offs, x)                     # 窗口外的 sink（只有 load）
      tl.store(TIME + pid * 16 + 1, t1)

num_warps：
  A 组：W = min(bytes / 512, 16)，同一个 bytes 下所有 dtype 相同。不同字节数的 W 不同，
        只在同一个字节数内比较。默认：1024 B -> W=2，4096 B -> W=8，16384 B -> W=16。
        封顶 16 的原因（编译检查）：fp16 / bf16 在 W = 32、I = 8 时就已经用了私栈 12 字节，
        窄类型在 32 个 warp 下的寄存器比 fp32 的溢出图更紧；降到 W = 16 后
        int8 / fp16 / bf16 / fp32 / int64 的 I 分别是 32 / 16 / 16 / 8 / 4。
  B 组：取 --num-warps（默认 4），I 在 {1, 2, 4, 8}。
  溢出策略：寄存器溢出到私栈（stack_bytes > 0）但能跑的行照常参与，只在表里标出私栈大小；编不过或运行出错的行记成 error 行并跳过。

默认取值：A 组 bytes {1024, 4096, 16384} x dtype {int8, fp16, bf16, fp32, int64}（W = 2 / 8 / 16）；
          B 组 I {1, 2, 4, 8} x dtype {int8, fp16, fp32, int64} x num_warps {4}；
          op {load, store}，grid 1。被测变体 62 个（A 30 + B 32，num_warps 不同，二进制不共用），
          另加每个 num_warps 2 个标频 kernel（默认 4 个 num_warps，共 8 个）。
--quick  ：A 组 bytes {4096}（W=8），B 组 I {1, 8}。被测变体 26 个，标频 kernel 4 个。
--bytes / --num-warps：覆盖取值（见 DESIGN.md §4）。
--passes ：通用参数，默认 2 遍；结论只用最后一遍。--dry-run：只编译不启动，不打印分析。

每一行结果都带 elements、bytes、I、num_warps 四个字段。

运行：python s03_simt_dtype/s03_simt_dtype.py [--quick] [--bytes ...] [--num-warps ...] [--dump-ir]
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

EXP = "s03_simt_dtype"
MODE = "simt"
OPS = ("load", "store")
GRID = 1
DTYPES_A = ("int8", "fp16", "bf16", "fp32", "int64")
DTYPES_B = ("int8", "fp16", "fp32", "int64")
ITEMSIZE = {"int8": 1, "fp16": 2, "bf16": 2, "fp32": 4, "int64": 8}
BYTES_A_FULL = (1024, 4096, 16384)
BYTES_A_QUICK = (4096,)
I_B_FULL = (1, 2, 4, 8)
I_B_QUICK = (1, 8)
BASE_WARPS_DEFAULT = [4]                        # B 组的 num_warps（--num-warps）
WARPS_PER_BYTE = 512                            # A 组：num_warps = bytes / 512，再封顶 MAX_WARPS_A
MAX_WARPS_A = 16                                # fp16 / bf16 在 W = 32、I = 8 时已溢出 12 字节（编译检查）
MIN_BYTES_A, MAX_BYTES_A = 512, 16384           # 使 A 组的 num_warps 落在 [1, 32]
MAX_WARPS_B = 32                                # README 的取值要求：B 组 1 <= I <= 8 且 num_warps <= 32
SPREAD_MAX = 0.05                               # 判据阈值：同 I 下跨 dtype 的极差 (max - min) / mean < 5%
STATUS_MARK = {"skipped_precheck": "skip", "error": "err", "compile_error": "cerr", "compiled": "comp"}


# --------------------------------------------------------------------------
# kernel。骨架与 S1 相同（S1 的 N_VALID 开关这里用不上，没有抄过来）。
# 尺寸走 constexpr 参数：jit 函数里不能引用模块级的普通全局量；dtype 只来自张量类型。
# --------------------------------------------------------------------------
@triton.jit
def s03_load(X, OUT, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)    # 窗口前：地址
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    x = tl.load(X + offs)                       # 被测 load
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)                     # 窗口外的 sink
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def s03_store(D, TIME, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)    # 窗口前：地址
    v = (offs + 1).to(D.dtype.element_ty)       # 窗口前（第一个 barrier 之前）：要写的值
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    tl.store(D + offs, v)                       # 被测 store
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


# --------------------------------------------------------------------------
# 配置表
# --------------------------------------------------------------------------
def grid_a_warps(nb):
    """A 组的 num_warps = min(bytes / 512, 16)：同一个字节量下所有 dtype 相同。
    1024 / 4096 / 16384 B -> W = 2 / 8 / 16（16384 B 封顶 16：fp16 / bf16 在 W = 32、I = 8 时溢出）。"""
    return min(nb // WARPS_PER_BYTE, MAX_WARPS_A)


def check_args(ap, args):
    """覆盖取值的合法性：失败就退出，不进入任何测量。"""
    for nb in (args.bytes or ()):
        if nb < MIN_BYTES_A or nb > MAX_BYTES_A or nb & (nb - 1):
            ap.error("--bytes: every value must be a power of two in [%d, %d]" % (MIN_BYTES_A, MAX_BYTES_A))
    for w in (args.num_warps or ()):
        if w < 1 or w > MAX_WARPS_B or w & (w - 1):
            ap.error("--num-warps: every value must be a power of two in [1, %d]" % MAX_WARPS_B)


def build_configs(args, warps_b):
    """A 组按 op -> bytes -> dtype 排序（同 bytes 的 dtype 在时间上相邻）；B 组按 op -> num_warps -> I -> dtype。"""
    bytes_a = list(args.bytes) if args.bytes else list(BYTES_A_QUICK if args.quick else BYTES_A_FULL)
    i_b = list(I_B_QUICK) if args.quick else list(I_B_FULL)
    cfgs = []
    for op in OPS:
        for nb in bytes_a:
            w = grid_a_warps(nb)
            for name in DTYPES_A:
                elems = nb // ITEMSIZE[name]
                assert elems & (elems - 1) == 0, (nb, name)
                cfgs.append(dict(group="A", op=op, dtype=name, elements=elems, warps=w))
        for w in warps_b:
            for i_val in i_b:
                for name in DTYPES_B:
                    cfgs.append(dict(group="B", op=op, dtype=name, elements=i_val * 32 * w, warps=w))
    return cfgs


def n_compiles(cfgs):
    """要编译的不同变体数（不含标频 kernel）：(op, dtype, 元素数, num_warps) 相同的配置共用一个二进制。"""
    return len({(c["op"], c["dtype"], c["elements"], c["warps"]) for c in cfgs})


def args_load(elems, dtype):
    def make_args(time_buf, sl):
        x = sl.get(elems, dtype)
        o = sl.get(elems, dtype)
        return (x, o, time_buf)
    return make_args


def args_store(elems, dtype):
    def make_args(time_buf, sl):
        d = sl.get(elems, dtype)
        return (d, time_buf)
    return make_args


def as_num(x):
    return int(x) if float(x).is_integer() else x


def own_row(tag, meta, reason, status):
    """脚本自己产生的行（不是 Runner.run 返回的）。meta 里不放 grid：它是 Runner.run 的形参名，
    放进去会被形参吃掉而不是记进行里；这里手工补上。"""
    row = dict(meta)
    row.update(status=status, tag=tag, reason=reason, grid=GRID)
    print("[%s] %s: %s" % (status.upper(), tag, reason), flush=True)
    return row


def measure(run, c, p):
    """跑一个配置，返回结果行。run 是对应 num_warps 的 Runner；没有 load 的 rate 时为 None。"""
    elems, w = c["elements"], c["warps"]
    itemsize = ITEMSIZE[c["dtype"]]
    meta = dict(mode=MODE, group=c["group"], op=c["op"], dtype=c["dtype"], elements=elems,
                itemsize=itemsize, bytes=elems * itemsize, num_warps=w,
                I=as_num(elems / (32.0 * w)), pass_idx=p)
    tag = "%s/g%d/%s/e%d_%s_w%d" % (c["group"], GRID, c["op"], elems, c["dtype"], w)
    if run is None:
        return own_row(tag, meta, "not run: no load rate (calibration failed)", "error")
    dtype = H.dtype_of(c["dtype"])
    if c["op"] == "load":
        return run.run(s03_load, args_load(elems, dtype), tag, constexpr={"BLOCK": elems}, **meta)
    return run.run(s03_store, args_store(elems, dtype), tag, constexpr={"BLOCK": elems}, **meta)


def calibrate(warps_list, args, p, rates_all):
    """每个 num_warps 把 load、store 各标一次频，同一遍的开头做。返回 {num_warps: {op: rate}}。"""
    rates = {}
    for w in warps_list:
        rates[w] = {}
        for op in OPS:
            try:
                r = H.calibrate_rate(op, GRID, num_warps=w, residency=args.residency)
            except Exception as e:
                print("[FAIL] calibrate_rate(%s, num_warps=%d): %s: %s"
                      % (op, w, type(e).__name__, str(e)[:300]), flush=True)
                continue
            r.update(pass_idx=p)
            rates[w][op] = r
            rates_all.append(r)
    return rates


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
    这是唯一的溢出判据。"""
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
    for r in sp[:30]:
        print("  %s stack_bytes=%s used_regs=%s" % (r.get("tag"), r.get("stack_bytes"), r.get("used_regs")))


def print_rates(rates_all, last):
    print("\n== rates of the last pass (CLOCK64 ticks per us; the conversion uses the load rate)")
    for r in rates_all:
        if r.get("pass_idx") != last:
            continue
        print("  num_warps=%d %s: rate_med=%.1f min=%.1f max=%.1f win/prof=%.3f"
              % (r["num_warps"], r["op"], r["rate_med"], r["rate_min"], r["rate_max"], r["win_over_prof"]))


def sanity(rows):
    """最后一遍 ok 行的自检：必须是纯 simt 编译且时钟补丁生效；列出溢出的行。"""
    ok = [r for r in rows if r.get("status") == "ok"]
    bad = [r for r in ok if not (r.get("pure_simt") and (r.get("clock_patched") or 0) > 0)]
    if bad:
        print("[WARN] %d ok rows are not pure simt with the clock patched:" % len(bad))
        for r in bad[:8]:
            print("   %s pure_simt=%s clock_patched=%s" % (r.get("tag"), r.get("pure_simt"), r.get("clock_patched")))
    else:
        print("sanity: %d ok rows in the last pass, all pure_simt with the clock patched" % len(ok))
    n_rep = len([r for r in ok if r.get("stack_bytes") is not None])
    sp = [r for r in ok if spilled(r)]
    if sp:
        print("[NOTE] SPILL: %d of %d ok rows in the last pass have stack_bytes > 0; they are kept"
              "in every spread, ratio and verdict; the resource table shows the private-stack bytes:" % (len(sp), n_rep))
        for r in sp[:20]:
            print("   %s stack_bytes=%s used_regs=%s" % (r.get("tag"), r.get("stack_bytes"), r.get("used_regs")))
    else:
        print("spill check: 0 of %d ok rows spilled (stack_bytes = 0)" % n_rep)


# --------------------------------------------------------------------------
# 分析
# --------------------------------------------------------------------------
def table_b(rows, nw, op, i_list):
    """[B] 同 I：各 dtype 的 ppmax ticks、跨 dtype 极差、ticks / I。
    返回 (num_warps, op, I, spread%)，只含 4 个 dtype 都干净 ok 的格。"""
    print("\n[B] equal I: ppmax ticks by dtype (num_warps=%d, op=%s); spread = (max - min) / mean across dtypes"
          % (nw, op))
    print("{:>3s} {:>8s}".format("I", "elements") + "".join("{:>10s}".format(d) for d in DTYPES_B)
          + "{:>9s}".format("spread%") + "{:>10s}".format("i8/fp32")
          + "  | ticks/I" + "".join("{:>10s}".format(d) for d in DTYPES_B))
    out = []
    for i_val in i_list:
        elems = i_val * 32 * nw
        rs = [find(rows, group="B", op=op, dtype=d, I=i_val, num_warps=nw) for d in DTYPES_B]
        ticks = [val(r, "ppmax_ticks") for r in rs]
        s = spread_pct(ticks)
        line = "{:>3d} {:>8d}".format(i_val, elems)
        line += "".join(show_row(r, "ppmax_ticks", 1, 10) for r in rs)
        line += show(s, 2, 9) + show(ratio(ticks[0], ticks[2]), 2, 10)
        line += "  |" + "".join(show(None if t is None else t / i_val, 2, 10) for t in ticks)
        print(line)
        print("{:>3s} {:>8s}".format("", "bytes") + "".join(show(r.get("bytes") if r is not None else None, 0, 10)
                                                          for r in rs))
        print("{:>3s} {:>8s}".format("", "stck/reg") + "".join(res_cell(r, 10) for r in rs))
        if s is not None and all(t is not None for t in ticks):
            out.append((nw, op, i_val, s))
    return out


def table_a(rows, op, bytes_list):
    """[A] 同字节量：各 dtype 的 ppmax ns、ns / byte、跨 dtype 极差（描述性，I 本来就不同）。"""
    print("\n[A] equal bytes: ppmax ns by dtype (op=%s); W = bytes / %d, the same for every dtype at that "
          "byte size" % (op, WARPS_PER_BYTE))
    print("{:>8s} {:>3s}".format("bytes", "W") + "".join("{:>10s}".format(d) for d in DTYPES_A)
          + "{:>9s}".format("spread%") + "{:>11s}".format("i8/fp32"))
    for nb in bytes_list:
        w = grid_a_warps(nb)
        rs = [find(rows, group="A", op=op, dtype=d, bytes=nb, num_warps=w) for d in DTYPES_A]
        ns = [val(r, "ppmax_ns") for r in rs]
        line = "{:>8d} {:>3d}".format(nb, w) + "".join(show_row(r, "ppmax_ns", 1, 10) for r in rs)
        line += show(spread_pct(ns), 2, 9) + show(ratio(ns[0], ns[3]), 2, 11)
        print(line)
        print("{:>8s} {:>3s}".format("I", "") + "".join(show(None if r is None else r.get("I"), 1, 10) for r in rs))
        print("{:>8s} {:>3s}".format("ns/byte", "")
              + "".join(show(None if x is None else x / nb, 4, 10) for x in ns))
        print("{:>8s} {:>3s}".format("stck/reg", "") + "".join(res_cell(r, 10) for r in rs))


def verdict(cells):
    thr = 100 * SPREAD_MAX
    print("\n== verdict on B (threshold %.0f%%; a cell = num_warps x op x I with all %d dtypes ok and not "
          "spilled)" % (thr, len(DTYPES_B)))
    if not cells:
        print("B: no complete cell -> no conclusion")
        return
    bad = [x for x in cells if x[3] >= thr]
    worst = max(x[3] for x in cells)
    if bad:
        print("B: dtype does NOT reduce to I: %d of %d cells over threshold, worst spread %.2f%%"
              % (len(bad), len(cells), worst))
        for x in bad[:10]:
            print("   num_warps=%d op=%s I=%d spread=%.2f%%" % x)
        print("DECISION: simt time is NOT a function of (I, num_warps) alone; dtype has an effect of its own")
    else:
        print("B: dtype reduces to I: worst spread %.2f%% over %d cells" % (worst, len(cells)))
        print("DECISION: simt time depends only on (I, num_warps); dtype acts only through the element count")


def analyze(all_rows, args, warps_b, last, rates_all):
    rows = [r for r in all_rows if r.get("pass_idx") == last]      # 只用最后一遍
    bytes_a = list(args.bytes) if args.bytes else list(BYTES_A_QUICK if args.quick else BYTES_A_FULL)
    i_b = list(I_B_QUICK) if args.quick else list(I_B_FULL)
    print_rates(rates_all, last)
    sanity(rows)
    cells = []
    for w in warps_b:
        for op in OPS:
            cells += table_b(rows, w, op, i_b)
    for op in OPS:
        table_a(rows, op, bytes_a)
    verdict(cells)


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="S3: how does dtype act in simt mode"))
    ap.add_argument("--num-warps", type=int, nargs="+", default=None,
                    help="num_warps list for grid B, equal I (default: 4)")
    ap.add_argument("--bytes", type=int, nargs="+", default=None,
                    help="per-access bytes for grid A, equal bytes (default: 1024 4096 16384; --quick: 4096); "
                         "grid A uses num_warps = bytes / 512")
    args = ap.parse_args()
    check_args(ap, args)
    for name in DTYPES_A:
        assert torch.tensor([], dtype=H.dtype_of(name)).element_size() == ITEMSIZE[name], name
    warps_b = list(args.num_warps or BASE_WARPS_DEFAULT)
    cfgs = build_configs(args, warps_b)
    warps = sorted({c["warps"] for c in cfgs})
    ctx = H.begin(args, EXP)
    print("configs=%d per pass  distinct compiled variants=%d (+2 rate kernels per num_warps)  "
          "num_warps used=%s  passes=%d"
          % (len(cfgs), n_compiles(cfgs), warps, ctx["passes"]), flush=True)
    rows, rates_all = [], []
    for p in range(ctx["passes"]):
        rates = calibrate(warps, args, p, rates_all)                # 每遍开头重新标频
        runners = {}
        for w in warps:
            if "load" in rates[w]:
                runners[w] = H.Runner("simt", grid=GRID, num_warps=w, rate=rates[w]["load"],
                                      n_launch=args.n_launch, warmup=args.warmup,
                                      residency=args.residency, exp=EXP)
        for c in cfgs:
            rows.append(measure(runners.get(c["warps"]), c, p))
    compile_report(rows)
    if ctx["dry_run"]:
        return H.finish(ctx, rows, rates=rates_all)
    try:
        analyze(H.best_rows(rows, ctx["passes"]), args, warps_b, ctx["passes"] - 1, rates_all)
    except Exception:
        # 分析出错不能丢掉已经测到的原始行：打印堆栈后照常落盘
        print("[WARN] analysis failed; raw rows are still saved", flush=True)
        traceback.print_exc()
    return H.finish(ctx, rows, rates=rates_all)


if __name__ == "__main__":
    sys.exit(main())
