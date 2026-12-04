"""S2 —— mask 对纯 load / store 的影响（Ascend 950PR / triton-ascend，simd 与 simt 各一遍）。

问题：两个其它方面完全相同的程序，一个不带 mask，一个带"运行时全 true 的动态 mask"（另有一个带
静态 mask），窗口内的 load / store 本身差多少？simd 和 simt 下各是多少？
整个实验的重点是：mask 必须在计时窗口之外生成，否则 mask 的计算会污染窗口。
所有变体的读钟都是 t0 = clk()；mask（以及 store 要写的值）在第一个 barrier 之前算好。
（2026-11-27 之前带动态 mask 的变体和所有 store 写成 t0 = clk() + anchor(...)，编译出来归约
落在窗口里，已去掉。）

变体表（与 DESIGN.md §2 一致）。load、store 各一个 jit 函数；同一格（同 bytes）里的变体之间
只差 constexpr 开关 MASK_KIND / N_VALID / OTHER 和窗口内那一条访存语句：

  load（每格 5 个变体。sink 是窗口外的 tl.store(OUT + offs, x)，各变体逐字相同、不带 mask）
  | 变体      | 与对照 none 的唯一差别                                      | 窗口内的 load                             |
  |-----------|--------------------------------------------------------------|-------------------------------------------|
  | none      | 无 mask（对照）                                                | x = tl.load(X + offs)                     |
  | dyn       | 动态 mask；cut 是运行时标量（do_not_specialize），宿主传 cut = BLOCK | x = tl.load(X + offs, mask=m)        |
  | dyn_other | 同 dyn，另加 other = 0.0                                       | x = tl.load(X + offs, mask=m, other=0.0)  |
  | stat_full | 静态 mask，m = offs_local < BLOCK（编译期已知全 true）           | x = tl.load(X + offs, mask=m)             |
  | stat_part | 静态 mask，m = offs_local < N_VALID，N_VALID = BLOCK // 2        | x = tl.load(X + offs, mask=m)             |

  store（每格 4 个变体。v = (offs + 1).to(tl.float32) 在窗口前算好）
  | none      | 无 mask（对照）                                                | tl.store(D + offs, v)                     |
  | dyn       | 动态 mask（cut 运行时，= BLOCK）                                 | tl.store(D + offs, v, mask=m)             |
  | stat_full | 静态 mask，m = offs_local < BLOCK                                | tl.store(D + offs, v, mask=m)             |
  | stat_part | 静态 mask，m = offs_local < N_VALID = BLOCK // 2                 | tl.store(D + offs, v, mask=m)             |

  额外对照 X（有效元素数；不在 --quick 里）。两对都是"遮掉一部分的大 BLOCK"对"刚好那么多元素的
  无 mask 小 BLOCK"。两侧 num_warps 相同，取 masked 一侧的 BLOCK 按下面的规则定出来的值：
  | 对 | masked 一侧                                             | unmasked 一侧（新增行）       | num_warps（simt） |
  | p1 | stat_part(BLOCK = 1024, N_VALID = 512)：就是主表 bytes = 4096 的 stat_part | none(BLOCK = 512)，2048 B | 4 |
  | p2 | stat_part4(BLOCK = 4096, N_VALID = 1024)：新增行             | none(BLOCK = 1024)，4096 B    | 16 |

窗口骨架（load；store 把窗口内的 load 换成 tl.store(D + offs, v[, mask=m])，没有 sink）：

      pid = tl.program_id(0)
      offs_local = tl.arange(0, BLOCK)
      offs = pid * BLOCK + offs_local              # 窗口前：地址
      [m = offs_local < cut]                       # 窗口前：动态 mask（只在 MASK_KIND = "dyn"）
      [m = offs_local < N_VALID]                   # 窗口前：静态 mask（只在 MASK_KIND = "stat"）
      [v = (offs + 1).to(tl.float32)]              # 窗口前：只在 store 里
      tl.debug_barrier()
      t0 = clk()                                   # 窗口里只有读钟和被测的那一条访存
      tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
      x = tl.load(X + offs[, mask=m[, other=0.0]]) # 被测操作
      tl.debug_barrier()
      t1 = clk()
      tl.store(OUT + offs, x)                      # 窗口外的 sink（只有 load）
      tl.store(TIME + pid * 16 + 1, t1)

simt 的 num_warps：每个 bytes 一个，同格所有变体相同，使 I = BLOCK / (32 * num_warps) 落在 [1, 8]。
以 base（--num-warps，默认 4）为准：I 在 [1, 8] 内就用 base；I < 1 时降到 I = 2；I > 8 时升到 I = 8。
默认取值下：256 B -> W=1（I=2），1024 B -> W=4（I=2），4096 B -> W=4（I=8），16384 B -> W=16（I=8）。
simd 不看 num_warps。

默认取值：bytes {256, 1024, 4096, 16384}，fp32，grid 默认 1（--grids）。
          被测变体 84 个（simd 42 + simt 42），另加 6 个标频 kernel（num_warps 1 / 4 / 16 各一对）。
--quick  ：bytes {1024, 4096}（simt 都是 W=4），不含额外对照。
--bytes / --num-warps：覆盖取值（见 DESIGN.md §4）。
--passes ：通用参数，默认 2 遍；结论只用最后一遍。--dry-run：只编译不启动，不打印分析。

运行：python s02_mask/s02_mask.py [--grids 1 56] [--quick] [--bytes ...] [--num-warps ...] [--dump-ir]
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

EXP = "s02_mask"
OPS = ("load", "store")
ITEMSIZE = 4                                    # fp32
VARIANTS = {"load": ("none", "dyn", "dyn_other", "stat_full", "stat_part"),
            "store": ("none", "dyn", "stat_full", "stat_part")}
BYTES_FULL = (256, 1024, 4096, 16384)
BYTES_QUICK = (1024, 4096)
BASE_WARPS_DEFAULT = [4]                        # simt 的基准 warp 数（--num-warps）
MAX_WARPS = 32                                  # README 的取值要求：1 <= I <= 8 且 num_warps <= 32
MIN_BYTES, MAX_BYTES = 256, 32768               # 256 B 是 I >= 1 的最小格；32768 B 时 W = 32、I = 8
SIMD_TILE_MAX = 128 * 1024
GAP_MAX = 0.05                                  # 判据阈值：|dyn - none| / none < 5%
# 额外对照里要新增的行：(变体, BLOCK, 用来定 num_warps 的 BLOCK, 对, 角色)
X_ROWS = (("none", 512, 1024, "p1", "ref"),
          ("none", 1024, 4096, "p2", "ref"),
          ("stat_part4", 4096, 4096, "p2", "masked"))
X_PAIRS = (("p1", "none(512), 2048 B", "stat_part(1024, N_VALID=512), 4096 B"),
           ("p2", "none(1024), 4096 B", "stat_part4(4096, N_VALID=1024), 16384 B"))
STATUS_MARK = {"skipped_precheck": "skip", "error": "err", "compile_error": "cerr", "compiled": "comp"}


# --------------------------------------------------------------------------
# kernel。尺寸和开关全部走 constexpr 参数：jit 函数里不能引用模块级的普通全局量。
# cut 是运行时标量（do_not_specialize），只有 MASK_KIND = "dyn" 的变体会用到它。
# --------------------------------------------------------------------------
@triton.jit(do_not_specialize=["cut"])
def s02_load(X, OUT, TIME, cut, BLOCK: tl.constexpr, N_VALID: tl.constexpr, MASK_KIND: tl.constexpr,
             OTHER: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local              # 窗口前：地址
    if MASK_KIND == "dyn":
        m = offs_local < cut                     # 窗口前：动态 mask
    if MASK_KIND == "stat":
        m = offs_local < N_VALID                 # 窗口前：静态 mask
    tl.debug_barrier()
    t0 = clk()                                   # mask 在第一个 barrier 之前算好，窗口里不含它的计算
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    if MASK_KIND == "none":
        x = tl.load(X + offs)                    # 被测 load
    elif MASK_KIND == "dyn":
        if OTHER:
            x = tl.load(X + offs, mask=m, other=0.0)
        else:
            x = tl.load(X + offs, mask=m)
    else:
        x = tl.load(X + offs, mask=m)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)                      # 窗口外的 sink，各变体逐字相同（不带 mask）
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["cut"])
def s02_store(D, TIME, cut, BLOCK: tl.constexpr, N_VALID: tl.constexpr, MASK_KIND: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local              # 窗口前：地址
    v = (offs + 1).to(tl.float32)                # 窗口前（第一个 barrier 之前）：要写的值
    if MASK_KIND == "dyn":
        m = offs_local < cut                     # 窗口前：动态 mask
    if MASK_KIND == "stat":
        m = offs_local < N_VALID                 # 窗口前：静态 mask
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    if MASK_KIND == "none":
        tl.store(D + offs, v)                    # 被测 store
    else:
        tl.store(D + offs, v, mask=m)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


# --------------------------------------------------------------------------
# 配置表
# --------------------------------------------------------------------------
def variant_params(name, block):
    """变体名 -> (MASK_KIND, N_VALID, OTHER)，直接进 constexpr。"""
    if name == "none":
        return "none", 0, False
    if name == "dyn":
        return "dyn", 0, False
    if name == "dyn_other":
        return "dyn", 0, True
    if name == "stat_full":
        return "stat", block, False
    if name == "stat_part":
        return "stat", block // 2, False
    if name == "stat_part4":
        return "stat", block // 4, False
    raise ValueError("unknown variant %s" % name)


def simt_warps(elements, base):
    """simt 的 num_warps：让 I = elements / (32 * num_warps) 落在 [1, 8]，且 num_warps <= 32。
    base 下已经在 [1, 8] 内就用 base；I < 1（元素比线程少）时降到 I = 2；I > 8 时升到 I = 8。"""
    i0 = elements / (32.0 * base)
    if i0 < 1:
        w = elements // 64
    elif i0 > 8:
        w = elements // 256
    else:
        w = base
    assert 1 <= w <= MAX_WARPS and w & (w - 1) == 0, "cannot pick num_warps for %d elements" % elements
    assert 1 <= elements / (32.0 * w) <= 8, (elements, base, w)
    return w


def warps_of(c, base):
    """一格的 simt num_warps。额外对照按 masked 一侧的 BLOCK 定，所以一对的两侧相同。"""
    return simt_warps(c["warps_block"] or c["block"], base)


def build_configs(args):
    """主表按 op -> bytes -> 变体排序，同格的变体在时间上相邻；额外对照的行跟在每个 op 后面。"""
    bytes_list = list(args.bytes) if args.bytes else list(BYTES_QUICK if args.quick else BYTES_FULL)
    cfgs = []
    for op in OPS:
        for nb in bytes_list:
            for name in VARIANTS[op]:
                cfg = dict(group="M", op=op, bytes=nb, block=nb // ITEMSIZE, variant=name,
                           warps_block=None, pair=None, role=None)
                if not args.quick and nb == 4096 and name == "stat_part":
                    cfg.update(pair="p1", role="masked")       # 对 p1 的 masked 一侧就用主表这一格
                cfgs.append(cfg)
        if not args.quick:
            for name, block, wblock, pair, role in X_ROWS:
                cfgs.append(dict(group="X", op=op, bytes=block * ITEMSIZE, block=block, variant=name,
                                 warps_block=wblock, pair=pair, role=role))
    return cfgs


def n_compiles(cfgs, bases):
    """要编译的不同变体数（不含标频 kernel）：simt 下 num_warps 也进编译键。"""
    keys = set()
    for c in cfgs:
        kind, nv, other = variant_params(c["variant"], c["block"])
        keys.add(("simd", c["op"], c["block"], kind, nv, other))
        for base in bases:
            keys.add(("simt", c["op"], c["block"], kind, nv, other, warps_of(c, base)))
    return len(keys)


def check_args(ap, args):
    """覆盖取值的合法性：失败就退出，不进入任何测量。"""
    for nb in (args.bytes or ()):
        if nb < MIN_BYTES or nb > MAX_BYTES or nb & (nb - 1):
            ap.error("--bytes: every value must be a power of two in [%d, %d]" % (MIN_BYTES, MAX_BYTES))
    for w in (args.num_warps or ()):
        if w < 1 or w > MAX_WARPS or w & (w - 1):
            ap.error("--num-warps: every value must be a power of two in [1, %d]" % MAX_WARPS)


def args_load(grid, block):
    """位置参数元组，顺序与 s02_load 的签名一致：X, OUT, TIME, cut（运行时标量，= BLOCK，
    所以动态 mask 运行时全 true）。constexpr 参数（BLOCK、N_VALID、MASK_KIND、OTHER）不走这里。"""
    def make_args(time_buf, sl):
        x = sl.get(grid * block, torch.float32)
        o = sl.get(grid * block, torch.float32)
        return (x, o, time_buf, block)
    return make_args


def args_store(grid, block):
    """位置参数元组，顺序与 s02_store 的签名一致：D, TIME, cut（= BLOCK）。"""
    def make_args(time_buf, sl):
        d = sl.get(grid * block, torch.float32)
        return (d, time_buf, block)
    return make_args


def as_num(x):
    return int(x) if float(x).is_integer() else x


def own_row(tag, meta, grid, reason, status):
    """脚本自己产生的行（不是 Runner.run 返回的）。skipped_precheck 不被 H.finish 算作 error。"""
    row = dict(meta)
    row.update(status=status, tag=tag, reason=reason, grid=grid)
    print("[%s] %s: %s" % (status.upper(), tag, reason), flush=True)
    return row


def measure(run, grid, mode, c, warps, base, p):
    """跑一个配置，返回结果行。run 是对应 num_warps 的 Runner；没有 load 的 rate 时为 None。"""
    op, block = c["op"], c["block"]
    kind, nv, other = variant_params(c["variant"], block)
    meta = dict(mode=mode, op=op, group=c["group"], bytes=c["bytes"], block=block, elements=block,
                itemsize=ITEMSIZE, mask=c["variant"], kind=kind,
                n_valid=(nv if kind == "stat" else block), other=other, cut=block,
                pair=c["pair"], role=c["role"], pass_idx=p)
    tag = "%s/%s/g%d/%s/b%d_%s" % (c["group"], mode, grid, op, c["bytes"], c["variant"])
    if mode == "simt":
        meta.update(num_warps=warps, warps_base=base, I=as_num(block / (32.0 * warps)))
    else:
        meta.update(num_warps=None, warps_base=None)      # simd 不看 num_warps
    if run is None:
        return own_row(tag, meta, grid, "not run: simt has no load rate (calibration failed)", "error")
    if block * ITEMSIZE > SIMD_TILE_MAX:
        return own_row(tag, meta, grid, "tile %d B > %d B" % (block * ITEMSIZE, SIMD_TILE_MAX),
                       "skipped_precheck")
    cexpr = {"BLOCK": block, "N_VALID": nv, "MASK_KIND": kind}
    if op == "load":
        cexpr["OTHER"] = other
        return run.run(s02_load, args_load(grid, block), tag, constexpr=cexpr, **meta)
    return run.run(s02_store, args_store(grid, block), tag, constexpr=cexpr, **meta)


def calibrate(g, warps_list, args, p, base, rates_all):
    """simt：每个 num_warps 把 load、store 各标一次频，同一遍的开头做。返回 {num_warps: {op: rate}}。"""
    rates = {}
    for w in warps_list:
        rates[w] = {}
        for op in OPS:
            try:
                r = H.calibrate_rate(op, g, num_warps=w, residency=args.residency)
            except Exception as e:
                print("[FAIL] calibrate_rate(%s, grid=%d, num_warps=%d): %s: %s"
                      % (op, g, w, type(e).__name__, str(e)[:300]), flush=True)
                continue
            r.update(pass_idx=p, warps_base=base)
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


def ratio(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def devpct(x, w=9, nd=2):
    """比值相对 1 的偏离，带符号百分数；None 显示为 -。"""
    if x is None:
        return "-".rjust(w)
    return ("{:>+%d.%df}%%" % (w, nd)).format(100.0 * (x - 1.0))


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


def print_rates(rates_all, last):
    print("\n== rates of the last pass (CLOCK64 ticks per us; the conversion uses the load rate)")
    for r in rates_all:
        if r.get("pass_idx") != last:
            continue
        print("  grid=%d num_warps=%d base=%s %s: rate_med=%.1f min=%.1f max=%.1f win/prof=%.3f"
              % (r["grid"], r["num_warps"], r.get("warps_base"), r["op"], r["rate_med"], r["rate_min"],
                 r["rate_max"], r["win_over_prof"]))


def sanity(rows):
    """最后一遍 ok 行的自检：simt 必须是纯 simt 编译且时钟补丁生效；simd 不应被补丁。"""
    bad = []
    for r in rows:
        if r.get("status") != "ok":
            continue
        if r.get("mode") == "simt":
            if not (r.get("pure_simt") and (r.get("clock_patched") or 0) > 0):
                bad.append(r)
        elif r.get("pure_simt") or r.get("clock_patched"):
            bad.append(r)
    n_ok = len([r for r in rows if r.get("status") == "ok"])
    if bad:
        print("[WARN] %d ok rows have unexpected compile flags:" % len(bad))
        for r in bad[:8]:
            print("   %s mode=%s pure_simt=%s clock_patched=%s"
                  % (r.get("tag"), r.get("mode"), r.get("pure_simt"), r.get("clock_patched")))
    else:
        print("sanity: %d ok rows in the last pass; simt rows are pure_simt with the clock patched, "
              "simd rows are not patched" % n_ok)
    sp = [r for r in rows if spilled(r)]
    n_rep = len([r for r in rows if r.get("status") == "ok" and r.get("stack_bytes") is not None])
    if sp:
        print("[NOTE] SPILL: %d of %d simt ok rows in the last pass have stack_bytes > 0; they are kept"
              "in every spread, ratio and verdict; the resource table shows the private-stack bytes:" % (len(sp), n_rep))
        for r in sp[:12]:
            print("   %s stack_bytes=%s used_regs=%s" % (r.get("tag"), r.get("stack_bytes"), r.get("used_regs")))
    else:
        print("spill check: 0 of %d simt ok rows spilled (stack_bytes = 0)" % n_rep)


# --------------------------------------------------------------------------
# 分析
# --------------------------------------------------------------------------
def tables(rows, grid, mode, base, op, bytes_list):
    """一个 (grid, mode, base, op) 的表：ppmax ticks、ppmax ns、相对 none 的偏离，以及资源表。
    返回对照完整的格 [(grid, mode, base, op, bytes, {变体: 相对 none 的偏离}), ...]。"""
    names = VARIANTS[op]
    where = dict(grid=grid, mode=mode, warps_base=base, op=op)
    title = "%s g=%d %s%s" % (mode, grid, op, "" if base is None else " base_warps=%d" % base)
    head = "{:>8s} {:>3s}".format("bytes", "W") + "".join("{:>13s}".format(n) for n in names)

    def warps_cell(nb):
        return "-" if mode == "simd" else str(simt_warps(nb // ITEMSIZE, base))

    def line_of(nb, cell_fn):
        line = "{:>8d} {:>3s}".format(nb, warps_cell(nb))
        for n in names:
            line += cell_fn(find(rows, bytes=nb, mask=n, **where))
        return line

    for key, label in (("ppmax_ticks", "ppmax ticks"), ("ppmax_ns", "ppmax ns")):
        print("\n[%s] %s by variant" % (title, label))
        print(head)
        for nb in bytes_list:
            print(line_of(nb, lambda r: show_row(r, key, 1, 13)))

    print("\n[%s] (variant - none) / none in ppmax_ns, %%" % title)
    print("{:>8s} {:>3s}".format("bytes", "W") + "".join("{:>13s}".format(n + "/none") for n in names))
    out = []
    for nb in bytes_list:
        b = val(find(rows, bytes=nb, mask="none", **where))
        devs = {}
        for n in names:
            v = val(find(rows, bytes=nb, mask=n, **where))
            devs[n] = None if (v is None or not b) else v / b - 1.0
        line = "{:>8d} {:>3s}".format(nb, warps_cell(nb)) + "".join(devpct(devs[n], 13) for n in names)
        print(line)
        if devs.get("none") is not None and devs.get("dyn") is not None:
            out.append((grid, mode, base, op, nb, devs))

    print("\n[%s] bishengir stack_bytes / used_regs (SPILL = stack_bytes > 0)" % title)
    print(head)
    for nb in bytes_list:
        print(line_of(nb, lambda r: res_cell(r, 13)))
    return out


def pairs_table(rows, grid, mode, base, op):
    """额外对照：遮掉一部分的大 BLOCK，对"有效元素数"那么多的无 mask 小 BLOCK。"""
    where = dict(grid=grid, mode=mode, warps_base=base, op=op)
    title = "%s g=%d %s%s" % (mode, grid, op, "" if base is None else " base_warps=%d" % base)
    print("\n[%s] extra contrast, effective elements: masked / unmasked - 1 in ppmax_ns" % title)
    for pair, ref_label, msk_label in X_PAIRS:
        a = find(rows, pair=pair, role="ref", **where)
        b = find(rows, pair=pair, role="masked", **where)
        print("  %s: %s  vs  %s  ->  %s" % (pair, msk_label, ref_label, devpct(ratio(val(b), val(a)), 10)))
        print("       num_warps %s / %s   I (slots per thread) %s / %s   stack/reg %s | %s"
              % ((b or {}).get("num_warps"), (a or {}).get("num_warps"), (b or {}).get("I"),
                 (a or {}).get("I"), res_cell(b, 12), res_cell(a, 12)))


def verdict(cells):
    thr = 100 * GAP_MAX
    print("\n== verdict (threshold %.0f%%; a cell = grid x mode x base x op x bytes with none and dyn ok)" % thr)
    if not cells:
        print("no complete cell -> no conclusion")
        return
    for name in ("dyn", "dyn_other", "stat_full", "stat_part"):
        xs = [c for c in cells if c[5].get(name) is not None]
        if not xs:
            continue
        bad = [c for c in xs if abs(c[5][name]) >= GAP_MAX]
        worst = 100.0 * max(abs(c[5][name]) for c in xs)
        if bad:
            print("%-9s NOT within threshold: %d of %d cells over (worst %.2f%%)"
                  % (name, len(bad), len(xs), worst))
            for c in bad[:8]:
                print("           grid=%d %s base=%s %s bytes=%d: %+.2f%%"
                      % (c[0], c[1], c[2], c[3], c[4], 100.0 * c[5][name]))
        else:
            print("%-9s within threshold in all %d cells (worst %.2f%%)" % (name, len(xs), worst))
    if [c for c in cells if abs(c[5]["dyn"]) >= GAP_MAX]:
        print("DECISION: the dynamic all-true mask does NOT fold into no-mask")
    else:
        print("DECISION: the dynamic all-true mask folds into no-mask "
              "(|dyn - none| / none < %.0f%% in every cell)" % thr)


def analyze(all_rows, args, bases, last, rates_all):
    rows = [r for r in all_rows if r.get("pass_idx") == last]      # 只用最后一遍
    bytes_list = list(args.bytes) if args.bytes else list(BYTES_QUICK if args.quick else BYTES_FULL)
    print_rates(rates_all, last)
    sanity(rows)
    cells = []
    for g in args.grids:
        for base in [None] + bases:                                # None = simd
            mode = "simd" if base is None else "simt"
            for op in OPS:
                cells += tables(rows, g, mode, base, op, bytes_list)
                if not args.quick:
                    pairs_table(rows, g, mode, base, op)
    verdict(cells)


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="S2: effect of a mask on pure load/store"))
    ap.add_argument("--grids", type=int, nargs="+", default=[1], help="grids to run (default: 1)")
    ap.add_argument("--bytes", type=int, nargs="+", default=None,
                    help="per-access bytes, fp32 (default: 256 1024 4096 16384; --quick: 1024 4096)")
    ap.add_argument("--num-warps", type=int, nargs="+", default=None,
                    help="simt base warp counts (default: 4); the warp count of a byte size is derived "
                         "so that 1 <= elements per thread <= 8")
    args = ap.parse_args()
    check_args(ap, args)
    bases = list(args.num_warps or BASE_WARPS_DEFAULT)
    cfgs = build_configs(args)
    n_w = len({warps_of(c, b) for c in cfgs for b in bases})      # 提前走一遍规则：选不出合法的 num_warps 就在这里失败
    ctx = H.begin(args, EXP)
    print("configs=%d per pass and mode  distinct compiled variants=%d (+2 rate kernels per grid, base "
          "and num_warps; %d distinct num_warps)  grids=%s  passes=%d"
          % (len(cfgs), n_compiles(cfgs, bases), n_w, args.grids, ctx["passes"]), flush=True)
    rows, rates_all = [], []
    for p in range(ctx["passes"]):
        for g in args.grids:
            run = H.Runner("simd", grid=g, n_launch=args.n_launch, warmup=args.warmup,
                           residency=args.residency, exp=EXP)
            for c in cfgs:
                rows.append(measure(run, g, "simd", c, None, None, p))
            for base in bases:
                ws = sorted({warps_of(c, base) for c in cfgs})
                rates = calibrate(g, ws, args, p, base, rates_all)  # 每遍开头重新标频
                runners = {}
                for w in ws:
                    if "load" in rates[w]:
                        runners[w] = H.Runner("simt", grid=g, num_warps=w, rate=rates[w]["load"],
                                              n_launch=args.n_launch, warmup=args.warmup,
                                              residency=args.residency, exp=EXP)
                for c in cfgs:
                    w = warps_of(c, base)
                    rows.append(measure(runners.get(w), g, "simt", c, w, base, p))
    compile_report(rows)
    if ctx["dry_run"]:
        return H.finish(ctx, rows, rates=rates_all)
    try:
        analyze(H.best_rows(rows, ctx["passes"]), args, bases, ctx["passes"] - 1, rates_all)
    except Exception:
        # 分析出错不能丢掉已经测到的原始行：打印堆栈后照常落盘
        print("[WARN] analysis failed; raw rows are still saved", flush=True)
        traceback.print_exc()
    return H.finish(ctx, rows, rates=rates_all)


if __name__ == "__main__":
    sys.exit(main())
