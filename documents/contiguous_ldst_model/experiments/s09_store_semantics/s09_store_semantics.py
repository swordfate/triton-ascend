"""S9 store 的"代价"指什么：只发射（issue）、写到能读回（含排空 drain）、背靠背连续写（sustained）。

五个 kernel 的窗口骨架与语句顺序相同（pid → offs → v → barrier → t0 → 窗口内的操作
→ barrier → t1 → 窗口外的 sink → 存 TIME），只有窗口内的操作和随之而来的 sink 不同。
v = (offs + 1).to(tl.float32) 在第一个 barrier 之前算好；所有变体的读钟都是 t0 = clk()。
（2026-11-27 之前凡是窗口里要写 v 的变体、以及 load_ref_hot，读钟写成 t0 = clk() + anchor(x)，
编译出来归约落在窗口里，已去掉。）

| 变体          | 与对照（issue）的唯一差别                                                      | 说明 |
|---------------|---------------------------------------------------------------------------------|------|
| issue         | 窗口内：tl.store(D + offs, v)                                                   | 对照：只发射一条 store |
| sustained     | 窗口内换成 for j in tl.static_range(K): tl.store(D + j * BLOCK + offs, v)；offs 从 pid*K*BLOCK 起 | K 次背靠背 store，每个程序 K 个互不重叠的块 |
| readback      | 窗口内在 store 之后加 x = tl.load(D + offs)；窗口外加 sink tl.store(OUT + offs, x)  | 写完立刻读回 |
| load_ref      | 窗口内只有 x = tl.load(D + offs)；窗口外加 sink tl.store(OUT + offs, x)；没有 v | 参照：冷读同样大小的一段（只作参照，不拿来减） |
| load_ref_hot  | 同 load_ref，另加：第一个 barrier 之前先把同一批地址读一遍（w = tl.load(D + offs)），窗口后多一个 sink tl.store(WARM + offs, w) 保活 | 参照：热读。readback 里那条 load 读的是刚写过的地址，按构造就是热读，所以参照必须也是热读 |

**readback - load_ref_hot 记作 drain_est**：估计一条 store 写下去到能读回来要多久。它里面仍然
含着 store→load 的转发 / 往返延迟，是"到能读回为止"的上限式估计，不是纯粹的写排空时间。

fp32，字节数 ∈ {1024, 4096, 16384}（--quick：{4096}），grid 默认 [1]。simd 的 tile 最大 16KB
（上限 128KB）。simt 下每个 (bytes, num_warps) 必须满足 1 <= I <= 8，I = 元素数 / (32 * W)，
且 num_warps ≤ 32（README 检查单第 5 条）。不满足的取值在编译之前就跳过，并打一行说明，
跳过的 (bytes, W) 组合另记一行 status = "skipped_precheck"。simt 的 num_warps 默认 `4 16`：
    1024 B / 4096 B 在 W=4（I = 2 / 8），4096 B / 16384 B 在 W=16（I = 2 / 8）。
**16384 B 是在 W=16 上测的，和 W=4 上的 1024 B、4096 B 不是同一个 num_warps，不能直接比，
只能在同一个 W 组内比。**

缓冲与切片：每个 kernel 每次 launch 都按 D、OUT（、WARM）的顺序取切片。D 的长度只有
sustained 不同：grid*K*BLOCK（它全写到），其余四个都是 grid*BLOCK。WARM 只有 load_ref_hot 取，
紧跟在 OUT 之后。这样每个变体取的就是它碰到的数据。

分析（只用最后一遍、status=ok 的行，单位 ns，取 ppmax_ns）：每个 (mode, grid, W) 一张表，
每行一个字节数，列出 issue、sustained/K、readback、load_ref（冷）、load_ref_hot（热）、
drain_est = readback - load_ref_hot、drain_est - issue 及其相对 issue 的比例。
stack_bytes > 0（寄存器溢出到私栈）但能跑的行照常进所有的数，表里标出私栈大小；编不过或运行出错的行记成 error 行并跳过。读法：
    issue                  只发射的窗口
    drain_est              写下去到能读回要多久（上限式估计，见上）
    sustained / K          背靠背写的稳态代价
    simd 下 barrier 预期会等 MTE3 做完，所以 issue 里应当已经含了排空，
    readback ≈ issue + load_ref_hot；数据不是这样，就照实报告。

测量遍数（--passes，默认 2）：每一遍开头重新标频，所有变体带 pass_idx 再跑一遍；
结论只用最后一遍（没有编译间隔）。

用法：python s09_store_semantics.py [--quick] [--grids 1 56] [--modes simd simt]
                                    [--bytes 1024 4096 16384] [--num-warps 4 16] [--k 8]
                                    [--passes 2] [--dry-run]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

EXP = "s09_store_semantics"
BYTES_FULL = [1024, 4096, 16384]
BYTES_QUICK = [4096]
SIMD_TILE_MAX = 128 * 1024
I_MAX = 8                                # simt：每线程元素数 I 的上限（num_warps ≤ 32 时 I = 8 不溢出）
MAX_WARPS = 32                           # simt：I = 8 时只有 num_warps ≤ 32 才保证不溢出（README 检查单第 5 条）
PROD_RATE_MIN = 1000.0                   # 生产档的核钟走速约 1600 tick/us；明显低于此说明卡在深闲频态
THRESH = 0.05                            # 相对差不到 5% 记为"相等"
HOT_SUSPECT = 0.25                       # 热参照不到冷参照的 25%：预热 load 可能被合并，报警
HOT_FLAT = 1.1                           # 最大字节数的热参照不到最小字节数的 1.1 倍：窗口里可能已经没有 load，报警


@triton.jit
def s09_store_issue(D, OUT, TIME, BLOCK: tl.constexpr):
    """对照：窗口内只发射一条 store。OUT 不用（为了与另外几个 kernel 的缓冲一致）。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)        # 窗口外（第一个 barrier 之前）算好
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    tl.store(D + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def s09_store_sustained(D, OUT, TIME, BLOCK: tl.constexpr, K: tl.constexpr):
    """窗口内 K 次背靠背 store，写的是同一个 v，地址互不重叠。OUT 不用（同上）。

    每个程序占连续的 K*BLOCK 个元素：offs 从 pid * K * BLOCK 起，第 j 条 store 再偏移 j * BLOCK，
    所以程序之间也不重叠。
    """
    pid = tl.program_id(0)
    offs = pid * K * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    for j in tl.static_range(K):
        tl.store(D + j * BLOCK + offs, v)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def s09_store_readback(D, OUT, TIME, BLOCK: tl.constexpr):
    """store 之后立刻从同一地址读回；读回的值在窗口外存进 OUT。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = (offs + 1).to(tl.float32)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    tl.store(D + offs, v)
    x = tl.load(D + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def s09_store_load_ref(D, OUT, TIME, BLOCK: tl.constexpr):
    """参照（冷）：窗口内只有一条 load，读的是冷数据。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    x = tl.load(D + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit
def s09_store_load_ref_hot(D, OUT, WARM, TIME, BLOCK: tl.constexpr):
    """参照（热）：与 load_ref 同样的窗口，只是第一个 barrier 之前先把同一批地址读一遍（w）。
    w 在窗口后存进 WARM：预热的那条 load 不会被编译器删掉。第一个 barrier 会等它读完
    （与所有 load 骨架里"barrier 等 load 回来"是同一个前提），窗口里不混预热读的尾巴。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    w = tl.load(D + offs)
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)   # 读完立刻存进 TIME：t0 被这条 store 用掉，编译器就不能把它下沉到窗口操作之后（见 README 踩过的坑）
    x = tl.load(D + offs)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(WARM + offs, w)
    tl.store(TIME + pid * 16 + 1, t1)


# (名字, kernel, 是否带 constexpr K, 是否在 OUT 之后再取一个 WARM 切片)，顺序即分析表里的列顺序
KERNELS = [
    ("issue", s09_store_issue, False, False),
    ("sustained", s09_store_sustained, True, False),
    ("readback", s09_store_readback, False, False),
    ("load_ref", s09_store_load_ref, False, False),
    ("load_ref_hot", s09_store_load_ref_hot, False, True),
]
LOAD_REFS = ("load_ref", "load_ref_hot")


def make_args(nd, nout, with_warm):
    """按 D、OUT（、WARM）的顺序取切片，nd 由调用方给（sustained 是 grid*K*BLOCK，其余是 grid*BLOCK）。
    每个 kernel 的 OUT 都一样；只有 load_ref_hot 在最后多取一个 WARM。"""
    def f(tb, sl):
        d = sl.get(nd, torch.float32)
        out = sl.get(nout, torch.float32)
        if with_warm:
            return (d, out, sl.get(nout, torch.float32), tb)
        return (d, out, tb)
    return f


def calibrate(g, args, rates, p):
    """给这个 grid 标频：load、store 各一次（同一进程内，每一遍开头各标一次）。
    返回 load 的 rate（simt 换算用），标不出来返回 None；两个 rate 都记进 rates。"""
    got = None
    for op in ("load", "store"):
        try:
            r = H.calibrate_rate(op, g, num_warps=4, residency=args.residency)
        except Exception as e:  # 标频失败不能让脚本停下：这个 grid 的 simt 变体记成 error
            print(f"[FAIL] calibrate_rate({op}, grid={g}): {H.err_text(e)}", flush=True)
            continue
        r["pass_idx"] = p
        rates.append(r)
        low = not args.dry_run and r["rate_med"] < PROD_RATE_MIN
        print(f"  [rate g={g}] {op}: med={r['rate_med']:.1f} min={r['rate_min']:.1f} max={r['rate_max']:.1f} tick/us"
              + ("  [注意] 核钟走速不在生产档，simt 的绝对时间只对该频态成立" if low else ""), flush=True)
        if op == "load":
            got = r
    return got


def num(x):
    """一位小数；绝对值不到 0.05 的记作 0.0（避免打出 -0.0）。"""
    if x is None:
        return "-"
    return f"{0.0 if abs(x) < 0.05 else x:.1f}"


def cell(key, b, name, t, spill):
    """表里一格的数值（ns）；溢出或没有数据的格子是 None。"""
    if (key, b, name) in spill:
        return None
    return t.get(key, {}).get(b, {}).get(name)


def cell_text(key, b, name, t, spill):
    if (key, b, name) in spill:
        return f"SPILL({spill[(key, b, name)]}B)"
    return num(cell(key, b, name, t, spill))


def res_line(key, b, res, spill):
    """这一行各 kernel 的 私栈字节/寄存器数；溢出的格子标 SPILL，没有报告的（simd）画横线。"""
    parts = []
    for name, _, _, _ in KERNELS:
        if (key, b, name) in spill:
            parts.append(f"{name}:SPILL({spill[(key, b, name)]}B)")
        elif (key, b, name) in res:
            parts.append(f"{name}:{res[(key, b, name)][0]}B/{res[(key, b, name)][1]}r")
        else:
            parts.append(f"{name}:-")
    return "  ".join(parts)


def analyze(rows, last, kk):
    """只用最后一遍（pass_idx == last）里 status == "ok" 的行。
    t[(mode, grid, W)][bytes][kind] = ppmax_ns；res[...] = (私栈, 寄存器数)；spill[...] = 私栈字节数（> 0 即溢出）。"""
    t, res, spill, ival = {}, {}, {}, {}
    no_stack = 0
    for r in rows:
        if r.get("status") != "ok" or r.get("pass_idx") != last:
            continue
        if r["mode"] == "simt" and r.get("stack_bytes") is None:
            no_stack += 1                   # 没有私栈报告：溢出检查对这一行没有生效
        w = int(r["num_warps"]) if r["mode"] == "simt" else 0
        key = (r["mode"], r["grid"], w)
        if r["mode"] == "simt":
            ival[(key, r["bytes"])] = r.get("I")
        t.setdefault(key, {}).setdefault(r["bytes"], {})[r["kind"]] = r["ppmax_ns"]
        if r.get("stack_bytes") is not None:
            res[(key, r["bytes"], r["kind"])] = (r["stack_bytes"], r["used_regs"])
    print(f"\n== S9 分析：只用第 {last + 1} 遍、status=ok 的行；单位 ns，取 ppmax_ns；K={kk} ==")
    if last == 0:
        print("   注意：只跑了 1 遍，这些数据是边编译边测出来的，按设计只能作参考。")
    if no_stack:
        print(f"   [WARN] 有 {no_stack} 行 simt 结果没有私栈报告（stack_bytes 为空），溢出检查对它们没有生效；"
              f"下结论前先确认 bishengir 的输出被解析到了。")
    print("   issue：只发射的窗口。sustained/K：背靠背写的稳态代价。")
    print("   drain_est = readback - load_ref_hot：写下去到能读回要多久（上限式估计，含 store→load 转发延迟）。")
    print("   load_ref 是冷读，只作参照，不拿来减 readback。d.est-issue = drain_est - issue；|/issue| <= 5% 记为相符。")
    for key in sorted(t):
        mode, g, w = key
        print(f"\n[{mode} grid={g}" + (f" W={w}]" if mode == "simt" else "]"))
        if mode == "simt":
            print("   simt 的不同 W 组之间不能直接比（字节数相同也处在不同的每线程元素数 I 下）。")
        print(f"  {'bytes':>6s} {'I':>5s} | {'issue':>10s} {'sustained/K':>11s} {'readback':>10s} {'load_ref':>10s} "
              f"{'load_hot':>10s} | {'drain_est':>10s} {'d.est-issue':>11s} {'/issue':>7s}  判定")
        for b in sorted(t[key]):
            iss, sus, rb = (cell(key, b, "issue", t, spill), cell(key, b, "sustained", t, spill),
                            cell(key, b, "readback", t, spill))
            cold, hot = cell(key, b, "load_ref", t, spill), cell(key, b, "load_ref_hot", t, spill)
            sus_k = None if sus is None else sus / kk
            drain = None if rb is None or hot is None else rb - hot
            beyond = None if drain is None or iss is None else drain - iss
            rel = None if beyond is None or not iss else beyond / iss
            hot_suspect = cold is not None and hot is not None and cold > 0 and hot < HOT_SUSPECT * cold
            if hot_suspect:
                judge = "热参照可疑（不到冷参照的 25%），这一行的判定作废"
            elif rel is None:
                judge = "（这一行有变体失败、缺数据或溢出，判不了）"
            elif abs(rel) <= THRESH:
                judge = "readback ≈ issue + load_hot（相符，≤5%）"
            else:
                judge = f"readback ≠ issue + load_hot（相差 {abs(rel) * 100:.0f}%）"
            i_s = "-" if ival.get((key, b)) is None else f"{ival[(key, b)]:g}"
            rel_s = "-" if rel is None else f"{rel * 100:+.0f}%"
            sus_txt = cell_text(key, b, "sustained", t, spill) if sus is None else num(sus_k)
            print(f"  {b:>6d} {i_s:>5s} | {cell_text(key, b, 'issue', t, spill):>10s} {sus_txt:>11s} "
                  f"{cell_text(key, b, 'readback', t, spill):>10s} {cell_text(key, b, 'load_ref', t, spill):>10s} "
                  f"{cell_text(key, b, 'load_ref_hot', t, spill):>10s} | {num(drain):>10s} {num(beyond):>11s} "
                  f"{rel_s:>7s}  {judge}")
            rb_cold = None if rb is None or cold is None else rb - cold
            hot_cold = None if hot is None or cold is None else hot - cold
            print(f"  {'':<6s} {'':<5s}   参照：readback-load_ref(冷)={num(rb_cold)}（不作 drain）  "
                  f"load_hot-load_ref={num(hot_cold)}  私栈/寄存器：{res_line(key, b, res, spill)}")
            if hot_suspect:
                print(f"  {'':<6s} {'':<5s}   [WARN] 热参照不到冷参照的 {HOT_SUSPECT:.0%}：预热的那条 load 可能被合并或删掉，"
                      f"这一行的 drain_est 不可信，用 --dump-ir 核对")
        # 第二道报警：真有一条热读的话，窗口应当随字节数增长；几乎不变说明预热 load 被合并、窗口里已经没有 load
        hot_pts = [(b, cell(key, b, "load_ref_hot", t, spill)) for b in sorted(t[key])]
        hot_pts = [(b, h) for b, h in hot_pts if h is not None]
        if len(hot_pts) >= 2 and hot_pts[-1][0] >= 4 * hot_pts[0][0] and hot_pts[0][1] > 0 \
                and hot_pts[-1][1] < HOT_FLAT * hot_pts[0][1]:
            print(f"  [WARN] 热参照几乎不随字节数增长：{hot_pts[0][0]}B 时 {hot_pts[0][1]:.1f}，{hot_pts[-1][0]}B 时才 "
                  f"{hot_pts[-1][1]:.1f}（比值 {hot_pts[-1][1] / hot_pts[0][1]:.2f}）。预热的那条 load 可能被合并或删掉，"
                  f"这一组的 drain_est 不可信，用 --dump-ir 核对")
    if spill:
        worst = sorted(spill.items(), key=lambda kv: (-kv[1], str(kv[0])))
        print("\n  SPILL（寄存器溢出，已从上面所有的数里排除）：")
        for (key, b, name), st in worst[:12]:
            print(f"    {key[0]} grid={key[1]} W={key[2]} {b}B {name}: 私栈 {st} 字节")
        if len(worst) > 12:
            print(f"    ……共 {len(worst)} 格")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="S9 store 的代价：发射、读回（含排空）、连续写"))
    ap.add_argument("--modes", nargs="+", choices=["simd", "simt"], default=["simd", "simt"], help="要跑的模式")
    ap.add_argument("--num-warps", type=int, nargs="+", default=[4, 16],
                    help="simt 的 num_warps 列表，不超过 32；默认 4 16，使三种字节数都有不溢出的组合")
    ap.add_argument("--grids", type=int, nargs="+", default=[1], help="grid 列表，默认只跑 1")
    ap.add_argument("--bytes", type=int, nargs="+", default=None,
                    help="每次 store 的字节数列表（4 的倍数、2 的幂）；默认 1024 4096 16384（--quick 为 4096）")
    ap.add_argument("--k", type=int, default=8, help="sustained 的 store 条数 K（constexpr，1~64）")
    args = ap.parse_args()
    nws_all = sorted(set(args.num_warps))
    if min(nws_all) < 1 or max(nws_all) > 64 or any(w & (w - 1) for w in nws_all):
        ap.error("--num-warps 必须是 1~64 之间的 2 的幂（tl.arange 的长度必须是 2 的幂）")
    if min(args.grids) < 1:
        ap.error("--grids 必须都是正整数")
    if not (1 <= args.k <= 64):
        ap.error("--k 必须在 1 到 64 之间")
    bytes_list = sorted(set(args.bytes)) if args.bytes else list(BYTES_QUICK if args.quick else BYTES_FULL)
    for b in bytes_list:
        block = b // 4
        if b <= 0 or b % 4 or block & (block - 1):
            ap.error("--bytes 必须是 4 的倍数且字节数/4 是 2 的幂（tl.arange 的长度必须是 2 的幂）")
        if b > SIMD_TILE_MAX:
            ap.error(f"--bytes 不能超过 simd 的 tile 上限 {SIMD_TILE_MAX} 字节")
    grids = sorted(set(args.grids))
    modes = list(dict.fromkeys(args.modes))
    # README 检查单第 5 条：num_warps ≤ 32 时 I 取到 8 才保证不溢出，更大的值不跑
    nws = [w for w in nws_all if w <= MAX_WARPS]
    if "simt" in modes and len(nws) != len(nws_all):
        for w in nws_all:
            if w > MAX_WARPS:
                print(f"  [SKIP] simt num_warps={w}：超过 {MAX_WARPS}（I 取到 8 时不能保证不溢出），不跑", flush=True)
    if "simt" in modes and not nws:
        ap.error(f"simt 的 num_warps 全都超过了 {MAX_WARPS}")
    kk = args.k
    ctx = H.begin(args, EXP)
    n_pass = ctx["passes"]

    # 取值网格：grid → mode → num_warps → bytes → kernel。不满足 1 <= I <= I_MAX 的 simt 组合在这里就跳过
    configs, skipped = [], []
    for g in grids:
        for mode in modes:
            for nw in (nws if mode == "simt" else [4]):
                for b in bytes_list:
                    block = b // 4
                    tag0 = f"{mode}/W{nw}/g{g}/{b}B" if mode == "simt" else f"{mode}/g{g}/{b}B"
                    i_val = block / (32 * nw) if mode == "simt" else None
                    if mode == "simt" and not (1 <= i_val <= I_MAX):
                        why = (f"I={i_val:g} 大于 {I_MAX}" if i_val > I_MAX else f"I={i_val:g} 小于 1"
                               ) + "：simt 下会溢出 / 线程比元素还多，按设计跳过"
                        skipped.append(dict(tag=tag0, mode=mode, grid=g, num_warps=nw, bytes=b, elements=block,
                                            I=i_val, K=kk, reason=why))
                        print(f"  [SKIP] simt bytes={b} num_warps={nw}：{why}", flush=True)
                        continue
                    for kname, kfn, has_k, with_warm in KERNELS:
                        configs.append(dict(tag=f"{tag0}/{kname}", mode=mode, grid=g, nw=nw, b=b, block=block,
                                            i=i_val, kname=kname, kfn=kfn, has_k=has_k, with_warm=with_warm))
    calib_grids = sorted({c["grid"] for c in configs if c["mode"] == "simt"})

    rows, rates = [], []
    for p in range(n_pass):           # 每一遍开头重新标频；第 1 遍边编译边测，之后各遍没有编译间隔
        rate_of = {g: calibrate(g, args, rates, p) for g in calib_grids}
        for s in skipped:             # 被跳过的组合每一遍都记一行，JSONL 里看得出是有意不跑
            rows.append(dict(s, status="skipped_precheck", pass_idx=p))
        runners = {}
        for c in configs:
            key = (c["mode"], c["grid"], c["nw"])
            if key not in runners:
                rate = rate_of.get(c["grid"]) if c["mode"] == "simt" else None
                runners[key] = None
                if c["mode"] == "simt" and rate is None:
                    print(f"[FAIL] grid={c['grid']} 的 simt 变体：没有可用的 rate（标频失败），不运行", flush=True)
                else:
                    runners[key] = H.Runner(c["mode"], c["grid"], num_warps=c["nw"], n_launch=args.n_launch,
                                            warmup=args.warmup, residency=args.residency, rate=rate, exp=EXP)
            # kind 是这个 kernel 的名字；不能叫 kernel（会与 Runner.run 的同名参数撞车）
            is_load = c["kname"] in LOAD_REFS
            meta = dict(pass_idx=p, bytes=c["b"], elements=c["block"], kind=c["kname"], K=kk,
                        op="load" if is_load else "store")
            if c["i"] is not None:
                meta["I"] = c["i"]
            if runners[key] is None:   # 标频失败：照记一行 error，让 JSONL 里看得出这个点没跑
                row = dict(status="error", error="没有可用的 rate（标频失败），未运行", tag=c["tag"],
                           mode=c["mode"], grid=c["grid"], num_warps=c["nw"])
                row.update(meta)
                rows.append(row)
                continue
            cexpr = {"BLOCK": c["block"], "K": kk} if c["has_k"] else {"BLOCK": c["block"]}
            nd = c["grid"] * (kk if c["kname"] == "sustained" else 1) * c["block"]
            runners[key].run(c["kfn"], make_args(nd, c["grid"] * c["block"], c["with_warm"]), tag=c["tag"],
                             constexpr=cexpr, **meta)
        for run in runners.values():
            if run is not None:
                rows += run.rows

    if ctx["dry_run"]:
        return H.finish(ctx, rows, rates)
    analyze(H.best_rows(rows, n_pass), n_pass - 1, kk)
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
