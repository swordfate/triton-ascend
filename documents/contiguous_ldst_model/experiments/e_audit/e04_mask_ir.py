"""E4: SIMT 动态 mask 去向量化机制 + SIMD 静态部分 mask DMA 机制与有效比例扫描。

Part A（SIMT 动态 mask）：
  (bytes, W) ∈ {(1024, 4), (4096, 4), (4096, 16), (16384, 16)} × {load, store} × grid=1
  变体：none, dyn_100 (cut=BLOCK), dyn_50 (cut=BLOCK/2), dyn_25 (cut=BLOCK/4), dyn_0 (cut=0), stat_50 (N_VALID=BLOCK/2)
  同时记录寄存器/私栈数，并抽检 IR (ttadapter / bcmlir) 对比向量化与标量化指令数量。

Part B（SIMD 静态部分 mask）：
  bytes ∈ {1024, 4096, 16384} × {load, store} × ratio ∈ {25%, 50%, 75%, 100%}，
  同时测等有效字节的无 mask 基准（256B ~ 16384B），并输出 IR DMA 关键字计数。

用法：
  python e_audit/e04_mask_ir.py [--passes 3] [--dump-ir] [--quick] [--dry-run]
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import ldst_common as H  # noqa: E402
from ldst_common import clk  # noqa: E402

EXP = "e04_mask_ir"


@triton.jit(do_not_specialize=["cut"])
def e04_load(X, OUT, TIME, cut, BLOCK: tl.constexpr, N_VALID: tl.constexpr, MASK_KIND: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local
    if MASK_KIND == "dyn":
        m = offs_local < cut
    elif MASK_KIND == "stat":
        m = offs_local < N_VALID
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    if MASK_KIND == "none":
        x = tl.load(X + offs)
    else:
        x = tl.load(X + offs, mask=m, other=0.0)
    tl.debug_barrier()
    t1 = clk()
    tl.store(OUT + offs, x)
    tl.store(TIME + pid * 16 + 1, t1)


@triton.jit(do_not_specialize=["cut"])
def e04_store(D, TIME, cut, BLOCK: tl.constexpr, N_VALID: tl.constexpr, MASK_KIND: tl.constexpr):
    pid = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK)
    offs = pid * BLOCK + offs_local
    v = (offs + 1).to(tl.float32)
    if MASK_KIND == "dyn":
        m = offs_local < cut
    elif MASK_KIND == "stat":
        m = offs_local < N_VALID
    tl.debug_barrier()
    t0 = clk()
    tl.store(TIME + pid * 16, t0)
    if MASK_KIND == "none":
        tl.store(D + offs, v)
    else:
        tl.store(D + offs, v, mask=m)
    tl.debug_barrier()
    t1 = clk()
    tl.store(TIME + pid * 16 + 1, t1)


def mk_load(ne, cut):
    def f(tb, sl):
        return (sl.get(ne, torch.float32), sl.get(ne, torch.float32), tb, cut)
    return f


def mk_store(ne, cut):
    def f(tb, sl):
        return (sl.get(ne, torch.float32), tb, cut)
    return f


def inspect_ir(out_dir):
    """抽检 4KB none vs dyn(SIMT W4) 与 4KB none vs stat_50(SIMD) 的 IR 差异。"""
    print("\n== E4 IR 抽检（向量化与 DMA 下降特征）==")
    checks = [
        ("simt_W4_4KB_load_none", e04_load, "simt", 4, 1024, 0, "none"),
        ("simt_W4_4KB_load_dyn", e04_load, "simt", 4, 1024, 0, "dyn"),
        ("simt_W4_4KB_store_none", e04_store, "simt", 4, 1024, 0, "none"),
        ("simt_W4_4KB_store_dyn", e04_store, "simt", 4, 1024, 0, "dyn"),
        ("simd_4KB_load_none", e04_load, "simd", 4, 1024, 0, "none"),
        ("simd_4KB_load_stat50", e04_load, "simd", 4, 1024, 512, "stat"),
        ("simd_4KB_store_none", e04_store, "simd", 4, 1024, 0, "none"),
        ("simd_4KB_store_stat50", e04_store, "simd", 4, 1024, 512, "stat"),
    ]
    ir_dir = Path(out_dir) / "ir_inspect"
    ir_dir.mkdir(parents=True, exist_ok=True)
    for name, fn, mode, w, blk, nv, mk in checks:
        kw = H.launch_kwargs(mode, 1, num_warps=w)
        H.set_tag("e04_ir/" + name)
        try:
            if fn is e04_load:
                ret = fn.warmup(torch.float32, torch.float32, torch.int64, blk,
                                grid=(1,), BLOCK=blk, N_VALID=nv, MASK_KIND=mk, **kw)
            else:
                ret = fn.warmup(torch.float32, torch.int64, blk,
                                grid=(1,), BLOCK=blk, N_VALID=nv, MASK_KIND=mk, **kw)
            asm = getattr(ret, "asm", {}) or {}
            summary = [f"keys={sorted(asm.keys())}"]
            for stage in sorted(asm.keys()):
                txt = asm.get(stage)
                if isinstance(txt, str) and txt:
                    (ir_dir / f"{name}.{stage}").write_text(txt)
                    if mode == "simt" and stage in ("bcmlir", "llir", "npuir", "ttadapter", "ttir"):
                        v2 = len(re.findall(r"<2\s*x\s*float>|v2\.f32|vector<2xf32>", txt))
                        v4 = len(re.findall(r"<4\s*x\s*float>|v4\.f32|vector<4xf32>", txt))
                        ld = len(re.findall(r"\bload\b|memref\.load|vector\.load|llvm\.load", txt))
                        st = len(re.findall(r"\bstore\b|memref\.store|vector\.store|llvm\.store", txt))
                        sc = len(re.findall(r"scf\.if|select\b|masked", txt))
                        summary.append(f"{stage}[v2={v2},v4={v4},ld={ld},st={st},if/sel={sc}]")
                    elif mode == "simd" and stage in ("ttadapter", "bcmlir", "npuir"):
                        g2u = len(re.findall(r"copy_gm_to_ubuf|hivm\.hir\.load|dma", txt, re.I))
                        u2g = len(re.findall(r"copy_ubuf_to_gm|hivm\.hir\.store", txt, re.I))
                        pad = len(re.findall(r"pad|mask|select|scf\.if|vpad|vbrc", txt, re.I))
                        summary.append(f"{stage}[g2u={g2u},u2g={u2g},pad/mask={pad}]")
            rs = H.resource_summary("e04_ir/" + name)
            print(f"  {name:<26s} regs={rs['used_regs']} stack={rs['stack_bytes']}  " + "  ".join(summary), flush=True)
        except Exception as e:
            print(f"  {name:<26s} [IR FAIL] {H.err_text(e)}", flush=True)


def analyze(rows, last):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("pass_idx") == last]
    print(f"\n== E4 Part A: SIMT 动态 mask 有效比例扫描（pass={last}，grid=1，单位 ns）==")
    by_a = {}
    regs_a = {}
    for r in ok:
        if r.get("group") != "partA":
            continue
        key = (r["op"], r["num_warps"], r["bytes"])
        by_a.setdefault(key, {})[r["variant"]] = r["ppmax_ns"]
        regs_a[(key, r["variant"])] = (r.get("used_regs"), r.get("stack_bytes"))
    cols = ["none", "dyn_100", "dyn_50", "dyn_25", "dyn_0", "stat_50"]
    print(f"  {'op':<5s} {'W':>2s} {'bytes':>6s} | " + " ".join(f"{c:>8s}" for c in cols) + " | dyn100/none  regs(none->dyn)")
    for key in sorted(by_a):
        op, w, nb = key
        m = by_a[key]
        vals = " ".join(f"{m[c]:>8.1f}" if c in m else f"{'-':>8s}" for c in cols)
        rat = (m["dyn_100"] / m["none"]) if ("dyn_100" in m and "none" in m and m["none"] > 0) else None
        rn = regs_a.get((key, "none"), (None, None))[0]
        rd = regs_a.get((key, "dyn_100"), (None, None))[0]
        print(f"  {op:<5s} {w:>2d} {nb:>6d} | {vals} | {f'{rat:.2f}x' if rat else '-':>11s}  {rn}->{rd}")

    print(f"\n== E4 Part B: SIMD 静态部分 mask vs 等有效字节无 mask（pass={last}，grid=1，单位 ns）==")
    ref_b = {}
    part_b = {}
    for r in ok:
        if r.get("group") == "partB_ref":
            ref_b[(r["op"], r["bytes"])] = r["ppmax_ns"]
        elif r.get("group") == "partB_mask":
            part_b.setdefault((r["op"], r["bytes"]), {})[r["mask_ratio"]] = r["ppmax_ns"]
    print("  无 mask 基准: " + "  ".join(f"{op}:{nb}B={v:.1f}" for (op, nb), v in sorted(ref_b.items())))
    print(f"  {'op':<5s} {'BLOCK_B':>7s} | {'25%':>8s} {'(vs ref)':>9s} {'50%':>8s} {'(vs ref)':>9s} {'75%':>8s} {'100%':>8s}")
    for key in sorted(part_b):
        op, nb = key
        m = part_b[key]
        v25, v50, v75, v100 = m.get("25%"), m.get("50%"), m.get("75%"), m.get("100%")
        r25 = ref_b.get((op, nb // 4))
        r50 = ref_b.get((op, nb // 2))
        e25 = f"{(v25/r25 - 1)*100:+.1f}%" if (v25 and r25) else "-"
        e50 = f"{(v50/r50 - 1)*100:+.1f}%" if (v50 and r50) else "-"
        f8 = lambda x: f"{x:>8.1f}" if x is not None else f"{'-':>8s}"
        print(f"  {op:<5s} {nb:>7d} | {f8(v25)} {e25:>9s} {f8(v50)} {e50:>9s} {f8(v75)} {f8(v100)}")


def main():
    ap = H.add_common_args(argparse.ArgumentParser(description="E4 SIMT动态mask与SIMD静态部分mask机制"))
    args = ap.parse_args()
    ctx = H.begin(args, EXP)

    simt_pairs = [(4096, 4)] if args.quick else [(1024, 4), (4096, 4), (4096, 16), (16384, 16)]
    simd_sizes = [4096] if args.quick else [1024, 4096, 16384]
    ref_sizes = sorted({nb // d for nb in simd_sizes for d in (1, 2, 4)})

    rows, rates = [], []
    for p in range(ctx["passes"]):
        rate = H.calibrate_rate("load", 1, num_warps=4, residency="cold")
        rate["pass_idx"] = p
        rates.append(rate)
        if not args.dry_run:
            print(f"  [rate pass={p} g=1] med={rate['rate_med']:.1f} win/prof={rate['win_over_prof']:.3f}", flush=True)

        # Part A: SIMT dynamic mask sweep
        for nb, w in simt_pairs:
            blk = nb // 4
            run = H.Runner("simt", 1, num_warps=w, n_launch=args.n_launch, warmup=args.warmup,
                           residency=args.residency, rate=rate, exp=EXP)
            for op, fn, mkf in (("load", e04_load, mk_load), ("store", e04_store, mk_store)):
                specs = [
                    ("none", "none", 0, blk),
                    ("dyn_100", "dyn", 0, blk),
                    ("dyn_50", "dyn", 0, blk // 2),
                    ("dyn_25", "dyn", 0, blk // 4),
                    ("dyn_0", "dyn", 0, 0),
                    ("stat_50", "stat", blk // 2, blk),
                ]
                for vname, mkind, nv, cut in specs:
                    run.run(fn, mkf(blk, cut), tag=f"A/simt/W{w}/{op}/b{nb}/{vname}",
                            constexpr={"BLOCK": blk, "N_VALID": nv, "MASK_KIND": mkind},
                            pass_idx=p, group="partA", op=op, bytes=nb, variant=vname, I=blk // (32 * w))
            rows += run.rows

        # Part B: SIMD static partial mask + unmasked refs
        run_s = H.Runner("simd", 1, n_launch=args.n_launch, warmup=args.warmup,
                         residency=args.residency, exp=EXP)
        for op, fn, mkf in (("load", e04_load, mk_load), ("store", e04_store, mk_store)):
            for nb in ref_sizes:
                blk = nb // 4
                run_s.run(fn, mkf(blk, blk), tag=f"B/simd/ref/{op}/b{nb}",
                          constexpr={"BLOCK": blk, "N_VALID": 0, "MASK_KIND": "none"},
                          pass_idx=p, group="partB_ref", op=op, bytes=nb, variant="none")
            for nb in simd_sizes:
                blk = nb // 4
                for rname, num, den in (("25%", 1, 4), ("50%", 1, 2), ("75%", 3, 4), ("100%", 1, 1)):
                    nv = blk * num // den
                    run_s.run(fn, mkf(blk, blk), tag=f"B/simd/mask/{op}/b{nb}/{rname}",
                              constexpr={"BLOCK": blk, "N_VALID": nv, "MASK_KIND": "stat"},
                              pass_idx=p, group="partB_mask", op=op, bytes=nb, mask_ratio=rname, n_valid=nv)
        rows += run_s.rows

    if not ctx["dry_run"]:
        analyze(H.best_rows(rows, ctx["passes"]), ctx["passes"] - 1)
    inspect_ir(ctx["out_dir"])
    return H.finish(ctx, rows, rates)


if __name__ == "__main__":
    sys.exit(main())
