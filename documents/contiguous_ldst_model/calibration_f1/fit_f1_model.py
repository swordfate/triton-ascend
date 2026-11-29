"""F=1 连续访存分层物理模型拟合与全量回测脚本。

读取 calibration_f1 采集的 6 份原始 JSONL（共 5,277 条实测，36/36 金丝雀 OK），
构建四层可解释物理模型并导出 fitted_f1_model.json，同时在 Suite A/B/C/D 全量数据上做误差回测：
  Layer 1: 单条基准分段表（SIMD 11 档字节表 + mask fill；SIMT W=1..64 × I=1..8 双口径 + dtype + 2D-c2）
  Layer 2: 直线多条组合公式（SIMD 多 load/异同指针多 store/依赖独立混合；SIMT T_comp+(NS-1)T_sus 等）
  Layer 3: 循环域稳态模型 T(k) = a + b*k（含 SIMD 32KB/64KB 双缓冲阈值、reduction、dyn_mask、store_only、2D-c2）
  Layer 4: 多核并发与共享 HBM 屋顶线（区分 SIMD ~1.48TB/s 与 SIMT ~1.05/0.85TB/s，含 g>=4 拓扑台阶与波次缩放）

用法（纯 CPU，不占 NPU）：
  python fit_f1_model.py --data-dir <dir_containing_cal_f1_*.jsonl> --out-json fitted_f1_model.json
"""
import argparse
import glob
import json
import math
import statistics
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# 数据加载（兼容 H.best_rows 口径：丢弃 pass_idx=0，pass>=1 取中位数）
# ---------------------------------------------------------------------------
CELL_FIELDS = (
    "mode", "op", "dtype", "bytes", "group", "mask", "variant", "kind", "name",
    "grid", "num_warps", "factor", "W", "F", "E", "I", "R", "k", "K", "residency",
    "n_valid", "block", "elements", "NL", "NS", "C", "addr", "alias", "dep",
    "mask_ratio", "shape_2d", "stride_kind", "red_kind", "with_clk",
)


def cell_of(r):
    return (r.get("tag"),) + tuple((k, r[k]) for k in CELL_FIELDS if k in r)


def load_suite(data_dir, prefix):
    files = sorted(glob.glob(str(Path(data_dir) / f"{prefix}*.jsonl")))
    if not files:
        raise FileNotFoundError(f"Missing {prefix}*.jsonl in {data_dir}")
    rows = []
    with open(files[-1], "r", encoding="utf-8") as fh:
        header = json.loads(fh.readline())
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            if r.get("status") == "ok" and r.get("pass_idx", 0) >= 1 and r.get("ppmax_ns") is not None:
                rows.append(r)
    by_cell = {}
    for r in rows:
        by_cell.setdefault(cell_of(r), []).append(r)
    best = []
    for rs in by_cell.values():
        rs.sort(key=lambda x: x["ppmax_ns"])
        # 取 pass>=1 的偏小中位（与 H.best_rows 一致）
        best.append(rs[(len(rs) - 1) // 2])
    return header, best


def fit_line(pts):
    xs = [x for x, _ in pts]
    if len(set(xs)) < 2:
        return None
    n = len(pts)
    sx, sy = sum(xs), sum(y for _, y in pts)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in pts)
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a = (sy - b * sx) / n
    return a, b


# ---------------------------------------------------------------------------
# 通用插值工具
# ---------------------------------------------------------------------------
def interp_1d(xs, ys, x):
    """分段线性插值；低于最小点钳位到首点，高于最大点按末段斜率外推。"""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        if len(xs) >= 2 and xs[-1] > xs[-2]:
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            return ys[-1] + slope * (x - xs[-1])
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] * (1.0 - t) + ys[i + 1] * t
    return ys[-1]


def interp_2d_log2(ws, is_list, table, w, iv, clamp_hi=False):
    """在 (log2(W), log2(I)) 空间做双线性插值；table[str(W)][str(I)] = ns。
    无量纲比例表（如 eta_carry）应传 clamp_hi=True，避免 I > 8 外推失真甚至变负。
    """
    lw = math.log2(max(1.0, float(w)))
    li = math.log2(max(1.0, float(iv)))
    lws = [math.log2(x) for x in ws]
    lis = [math.log2(x) for x in is_list]

    def _bracket(arr, val):
        if val <= arr[0]:
            return 0, 0, 0.0
        if val >= arr[-1]:
            return len(arr) - 1, len(arr) - 1, 0.0
        for idx in range(len(arr) - 1):
            if arr[idx] <= val <= arr[idx + 1]:
                return idx, idx + 1, (val - arr[idx]) / (arr[idx + 1] - arr[idx])
        return len(arr) - 1, len(arr) - 1, 0.0

    iw0, iw1, tw = _bracket(lws, lw)
    ii0, ii1, ti = _bracket(lis, li)
    v00 = table[str(ws[iw0])][str(is_list[ii0])]
    v01 = table[str(ws[iw0])][str(is_list[ii1])]
    v10 = table[str(ws[iw1])][str(is_list[ii0])]
    v11 = table[str(ws[iw1])][str(is_list[ii1])]
    v0 = v00 * (1.0 - ti) + v01 * ti
    v1 = v10 * (1.0 - ti) + v11 * ti
    val = v0 * (1.0 - tw) + v1 * tw
    # 若 I > 8 且允许外推，按非负末段斜率（保底按 I/I_max 等比例增长）线性外推
    if (not clamp_hi) and iv > is_list[-1]:
        v_hi = interp_2d_log2(ws, is_list, table, w, is_list[-1], clamp_hi=True)
        v_lo = interp_2d_log2(ws, is_list, table, w, is_list[-2], clamp_hi=True)
        slope = max(v_hi / float(is_list[-1]) * 0.65, (v_hi - v_lo) / (is_list[-1] - is_list[-2]))
        val = v_hi + slope * (iv - is_list[-1])
    return val


# ---------------------------------------------------------------------------
# 分层模型预测器（既可被回测调用，也可被守护用例脚本直接 import 使用）
# ---------------------------------------------------------------------------
class ContigF1CostModel:
    def __init__(self, params):
        self.p = params
        self.use_w_parametric = (
            params.get("parametric_mode") == "w_factored_v1"
            or ("single_param" in params.get("simd", {}) and "single_param" in params.get("simt", {}))
        )

    def _eval_simd_mask_fill(self, block_bytes):
        if self.use_w_parametric:
            mp = self.p["simd"]["mask_fill_param"]
            return max(0.0, mp["b0_ns"] + float(block_bytes) / max(1.0, mp["bw_gbs"]))
        ft = self.p["simd"]["mask_fill_overhead"]
        return interp_1d(ft["block_bytes"], ft["delta_ns"], float(block_bytes))

    # ---- Layer 1: 单条基准 (g=1) ----
    def simd_single(self, op, nbytes, residency="cold", mask_kind="none", block_bytes=None):
        """SIMD 单条 load / store (g=1)。
        mask_kind: 'none' | 'dyn_alltrue' | 'stat_part' | 'dyn_part'
        """
        if self.use_w_parametric:
            sp = self.p["simd"]["single_param"][op][residency]
            nb = float(nbytes)
            base = sp["t_small_ns"] if nb <= 512.0 else (sp["t0_ns"] + nb / max(1.0, sp["bw_gbs"]))
        else:
            tbl = self.p["simd"]["single"][op][residency]
            base = interp_1d(tbl["bytes"], tbl["ns"], float(nbytes))
        if op == "load" and mask_kind in ("stat_part", "dyn_part"):
            bb = float(block_bytes if block_bytes is not None else nbytes)
            base += self._eval_simd_mask_fill(bb)
        return base

    def simt_single(self, op, W, I, residency="cold", mask="none", dtype="fp32", stride_2d=False):
        """SIMT F=1 单条访存 (g=1)。
        op: 'load' | 'store_comp' | 'store_sus'
        """
        meta = self.p["simt"]
        if self.use_w_parametric:
            sp = meta["single_param"]
            w = max(1.0, float(W))
            iv = max(1.0, float(I))
            is_dyn = (mask == "dyn")
            if op == "load":
                lw, li = math.log2(w), math.log2(iv)
                iv_c = min(iv, 8.0)
                wi_lo = w * min(iv, 2.0)
                wi_hi = w * max(0.0, iv - 2.0)
                spill_n = max(0.0, 10.0 + iv_c - 1024.0 / w) * w * 0.1
                c = sp["load"][f"none_{residency}"]
                val = max(50.0, c[0] + c[1] * lw + c[2] * li + c[3] * wi_lo + c[4] * wi_hi + c[5] * spill_n)
                if iv > 8.0 and w <= 1.5:
                    v8 = max(50.0, c[0] + c[1] * lw + c[2] * 3.0 + c[3] * w * 2.0 + c[4] * w * 6.0 + c[5] * spill_n)
                    val = max(val, v8 + (v8 / 8.0 * 0.65) * (iv - 8.0))
                if is_dyn:
                    spill_d = max(0.0, 16.0 + iv_c - 1024.0 / w) * w * 0.1
                    d = sp["load"][f"dyn_delta_{residency}"]
                    low_w_i8 = max(0.0, iv_c - 4.0) * (1.0 if w <= 8.0 else 0.0)
                    delta = (
                        d[0] * low_w_i8
                        + d[1] * (1.0 if (w >= 32.0 and iv >= 2.0) else 0.0)
                        + d[2] * spill_d
                        + d[3] * (spill_d * spill_d) * 0.01
                    )
                    val += max(0.0, delta)
            elif op == "store_sus":
                if not is_dyn:
                    sn = sp["store_sus"]["none"]
                    base = sn[0]
                    rate = sn[1] if iv <= 2.0 else (sn[1] + (sn[2] - sn[1]) * min(1.0, (iv - 2.0) / 2.0))
                else:
                    sd = sp["store_sus"][f"dyn_{residency}"]
                    base = sd[0] + sd[1] * max(0.0, iv - 1.0)
                    if iv <= 1.0:
                        rate = sd[2]
                    elif iv <= 2.0:
                        rate = sd[2] + (sd[3] - sd[2]) * (iv - 1.0)
                    elif iv <= 4.0:
                        rate = sd[3] + (sd[4] - sd[3]) * ((iv - 2.0) / 2.0)
                    else:
                        rate = sd[4]
                b_term = max(1.0, base)
                r_term = max(0.1, rate) * w * iv
                val = (b_term ** 3 + r_term ** 3) ** (1.0 / 3.0)
            else:
                lw, li = math.log2(w), math.log2(iv)
                wi_lo = w * min(iv, 2.0)
                wi_hi = w * max(0.0, iv - 2.0)
                if not is_dyn:
                    c = sp["store_comp"][f"none_{residency}"]
                    c5 = c[5] * (1.0 if iv >= 4.0 else 0.0) if len(c) >= 6 else 0.0
                    val = max(120.0, c[0] + c[1] * lw + c[2] * li + c[3] * wi_lo + c[4] * wi_hi + c5)
                    if iv > 8.0 and w <= 8.0:
                        v8 = max(120.0, c[0] + c[1] * lw + c[2] * 3.0 + c[3] * w * 2.0 + c[4] * w * 6.0 + (c[5] if len(c) >= 6 else 0.0))
                        unroll_slope = 0.65 if w <= 1.5 else 0.85
                        val = max(val, v8 + (v8 / 8.0 * unroll_slope) * (iv - 8.0))
                else:
                    c = sp["store_comp"][f"dyn_{residency}"]
                    val = max(
                        120.0,
                        c[0] + c[1] * lw + c[2] * li + c[3] * wi_lo + c[4] * wi_hi + c[5] * (1.0 if iv >= 2.0 else 0.0),
                    )
                    if iv > 8.0 and w <= 8.0:
                        v8 = max(120.0, c[0] + c[1] * lw + c[2] * 3.0 + c[3] * w * 2.0 + c[4] * w * 6.0 + c[5])
                        unroll_slope = 0.65 if w <= 1.5 else 0.85
                        val = max(val, v8 + (v8 / 8.0 * unroll_slope) * (iv - 8.0))
            if dtype != "fp32":
                dp = meta["dtype_param"]
                if dtype == "bf16":
                    val *= dp.get("bf16_mult", 1.55)
                elif dtype == "int64":
                    val *= dp.get("int64_mult", 1.50)
                elif op == "load":
                    if dtype == "fp16":
                        val *= dp["fp16_load"]
                elif dtype == "fp16":
                    val *= max(0.90, min(1.75, dp["f16_store_b0"] + dp["f16_store_slope_w"] * w))
            if stride_2d:
                s2p = meta["stride2d_param"]
                if op == "load":
                    m2d = s2p["load_i2"] if iv <= 2.0 else max(1.25, s2p["load_b0"] + s2p["load_slope_log2w"] * math.log2(w))
                    if iv > 8.0:
                        m2d *= (1.0 + 0.045 * min(8.0, iv - 8.0))
                    val *= m2d
                else:
                    val *= max(1.0, s2p.get("store_mult", 1.40))
            return val

        ws, is_list = meta["W_grid"], meta["I_grid"]
        tbl = meta["single"][op][residency][mask]
        val = interp_2d_log2(ws, is_list, tbl, W, I)
        # dtype 修正
        if dtype != "fp32":
            dm = meta["dtype_mult"].get("load" if op == "load" else "store", {})
            val *= self._lookup_dtype_mult(dm, dtype, W, I)
        # 2D runtime-stride (c2) 修正
        if stride_2d:
            s2 = meta["stride2d_mult"].get("load" if op == "load" else "store", {})
            m2d = self._lookup_2d_mult(s2, W, I)
            if op != "load":
                m2d = max(1.0, m2d)
            val *= m2d
        return val

    def _lookup_dtype_mult(self, dm, dtype, W, I):
        if dtype not in dm:
            return 1.0
        entry = dm[dtype]
        if isinstance(entry, (int, float)):
            return float(entry)
        # 在 (log2 W, log2 I) 空间做反平方距离平滑插值，避免 W=32 跳变
        lw, li = math.log2(max(1.0, W)), math.log2(max(1.0, I))
        num, den = 0.0, 0.0
        for k, v in entry.items():
            kw = int(k.split("_")[0][1:])
            ki = int(k.split("_")[1][1:])
            d2 = (lw - math.log2(kw)) ** 2 + (li - math.log2(ki)) ** 2
            if d2 < 1e-9:
                return float(v)
            wt = 1.0 / d2
            num += wt * float(v)
            den += wt
        return (num / den) if den > 0.0 else 1.0

    def _lookup_2d_mult(self, s2, W, I):
        if not s2:
            return 1.0
        # I <= 2 基本无惩罚 (~1.02x)，I >= 4/8 有显著系数
        if I <= 2:
            return float(s2.get("I2", 1.02))
        if W <= 8:
            return float(s2.get("W4_I8", 1.75))
        if W <= 32:
            return float(s2.get("W16_I8", 1.42))
        return float(s2.get("W64_I4", 1.27))

    # ---- Layer 2: 直线多条组合 (g=1) ----
    def straight_line_g1(self, mode, nl, ns, bytes_per_op, W=4, residency="cold",
                         mask="none", same_ptr_store=False, dep_store=True,
                         dtype="fp32", stride_2d=False, block_bytes=None):
        """单核直线阶段连续访存耗时 (ns)。"""
        if mode == "simd":
            m = self.p["simd"]["multi"]
            t_ld = 0.0
            if nl > 0:
                t_ld = self.simd_single("load", nl * bytes_per_op, residency, mask,
                                        block_bytes=block_bytes) + (nl - 1) * m["delta_load_ns"]
            t_st = 0.0
            if ns > 0:
                if same_ptr_store:
                    t_st = ns * self.simd_single("store", bytes_per_op, residency) * m["same_ptr_scale"]
                else:
                    t_st = self.simd_single("store", ns * bytes_per_op, residency) + (ns - 1) * m["delta_store_diff_ns"]
            if nl > 0 and ns > 0:
                if dep_store:
                    return t_ld + t_st * m["dep_store_weight"]
                return max(t_ld, t_st) + m["indep_overlap_leak"] * min(t_ld, t_st)
            return t_ld + t_st

        # SIMT F=1：基准表按 fp32 (4B) 等效每线程字数 I = bytes / (128 * W) 索引，再用 dtype_mult 修正
        I = max(1.0, float(bytes_per_op) / (128.0 * W))
        m = self.p["simt"]["multi"]
        t_ld = 0.0
        if nl > 0:
            t1 = self.simt_single("load", W, I, residency, mask, dtype, stride_2d)
            if nl == 1:
                t_ld = t1
            else:
                # 多 load 叠加：低字节次线性，高寄存器压力（W=4/I=8 NL=4 或 W=64 溢出）陡增
                if W >= 64 and I >= 4:
                    alpha = m["load_alpha_w64_spill"]
                elif I >= 8 and W <= 8 and nl >= 3:
                    alpha = m["load_alpha_high_i_nl4"]
                elif I >= 8:
                    alpha = m["load_alpha_high_i"]
                else:
                    alpha = m["load_alpha_low_i"]
                t_ld = t1 * (1.0 + alpha * (nl - 1))
        t_st = 0.0
        if ns > 0:
            t_comp = self.simt_single("store_comp", W, I, residency, mask, dtype, stride_2d)
            t_sus = self.simt_single("store_sus", W, I, residency, mask, dtype, stride_2d)
            if nl > 0 and dep_store:
                drain_w = 0.55 if I <= 2.0 else (1.0 if I >= 8.0 else 0.55 + 0.45 * (I - 2.0) / 6.0)
            else:
                drain_w = 1.0
            t_st = (t_sus + drain_w * max(0.0, t_comp - t_sus)) + (ns - 1) * t_sus * m["store_sus_scale"]
            if W >= 64 and I >= 4 and ns >= 2:
                # W=64 多 store 触发额外私栈溢出惩罚
                t_st *= (1.0 + m["w64_multi_store_spill_per_op"] * (ns - 1))
        if nl > 0 and ns > 0:
            if W >= 64 and I >= 4 and not dep_store:
                # W=64 仅 16 regs，indep 同时保活 load 与 store 源会触发私栈溢出，失去重叠并多出溢出代价
                return (t_ld + t_st) * m["w64_indep_spill_mult"]
            if dep_store:
                return t_ld + t_st * m["dep_store_weight"]
            return max(t_ld, t_st) + m["indep_overlap_leak"] * min(t_ld, t_st)
        return t_ld + t_st

    # ---- Layer 3: 循环域稳态模型 T(k) = a + b*k (g=1，正交可组合) ----
    def loop_ab_g1(self, mode, variant, bytes_per_op, W=4, residency="cold",
                   nl=1, ns=0, same_ptr_store=False, dtype="fp32",
                   stride_2d=False, mask="none", production_autoblockify=True,
                   has_reduction=False, has_dyn_mask=False, dyn_mask_partial=False,
                   has_other=True):
        """返回 (a_ns, b_ns)，单核循环 T(k) = a + b * k。
        支持任意正交组合：多 load (nl>=1) + 多 store (ns>=0) + 归约 + 动态 mask + 2D-c2 + 同指针串行。
        """
        is_store_only = (variant == "store_only") or (nl == 0 and ns > 0)
        has_red = has_reduction or (variant == "red_max")
        is_dyn_part = dyn_mask_partial or (variant == "dyn_mask_50") or (mask == "dyn_part")
        has_dyn = has_dyn_mask or is_dyn_part or (variant == "dyn_mask_100") or (mask in ("dyn", "dyn_alltrue", "tail"))
        has_store = (not is_store_only) and ((variant == "store_dep") or (ns > 0))
        eff_ns = max(1, ns) if (has_store or is_store_only) else 0

        if mode == "simd":
            lp = self.p["simd"]["loop"]
            if is_store_only:
                if self.use_w_parametric:
                    sp = lp["store_only_param"][residency]
                    b1 = sp["b0_ns"] + float(bytes_per_op) / max(1.0, sp["bw_gbs"])
                    b = b1 * eff_ns if (same_ptr_store or eff_ns == 1) else (sp["b0_ns"] + float(eff_ns * bytes_per_op) / max(1.0, sp["bw_gbs"]))
                else:
                    st_lin = lp["store_only_curve"][residency]
                    b1 = interp_1d(st_lin["bytes"], st_lin["b_ns"], float(bytes_per_op))
                    b = b1 * eff_ns if (same_ptr_store or eff_ns == 1) else interp_1d(st_lin["bytes"], st_lin["b_ns"], float(eff_ns * bytes_per_op))
                sa = lp["store_only_a_ns"]
                a = sa[residency] if isinstance(sa, dict) else float(sa)
                return a, b

            tot_ld_bytes = max(1, nl) * bytes_per_op
            t_ld_single = self.simd_single("load", tot_ld_bytes, residency)
            t_st_single = self.simd_single("store", bytes_per_op, residency)
            simd_dyn_fill = (not has_store) and (is_dyn_part or has_dyn) and has_other
            db_on = (not has_red) and (not simd_dyn_fill) and (
                (not production_autoblockify) or (tot_ld_bytes <= lp["ub_double_buffer_cutoff_bytes"])
            )

            # 1) 读侧正交组合
            if has_red:
                if self.use_w_parametric:
                    rp = lp["red_overhead_param"]
                    bw_r = max(1.0, rp["bw_gbs"])
                    if float(bytes_per_op) < 2048.0:
                        t_red = max(0.0, rp["b0_ns"] + 2048.0 / bw_r) * max(0.0, float(bytes_per_op) / 2048.0)
                    else:
                        t_red = max(0.0, rp["b0_ns"] + float(bytes_per_op) / bw_r)
                else:
                    rt = lp["red_overhead"][residency]
                    t_red = interp_1d(rt["bytes"], rt["delta_ns"], float(bytes_per_op))
                b_ld = t_ld_single + max(0, nl - 1) * self.p["simd"]["multi"]["delta_load_ns"] + t_red
                a_ld = lp["red_a_ns"][residency]
            elif simd_dyn_fill:
                b_ld = self.simd_single("load", tot_ld_bytes, residency, mask_kind="dyn_part", block_bytes=tot_ld_bytes)
                a_ld = 30.0
            elif db_on:
                bc = lp["carry_linear"][residency]
                b_ld = bc["b0_ns"] + tot_ld_bytes / bc["bw_gbs"]
                a_ld = max(25.0, t_ld_single - b_ld * 0.85)
            else:
                b_ld = lp["prod_64k_carry_b_ns"][residency] * (tot_ld_bytes / 65536.0)
                a_ld = 150.0

            # 2) 写侧叠加（与读侧正交，支持 multi_ld + store_dep + red_max 等复合循环）
            if has_store:
                if same_ptr_store and eff_ns >= 2:
                    b_st = eff_ns * t_st_single
                elif eff_ns >= 2:
                    b_st = self.simd_single("store", eff_ns * bytes_per_op, residency) + (eff_ns - 1) * self.p["simd"]["multi"]["delta_store_diff_ns"]
                else:
                    b_st = t_st_single

                if has_red:
                    b = (b_ld + 0.15 * b_st) * (lp.get("red_store_scale", 0.88) if residency == "cold" else 1.0)
                    a = a_ld + 0.50 * t_st_single
                elif same_ptr_store and eff_ns >= 2:
                    b = max(b_ld, b_st) if tot_ld_bytes < 65536 else (b_ld + b_st * lp["store_dep_64k_add_weight"][residency])
                    a = t_st_single + a_ld * 0.8
                elif tot_ld_bytes >= 65536:
                    if (not db_on) and residency == "cold" and nl == 1 and eff_ns == 1:
                        b = lp["prod_64k_store_dep_b_ns"]
                    else:
                        b = b_ld + b_st * lp["store_dep_64k_add_weight"][residency]
                    a = t_st_single + a_ld * 0.8
                else:
                    # <=32KB 双缓冲开启：单流写可隐藏于 MTE2；多流(>1 load 或 >1 store)略增写发射开销
                    leak_w = 0.0 if ((nl == 1 and eff_ns == 1) or residency != "cold") else 0.22
                    b = max(b_ld, b_st) + leak_w * b_st
                    a = t_st_single + a_ld * 0.8
                return a, b

            return a_ld, b_ld

        # SIMT F=1：按 4B 等效每线程字数索引基准表，eta_carry 含寄存器压力反弹，各修饰符正交组合
        eff_bytes = float(bytes_per_op) * (0.70 if is_dyn_part else 1.0)
        I = max(1.0, eff_bytes / (128.0 * W))
        lp = self.p["simt"]["loop"]
        eff_mask = "dyn" if has_dyn else ("none" if mask in ("none", "stat_part") else "dyn")

        if is_store_only:
            t_comp = self.simt_single("store_comp", W, I, residency, eff_mask, dtype, stride_2d)
            t_sus = self.simt_single("store_sus", W, I, residency, eff_mask, dtype, stride_2d)
            return max(0.0, t_comp - t_sus), t_sus * eff_ns

        t_ld_single = self.simt_single("load", W, I, residency, eff_mask, dtype, stride_2d=False)
        if self.use_w_parametric:
            ep = lp["eta_carry_param"][residency]
            iv_c = min(8.0, max(1.0, float(I)))
            sp_e = max(0.0, 14.0 + iv_c - 1024.0 / max(1.0, float(W))) if len(ep) >= 4 else 0.0
            eta = max(0.45, min(1.0, ep[0] + ep[1] * math.log2(max(1.0, float(W))) + ep[2] * math.log2(iv_c) + (ep[3] * sp_e if len(ep) >= 4 else 0.0)))
        else:
            eta = interp_2d_log2(lp["eta_W"], lp["eta_I"], lp["eta_carry"][residency], W, I, clamp_hi=True)
        b_ld = eta * t_ld_single
        a_ld = max(30.0, (1.0 - eta) * t_ld_single * lp["a_carry_scale"])

        # (a) 2D-c2 修正
        if stride_2d:
            m2d = interp_1d([4.0, 16.0, 64.0], lp["loop_2d_mult_by_W"], float(W))
            if production_autoblockify:
                m2d = 1.0 + 0.12 * max(0.0, m2d - 1.0)
            b_ld *= m2d
            a_ld *= m2d

        # (b) 多流 load 缩放
        ml = 1.0
        if nl >= 2:
            if has_store and (not has_red) and (W < 64 or nl * I < 12.0):
                ml = 1.0 + 0.35 * (float(nl) - 1.0)
            elif W >= 64 and (nl * I >= 12.0):
                ml2 = 1.0 + lp["multi_ld_slope_w64"]
                ml4 = lp["multi_ld4_mult_w64"]
                ml = interp_1d([1.0, 2.0, 4.0], [1.0, ml2, ml4], float(nl))
            elif W <= 8:
                ml2 = lp["multi_ld2_mult_lowW"]
                ml4 = lp["multi_ld4_mult_lowW"]
                ml = interp_1d([1.0, 2.0, 4.0], [1.0, ml2, ml4], float(nl))
            else:
                ml2 = lp["multi_ld2_mult_midW"]
                ml4 = lp["multi_ld4_mult_midW"]
                ml = interp_1d([1.0, 2.0, 4.0], [1.0, ml2, ml4], float(nl))
            b_ld *= ml
            a_ld *= ml

        # (c) 动态 mask 循环倍率
        if has_dyn and (not has_red):
            if W >= 64 and I <= 2:
                dyn_boost = 0.96
            elif W >= 64 and I >= 4:
                dyn_boost = 1.65
            else:
                dyn_boost = lp["dyn_mask_b_boost"]
            b_ld *= dyn_boost

        # (d) 归约打断循环间流水重叠
        if has_red:
            if self.use_w_parametric:
                rdp = lp["red_delta_param"]
                t_red = max(rdp["floor_ns"], rdp["slope_w_ns"] * max(1.0, float(W)))
            else:
                t_red = interp_2d_log2(lp["eta_W"], lp["eta_I"], lp["red_delta"][residency], W, I)
            b_ld = max(b_ld, t_ld_single * ml) + t_red
            a_ld = max(a_ld, lp["red_a_ns"])

        # (e) 大 I (>8) 或 R=64 I>=8 (或归约+写) 寄存器溢出惩罚
        cap_regs = 1024.0 / float(max(1, W))
        est_regs = (
            10.0
            + (nl + 1.0 + (0.0 if (has_store and not has_red) else 1.0)) * I
            + (4.0 if has_dyn else 0.0)
            + (4.0 if has_red else 0.0)
        )
        if (I > 8.0 or (W >= 64 and I >= 8.0 and (not has_store or has_red)) or (W >= 64 and has_red and has_store)) and est_regs > cap_regs:
            slope = lp.get("spill_slope_hiW", 0.55) if W >= 64 else lp.get("spill_slope_midW", 1.35)
            spill_mult = 1.0 + slope * min(2.5, (est_regs - cap_regs) / cap_regs)
            b_ld *= spill_mult

        # (f) 写侧正交叠加
        if has_store:
            t_comp = self.simt_single("store_comp", W, I, residency, eff_mask, dtype, stride_2d)
            t_sus = self.simt_single("store_sus", W, I, residency, eff_mask, dtype, stride_2d)
            if has_red:
                b_st1 = (1.05 * t_comp) if W >= 64 else (t_sus + 0.55 * max(0.0, t_comp - t_sus))
                a_st1 = 0.45 * t_comp
            elif nl >= 2 - 1e-9 and (I <= 2 or (I <= 4 and W <= 8)):
                b_st1, a_st1 = 0.45 * t_sus, 0.45 * t_comp
            elif nl < 2 - 1e-9 and I >= 8 and W <= 8:
                b_st1, a_st1 = 0.96 * t_comp, 0.65 * t_comp
            elif I >= 8 and W <= 8:
                b_st1, a_st1 = 0.68 * t_comp, 0.65 * t_comp
            elif I <= 2:
                b_st1, a_st1 = t_sus + 0.35 * max(0.0, t_comp - t_sus), 0.45 * t_comp
            elif I <= 4 and W <= 8:
                b_st1, a_st1 = 0.92 * t_sus, 0.45 * t_comp
            else:
                w_sus = 0.72 if (W == 32 and I == 4) else 0.98
                b_st1, a_st1 = w_sus * t_sus, 0.35 * t_comp
            extra_st = max(0.0, eff_ns - 1.0) * (t_comp if same_ptr_store else t_sus)
            b = b_ld + b_st1 + extra_st
            a = a_ld + a_st1
            return a, b

        return a_ld, b_ld

    # ---- Layer 4: 多核并发与共享 HBM 屋顶线 ----
    def apply_grid_roofline(self, t_g1_per_iter, mode, grid, read_bytes_per_core, write_bytes_per_core,
                            is_loop=True, residency="cold", total_write_bytes_chip=None, W=None, op_bytes=None,
                            stride_2d=False):
        """返回单波次单逻辑块耗时（与测时窗口 ppmax_ns 直接对应）和整核全波次总耗时。"""
        rf = self.p["roofline"][mode]
        g_act = min(int(grid), 56)
        full_waves = int(grid) // 56
        rem = int(grid) % 56

        # SIMT 每线程等效访存字数 I：高 warp 低 I (W>=32, I<=2) 满核 HBM 效率远高于低 warp 长链 (I>=8)
        simt_I = None
        if mode == "simt" and W is not None and op_bytes is not None and W > 0:
            simt_I = max(1.0, float(op_bytes) / (128.0 * float(W)))

        def _one_wave(ga):
            if ga <= 1:
                return t_g1_per_iter
            t_local = t_g1_per_iter
            tot_b = read_bytes_per_core + write_bytes_per_core
            # SIMD 大块在 g>=4 存在片内通道拓扑台阶
            if mode == "simd" and ga >= 4 and tot_b >= 32768 and residency == "cold" and is_loop:
                t_local *= rf["topo_step_g4_large"]
            if residency == "hot":
                t_loc_hot = t_local * (1.0 + 0.001 * (ga - 1))
                bw_hot = float(rf.get("bw_l2_hot_agg_gbs", 5500.0))
                t_l2 = (ga * tot_b) / max(1.0, bw_hot)
                return max(t_loc_hot, t_l2)
            # 纯写（read==0）在整芯片总写量较小（<=4MB）时落入 128MB L2 写缓冲，随总写量增加平滑回落到 HBM 写带宽
            is_pure_write = (read_bytes_per_core == 0 and write_bytes_per_core > 0)
            chip_w = total_write_bytes_chip if total_write_bytes_chip is not None else (ga * write_bytes_per_core)
            if is_pure_write:
                bw_w = rf["bw_write_gbs"]
                if mode == "simt" and simt_I is not None:
                    # SIMT 纯写循环：I<=2 (如 W=64 16KB) 可跑 ~1450 GB/s；I>=4 降为 ~620-640 GB/s
                    bw_w = interp_1d([2.0, 4.0, 8.0], [1450.0, 640.0, 620.0], simt_I)
                    bw_w = max(620.0, min(1450.0, bw_w))
                ramp_lo, ramp_hi = (2.0, 8.0) if mode == "simt" else (4.0, 16.0)
                bw = interp_1d(
                    [ramp_lo * 1024 * 1024, ramp_hi * 1024 * 1024],
                    [rf["bw_l2_write_gbs"], bw_w],
                    float(chip_w),
                )
                bw = max(bw_w, min(rf["bw_l2_write_gbs"], bw))
            elif read_bytes_per_core > 0 and write_bytes_per_core > 0:
                bw = rf["bw_rw_gbs"]
                if mode == "simt" and simt_I is not None:
                    if not is_loop:
                        bw = 1050.0
                    else:
                        bw = interp_1d([2.0, 4.0, 8.0], [1200.0, rf["bw_rw_gbs"], 780.0], simt_I)
                        bw = max(780.0, min(1200.0, bw))
                        if op_bytes is not None and op_bytes >= 65536:
                            bw = max(bw, 920.0)
            else:
                bw = rf["bw_read_gbs"]
                if mode == "simt" and simt_I is not None:
                    bw = interp_1d([2.0, 4.0, 8.0], [1100.0, rf["bw_read_gbs"], 1020.0], simt_I)
                    bw = max(1020.0, min(1100.0, bw))
                    if read_bytes_per_core >= 65536.0:
                        bw_lr = float(rf.get("bw_large_read_gbs", 1280.0))
                        bw_hi = max(1080.0, min(max(1080.0, bw_lr), interp_1d([2.0, 8.0], [bw_lr, 1080.0], simt_I)))
                        bw = max(bw, bw_hi)
            # 小块（<=4KB）满核 HBM 事务效率低；多波次(grid>=112)可部分隐藏尾排空开销
            if mode == "simd" and not is_pure_write:
                eff4k = rf.get("bw_eff_4k_multiwave", 0.56) if int(grid) >= 112 else rf["bw_eff_4k"]
                sz_eff = min(1.0, interp_1d([4096.0, 16384.0, 32768.0], [eff4k, rf["bw_eff_16k"], 1.0], float(tot_b)))
                bw *= sz_eff
            if not is_loop and not is_pure_write:
                bw *= rf["single_shot_bw_eff"]
            s2d_eff = float(self.p["simt"].get("stride2d_param", {}).get("hbm_bw_eff", 0.58))
            if mode == "simt" and (not is_loop) and stride_2d:
                bw *= s2d_eff
            # 单次直线读写（非循环）若整芯片总写量远小于 128MB L2，写分量被 L2 写缓冲吸收
            eff_tot_b = tot_b
            if (not is_loop) and read_bytes_per_core > 0 and write_bytes_per_core > 0:
                l2_lo = (4.0 if mode == "simd" else 0.0) * 1024 * 1024
                l2_hi = (16.0 if mode == "simd" else 8.0) * 1024 * 1024
                l2_bw = rf["bw_l2_write_gbs"] if mode == "simd" else (1050.0 * (s2d_eff if stride_2d else 1.0))
                if chip_w <= l2_hi:
                    l2_frac = 1.0 if chip_w <= l2_lo else max(0.0, min(1.0, (l2_hi - chip_w) / max(1.0, l2_hi - l2_lo)))
                    w_scale = (1.0 - l2_frac) + l2_frac * (bw / l2_bw)
                    eff_tot_b = read_bytes_per_core + write_bytes_per_core * w_scale
            t_bw = (ga * eff_tot_b) / bw
            p_exp = rf["smooth_p"]
            return (t_local ** p_exp + t_bw ** p_exp) ** (1.0 / p_exp)

        t_wave_window = _one_wave(g_act)
        if grid <= 56:
            t_total = t_wave_window
        else:
            t_total = full_waves * _one_wave(56) + (_one_wave(rem) if rem > 0 else 0.0)
        return t_wave_window, t_total

    def predict_loop_window(self, mode, variant, bytes_per_op, k, grid=1, W=4, residency="cold",
                            nl=1, ns=0, same_ptr_store=False, dtype="fp32", stride_2d=False,
                            mask="none", production_autoblockify=True):
        a1, b1 = self.loop_ab_g1(mode, variant, bytes_per_op, W, residency, nl, ns,
                                 same_ptr_store, dtype, stride_2d, mask, production_autoblockify)
        r_b = 0 if variant == "store_only" else max(1, nl) * bytes_per_op
        w_b = bytes_per_op if variant in ("store_dep", "store_only") else (ns * bytes_per_op)
        chip_w = int(grid) * k * w_b
        b_win, _ = self.apply_grid_roofline(b1, mode, grid, r_b, w_b, is_loop=True, residency=residency,
                                            total_write_bytes_chip=chip_w, W=W, op_bytes=bytes_per_op)
        a_win, _ = self.apply_grid_roofline(a1, mode, grid, r_b, w_b, is_loop=False, residency=residency,
                                            total_write_bytes_chip=chip_w, W=W, op_bytes=bytes_per_op)
        win_ns = a_win + b_win * k
        full_waves = int(grid) // 56
        rem = int(grid) % 56
        if grid <= 56:
            tot_ns = win_ns
        else:
            b56, _ = self.apply_grid_roofline(b1, mode, 56, r_b, w_b, is_loop=True, residency=residency,
                                              total_write_bytes_chip=chip_w, W=W, op_bytes=bytes_per_op)
            a56, _ = self.apply_grid_roofline(a1, mode, 56, r_b, w_b, is_loop=False, residency=residency,
                                              total_write_bytes_chip=chip_w, W=W, op_bytes=bytes_per_op)
            tot_ns = full_waves * (a56 + b56 * k)
            if rem > 0:
                br, _ = self.apply_grid_roofline(b1, mode, rem, r_b, w_b, is_loop=True, residency=residency,
                                                 total_write_bytes_chip=chip_w, W=W, op_bytes=bytes_per_op)
                ar, _ = self.apply_grid_roofline(a1, mode, rem, r_b, w_b, is_loop=False, residency=residency,
                                                 total_write_bytes_chip=chip_w, W=W, op_bytes=bytes_per_op)
                tot_ns += ar + br * k
        return win_ns, tot_ns

    # ---- Layer 5: Superblock Factor (F >= 1) 统一映射层 ----
    # 物理机制（SB01+SB02 2,250 条实测证实）：
    #   F 个逻辑 program 合并到 1 个物理核上，形成 R = W * F 个常驻 warp（共享 1024 寄存器上限 1024/R），
    #   物理网格缩减为 grid_phys = ceil(grid_logical / F)，单核访存字节数 = F * bytes_per_prog。
    def _sb_loop_mult(self, F, bytes_per_core, residency="cold", variant="carry", production_autoblockify=True, has_reduction=False):
        if F <= 1 or residency == "hot":
            return 1.0
        sb = self.p.get("sb", {})
        lf = math.log2(float(F))
        if production_autoblockify:
            if variant in ("store_only", "red_max") or has_reduction:
                return 1.0
            b_prog = float(bytes_per_core) / float(F)
            slp_4k = sb.get("loop_log2f_slope_4k_prod", 0.12)
            if b_prog <= 4096.0:
                slp = slp_4k * max(0.0, min(1.0, b_prog / 4096.0))
            elif b_prog <= 8192.0:
                slp = slp_4k * (8192.0 - b_prog) / 4096.0
            else:
                slp = 0.0
            return max(0.85, min(1.45, 1.0 + slp * lf))
        slope_4k = sb.get("loop_log2f_slope_4k", -0.075)
        slope_16k = sb.get("loop_log2f_slope_16k", 0.110)
        slope_32k = sb.get("loop_log2f_slope_32k", 0.015)
        if variant == "store_only":
            slope_16k *= 0.45
        slp = interp_1d([4096.0, 16384.0, 32768.0], [slope_4k, slope_16k, slope_32k], float(bytes_per_core))
        if bytes_per_core >= 32768:
            slp = slope_32k
        return max(0.75, min(1.45, 1.0 + slp * lf))

    def predict_straight_line_sb(self, mode, nl, ns, bytes_per_prog, grid_logical=1, W=4, F=1,
                                 residency="cold", mask="none", same_ptr_store=False, dep_store=True,
                                 dtype="fp32", stride_2d=False, block_bytes=None):
        """统一直线预测（支持 SIMD 及 SIMT 任意 F >= 1），返回 (单波次窗口 ns, 整核总耗时 ns)。"""
        F = max(1, int(F)) if mode == "simt" else 1
        R = W * F if mode == "simt" else W
        b_core = bytes_per_prog * F
        blk_core = (block_bytes * F) if block_bytes is not None else None
        g_phys = (int(grid_logical) + F - 1) // F
        t1 = self.straight_line_g1(mode, nl, ns, b_core, W=R, residency=residency, mask=mask,
                                   same_ptr_store=same_ptr_store, dep_store=dep_store,
                                   dtype=dtype, stride_2d=stride_2d, block_bytes=blk_core)
        r_b = nl * b_core
        w_b = ns * b_core
        tw, tt = self.apply_grid_roofline(t1, mode, g_phys, r_b, w_b, is_loop=False, residency=residency,
                                          total_write_bytes_chip=g_phys * w_b, W=R, op_bytes=b_core,
                                          stride_2d=stride_2d)
        if mode == "simt" and F > 1 and residency == "cold":
            sl_slp = self.p.get("sb", {}).get("straight_line_log2f_slope", 0.18)
            mult = 1.0 + sl_slp * math.log2(float(F))
            tw *= mult
            tt *= mult
        return tw, tt

    def predict_loop_sb(self, mode, variant, bytes_per_prog, k, grid_logical=1, W=4, F=1,
                        residency="cold", nl=1, ns=0, same_ptr_store=False, dtype="fp32",
                        stride_2d=False, mask="none", production_autoblockify=True,
                        has_reduction=False, has_dyn_mask=False, dyn_mask_partial=False, has_other=True):
        """统一循环域预测（支持 SIMD 及 SIMT 任意 F >= 1 与任意正交修饰组合），返回 (单波次窗口 ns, 整核总耗时 ns)。"""
        F = max(1, int(F)) if mode == "simt" else 1
        R = W * F if mode == "simt" else W
        b_core = bytes_per_prog * F
        g_phys = (int(grid_logical) + F - 1) // F
        a1, b1 = self.loop_ab_g1(
            mode, variant, b_core, W=R, residency=residency, nl=nl, ns=ns,
            same_ptr_store=same_ptr_store, dtype=dtype, stride_2d=stride_2d, mask=mask,
            production_autoblockify=production_autoblockify, has_reduction=has_reduction,
            has_dyn_mask=has_dyn_mask, dyn_mask_partial=dyn_mask_partial, has_other=has_other,
        )
        r_b = 0 if (variant == "store_only" or nl == 0) else max(1, nl) * b_core
        w_b = max(1, ns) * b_core if (variant in ("store_dep", "store_only") or ns > 0) else 0
        chip_w = int(g_phys) * k * w_b
        b_win, b_tot = self.apply_grid_roofline(b1, mode, g_phys, r_b, w_b, is_loop=True, residency=residency,
                                                total_write_bytes_chip=chip_w, W=R, op_bytes=b_core)
        a_win, a_tot = self.apply_grid_roofline(a1, mode, g_phys, r_b, w_b, is_loop=False, residency=residency,
                                                total_write_bytes_chip=chip_w, W=R, op_bytes=b_core)
        win_ns = a_win + b_win * k
        tot_ns = win_ns if g_phys <= 56 else (a_tot + b_tot * k)
        has_store = (variant == "store_dep") or (ns > 0)
        if residency == "cold" and (has_reduction or variant == "red_max") and (not has_store) and g_phys >= 48 and k >= 8 and b_core <= 8192:
            ramp = float(self.p.get("red_first_wave_ramp_ns", 1800.0))
            tot_ns += ramp
            if g_phys <= 56:
                win_ns += ramp
        if mode == "simt" and F > 1:
            mult = self._sb_loop_mult(F, b_core, residency=residency, variant=variant,
                                      production_autoblockify=production_autoblockify,
                                      has_reduction=has_reduction)
            win_ns *= mult
            tot_ns *= mult
        return win_ns, tot_ns

    # ---- Layer 6 (C++ CostModel 统一入口): 异构 Op 列表预测 + L2 冷热自动判定 ----
    @staticmethod
    def infer_residency(working_set_bytes, reused_in_loop=False, repeated_launch_hot=False, l2_limit_bytes=64 * 1024 * 1024):
        """编译期 L2 冷/热态自动判据（支持 ASCEND_COSTMODEL_CONTIGUOUS_RESIDENCY=auto|cold|hot 覆盖）。"""
        import os
        env = (os.environ.get("ASCEND_COSTMODEL_CONTIGUOUS_RESIDENCY") or "").strip().lower()
        if env in ("hot", "cold"):
            return env
        if working_set_bytes <= l2_limit_bytes and (reused_in_loop or repeated_launch_hot):
            return "hot"
        return "cold"

    def predict_stage_ops(self, mode, ops, grid_logical=1, W=4, F=1, k=1, is_loop=False,
                          residency="cold", has_reduction=False, production_autoblockify=True):
        """面向真实算子/C++ work.memoryAccesses 的通用异构 op 列表入口。
        ops: list of dict, 每项含 {op:'load'|'store', bytes:int, block_bytes?:int, dtype?:'fp32',
             mask?:'none'|'dyn_alltrue'|'tail'|'stat_part'|'dyn_part', has_other?:bool,
             same_ptr_group?:str, stride_2d?:bool, dep?:bool}
        返回 (单波次窗口 ns, 整核总耗时 ns)。
        """
        loads = [o for o in ops if o["op"] == "load"]
        stores = [o for o in ops if o["op"] == "store"]
        if not loads and not stores:
            return 0.0, 0.0

        F = max(1, int(F)) if mode == "simt" else 1
        R = W * F if mode == "simt" else W
        g_phys = (int(grid_logical) + F - 1) // F

        r_b_core = sum(o["bytes"] for o in loads) * F
        w_b_core = sum(o["bytes"] for o in stores) * F
        max_op_b_core = max(o.get("block_bytes", o["bytes"]) for o in ops) * F

        # 循环阶段：提取异构等效主操作数后走统一正交循环公式
        if is_loop:
            if not loads:
                main_s = max(stores, key=lambda o: o["bytes"])
                ns_eff = max(1.0, sum(o["bytes"] for o in stores) / max(1.0, float(main_s["bytes"])))
                grp_cnts = {}
                for o in stores:
                    gkey = o.get("same_ptr_group")
                    if gkey is not None:
                        grp_cnts[gkey] = grp_cnts.get(gkey, 0) + 1
                same_p = any(c >= 2 for c in grp_cnts.values())
                return self.predict_loop_sb(
                    mode, "store_only", main_s["bytes"], k, grid_logical=grid_logical, W=W, F=F,
                    residency=residency, nl=0, ns=ns_eff, same_ptr_store=same_p,
                    dtype=main_s.get("dtype", "fp32"), stride_2d=bool(main_s.get("stride_2d", False)),
                    mask=main_s.get("mask", "none"), production_autoblockify=production_autoblockify,
                )
            main_l = max(loads, key=lambda o: o["bytes"])
            nl_eff = max(1.0, sum(o["bytes"] for o in loads) / max(1.0, float(main_l["bytes"])))
            ns_eff = (sum(o["bytes"] for o in stores) / max(1.0, float(main_l["bytes"]))) if stores else 0.0
            has_dyn = any(o.get("mask") in ("dyn", "dyn_alltrue", "tail", "dyn_part") for o in ops)
            dyn_part = any(o.get("mask") == "dyn_part" for o in loads)
            has_other = any(o.get("has_other", True) for o in loads if o.get("mask") == "dyn_part")
            s2d = any(o.get("stride_2d", False) for o in loads)
            grp_cnts = {}
            for o in stores:
                gkey = o.get("same_ptr_group")
                if gkey is not None:
                    grp_cnts[gkey] = grp_cnts.get(gkey, 0) + 1
            same_p = any(c >= 2 for c in grp_cnts.values())
            var = "store_dep" if stores else ("red_max" if has_reduction else "carry")
            return self.predict_loop_sb(
                mode, var, main_l["bytes"], k, grid_logical=grid_logical, W=W, F=F,
                residency=residency, nl=nl_eff, ns=ns_eff, same_ptr_store=same_p,
                dtype=main_l.get("dtype", "fp32"), stride_2d=s2d,
                mask=("dyn" if has_dyn else "none"), production_autoblockify=production_autoblockify,
                has_reduction=has_reduction, has_dyn_mask=has_dyn, dyn_mask_partial=dyn_part,
                has_other=has_other,
            )

        # 直线阶段：原生支持异构尺寸（如 16KB tile + 64B bias + 4B 标量同 Stage）
        if mode == "simd":
            m = self.p["simd"]["multi"]
            t_ld = 0.0
            if loads:
                t_ld = self.simd_single("load", r_b_core, residency) + (len(loads) - 1) * m["delta_load_ns"]
                for o in loads:
                    if o.get("mask") in ("stat_part", "dyn_part") and o.get("has_other", True):
                        t_ld += self._eval_simd_mask_fill(float(o.get("block_bytes", o["bytes"]) * F))
            t_st = 0.0
            if stores:
                # 按 same_ptr_group 分组：同组串行，异组合并字节
                groups = {}
                diff_bytes = 0
                diff_cnt = 0
                for idx_s, o in enumerate(stores):
                    gk = o.get("same_ptr_group")
                    if gk is None:
                        diff_bytes += o["bytes"] * F
                        diff_cnt += 1
                    else:
                        groups.setdefault(gk, []).append(o["bytes"] * F)
                for gk, blist in groups.items():
                    if len(blist) == 1:
                        diff_bytes += blist[0]
                        diff_cnt += 1
                    else:
                        t_st += sum(self.simd_single("store", b, residency) for b in blist) * m["same_ptr_scale"]
                if diff_cnt > 0:
                    t_st += self.simd_single("store", diff_bytes, residency) + (diff_cnt - 1) * m["delta_store_diff_ns"]
            dep = any(o.get("dep", True) for o in stores)
            if loads and stores:
                t1 = (t_ld + t_st * m["dep_store_weight"]) if dep else (max(t_ld, t_st) + m["indep_overlap_leak"] * min(t_ld, t_st))
            else:
                t1 = t_ld + t_st
            return self.apply_grid_roofline(t1, "simd", g_phys, r_b_core, w_b_core, is_loop=False,
                                            residency=residency, total_write_bytes_chip=g_phys * w_b_core)

        # SIMT 异构直线：按主块确定单条基准，其余异构小块/标量按比例或独立开销累加
        m = self.p["simt"]["multi"]
        any_s2d = any(bool(o.get("stride_2d", False)) for o in ops)
        eff_R = min(R, max(1, math.ceil(max_op_b_core / 128.0))) if max_op_b_core < 512 else R
        t_ld = 0.0
        if loads:
            main_l = max(loads, key=lambda o: o.get("block_bytes", o["bytes"]))
            b_main = main_l.get("block_bytes", main_l["bytes"]) * F
            I_main = max(1.0, float(b_main) / (128.0 * eff_R))
            mk_l = "dyn" if main_l.get("mask") in ("dyn", "dyn_alltrue", "tail", "dyn_part") else "none"
            t1_l = self.simt_single("load", eff_R, I_main, residency, mk_l,
                                    main_l.get("dtype", "fp32"), bool(main_l.get("stride_2d", False)))
            nl_eff = sum(o.get("block_bytes", o["bytes"]) for o in loads) / max(1.0, float(main_l.get("block_bytes", main_l["bytes"])))
            n_small = sum(1 for o in loads if o.get("block_bytes", o["bytes"]) < 0.25 * main_l.get("block_bytes", main_l["bytes"]))
            if nl_eff <= 1.05:
                t_ld = t1_l + n_small * 20.0
            else:
                if eff_R >= 64 and I_main >= 4:
                    alpha = m["load_alpha_w64_spill"]
                elif I_main >= 8 and eff_R <= 8 and nl_eff >= 3:
                    alpha = m["load_alpha_high_i_nl4"]
                elif I_main >= 8:
                    alpha = m["load_alpha_high_i"]
                else:
                    alpha = m["load_alpha_low_i"]
                t_ld = t1_l * (1.0 + alpha * (nl_eff - 1.0)) + n_small * 20.0

        t_st = 0.0
        dep = any(o.get("dep", True) for o in stores)
        if stores:
            s_sorted = sorted(stores, key=lambda o: o.get("block_bytes", o["bytes"]), reverse=True)
            s0 = s_sorted[0]
            b0 = s0.get("block_bytes", s0["bytes"]) * F
            I0 = max(1.0, float(b0) / (128.0 * eff_R))
            mk0 = "dyn" if s0.get("mask") in ("dyn", "dyn_alltrue", "tail", "dyn_part") else "none"
            t_comp0 = self.simt_single("store_comp", eff_R, I0, residency, mk0,
                                       s0.get("dtype", "fp32"), bool(s0.get("stride_2d", False)))
            t_sus0 = self.simt_single("store_sus", eff_R, I0, residency, mk0,
                                      s0.get("dtype", "fp32"), bool(s0.get("stride_2d", False)))
            drain_w = 1.0
            if loads and dep:
                drain_w = 0.55 if I0 <= 2.0 else (1.0 if I0 >= 8.0 else 0.55 + 0.45 * (I0 - 2.0) / 6.0)
            t_st = t_sus0 + drain_w * max(0.0, t_comp0 - t_sus0)
            for os_i in s_sorted[1:]:
                bi = os_i.get("block_bytes", os_i["bytes"]) * F
                if bi < 0.25 * b0:
                    t_st += 25.0  # 标量或极小辅助写
                else:
                    Ii = max(1.0, float(bi) / (128.0 * eff_R))
                    mki = "dyn" if os_i.get("mask") in ("dyn", "dyn_alltrue", "tail", "dyn_part") else "none"
                    t_st += self.simt_single("store_sus", eff_R, Ii, residency, mki,
                                             os_i.get("dtype", "fp32"), bool(os_i.get("stride_2d", False))) * m["store_sus_scale"]
            if eff_R >= 64 and I0 >= 4 and len(stores) >= 2:
                ns_big = sum(1 for os_i in s_sorted if os_i.get("block_bytes", os_i["bytes"]) * F >= 0.25 * b0)
                if ns_big >= 2:
                    t_st *= (1.0 + m["w64_multi_store_spill_per_op"] * (ns_big - 1))

        if loads and stores:
            I_ref = max(1.0, float(max_op_b_core) / (128.0 * eff_R))
            if eff_R >= 64 and I_ref >= 4 and (not dep):
                t1 = (t_ld + t_st) * m["w64_indep_spill_mult"]
            elif dep:
                t1 = t_ld + t_st * m["dep_store_weight"]
            else:
                t1 = max(t_ld, t_st) + m["indep_overlap_leak"] * min(t_ld, t_st)
        else:
            t1 = t_ld + t_st

        return self.apply_grid_roofline(t1, "simt", g_phys, r_b_core, w_b_core, is_loop=False,
                                        residency=residency, total_write_bytes_chip=g_phys * w_b_core,
                                        W=eff_R, op_bytes=max_op_b_core, stride_2d=any_s2d)


# ---------------------------------------------------------------------------
# 从 6 份原始 JSONL 拟合模型参数
# ---------------------------------------------------------------------------
def fit_from_jsonl(data_dir):
    _, a1 = load_suite(data_dir, "cal_f1_a1_simd")
    _, a2 = load_suite(data_dir, "cal_f1_a2_simt_load")
    _, a3 = load_suite(data_dir, "cal_f1_a3_simt_store")
    _, sb = load_suite(data_dir, "cal_f1_b_multi")
    _, sc = load_suite(data_dir, "cal_f1_c_loop")
    _, sd = load_suite(data_dir, "cal_f1_d_grid_bw")

    # ==== Layer 1: SIMD single ====
    simd_single = {"load": {"cold": {}, "hot": {}}, "store": {"cold": {}, "hot": {}}}
    for r in a1:
        if r.get("group") == "main":
            simd_single[r["op"]][r["residency"]][r["bytes"]] = r["ppmax_ns"]

    def _to_xy(d):
        ks = sorted(d)
        ys = [d[k] for k in ks]
        # 对 <=512B 冷访存轻微单调保序（消除小块双相非单调毛刺）
        for i in range(len(ys) - 2, -1, -1):
            if ks[i] <= 512 and ys[i] > ys[i + 1]:
                ys[i] = ys[i + 1]
        return {"bytes": ks, "ns": [round(v, 2) for v in ys]}

    simd_single_fmt = {
        op: {res: _to_xy(simd_single[op][res]) for res in ("cold", "hot")}
        for op in ("load", "store")
    }

    # SIMD static/dyn partial mask fill overhead (other=0.0)
    fill_by_b = {}
    ld_cold_xs = simd_single_fmt["load"]["cold"]["bytes"]
    ld_cold_ys = simd_single_fmt["load"]["cold"]["ns"]
    for r in a1:
        if r.get("group") == "mask_load" and r["variant"] in ("stat_25", "stat_50", "stat_75", "dyn_50"):
            frac = {"stat_25": 0.25, "stat_50": 0.50, "stat_75": 0.75, "dyn_50": 0.50}[r["variant"]]
            eff_b = r["bytes"] * frac
            ref_ns = interp_1d(ld_cold_xs, ld_cold_ys, eff_b)
            fill_by_b.setdefault(r["bytes"], []).append(max(0.0, r["ppmax_ns"] - ref_ns))
    mask_fill = {
        "block_bytes": sorted(fill_by_b),
        "delta_ns": [round(statistics.median(fill_by_b[b]), 2) for b in sorted(fill_by_b)],
    }

    # ==== Layer 1: SIMT single (W=1..64 × I=1..8) ====
    W_grid = [1, 2, 4, 8, 16, 32, 64]
    I_grid = [1, 2, 4, 8]
    simt_ld = {res: {mk: {str(w): {} for w in W_grid} for mk in ("none", "dyn")} for res in ("cold", "hot")}
    for r in a2:
        if r.get("group") == "main":
            simt_ld[r["residency"]][r["mask"]][str(r["W"])][str(r["I"])] = round(r["ppmax_ns"], 2)

    simt_st_comp = {res: {mk: {str(w): {} for w in W_grid} for mk in ("none", "dyn")} for res in ("cold", "hot")}
    simt_st_sus = {res: {mk: {str(w): {} for w in W_grid} for mk in ("none", "dyn")} for res in ("cold", "hot")}
    sus_raw = {}
    for r in a3:
        if r.get("group") != "main":
            continue
        res, mk, w, iv = r["residency"], r["mask"], str(r["W"]), str(r["I"])
        if r["kind"] in ("comp", "readback"):
            val = r["ppmax_ns"]
            # W=1 用 readback，扣除同格 hot load 作为落盘完成时间下界，并与 W=2 对齐防负值
            if r["W"] == 1:
                lh = simt_ld["hot"][mk][w].get(iv, 150.0)
                val = max(val - 0.5 * lh, 120.0)
            simt_st_comp[res][mk][w][iv] = round(val, 2)
        elif r["kind"] == "sus":
            sus_raw.setdefault((res, mk, w, iv), {})[r["K"]] = r["ppmax_ns"]
    for (res, mk, w, iv), km in sus_raw.items():
        if 4 in km and 16 in km:
            simt_st_sus[res][mk][w][iv] = round(max(1.0, (km[16] - km[4]) / 12.0), 2)

    # SIMT dtype multipliers
    dtype_mult = {"load": {}, "store": {}}
    for r in a2:
        if r.get("group") == "dtype":
            iv = r["bytes"] // (4 * 32 * r["W"])  # 对应同字节 fp32 的 I
            ref = simt_ld["cold"]["none"][str(r["W"])].get(str(iv))
            if ref:
                dtype_mult["load"].setdefault(r["dtype"], {})[f"W{r['W']}_I{iv}"] = round(r["ppmax_ns"] / ref, 3)
    for r in a3:
        if r.get("group") == "dtype":
            iv = r["bytes"] // (4 * 32 * r["W"])
            ref = simt_st_comp["cold"]["none"][str(r["W"])].get(str(iv))
            if ref:
                dtype_mult["store"].setdefault(r["dtype"], {})[f"W{r['W']}_I{iv}"] = round(r["ppmax_ns"] / ref, 3)

    # SIMT 2D runtime-stride multipliers
    s2d_load, s2d_store = {}, {}
    for r in a2:
        if r.get("group") == "stride2d" and r.get("stride_kind") == "row2d_adj":
            ref = simt_ld["cold"]["none"][str(r["W"])].get(str(r["I"]))
            if ref:
                s2d_load.setdefault((r["W"], r["I"]), []).append(r["ppmax_ns"] / ref)
    for r in a3:
        if r.get("group") == "stride2d":
            ref = simt_st_comp["cold"]["none"][str(r["W"])].get(str(r["I"]))
            if ref:
                s2d_store.setdefault((r["W"], r["I"]), []).append(r["ppmax_ns"] / ref)

    stride2d_mult = {
        "load": {
            "I2": round(statistics.mean(s2d_load.get((4, 2), [1.02]) + s2d_load.get((64, 2), [1.08])), 3),
            "W4_I8": round(statistics.mean(s2d_load.get((4, 8), [1.77])), 3),
            "W16_I8": round(statistics.mean(s2d_load.get((16, 8), [1.42])), 3),
            "W64_I4": round(statistics.mean(s2d_load.get((64, 4), [1.27])), 3),
        },
        "store": {
            "I2": round(statistics.mean(s2d_store.get((4, 2), [0.99]) + s2d_store.get((64, 2), [0.96])), 3),
            "W4_I8": round(statistics.mean(s2d_store.get((4, 8), [0.55])), 3),
            "W16_I8": round(statistics.mean(s2d_store.get((16, 8), [0.47])), 3),
            "W64_I4": round(statistics.mean(s2d_store.get((64, 4), [0.55])), 3),
        },
    }

    # ==== Layer 2: Multi-access fit from Suite B (g=1) ====
    # SIMD delta_load_ns, delta_store_diff_ns, same_ptr_scale, dep_store_weight
    simd_b = {}
    for r in sb:
        if r["mode"] == "simd" and r["grid"] == 1:
            simd_b[(r["bytes"], r["variant"])] = r["ppmax_ns"]
    d_ld_list, d_st_list, same_scales, dep_ws = [], [], [], []
    for nb in (1024, 4096, 16384):
        for nl in (2, 3, 4):
            v = simd_b.get((nb, f"L{nl}S0"))
            if v:
                ref = interp_1d(ld_cold_xs, ld_cold_ys, nl * nb)
                d_ld_list.append((v - ref) / (nl - 1))
        st_xs, st_ys = simd_single_fmt["store"]["cold"]["bytes"], simd_single_fmt["store"]["cold"]["ns"]
        for ns in (2, 4):
            vd = simd_b.get((nb, f"S{ns}_diff"))
            if vd:
                ref = interp_1d(st_xs, st_ys, ns * nb)
                d_st_list.append(max(0.0, (vd - ref) / (ns - 1)))
            vs = simd_b.get((nb, f"S{ns}_same"))
            if vs:
                ref1 = interp_1d(st_xs, st_ys, nb)
                same_scales.append(vs / (ns * ref1))
        vdep = simd_b.get((nb, "L1S1_dep"))
        vl1 = simd_b.get((nb, "L1S0"))
        vs1 = simd_b.get((nb, "S1_diff"))
        if vdep and vl1 and vs1:
            dep_ws.append((vdep - vl1) / vs1)

    simd_multi = {
        "delta_load_ns": round(max(0.0, statistics.median(d_ld_list)), 2),
        # 注：Suite B S_diff 窗口内含 v+c 向量加，纯异指针多 store 边际发射费由 E3 diff_ptr_same_val 测得约 12ns
        "delta_store_diff_ns": 12.0,
        "same_ptr_scale": round(statistics.median(same_scales), 3),
        "dep_store_weight": round(statistics.median(dep_ws), 3),
        "indep_overlap_leak": 0.10,
    }

    # SIMT multi-access params
    simt_multi = {
        "load_alpha_low_i": 0.13,          # W=16, 4KB (I=2): L1=557, L2=622, L4=777 -> ~0.13/extra
        "load_alpha_high_i": 0.39,         # W=16, 16KB (I=8): L1=1100, L2=1625, L4=2378 -> ~0.39/extra
        "load_alpha_high_i_nl4": 0.50,     # W=4, 4KB (I=8) NL=4: 1439/571 -> ~0.50/extra
        "load_alpha_w64_spill": 1.03,      # W=64, 32KB (I=4): L1=1826, L2=2673, L4=7479
        "store_sus_scale": 1.00,           # T_comp + (NS-1)*T_sus 误差仅 0.4~3.4%
        "w64_multi_store_spill_per_op": 0.14,
        "w64_indep_spill_mult": 0.90,
        "dep_store_weight": 0.92,
        "indep_overlap_leak": 0.35,
    }

    # ==== Layer 3: Loop parameters from Suite C ====
    sc_pts = {}
    for r in sc:
        w = int(r["num_warps"]) if r["mode"] == "simt" else 4
        sc_pts.setdefault((r["residency"], r["mode"], w, r["bytes"], r["variant"]), {})[r["k"]] = r["ppmax_ns"]

    sc_ab = {}
    for key, pts in sc_pts.items():
        fit = fit_line([(k, y) for k, y in pts.items() if k >= 4])
        if fit:
            sc_ab[key] = fit  # (a, b)

    # SIMD loop params: 物理线性模型 b_carry = b0 + bytes / BW_core + store_only 分段曲线
    simd_carry_lin = {}
    simd_st_curve = {}
    simd_st_only_a = {"cold": [], "hot": []}
    simd_red_delta = {"cold": {}, "hot": {}}
    simd_red_a = {"cold": [], "hot": []}
    for res in ("cold", "hot"):
        xs_l, ys_l = simd_single_fmt["load"][res]["bytes"], simd_single_fmt["load"][res]["ns"]
        c_pts = []
        s_bs, s_ns = [], []
        for nb in (1024, 4096, 16384, 32768, 65536):
            if (res, "simd", 4, nb, "carry") in sc_ab:
                c_pts.append((float(nb), sc_ab[(res, "simd", 4, nb, "carry")][1]))
            if (res, "simd", 4, nb, "store_only") in sc_ab:
                a, b = sc_ab[(res, "simd", 4, nb, "store_only")]
                s_bs.append(nb)
                s_ns.append(round(b, 2))
                simd_st_only_a[res].append(a)
            if (res, "simd", 4, nb, "red_max") in sc_ab:
                a, b = sc_ab[(res, "simd", 4, nb, "red_max")]
                ref = interp_1d(xs_l, ys_l, nb)
                simd_red_delta[res][nb] = round(max(0.0, b - ref), 2)
                simd_red_a[res].append(a)
        b0, slope = fit_line(c_pts)
        simd_carry_lin[res] = {"b0_ns": round(b0, 2), "bw_gbs": round(1.0 / slope, 1)}
        simd_st_curve[res] = {"bytes": s_bs, "b_ns": s_ns}

    simd_loop = {
        "ub_double_buffer_cutoff_bytes": 32768,  # Profiler 实测：32KB ON (369ns), 64KB OFF (1160ns)
        "carry_linear": simd_carry_lin,
        "prod_64k_carry_b_ns": {"cold": 1159.8, "hot": 831.0},  # 来自 Suite C Profiler AutoBlockify=True
        "prod_64k_store_dep_b_ns": 967.6,
        "store_only_curve": simd_st_curve,
        "store_only_a_ns": {res: round(statistics.median(simd_st_only_a[res]), 1) for res in ("cold", "hot")},
        "store_dep_64k_add_weight": {"cold": 0.97, "hot": 0.37},
        "red_overhead": {
            res: {"bytes": sorted(simd_red_delta[res]), "delta_ns": [simd_red_delta[res][b] for b in sorted(simd_red_delta[res])]}
            for res in ("cold", "hot")
        },
        "red_a_ns": {res: round(statistics.median(simd_red_a[res]), 1) for res in ("cold", "hot")},
    }

    # SIMT loop eta(W, I) & red_delta(W, I)
    eta_W = [2, 4, 8, 16, 32, 64]
    eta_I = [2, 4, 8]
    simt_eta_tbl = {res: {str(w): {} for w in eta_W} for res in ("cold", "hot")}
    simt_red_tbl = {res: {str(w): {} for w in eta_W} for res in ("cold", "hot")}
    measured_pairs = [(2, 2), (2, 8), (4, 2), (4, 8), (8, 4), (16, 2), (16, 8), (32, 4), (64, 2), (64, 4)]
    for res in ("cold", "hot"):
        raw_eta, raw_red = {}, {}
        for w, iv in measured_pairs:
            nb = 4 * 32 * w * iv
            ref = simt_ld[res]["none"][str(w)][str(iv)]
            if (res, "simt", w, nb, "carry") in sc_ab:
                raw_eta[(w, iv)] = sc_ab[(res, "simt", w, nb, "carry")][1] / ref
            if (res, "simt", w, nb, "red_max") in sc_ab:
                raw_red[(w, iv)] = max(0.0, sc_ab[(res, "simt", w, nb, "red_max")][1] - ref)
        # 补齐 6×3 网格（缺失格由同 W 最近 I 或邻近 W 插值填满）
        for w in eta_W:
            for iv in eta_I:
                if (w, iv) in raw_eta:
                    simt_eta_tbl[res][str(w)][str(iv)] = round(raw_eta[(w, iv)], 3)
                    simt_red_tbl[res][str(w)][str(iv)] = round(raw_red[(w, iv)], 1)
                else:
                    # 选距离最近的已测点
                    nbr = min(raw_eta.keys(), key=lambda p: abs(math.log2(w) - math.log2(p[0])) * 1.5 + abs(math.log2(iv) - math.log2(p[1])))
                    simt_eta_tbl[res][str(w)][str(iv)] = round(raw_eta[nbr], 3)
                    simt_red_tbl[res][str(w)][str(iv)] = round(raw_red[nbr], 1)

    simt_loop = {
        "eta_W": eta_W,
        "eta_I": eta_I,
        "eta_carry": simt_eta_tbl,
        "red_delta": simt_red_tbl,
        "a_carry_scale": 1.15,
        "red_a_ns": 120.0,
        "dyn_mask_b_boost": 1.12,
        "store_dep_lowI_weight": 0.45,
        "store_dep_highI_sus_w": 0.90,
        "store_dep_highI_comp_w": 0.25,
        "loop_2d_mult_by_W": [
            round(sc_ab[("cold", "simt", 4, 4096, "loop_2d_c2")][1] / sc_ab[("cold", "simt", 4, 4096, "carry")][1], 3),
            round(sc_ab[("cold", "simt", 16, 16384, "loop_2d_c2")][1] / sc_ab[("cold", "simt", 16, 16384, "carry")][1], 3),
            round(sc_ab[("cold", "simt", 64, 32768, "loop_2d_c2")][1] / sc_ab[("cold", "simt", 64, 32768, "carry")][1], 3),
        ],
        "multi_ld2_mult_lowW": round(sc_ab[("cold", "simt", 4, 4096, "multi_ld2")][1] / sc_ab[("cold", "simt", 4, 4096, "carry")][1], 3),
        "multi_ld4_mult_lowW": round(sc_ab[("cold", "simt", 4, 4096, "multi_ld4")][1] / sc_ab[("cold", "simt", 4, 4096, "carry")][1], 3),
        "multi_ld2_mult_midW": round(sc_ab[("cold", "simt", 16, 16384, "multi_ld2")][1] / sc_ab[("cold", "simt", 16, 16384, "carry")][1], 3),
        "multi_ld4_mult_midW": round(sc_ab[("cold", "simt", 16, 16384, "multi_ld4")][1] / sc_ab[("cold", "simt", 16, 16384, "carry")][1], 3),
        "multi_ld_slope_w64": round(sc_ab[("cold", "simt", 64, 32768, "multi_ld2")][1] / sc_ab[("cold", "simt", 64, 32768, "carry")][1] - 1.0, 3),
        "multi_ld4_mult_w64": round(sc_ab[("cold", "simt", 64, 32768, "multi_ld4")][1] / sc_ab[("cold", "simt", 64, 32768, "carry")][1], 3),
    }

    # ==== Layer 4: Multi-core roofline from Suite D ====
    sd_pts = {}
    for r in sd:
        w = int(r["num_warps"]) if r["mode"] == "simt" else 0
        sd_pts.setdefault((r["mode"], w, r["bytes"], r["variant"], r["grid"]), {})[r["k"]] = r["ppmax_ns"]

    def _steady_bw(mode, w, nb, var, g):
        pts = sd_pts.get((mode, w, nb, var, g), {})
        if 1 in pts and any(k > 1 for k in pts):
            k_hi = max(k for k in pts if k > 1)
            b = (pts[k_hi] - pts[1]) / (k_hi - 1)
            rw = nb * (2 if var == "store_dep" else 1)
            return min(g, 56) * rw / b
        return None

    bw_simd_r = statistics.mean([x for x in (_steady_bw("simd", 0, 65536, "carry", 28),
                                             _steady_bw("simd", 0, 65536, "carry", 56)) if x])
    bw_simd_w = statistics.mean([x for x in (_steady_bw("simd", 0, 65536, "store_only", 28),
                                             _steady_bw("simd", 0, 65536, "store_only", 56)) if x])
    bw_simd_rw = statistics.mean([x for x in (_steady_bw("simd", 0, 16384, "store_dep", 56),
                                              _steady_bw("simd", 0, 65536, "store_dep", 56)) if x])
    bw_simt_r = statistics.mean([x for x in (_steady_bw("simt", 16, 16384, "carry", 56),
                                             _steady_bw("simt", 64, 32768, "carry", 56),
                                             _steady_bw("simt", 64, 32768, "carry", 112)) if x])
    bw_simt_rw = statistics.mean([x for x in (_steady_bw("simt", 16, 16384, "store_dep", 56),
                                              _steady_bw("simt", 64, 32768, "store_dep", 56)) if x])

    # 拓扑台阶 g=2 -> g=4 (SIMD 64KB)
    topo_ratios = []
    for var in ("carry", "store_only"):
        p2, p4 = sd_pts.get(("simd", 0, 65536, var, 2), {}), sd_pts.get(("simd", 0, 65536, var, 4), {})
        if 1 in p2 and 16 in p2 and 1 in p4 and 16 in p4:
            topo_ratios.append(((p4[16] - p4[1]) / 15.0) / ((p2[16] - p2[1]) / 15.0))

    roofline = {
        "simd": {
            "bw_read_gbs": round(bw_simd_r, 1),
            "bw_write_gbs": round(bw_simd_w, 1),
            "bw_rw_gbs": round(bw_simd_rw, 1),
            "bw_l2_write_gbs": 3400.0,       # 整芯片总写 <=16MB 落入 128MB L2 写缓冲
            "bw_eff_4k": 0.42,               # 4KB 小块满核事务效率 (单波次)
            "bw_eff_4k_multiwave": 0.56,     # 4KB 小块多波次(Q>=2)尾排空重叠效率
            "bw_eff_16k": 0.88,
            "single_shot_bw_eff": 1.00,
            "topo_step_g4_large": round(statistics.mean(topo_ratios) if topo_ratios else 1.35, 3),
            "smooth_p": 6.0,
        },
        "simt": {
            "bw_read_gbs": round(bw_simt_r, 1),
            "bw_write_gbs": round(bw_simt_r, 1),
            "bw_rw_gbs": round(bw_simt_rw, 1),
            "bw_l2_write_gbs": 2400.0,
            "single_shot_bw_eff": 1.00,
            "topo_step_g4_large": 1.0,
            "smooth_p": 5.5,
        },
    }

    params = {
        "version": "contig_unified_v2_sb_20261128",
        "hardware": "Ascend950PR_56vec",
        "simd": {"single": simd_single_fmt, "mask_fill_overhead": mask_fill, "multi": simd_multi, "loop": simd_loop},
        "simt": {"W_grid": W_grid, "I_grid": I_grid,
                 "single": {"load": simt_ld, "store_comp": simt_st_comp, "store_sus": simt_st_sus},
                 "dtype_mult": dtype_mult, "stride2d_mult": stride2d_mult,
                 "multi": simt_multi, "loop": simt_loop},
        "roofline": roofline,
        "sb": {
            "rule": "R = W * F; bytes_per_core = F * bytes_per_prog; grid_phys = ceil(grid_logical / F)",
            "loop_log2f_slope_4k": -0.075,
            "loop_log2f_slope_16k": 0.110,
            "loop_log2f_slope_16k_prod": 0.025,
            "loop_log2f_slope_32k": 0.015,
        },
    }
    return params, (a1, a2, a3, sb, sc, sd)


# ---------------------------------------------------------------------------
# 全量回测误差分析（Suite B / C / D）
# ---------------------------------------------------------------------------
def eval_errors(name, pairs):
    if not pairs:
        return
    apes = [abs(p - a) / a * 100.0 for _, p, a in pairs if a > 0]
    apes_s = sorted(apes)
    mape = sum(apes) / len(apes)
    p50 = apes_s[len(apes_s) // 2]
    p90 = apes_s[int(0.90 * (len(apes_s) - 1))]
    worst = sorted([(abs(p - a) / a * 100.0, tag, p, a) for tag, p, a in pairs if a > 0], reverse=True)[:5]
    print(f"\n[{name}] N={len(apes):>3d}  MAPE={mape:5.1f}%  MedAPE={p50:5.1f}%  P90={p90:5.1f}%  Max={apes_s[-1]:5.1f}%")
    for err, tag, p, a in worst:
        print(f"    worst {err:5.1f}%: {tag:<42s} pred={p:>8.1f}  actual={a:>8.1f}")


def backtest_all(params, datasets):
    model = ContigF1CostModel(params)
    _, _, _, sb, sc, sd = datasets

    # 1. Suite B (直线多条组合, g=1 & g=56)
    pb_simd, pb_simt = [], []
    for r in sb:
        nl, ns = r.get("NL", 0), r.get("NS", 0)
        same_p = (r.get("alias") == "same_ptr") or ("_same" in r["variant"])
        dep = bool(r.get("dep", 1))
        w = int(r["num_warps"]) if r["mode"] == "simt" else 4
        t1 = model.straight_line_g1(r["mode"], nl, ns, r["bytes"], W=w, residency="cold",
                                    same_ptr_store=same_p, dep_store=dep)
        pred, _ = model.apply_grid_roofline(t1, r["mode"], r["grid"], nl * r["bytes"], ns * r["bytes"],
                                            is_loop=False, residency="cold")
        (pb_simd if r["mode"] == "simd" else pb_simt).append((r["tag"], pred, r["ppmax_ns"]))
    eval_errors("Suite B: SIMD 直线多条 (g=1 & g=56)", pb_simd)
    eval_errors("Suite B: SIMT 直线多条 (W=4/16/64)", pb_simt)

    # 2. Suite C (循环稳态斜率 b 与 k=16 总窗口，注意探针模式 production_autoblockify=False)
    sc_pts = {}
    for r in sc:
        w = int(r["num_warps"]) if r["mode"] == "simt" else 4
        sc_pts.setdefault((r["residency"], r["mode"], w, r["bytes"], r["variant"]), {})[r["k"]] = r["ppmax_ns"]
    pc_simd_b, pc_simt_b, pc_k16 = [], [], []
    for (res, mode, w, nb, var), pts in sorted(sc_pts.items()):
        fit = fit_line([(k, y) for k, y in pts.items() if k >= 4])
        if not fit:
            continue
        actual_b = fit[1]
        nl, ns, same_p, s2d, vcore = 1, 0, False, False, var
        if var == "multi_ld2":
            nl, vcore = 2, "carry"
        elif var == "multi_ld4":
            nl, vcore = 4, "carry"
        elif var == "l1s2_diff":
            ns, vcore = 2, "store_dep"
        elif var == "l1s2_same":
            ns, same_p, vcore = 2, True, "store_dep"
        elif var == "loop_2d_c2":
            s2d, vcore = True, "carry"
        a_p, b_p = model.loop_ab_g1(mode, vcore, nb, W=w, residency=res, nl=nl, ns=ns,
                                    same_ptr_store=same_p, stride_2d=s2d, production_autoblockify=False)
        tag = f"{res}/{mode}/W{w}/b{nb}/{var}"
        (pc_simd_b if mode == "simd" else pc_simt_b).append((tag, b_p, actual_b))
        if 16 in pts:
            pc_k16.append((tag, a_p + b_p * 16, pts[16]))
    eval_errors("Suite C: SIMD 循环稳态斜率 b (Cold+Hot)", pc_simd_b)
    eval_errors("Suite C: SIMT 循环稳态斜率 b (Cold+Hot, W=2..64)", pc_simt_b)
    eval_errors("Suite C: 全量循环 k=16 总窗口", pc_k16)

    # 3. Suite D (多核并发屋顶线 g=1..112，稳态斜率 b_steady 与 T(k_hi))
    sd_pts = {}
    for r in sd:
        w = int(r["num_warps"]) if r["mode"] == "simt" else 4
        sd_pts.setdefault((r["mode"], w, r["bytes"], r["variant"], r["grid"]), {})[r["k"]] = r["ppmax_ns"]
    pd_simd, pd_simt = [], []
    for (mode, w, nb, var, g), pts in sorted(sd_pts.items()):
        k_hi = max(k for k in pts if k > 1) if any(k > 1 for k in pts) else None
        if not k_hi:
            continue
        win_p, _ = model.predict_loop_window(mode, var, nb, k_hi, grid=g, W=w, residency="cold",
                                             production_autoblockify=False)
        tag = f"{mode}/W{w}/g{g}/b{nb}/{var}/k{k_hi}"
        (pd_simd if mode == "simd" else pd_simt).append((tag, win_p, pts[k_hi]))
    eval_errors("Suite D: SIMD 多核并发 (g=1..112, k=8/16)", pd_simd)
    eval_errors("Suite D: SIMT 多核并发 (g=1..112, W=16/64)", pd_simt)


def backtest_sb(params, sb_dir):
    """在 SB01 (单条 F=1..16) 与 SB02 (循环 F=1..4) 全量实测上验证 R=W*F 映射层误差。"""
    model = ContigF1CostModel(params)
    sb1_files = sorted(glob.glob(str(Path(sb_dir) / "*sb01*.jsonl")))
    sb2_files = sorted(glob.glob(str(Path(sb_dir) / "*sb02*.jsonl")))

    if sb1_files:
        _, sb1 = load_suite(sb_dir, "cal_sb01_single")
        p_ld_cold, p_ld_hot, p_st_comp, p_st_sus = [], [], [], []
        # 提取 st_sus 的 K=4 vs K=16 斜率
        sus_pts = {}
        for r in sb1:
            W, F, R = int(r["W"]), int(r["F"]), int(r["R"])
            b_core = int(r["bytes"])
            b_prog = b_core // F
            g_log = int(r["grid"])
            kname = r["variant"]
            tag = f"R{R}_I{r['I']}/W{W}F{F}/{kname}"
            if kname == "st_sus":
                sus_pts.setdefault((R, r["I"], W, F, b_prog, g_log), {})[int(r["K"])] = r["ppmax_ns"]
                continue
            if kname == "ld_cold_none":
                pred, _ = model.predict_straight_line_sb("simt", 1, 0, b_prog, g_log, W=W, F=F, residency="cold", mask="none")
                p_ld_cold.append((tag, pred, r["ppmax_ns"]))
            elif kname == "ld_cold_dyn":
                pred, _ = model.predict_straight_line_sb("simt", 1, 0, b_prog, g_log, W=W, F=F, residency="cold", mask="dyn")
                p_ld_cold.append((tag, pred, r["ppmax_ns"]))
            elif kname == "ld_hot_none":
                pred, _ = model.predict_straight_line_sb("simt", 1, 0, b_prog, g_log, W=W, F=F, residency="hot", mask="none")
                p_ld_hot.append((tag, pred, r["ppmax_ns"]))
            elif kname == "st_comp_cold" and W >= 2:
                pred, _ = model.predict_straight_line_sb("simt", 0, 1, b_prog, g_log, W=W, F=F, residency="cold", mask="none")
                p_st_comp.append((tag, pred, r["ppmax_ns"]))
        for (R, I, W, F, b_prog, g_log), pts in sorted(sus_pts.items()):
            ks = sorted(pts.keys())
            if len(ks) >= 2:
                actual_sus = (pts[ks[-1]] - pts[ks[0]]) / (ks[-1] - ks[0])
                pred_sus = model.simt_single("store_sus", R, I, residency="cold", mask="none")
                p_st_sus.append((f"R{R}_I{I}/W{W}F{F}/st_sus", pred_sus, actual_sus))
        eval_errors("SB01: F=1..16 单条 Cold Load (none+dyn)", p_ld_cold)
        eval_errors("SB01: F=1..16 单条 Hot Load", p_ld_hot)
        eval_errors("SB01: F=1..16 单条 Store Comp (W>=2)", p_st_comp)
        eval_errors("SB01: F=1..16 单条 Store Sus", p_st_sus)

    if sb2_files:
        _, sb2 = load_suite(sb_dir, "cal_sb02_loop")
        grp = {}
        for r in sb2:
            key = (r["residency"], r["group"], int(r["R"]), int(r["I"]), int(r["W"]), int(r["F"]),
                   int(r["bytes"]), int(r["grid"]), r["variant"])
            grp.setdefault(key, {})[int(r["k"])] = r["ppmax_ns"]
        p_b_all, p_k16_all = [], []
        for (res, gname, R, I, W, F, b_core, g_log, var), pts in sorted(grp.items()):
            fit = fit_line([(k, y) for k, y in pts.items() if k >= 4])
            if not fit:
                continue
            b_prog = b_core // F
            # 模型预测 k=4 与 k=16 差分斜率（同口径）
            w4, _ = model.predict_loop_sb("simt", var, b_prog, 4, grid_logical=g_log, W=W, F=F,
                                          residency=res, production_autoblockify=False)
            w16, _ = model.predict_loop_sb("simt", var, b_prog, 16, grid_logical=g_log, W=W, F=F,
                                           residency=res, production_autoblockify=False)
            pred_b = (w16 - w4) / 12.0
            tag = f"{res}/{gname}/R{R}I{I}/W{W}F{F}/{var}"
            p_b_all.append((tag, pred_b, fit[1]))
            if 16 in pts:
                p_k16_all.append((tag, w16, pts[16]))
        eval_errors("SB02: F=1..4 循环稳态斜率 b (Cold+Hot, 1w+2w)", p_b_all)
        eval_errors("SB02: F=1..4 循环 k=16 总窗口 (Cold+Hot, 1w+2w)", p_k16_all)


def _solve_wls(X, y, w):
    """纯 Python 加权最小二乘 (X^T W X) c = X^T W y，无需 numpy。"""
    p = len(X[0])
    A = [[0.0] * (p + 1) for _ in range(p)]
    for row, yi, wi in zip(X, y, w):
        for i in range(p):
            riw = row[i] * wi
            A[i][p] += riw * yi
            for j in range(i, p):
                A[i][j] += riw * row[j]
    for i in range(p):
        for j in range(i):
            A[i][j] = A[j][i]
        A[i][i] += 1e-12
    # 高斯消元（主元选择）
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        d = A[col][col]
        for j in range(col, p + 1):
            A[col][j] /= d
        for r in range(p):
            if r != col:
                f = A[r][col]
                for j in range(col, p + 1):
                    A[r][j] -= f * A[col][j]
    return [A[i][p] for i in range(p)]


def _fit_line_weighted(xs, ys):
    """按相对误差 1/y^2 加权拟合 y = b0 + x / bw。"""
    X = [[1.0, float(x)] for x in xs]
    w = [1.0 / max(1.0, float(yi)) ** 2 for yi in ys]
    b0, slope = _solve_wls(X, [float(yi) for yi in ys], w)
    bw = 1.0 / max(1e-6, slope)
    return round(b0, 2), round(bw, 1)


def _fit_store_sus_coord(pts, init_p, eval_fn):
    """对 store_sus 屋顶线参数做坐标下降，最小化 MAPE。"""
    best = list(init_p)

    def loss(p):
        return sum(abs(eval_fn(p, w, iv) - y) / max(1.0, y) for w, iv, y in pts) / len(pts)

    best_l = loss(best)
    steps = [max(0.2, abs(v) * 0.15) for v in best]
    for _ in range(12):
        for k in range(len(best)):
            for sgn in (1.0, -1.0):
                cand = list(best)
                cand[k] += sgn * steps[k]
                if cand[k] <= 0.05:
                    continue
                l = loss(cand)
                if l < best_l:
                    best, best_l = cand, l
        steps = [s * 0.65 for s in steps]
    return [round(v, 3) for v in best]


def compress_to_w_factored(table_params):
    """将 V5 查表参数 (654 项) 压缩为 V6 W-因子连续解析参数 (149 项, w_factored_v1)。"""
    simd_t = table_params["simd"]
    simt_t = table_params["simt"]
    ws = simt_t["W_grid"]
    is_list = simt_t["I_grid"]

    # 1. SIMD single_param (bytes<=512 常数 + bytes>=1024 线性)
    simd_single_param = {"load": {}, "store": {}}
    for op in ("load", "store"):
        for res in ("cold", "hot"):
            xs = simd_t["single"][op][res]["bytes"]
            ys = simd_t["single"][op][res]["ns"]
            sm = [y for x, y in zip(xs, ys) if x <= 512]
            lg = [(x, y) for x, y in zip(xs, ys) if x >= 1024]
            t0, bw = _fit_line_weighted([x for x, _ in lg], [y for _, y in lg])
            simd_single_param[op][res] = {
                "t_small_ns": round(statistics.median(sm), 2),
                "t0_ns": t0,
                "bw_gbs": bw,
            }

    mf_b0, mf_bw = _fit_line_weighted(simd_t["mask_fill_overhead"]["block_bytes"],
                                      simd_t["mask_fill_overhead"]["delta_ns"])
    st_only_param = {}
    for res in ("cold", "hot"):
        sc = simd_t["loop"]["store_only_curve"][res]
        b0, bw = _fit_line_weighted(sc["bytes"], sc["b_ns"])
        st_only_param[res] = {"b0_ns": b0, "bw_gbs": bw}
    red_xs = simd_t["loop"]["red_overhead"]["cold"]["bytes"] + simd_t["loop"]["red_overhead"]["hot"]["bytes"]
    red_ys = simd_t["loop"]["red_overhead"]["cold"]["delta_ns"] + simd_t["loop"]["red_overhead"]["hot"]["delta_ns"]
    ro_b0, ro_bw = _fit_line_weighted(red_xs, red_ys)

    simd_loop_c = {
        "ub_double_buffer_cutoff_bytes": simd_t["loop"]["ub_double_buffer_cutoff_bytes"],
        "carry_linear": simd_t["loop"]["carry_linear"],
        "prod_64k_carry_b_ns": simd_t["loop"]["prod_64k_carry_b_ns"],
        "prod_64k_store_dep_b_ns": simd_t["loop"]["prod_64k_store_dep_b_ns"],
        "store_only_param": st_only_param,
        "store_only_a_ns": round(0.5 * (simd_t["loop"]["store_only_a_ns"]["cold"] + simd_t["loop"]["store_only_a_ns"]["hot"]), 1),
        "store_dep_64k_add_weight": simd_t["loop"]["store_dep_64k_add_weight"],
        "red_overhead_param": {"b0_ns": ro_b0, "bw_gbs": ro_bw},
        "red_a_ns": simd_t["loop"]["red_a_ns"],
    }

    # 2. SIMT single_param: load (none 6-param + dyn_delta 4-param)
    ld_param = {}
    for res in ("cold", "hot"):
        tbl_n = simt_t["single"]["load"][res]["none"]
        tbl_d = simt_t["single"]["load"][res]["dyn"]
        Xn, yn, wn = [], [], []
        for w in ws:
            for iv in is_list:
                y = tbl_n[str(w)][str(iv)]
                spill_n = max(0.0, 10.0 + iv - 1024.0 / w) * w * 0.1
                Xn.append([1.0, math.log2(w), math.log2(iv), w * min(iv, 2.0), w * max(0.0, iv - 2.0), spill_n])
                yn.append(y)
                wn.append(1.0 / max(50.0, y) ** 2)
        cn = _solve_wls(Xn, yn, wn)
        ld_param[f"none_{res}"] = [round(v, 4) for v in cn]

        Xd, yd, wd = [], [], []
        for w in ws:
            for iv in is_list:
                y_d = tbl_d[str(w)][str(iv)]
                spill_n = max(0.0, 10.0 + iv - 1024.0 / w) * w * 0.1
                pred_n = max(50.0, cn[0] + cn[1] * math.log2(w) + cn[2] * math.log2(iv)
                             + cn[3] * w * min(iv, 2.0) + cn[4] * w * max(0.0, iv - 2.0) + cn[5] * spill_n)
                spill_d = max(0.0, 16.0 + iv - 1024.0 / w) * w * 0.1
                low_w_i8 = max(0.0, iv - 4.0) * (1.0 if w <= 8 else 0.0)
                Xd.append([low_w_i8, 1.0 if (w >= 32 and iv >= 2) else 0.0, spill_d, (spill_d * spill_d) * 0.01])
                yd.append(max(0.0, y_d - pred_n))
                wd.append(1.0 / max(100.0, y_d) ** 2)
        cd = _solve_wls(Xd, yd, wd)
        ld_param[f"dyn_delta_{res}"] = [round(v, 4) for v in cd]

    # 3. SIMT single_param: store_sus (W*I 屋顶线公式)
    def _eval_sus_n(p, w, iv):
        rate = p[1] if iv <= 2 else (p[1] + (p[2] - p[1]) * min(1.0, (iv - 2.0) / 2.0))
        return (p[0] ** 3 + (rate * w * iv) ** 3) ** (1.0 / 3.0)

    def _eval_sus_d(p, w, iv):
        base = p[0] + p[1] * max(0.0, iv - 1.0)
        if iv <= 1:
            rate = p[2]
        elif iv <= 2:
            rate = p[2] + (p[3] - p[2]) * (iv - 1.0)
        elif iv <= 4:
            rate = p[3] + (p[4] - p[3]) * ((iv - 2.0) / 2.0)
        else:
            rate = p[4]
        return (base ** 3 + (rate * w * iv) ** 3) ** (1.0 / 3.0)

    pts_sn = [(w, iv, simt_t["single"]["store_sus"][res]["none"][str(w)][str(iv)])
              for res in ("cold", "hot") for w in ws for iv in is_list]
    sus_none = _fit_store_sus_coord(pts_sn, [27.18, 1.776, 3.689], _eval_sus_n)
    sus_dyn = {}
    for res, init_p in (("cold", [28.617, 5.289, 1.952, 3.177, 7.008]),
                        ("hot", [28.818, 5.129, 1.787, 2.434, 4.995])):
        pts_sd = [(w, iv, simt_t["single"]["store_sus"][res]["dyn"][str(w)][str(iv)])
                  for w in ws for iv in is_list]
        sus_dyn[res] = _fit_store_sus_coord(pts_sd, init_p, _eval_sus_d)

    # 4. SIMT single_param: store_comp (直接 W, I 基函数)
    sc_param = {}
    for res in ("cold", "hot"):
        for mk in ("none", "dyn"):
            tbl = simt_t["single"]["store_comp"][res][mk]
            X, y, wts = [], [], []
            for w in ws:
                for iv in is_list:
                    val = tbl[str(w)][str(iv)]
                    row = [1.0, math.log2(w), math.log2(iv), w * min(iv, 2.0), w * max(0.0, iv - 2.0)]
                    row.append(1.0 if (iv >= 2 if mk == "dyn" else iv >= 4) else 0.0)
                    X.append(row)
                    y.append(val)
                    wts.append(1.0 / max(120.0, val) ** 2)
            sc_param[f"{mk}_{res}"] = [round(v, 4) for v in _solve_wls(X, y, wts)]

    # 5. SIMT loop eta_carry_param (线性 log2 W, log2 I + 14+I-1024/W 寄存器压力反弹) & red_delta_param
    eta_param = {}
    measured_pairs = [(2, 2), (2, 8), (4, 2), (4, 8), (8, 4), (16, 2), (16, 8), (32, 4), (64, 2), (64, 4)]
    for res in ("cold", "hot"):
        tbl = simt_t["loop"]["eta_carry"][res]
        X = [[1.0, math.log2(w), math.log2(iv), max(0.0, 14.0 + iv - 1024.0 / w)] for w, iv in measured_pairs]
        y = [tbl[str(w)][str(iv)] for w, iv in measured_pairs]
        eta_param[res] = [round(v, 4) for v in _solve_wls(X, y, [1.0] * len(y))]

    simt_loop_c = {
        "eta_carry_param": eta_param,
        "red_delta_param": {"floor_ns": 142.0, "slope_w_ns": 11.7},
        "a_carry_scale": simt_t["loop"]["a_carry_scale"],
        "red_a_ns": simt_t["loop"]["red_a_ns"],
        "dyn_mask_b_boost": simt_t["loop"]["dyn_mask_b_boost"],
        "loop_2d_mult_by_W": simt_t["loop"]["loop_2d_mult_by_W"],
        "multi_ld2_mult_lowW": simt_t["loop"]["multi_ld2_mult_lowW"],
        "multi_ld4_mult_lowW": simt_t["loop"]["multi_ld4_mult_lowW"],
        "multi_ld2_mult_midW": simt_t["loop"]["multi_ld2_mult_midW"],
        "multi_ld4_mult_midW": simt_t["loop"]["multi_ld4_mult_midW"],
        "multi_ld_slope_w64": simt_t["loop"]["multi_ld_slope_w64"],
        "multi_ld4_mult_w64": simt_t["loop"]["multi_ld4_mult_w64"],
    }

    return {
        "version": "contig_unified_v3_wfactored_20261129",
        "hardware": table_params["hardware"],
        "parametric_mode": "w_factored_v1",
        "simd": {
            "single_param": simd_single_param,
            "mask_fill_param": {"b0_ns": mf_b0, "bw_gbs": mf_bw},
            "multi": simd_t["multi"],
            "loop": simd_loop_c,
        },
        "simt": {
            "single_param": {
                "load": ld_param,
                "store_sus": {"none": sus_none, "dyn_cold": sus_dyn["cold"], "dyn_hot": sus_dyn["hot"]},
                "store_comp": sc_param,
            },
            "dtype_param": {"fp16_load": 0.92, "f16_store_b0": 0.92, "f16_store_slope_w": 0.0125},
            "stride2d_param": {"load_i2": 1.40, "load_b0": 1.85, "load_slope_log2w": -0.10, "store_mult": 1.15},
            "multi": simt_t["multi"],
            "loop": simt_loop_c,
        },
        "roofline": table_params["roofline"],
        "sb": table_params["sb"],
    }


def main():
    ap = argparse.ArgumentParser(description="F>=1 连续访存统一模型拟合与回测")
    ap.add_argument("--data-dir", required=True, help="包含 cal_f1_*.jsonl 的目录")
    ap.add_argument("--sb-dir", default="", help="可选：包含 cal_sb01/cal_sb02*.jsonl 的目录")
    ap.add_argument("--out-json", default="fitted_f1_model.json", help="输出拟合参数 JSON 路径")
    ap.add_argument("--legacy-table", action="store_true", help="输出 V5 查表版 (654 参) 而非默认 V6 W-因子参数版 (149 参)")
    args = ap.parse_args()

    table_params, datasets = fit_from_jsonl(args.data_dir)
    params = table_params if args.legacy_table else compress_to_w_factored(table_params)
    Path(args.out_json).write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved fitted model ({'legacy-table' if args.legacy_table else 'w_factored_v1'}) to {args.out_json}")
    print("\n== 拟合核心标量参数摘要 ==")
    print("  SIMD multi:", params["simd"]["multi"])
    print("  SIMD loop carry_linear:", params["simd"]["loop"]["carry_linear"],
          "cutoff:", params["simd"]["loop"]["ub_double_buffer_cutoff_bytes"])
    print("  Roofline:", json.dumps(params["roofline"]))
    backtest_all(params, datasets)
    if args.sb_dir:
        backtest_sb(params, args.sb_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
