# -*- coding: utf-8 -*-
"""TTIR structural classifier for Q4 SIMT 01/05 analysis (Rules 2 -> 3 -> 4).

Strict rules:
- Tail axis = last dimension (`shape[-1]`), NOT reduction axis.
- `tail_bytes = shape[-1] * dtype_bytes`.
- `extent == 1` (`shape[-1] <= 1`) is scalar-folded and ignored.
- Priority / short-circuit: Rule 2 -> Rule 3 -> Rule 4 -> none.
  - Rule 2 (-> "05"): tt.reduce (combine in {and,or,xor,prod,max,min,sum}) or
    tt.scan (combine in {and,or,xor,prod,max,min,sum}) with operand tail_bytes < 256.
  - Rule 3 (-> "05"): tt.reduce ONLY (not tt.scan) with combine in {and,or,prod}
    and operand tail_bytes > 256. (Exact 256B matches neither 2 nor 3.)
  - Rule 4 (-> "01"): vec compute op (elementwise/math; excluding load/store,
    reduce/scan, mask/i1, pointer/address/index ops, tl.dot, broadcast/splat/arange,
    casts/structural ops) with tail_bytes < 256 and extent > 1.
"""

import fcntl
import json
import os
import re
from collections import defaultdict

BYTES = {
    "f16": 2, "bf16": 2, "i16": 2, "si16": 2, "ui16": 2,
    "f32": 4, "i32": 4, "si32": 4, "ui32": 4,
    "f64": 8, "i64": 8, "si64": 8, "ui64": 8,
    "i8": 1, "si8": 1, "ui8": 1,
    "f8": 1, "f8e4m3": 1, "f8e4m3fn": 1, "f8e4m3fnuz": 1,
    "f8e5m2": 1, "f8e5m2fnuz": 1, "f8e4m3b11fnuz": 1,
    "i1": 1,
}

NUM_RE = re.compile(r"^\d+$")
SSA_RE = re.compile(r"%[A-Za-z0-9_$.]+")

RULE2_COMBINES = {"and", "or", "xor", "prod", "max", "min", "sum"}
RULE3_COMBINES = {"and", "or", "prod"}

COMBINE_OP_MAP = {
    "arith.andi": "and",
    "arith.ori": "or",
    "arith.xori": "xor",
    "arith.mulf": "prod",
    "arith.muli": "prod",
    "arith.maximumf": "max",
    "arith.maxnumf": "max",
    "arith.maxsi": "max",
    "arith.maxui": "max",
    "arith.minimumf": "min",
    "arith.minnumf": "min",
    "arith.minsi": "min",
    "arith.minui": "min",
    "arith.addf": "sum",
    "arith.addi": "sum",
}

FP_VEC_OPS = {
    "arith.addf", "arith.subf", "arith.mulf", "arith.divf", "arith.remf", "arith.negf",
    "arith.maxnumf", "arith.minnumf", "arith.maximumf", "arith.minimumf",
    "math.exp", "math.exp2", "math.expm1",
    "math.log", "math.log2", "math.log10", "math.log1p",
    "math.sqrt", "math.rsqrt", "math.absf", "math.tanh",
    "math.sin", "math.cos", "math.tan", "math.erf",
    "math.floor", "math.ceil", "math.round", "math.roundeven",
    "math.fma", "math.powf", "math.copysign",
    "tt.clampf", "tt.precise_divf", "tt.precise_sqrt", "tt.extern_elementwise",
}

INT_VEC_OPS = {
    "arith.addi", "arith.subi", "arith.muli",
    "arith.divsi", "arith.divui", "arith.ceildivsi", "arith.ceildivui",
    "arith.floordivsi", "arith.remsi", "arith.remui",
    "arith.maxsi", "arith.maxui", "arith.minsi", "arith.minui",
    "arith.andi", "arith.ori", "arith.xori",
    "arith.shli", "arith.shrsi", "arith.shrui",
    "math.absi",
}

FP_DTYPES = {
    "f16", "bf16", "f32", "f64",
    "f8", "f8e4m3", "f8e4m3fn", "f8e4m3fnuz",
    "f8e5m2", "f8e5m2fnuz", "f8e4m3b11fnuz",
}


def tensor_spans(s):
    out = []
    i = 0
    while True:
        j = s.find("tensor<", i)
        if j < 0:
            break
        k = j + len("tensor<")
        depth = 1
        while k < len(s) and depth > 0:
            if s[k] == "<":
                depth += 1
            elif s[k] == ">":
                depth -= 1
            k += 1
        if depth == 0:
            out.append(s[j:k])
        i = j + len("tensor<")
    return out


def split_top_x(body):
    parts, cur, depth = [], "", 0
    for ch in body:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        if ch == "x" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts


def parse_tensor_type(type_str):
    spans = tensor_spans(type_str)
    if not spans:
        return None, None
    body = spans[0][len("tensor<"):-1]
    parts = split_top_x(body)
    shape = []
    i = 0
    while i < len(parts):
        p = parts[i].strip()
        if NUM_RE.match(p):
            shape.append(int(p))
            i += 1
        elif p == "?":
            shape.append(None)
            i += 1
        else:
            etype = "x".join(parts[i:]).strip()
            if "," in etype:
                etype = etype.split(",", 1)[0].strip()
            return shape, etype
    return shape, None


def dtype_bytes(etype):
    if not etype:
        return None
    et = etype.strip()
    if et.startswith("!tt.ptr<"):
        return None
    return BYTES.get(et.lower())


def is_fp_dtype(etype):
    return bool(etype) and etype.strip().lower() in FP_DTYPES


def _strip_loc(line):
    idx = line.find(" loc(")
    return line[:idx] if idx >= 0 else line


def _parse_def_lhs(line):
    m = re.match(r"\s*((?:%[A-Za-z0-9_$.]+(?::\d+)?(?:\s*,\s*%[A-Za-z0-9_$.]+(?::\d+)?)*))\s*=\s*(.*)", line)
    if not m:
        return [], ""
    lhs = [tok.strip().split(":")[0] for tok in m.group(1).split(",")]
    return lhs, m.group(2)


def _extract_op_and_operands(rhs):
    rhs_clean = _strip_loc(rhs).strip()
    if rhs_clean.startswith('"'):
        m = re.match(r'"([^"]+)"\s*\(([^)]*)\)', rhs_clean)
        if m:
            return m.group(1), SSA_RE.findall(m.group(2))
        m2 = re.match(r'"([^"]+)"', rhs_clean)
        return (m2.group(1) if m2 else ""), []
    m = re.match(r"([A-Za-z0-9_.]+)\s*(.*)", rhs_clean)
    if not m:
        return "", []
    opname = m.group(1)
    rest = m.group(2)
    head = re.split(r"\s+:\s+|\s+<\s*\{|\s+\{", rest, maxsplit=1)[0]
    return opname, SSA_RE.findall(head)


def _parse_reduce_scan_blocks(lines):
    """Return list of reduce/scan records and set of line indices inside their regions."""
    records = []
    region_lines = set()
    n = len(lines)
    i = 0
    while i < n:
        s = lines[i].strip()
        if '"tt.reduce"' in s or '"tt.scan"' in s:
            op = "tt.reduce" if '"tt.reduce"' in s else "tt.scan"
            axm = re.search(r"axis\s*=\s*(-?\d+)", s)
            axis = int(axm.group(1)) if axm else None

            depth = s.count("{") - s.count("}")
            j = i
            while j + 1 < n and depth > 0:
                j += 1
                ln = lines[j]
                depth += ln.count("{") - ln.count("}")
            for k in range(i, j + 1):
                region_lines.add(k)

            closing = _strip_loc(lines[j])
            op_types = []
            cm = re.search(r"\}\)\s*:\s*\(([^)]*)\)\s*->", closing)
            if cm:
                op_types = tensor_spans(cm.group(1))

            ret_tag = "tt.reduce.return" if op == "tt.reduce" else "tt.scan.return"
            inner_defs = {}
            ret_vals = []
            for k in range(i + 1, j):
                ln = _strip_loc(lines[k]).strip()
                lhs_k, rhs_k = _parse_def_lhs(ln)
                if lhs_k:
                    op_k, _ = _extract_op_and_operands(rhs_k)
                    for v in lhs_k:
                        inner_defs[v] = op_k
                if ret_tag in ln:
                    after = ln.split(ret_tag, 1)[1]
                    before_colon = after.split(" : ", 1)[0]
                    ret_vals.extend(SSA_RE.findall(before_colon))

            combine_kinds = [COMBINE_OP_MAP.get(inner_defs.get(rv, ""), "other") for rv in ret_vals]
            combine = combine_kinds[0] if (combine_kinds and len(set(combine_kinds)) == 1) else "other"

            for ot in op_types:
                shape, etype = parse_tensor_type(ot)
                if not shape or not etype:
                    continue
                b = dtype_bytes(etype)
                if b is None or shape[-1] is None:
                    continue
                tail_ext = shape[-1]
                tail_b = tail_ext * b
                records.append({
                    "op": op,
                    "axis": axis,
                    "operand_type": ot,
                    "operand_shape": shape,
                    "dtype": etype,
                    "tail_extent": tail_ext,
                    "tail_bytes": tail_b,
                    "combine": combine,
                    "line": i + 1,
                })
            i = j + 1
        else:
            i += 1
    return records, region_lines


def _analyze_scoped_ssa(lines, region_lines):
    """Lexically-scoped SSA analysis (handles MLIR %name reuse across sibling scf.for/scf.if regions).

    Returns:
      ops_info: list of dicts per tensor-defining op outside reduce/scan regions
      tmap_uid: dict[uid -> tensor_type_str]
      reaches_data: set of uids that transitively reach a genuine data sink
    """
    scopes = [{}]  # stack of dict[raw_ssa -> uid]
    tmap_uid = {}
    uses = defaultdict(list)  # uid -> list of (opname, res_uids, arg_i)
    data_sinks = set()
    ops_info = []
    block_stack = []  # (opname, res_uids, brace_depth)

    def resolve(name):
        for sc in reversed(scopes):
            if name in sc:
                return sc[name]
        return name

    def bind(name, idx):
        uid = f"{name}@{idx+1}"
        scopes[-1][name] = uid
        return uid

    def count_braces_outside_attrs(s):
        # Strip MLIR attribute dicts `<{...}>` and `{tt.divisibility = ...}` on tt.func / ops
        # Only region-opening `{` (at end of line or `else {` or `({`) and region-closing `}` matter!
        s_clean = re.sub(r"<\{[^}]*\}>", "", s)
        s_clean = re.sub(r"attributes\s*\{[^}]*\}", "", s_clean)
        s_clean = re.sub(r"\{[A-Za-z0-9_.\s=,:\"<>-]+\}", "", s_clean)
        return s_clean.count("{"), s_clean.count("}")

    for idx, raw in enumerate(lines):
        clean = _strip_loc(raw).strip()
        if not clean or clean.startswith("//") or clean.startswith("loc(") or clean.startswith("#loc"):
            continue

        opens, closes = count_braces_outside_attrs(clean)

        # Pop scopes if line starts with `}` (e.g. `} else {` or `}`)
        if clean.startswith("}"):
            for _ in range(closes):
                if len(scopes) > 1:
                    scopes.pop()
                if block_stack:
                    op_s, lhs_s, bd = block_stack[-1]
                    bd -= 1
                    if bd <= 0:
                        block_stack.pop()
                    else:
                        block_stack[-1] = (op_s, lhs_s, bd)
            # If `} else {`, open new scope for else branch
            if opens > 0:
                for _ in range(opens):
                    scopes.append({})
                if block_stack:
                    op_s, lhs_s, bd = block_stack[-1]
                    block_stack[-1] = (op_s, lhs_s, bd + opens)
            continue

        if idx in region_lines:
            # Header line of tt.reduce / tt.scan: mark operands as data sinks, bind results in outer scope
            if '"tt.reduce"' in clean or '"tt.scan"' in clean:
                lhs, rhs = _parse_def_lhs(clean)
                op = "tt.reduce" if '"tt.reduce"' in clean else "tt.scan"
                am = re.search(re.escape(op) + r'"\(([^)]*)\)', clean)
                if am:
                    for v in SSA_RE.findall(am.group(1)):
                        data_sinks.add(resolve(v))
                if lhs:
                    for v in lhs:
                        bind(v, idx)
            continue

        # Function header args: bind in outer scope
        if clean.startswith("tt.func "):
            if opens > 0:
                scopes.append({})
            for am in re.finditer(r"(%[A-Za-z0-9_$.]+)\s*:\s*(tensor<)", clean):
                uid = bind(am.group(1), idx)
                spans = tensor_spans(clean[am.start(2):])
                if spans:
                    tmap_uid[uid] = spans[0]
            continue

        lhs, rhs = _parse_def_lhs(clean)
        if lhs:
            opname, raw_ops = _extract_op_and_operands(rhs)
            if opname == "scf.for":
                # Bind loop results in enclosing scope
                res_uids = [bind(v, idx) for v in lhs]
                # Parse iter_args init expressions BEFORE pushing inner scope
                iter_pairs = []
                if "iter_args(" in clean:
                    for im in re.finditer(r"(%[A-Za-z0-9_$.]+)\s*=\s*(%[A-Za-z0-9_$.]+)", clean):
                        iter_pairs.append((im.group(1), resolve(im.group(2))))
                if opens > 0:
                    scopes.append({})
                    block_stack.append((opname, res_uids, opens))
                # Bind induction var and iter_args in inner scope
                ivm = re.search(r"scf\.for\s+(%[A-Za-z0-9_$.]+)", clean)
                if ivm:
                    bind(ivm.group(1), idx)
                for ia_raw, init_uid in iter_pairs:
                    ia_uid = bind(ia_raw, idx)
                    uses[init_uid].append(("scf.iter_init", [ia_uid], 0))
                continue
            elif opname == "scf.if":
                res_uids = [bind(v, idx) for v in lhs]
                if opens > 0:
                    scopes.append({})
                    block_stack.append((opname, res_uids, opens))
                continue

            # Normal defining op: resolve operands FIRST, then bind results
            op_uids = [resolve(v) for v in raw_ops]
            res_uids = [bind(v, idx) for v in lhs]

            spans = tensor_spans(rhs)
            if spans:
                if len(res_uids) == 1:
                    sp = spans[-1]
                    if opname == "tt.load" and "!tt.ptr<" in sp:
                        sp = re.sub(r"!tt\.ptr<([^>]+)>", r"\1", sp)
                    tmap_uid[res_uids[0]] = sp
                else:
                    if len(spans) >= len(res_uids):
                        for u, sp in zip(res_uids, spans[-len(res_uids):]):
                            tmap_uid[u] = sp
                    else:
                        for u in res_uids:
                            tmap_uid[u] = spans[-1]

            for arg_i, u in enumerate(op_uids):
                uses[u].append((opname, res_uids, arg_i))

            if opname in FP_VEC_OPS or opname in ("tt.dot", "tt.dot_scaled", "arith.sitofp", "arith.uitofp"):
                for u in op_uids:
                    data_sinks.add(u)
            elif opname == "tt.bitcast":
                if spans:
                    _, et = parse_tensor_type(spans[-1])
                    if is_fp_dtype(et):
                        for u in op_uids:
                            data_sinks.add(u)
            elif opname == "tt.atomic_rmw":
                if len(op_uids) >= 2:
                    data_sinks.add(op_uids[1])
            elif opname == "tt.atomic_cas":
                if len(op_uids) >= 3:
                    data_sinks.add(op_uids[1])
                    data_sinks.add(op_uids[2])
            elif opname == "arith.select":
                if spans:
                    _, et = parse_tensor_type(spans[-1])
                    if is_fp_dtype(et):
                        for u in op_uids[1:]:
                            data_sinks.add(u)

            ops_info.append({
                "line": idx + 1,
                "opname": opname,
                "res_uid": res_uids[0],
                "op_uids": op_uids,
            })
        else:
            opname, raw_ops = _extract_op_and_operands(clean)
            op_uids = [resolve(v) for v in raw_ops]
            if opname == "tt.store":
                if len(op_uids) >= 2:
                    data_sinks.add(op_uids[1])
            elif opname == "scf.yield" and block_stack:
                _, encl_res, _ = block_stack[-1]
                for yu, ru in zip(op_uids, encl_res):
                    uses[yu].append(("scf.yield", [ru], 0))
            if opens > 0:
                scopes.append({})
                block_stack.append((opname, [], opens))

    # Backward BFS from data_sinks over non-pointer/non-mask edges
    rev = defaultdict(set)
    NON_DATA_CONSUMER_OPS = {
        "tt.addptr", "tt.make_tensor_ptr", "tt.advance", "tt.int_to_ptr",
        "arith.cmpi", "arith.cmpf", "tt.load", "tt.store",
    }
    for u, use_list in uses.items():
        for opname, res_uids, arg_i in use_list:
            if opname in NON_DATA_CONSUMER_OPS:
                continue
            if opname == "arith.select" and arg_i == 0:
                continue
            for r in res_uids:
                rev[r].add(u)

    reaches_data = set(data_sinks)
    queue = list(data_sinks)
    while queue:
        cur = queue.pop()
        for prev in rev.get(cur, ()):
            if prev not in reaches_data:
                reaches_data.add(prev)
                queue.append(prev)

    return ops_info, tmap_uid, reaches_data


def _extract_kernel_name(lines):
    for ln in lines[:40]:
        m = re.search(r"tt\.func\s+(?:public\s+)?@([A-Za-z0-9_$.]+)", ln)
        if m:
            return m.group(1)
    return ""


def classify_ttir(ttir_text):
    """Classify a TTIR module strictly following Rules 2 -> 3 -> 4."""
    lines = ttir_text.splitlines()
    kernel = _extract_kernel_name(lines)
    rs_records, region_lines = _parse_reduce_scan_blocks(lines)

    # ---- Rule 2 (-> 05): tt.reduce (7 combines) or tt.scan (7 combines), tail_extent > 1, tail_bytes < 256 ----
    for rec in rs_records:
        if rec["tail_extent"] <= 1:
            continue
        if rec["combine"] in RULE2_COMBINES and rec["tail_bytes"] < 256:
            return {
                "kernel": kernel,
                "rule": 2,
                "class": "05",
                "early_exit_reason": (
                    f"Hit Rule 2: {rec['op']} (combine={rec['combine']}, axis={rec['axis']}, "
                    f"shape={rec['operand_shape']}, dtype={rec['dtype']}, tail_bytes={rec['tail_bytes']} < 256); "
                    f"short-circuited before Rule 3/4"
                ),
                "reduce_scan_op": rec["op"],
                "reduce_axis": rec["axis"],
                "operand_shape": rec["operand_shape"],
                "dtype": rec["dtype"],
                "tail_bytes": rec["tail_bytes"],
                "combine": rec["combine"],
                "vec_op": None,
                "vec_shape": None,
                "vec_dtype": None,
                "vec_tail_bytes": None,
                "line": rec["line"],
                "all_reduce_scans": rs_records,
            }

    # ---- Rule 3 (-> 05): tt.reduce ONLY, combine in {and,or,prod}, tail_extent > 1, tail_bytes > 256 ----
    for rec in rs_records:
        if rec["tail_extent"] <= 1:
            continue
        if rec["op"] == "tt.reduce" and rec["combine"] in RULE3_COMBINES and rec["tail_bytes"] > 256:
            return {
                "kernel": kernel,
                "rule": 3,
                "class": "05",
                "early_exit_reason": (
                    f"Rule 2 not matched; Hit Rule 3: tt.reduce (combine={rec['combine']}, axis={rec['axis']}, "
                    f"shape={rec['operand_shape']}, dtype={rec['dtype']}, tail_bytes={rec['tail_bytes']} > 256); "
                    f"short-circuited before Rule 4"
                ),
                "reduce_scan_op": rec["op"],
                "reduce_axis": rec["axis"],
                "operand_shape": rec["operand_shape"],
                "dtype": rec["dtype"],
                "tail_bytes": rec["tail_bytes"],
                "combine": rec["combine"],
                "vec_op": None,
                "vec_shape": None,
                "vec_dtype": None,
                "vec_tail_bytes": None,
                "line": rec["line"],
                "all_reduce_scans": rs_records,
            }

    # ---- Rule 4 (-> 01): vec compute op (elementwise/math), tail_extent > 1, tail_bytes < 256 ----
    ops_info, tmap_uid, reaches_data = _analyze_scoped_ssa(lines, region_lines)
    min_vec_seen = None

    for info in ops_info:
        opname = info["opname"]
        is_fp_op = opname in FP_VEC_OPS
        is_int_op = opname in INT_VEC_OPS
        is_select = (opname == "arith.select")
        if not (is_fp_op or is_int_op or is_select):
            continue

        res_uid = info["res_uid"]
        rtyp = tmap_uid.get(res_uid, "")
        rshape, retype = parse_tensor_type(rtyp)
        if not rshape or not retype:
            continue
        et_low = retype.strip().lower()
        if et_low == "i1" or et_low.startswith("!tt.ptr"):
            continue

        if is_int_op or (is_select and not is_fp_dtype(retype)):
            if res_uid not in reaches_data:
                continue

        candidates = [(rshape, retype)]
        for ou in info["op_uids"]:
            ot = tmap_uid.get(ou, "")
            if ot:
                osh, oet = parse_tensor_type(ot)
                if osh and oet:
                    oet_l = oet.strip().lower()
                    if oet_l != "i1" and not oet_l.startswith("!tt.ptr"):
                        candidates.append((osh, oet))

        for sh, et in candidates:
            if sh[-1] is None or sh[-1] <= 1:
                continue
            b = dtype_bytes(et)
            if b is None:
                continue
            tb = sh[-1] * b
            if min_vec_seen is None or tb < min_vec_seen[0]:
                min_vec_seen = (tb, opname, sh, et, info["line"])
            if tb < 256:
                return {
                    "kernel": kernel,
                    "rule": 4,
                    "class": "01",
                    "early_exit_reason": (
                        f"Rules 2 & 3 not matched; Hit Rule 4: {opname} "
                        f"(shape={sh}, dtype={et}, tail_bytes={tb} < 256)"
                    ),
                    "reduce_scan_op": None,
                    "reduce_axis": None,
                    "operand_shape": None,
                    "dtype": None,
                    "tail_bytes": None,
                    "combine": None,
                    "vec_op": opname,
                    "vec_shape": sh,
                    "vec_dtype": et,
                    "vec_tail_bytes": tb,
                    "line": info["line"],
                    "all_reduce_scans": rs_records,
                }

    return {
        "kernel": kernel,
        "rule": "none",
        "class": None,
        "early_exit_reason": (
            f"None matched (reduce/scan count={len(rs_records)}, "
            f"min_vec_tail_bytes={min_vec_seen[0] if min_vec_seen else None})"
        ),
        "reduce_scan_op": None,
        "reduce_axis": None,
        "operand_shape": None,
        "dtype": None,
        "tail_bytes": None,
        "combine": None,
        "vec_op": min_vec_seen[1] if min_vec_seen else None,
        "vec_shape": min_vec_seen[2] if min_vec_seen else None,
        "vec_dtype": min_vec_seen[3] if min_vec_seen else None,
        "vec_tail_bytes": min_vec_seen[0] if min_vec_seen else None,
        "line": min_vec_seen[4] if min_vec_seen else None,
        "all_reduce_scans": rs_records,
    }


def classify_and_write(ttir_text, metadata=None, opt=None):
    out_path = os.environ.get("Q4_CLASSIFY_OUT")
    if not out_path:
        return None
    rec = classify_ttir(ttir_text)
    rec["case_id"] = os.environ.get("Q4_CASE_JSON_ID", "")
    rec["nodeid"] = os.environ.get("Q4_CASE_ID", "")
    rec["operator"] = os.environ.get("Q4_CASE_ENTRY", "")
    cfg_raw = os.environ.get("Q4_CURRENT_CONFIG", "")
    try:
        rec["config"] = json.loads(cfg_raw) if cfg_raw else {}
    except Exception:
        rec["config"] = {"raw": cfg_raw}
    if metadata:
        rec["ttir_hash"] = metadata.get("hash", "")
        if not rec["kernel"] and metadata.get("name"):
            rec["kernel"] = metadata.get("name")
    rec["compile_status"] = "ok"

    dump_dir = os.environ.get("Q4_TTIR_DUMP_DIR")
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", rec["case_id"] or rec["nodeid"] or "unknown")[:80]
        safe_k = re.sub(r"[^A-Za-z0-9_.-]+", "_", rec["kernel"] or "kernel")[:60]
        h8 = (rec.get("ttir_hash") or "")[:8]
        tpath = os.path.join(dump_dir, f"{safe_id}__{safe_k}__{h8}.ttir")
        if not os.path.exists(tpath):
            with open(tpath, "w", encoding="utf-8") as tf:
                tf.write(ttir_text)
        rec["ttir_path"] = tpath

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with open(out_path, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(line)
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return rec
