#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Triton kernel 连续访存 pattern 静态普查（AST，启发式）。

对每个被 launch 的 @triton.jit kernel（内联同文件的 jit 设备函数），统计每条
tl.load / tl.store 的 kind：
  contig1d          一维连续 run（arange 系数 1，或仅加标量偏移）
  contig2d_packed   二维块且行距==行宽（编译期可证紧排）
  rowcontig2d       二维块：行内连续，行距是运行时值（是否紧排取决于张量布局）
  strided2d         二维块：行内连续，但行距是字面量且 != 行宽（行间有洞）
  strided           最内维 arange 乘了非 1 系数
  contig_loaded_base 连续 run，但地址表达式依赖另一条 load 的结果（如分页表→基址→连续段）
  indirect          索引本身来自 load 且无连续结构（逐元素 gather/scatter）
  scalar / blockptr / other
以及 mask（none / static / dynamic 启发式）、所在循环上下文、循环携带依赖、dtype、bytes。

用法：python census_triton_ast.py <root_dir> <out_json> [out_md]
注意：纯静态启发式，结论用于"看分布/定优先级"，不作为精确计数。
"""
import ast
import collections
import hashlib
import json
import math
import os
import re
import sys

TL_DTYPES = {"int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "fp16": 2, "bfloat16": 2,
             "float16": 2, "int32": 4, "uint32": 4, "fp32": 4, "float32": 4,
             "int64": 8, "uint64": 8, "fp64": 8, "float64": 8, "bool": 1}
NUM_RE = re.compile(r"^-?\d+$")
NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CONTIG_KINDS = ("contig1d", "contig2d_packed", "rowcontig2d", "contig_loaded_base")
REDUCE_CALLS = ("tl.dot", "tl.sum", "tl.max", "tl.min", "tl.cumsum", "tl.cumprod", "tl.reduce", "tl.cummax",
                "tl.cummin", "tl.argmax", "tl.argmin", "tl.sort", "tl.topk", "tl.histogram", "tl.associative_scan")


def is_jit_decorated(fn):
    for d in fn.decorator_list:
        s = ast.unparse(d)
        if s in ("triton.jit", "jit", "tl.jit") or s.startswith("triton.jit(") or s.startswith("jit("):
            return True
    return False


def call_name(node):
    f = node.func
    if isinstance(f, ast.Attribute):
        try:
            return ast.unparse(f)
        except Exception:  # noqa: BLE001
            return None
    if isinstance(f, ast.Name):
        return f.id
    return None


def lit(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id in ("tl", "torch", "torch_npu") and node.attr:
            return node.attr
    try:
        s = ast.unparse(node)
    except Exception:  # noqa: BLE001
        return None
    return int(s) if NUM_RE.match(s) else None


def names_in(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def has_arange(node):
    return any(isinstance(n, ast.Call) and call_name(n) == "tl.arange" for n in ast.walk(node))


class Scope:
    def __init__(self):
        self.defs = {}      # name -> 表达式字符串
        self.env = {}       # 设备函数内联的形参→实参名
        self.taint = set()  # 值来自 tl.load 的变量名
        self.num_prog = set()


class Analyzer:
    def __init__(self, path, src):
        self.path = path
        try:
            self.tree = ast.parse(src)
        except SyntaxError:
            self.tree = None
        self.src = src
        self.jit = {}
        if self.tree:
            for n in ast.walk(self.tree):
                if isinstance(n, ast.FunctionDef) and is_jit_decorated(n):
                    self.jit[n.name] = n
        self.launch_re = (re.compile(r"\b(" + "|".join(re.escape(k) for k in self.jit) + r")\s*\[")
                          if self.jit else None)
        # 体内含 tl.load 的设备函数：调用它等价于一次 load
        self.load_helpers = {n for n, f in self.jit.items()
                             if any(isinstance(m, ast.Call) and call_name(m) in ("tl.load", "tl.gather")
                                    for m in ast.walk(f))}

    # ---------------- launch 站点 ----------------
    def collect_launches(self):
        out = collections.defaultdict(list)
        if not self.tree:
            return out
        for fn in [n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef)]:
            dtype_of = {}
            for n in ast.walk(fn):
                tgt = dt = None
                if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                    tgt, v = n.targets[0].id, n.value
                    if isinstance(v, ast.Call):
                        for kw in v.keywords:
                            if kw.arg == "dtype":
                                dt = lit(kw.value)
                        if dt is None and (call_name(v) or "").split(".")[-1] in TL_DTYPES:
                            dt = (call_name(v) or "").split(".")[-1]
                    if isinstance(v, ast.Attribute) and v.attr in TL_DTYPES:
                        dt = v.attr
                elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None:
                    tgt = n.target.id
                    for kw in getattr(n.value, "keywords", []):
                        if kw.arg == "dtype":
                            dt = lit(kw.value)
                if tgt and dt:
                    dtype_of[tgt] = str(dt)
            for n in ast.walk(fn):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript) and isinstance(n.func.value, ast.Name):
                    k = n.func.value.id
                    if k not in self.jit:
                        continue
                    params = [a.arg for a in self.jit[k].args.args]
                    consts, argdt = {}, {}
                    for i, a in enumerate(n.args):
                        if i < len(params):
                            v = lit(a)
                            if v is not None:
                                consts[params[i]] = v
                            if isinstance(a, ast.Name) and a.id in dtype_of:
                                argdt[params[i]] = dtype_of[a.id]
                    for kw in n.keywords:
                        v = lit(kw.value)
                        if v is not None:
                            consts[kw.arg] = v
                    out[k].append({"consts": consts, "argdtypes": argdt,
                                   "grid": ast.unparse(n.func.slice)})
        return out

    # ---------------- kernel 体 ----------------
    def analyze_kernel(self, name, launch_consts=None, launch_dtypes=None):
        fn = self.jit[name]
        rec = {"name": name, "accs": [], "loops": [], "unresolved_helpers": set(), "depth_max": 0}
        self._walk_body(fn.body, Scope(), [], rec, self._param_runtime_names(fn, {}),
                        dict(launch_consts or {}), dict(launch_dtypes or {}), 0)
        rec["unresolved_helpers"] = sorted(rec["unresolved_helpers"])
        rec.pop("_active", None)
        return rec

    def _param_runtime_names(self, fn, env):
        runtime = set()
        allargs = fn.args.args + fn.args.kwonlyargs
        for a in allargs:
            ann = ast.unparse(a.annotation) if a.annotation else ""
            if "constexpr" in ann.lower() or re.fullmatch(r"[A-Z][A-Z0-9_]*", a.arg or ""):
                continue
            runtime.add(a.arg)
        return runtime

    def _walk_body(self, body, scope, loop_stack, rec, runtime, consts, dtypes, depth):
        rec["depth_max"] = max(rec["depth_max"], depth)
        for st in body:
            self._walk_stmt(st, scope, loop_stack, rec, runtime, consts, dtypes, depth)

    def _walk_stmt(self, st, scope, loop_stack, rec, runtime, consts, dtypes, depth):
        if isinstance(st, ast.Assign):
            self._walk_expr(st.value, scope, loop_stack, rec, runtime, consts, dtypes, depth, st)
            for t in st.targets:
                if isinstance(t, ast.Name):
                    try:
                        scope.defs[t.id] = ast.unparse(st.value)
                    except Exception:  # noqa: BLE001
                        pass
                    has_load = any(isinstance(n, ast.Call) and call_name(n) in ("tl.load", "tl.gather")
                                   for n in ast.walk(st.value))
                    if has_load or (names_in(st.value) & scope.taint):
                        scope.taint.add(t.id)
                    if isinstance(st.value, ast.Call) and call_name(st.value) == "tl.num_programs":
                        scope.num_prog.add(t.id)
                    if isinstance(st.value, ast.Call) and call_name(st.value) in (
                            "tl.num_programs", "tl.program_id", "tl.make_tensor_ptr", "tl.make_block_ptr"):
                        scope.taint.discard(t.id)
                else:
                    self._walk_expr(t, scope, loop_stack, rec, runtime, consts, dtypes, depth, st)
        elif isinstance(st, ast.AugAssign):
            self._walk_expr(st.value, scope, loop_stack, rec, runtime, consts, dtypes, depth, st)
            if isinstance(st.target, ast.Name):
                scope.defs.pop(st.target.id, None)
                has_load = any(isinstance(n, ast.Call) and call_name(n) in ("tl.load", "tl.gather")
                               for n in ast.walk(st.value))
                if has_load or (names_in(st.value) & scope.taint):
                    scope.taint.add(st.target.id)
        elif isinstance(st, ast.AnnAssign):
            if st.value is not None:
                self._walk_expr(st.value, scope, loop_stack, rec, runtime, consts, dtypes, depth, st)
                if isinstance(st.target, ast.Name):
                    scope.defs[st.target.id] = ast.unparse(st.value)
                    if any(isinstance(n, ast.Call) and call_name(n) in ("tl.load", "tl.gather")
                           for n in ast.walk(st.value)):
                        scope.taint.add(st.target.id)
        elif isinstance(st, (ast.Expr, ast.Return)):
            if getattr(st, "value", None) is not None:
                self._walk_expr(st.value, scope, loop_stack, rec, runtime, consts, dtypes, depth, st)
        elif isinstance(st, ast.If):
            self._walk_expr(st.test, scope, loop_stack, rec, runtime, consts, dtypes, depth, st)
            for b in st.body:
                self._walk_stmt(b, scope, loop_stack, rec, runtime, consts, dtypes, depth)
            for b in st.orelse:
                self._walk_stmt(b, scope, loop_stack, rec, runtime, consts, dtypes, depth)
        elif isinstance(st, ast.While):
            self._walk_expr(st.test, scope, loop_stack, rec, runtime, consts, dtypes, depth, st)
            info = {"kind": "while", "line": st.lineno, "carried_acc_from_load": [], "addr_depends_on_carried": []}
            rec["loops"].append(info)
            self._walk_body(st.body, scope, loop_stack + [info], rec, runtime, consts, dtypes, depth + 1)
        elif isinstance(st, ast.For):
            self._handle_for(st, scope, loop_stack, rec, runtime, consts, dtypes, depth)
        elif isinstance(st, ast.With):
            for b in st.body:
                self._walk_stmt(b, scope, loop_stack, rec, runtime, consts, dtypes, depth)
        else:
            for n in ast.walk(st):
                if isinstance(n, ast.Call) and call_name(n) in ("tl.load", "tl.store", "tl.gather"):
                    self._record(n, scope, loop_stack, rec, runtime, consts, dtypes, st)

    def _handle_for(self, st, scope, loop_stack, rec, runtime, consts, dtypes, depth):
        it = st.iter
        cn = call_name(it) if isinstance(it, ast.Call) else None
        info = {"kind": "loop", "line": st.lineno, "grid_stride": False, "static": False,
                "num_stages": None, "carried_acc_from_load": [], "addr_depends_on_carried": [],
                "carried": [], "nest_depth": depth + 1, "range": None}
        args = []
        if isinstance(it, ast.Call):
            args = [ast.unparse(a) for a in it.args]
            for kw in it.keywords:
                if kw.arg == "num_stages":
                    info["num_stages"] = lit(kw.value)
        info["range"] = args
        if cn and "static_range" in cn:
            info["static"] = True
        if cn and "range" in cn:
            if len(args) >= 3 or any(("num_programs" in a) or any(np in a for np in scope.num_prog) for a in args):
                info["grid_stride"] = True
        carried, assign_rhs, body_ld, rhs_has_load = self._carried_info(st.body)
        acc_from_load, addr_dep = set(), set()
        # 携带变量在体内由 load（直接，或经中间量/dot/softmax 间接）更新 → acc += load 类
        for v, rhss in assign_rhs.items():
            if v not in carried:
                continue
            for r in rhss:
                if rhs_has_load(r) or (names_in(r) & (body_ld - {v})):
                    acc_from_load.add(v)
        for b in st.body:
            for n in ast.walk(b):
                if isinstance(n, ast.Call) and call_name(n) in ("tl.load", "tl.store", "tl.gather") and n.args:
                    hit = names_in(n.args[0]) & carried
                    if hit:
                        addr_dep |= hit
        # 归纳判别：地址用到的携带变量，其体内每次赋值的 RHS 都不是 load、不用体内 load 出来的值、
        # 不含张量因子 → 指针/偏移归纳（良性）；否则 → 地址依赖携带的数据值（迭代间串行链）
        induction, true_dep = set(), set()
        for v in addr_dep:
            rhss = assign_rhs.get(v, [])
            benign = bool(rhss) and all(
                not rhs_has_load(r) and not (names_in(r) & (body_ld - {v})) and not has_arange(r) for r in rhss)
            (induction if benign else true_dep).add(v)
        info["has_reduce_or_dot"] = any(
            isinstance(m, ast.Call) and call_name(m) in REDUCE_CALLS for b in st.body for m in ast.walk(b))
        info.update({"carried": sorted(carried), "carried_acc_from_load": sorted(acc_from_load),
                     "addr_depends_on_carried": sorted(addr_dep), "induction": sorted(induction),
                     "true_addr_dep": sorted(true_dep)})
        rec["loops"].append(info)
        self._walk_expr(it, scope, loop_stack, rec, runtime, consts, dtypes, depth, st)
        if isinstance(st.target, ast.Name):
            scope.defs[st.target.id] = f"i{len(rec['loops'])}"
            scope.taint.discard(st.target.id)
        self._walk_body(st.body, scope, loop_stack + [info], rec, runtime, consts, dtypes, depth + 1)
        for b in st.orelse:
            self._walk_stmt(b, scope, loop_stack, rec, runtime, consts, dtypes, depth + 1)

    def _carried_info(self, body):
        """按语句顺序遍历循环体，返回 (携带变量集, {变量: [RHS...]}, 体内 load 派生名集, RHS 是否含 load)。

        携带变量 = 体内被赋值、且在体内"首次赋值之前"被读到的变量（读到的是上一迭代的值）。
        嵌套 for 的循环变量在进入其循环体前即已定义；if 分支内先赋值后使用不算携带。
        """
        assigned, reads_before, defined = set(), set(), set()
        assign_rhs = collections.defaultdict(list)
        load_targets = set()

        def stores(t):
            return {n.id for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

        def stmt(s):
            if isinstance(s, ast.For):
                reads_before.update(names_in(s.iter) - defined)
                tn = stores(s.target)
                defined.update(tn)
                assigned.update(tn)
                for b in s.body:
                    stmt(b)
                for b in s.orelse:
                    stmt(b)
            elif isinstance(s, ast.While):
                reads_before.update(names_in(s.test) - defined)
                for b in s.body:
                    stmt(b)
            elif isinstance(s, ast.If):
                reads_before.update(names_in(s.test) - defined)
                for b in s.body:
                    stmt(b)
                for b in s.orelse:
                    stmt(b)
            elif isinstance(s, ast.Assign):
                reads_before.update(names_in(s.value) - defined)
                tn = set()
                for t in s.targets:
                    tn |= stores(t)
                for v in tn:
                    assign_rhs[v].append(s.value)
                if any(isinstance(m, ast.Call) and call_name(m) in ("tl.load", "tl.gather") for m in ast.walk(s.value)):
                    load_targets.update(tn)
                defined.update(tn)
                assigned.update(tn)
            elif isinstance(s, ast.AugAssign):
                tn = stores(s.target)
                reads_before.update((names_in(s.value) | tn) - defined)
                for v in tn:
                    assign_rhs[v].append(s.value)
                defined.update(tn)
                assigned.update(tn)
            elif isinstance(s, ast.AnnAssign):
                if s.value is not None:
                    reads_before.update(names_in(s.value) - defined)
                    tn = stores(s.target)
                    for v in tn:
                        assign_rhs[v].append(s.value)
                    defined.update(tn)
                    assigned.update(tn)
            elif isinstance(s, (ast.Expr, ast.Return)):
                if getattr(s, "value", None) is not None:
                    reads_before.update(names_in(s.value) - defined)
            else:
                reads_before.update(names_in(s) - defined)
                defined.update(n.id for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
        for b in body:
            stmt(b)

        def rhs_has_load(r):
            return any(isinstance(m, ast.Call) and (call_name(m) in ("tl.load", "tl.gather")
                                                    or call_name(m) in self.load_helpers)
                       for m in ast.walk(r))

        def all_assigns(stmts):
            for s in stmts:
                yield s
                if isinstance(s, (ast.For, ast.While, ast.If, ast.With)):
                    for b in list(getattr(s, "body", [])) + list(getattr(s, "orelse", [])):
                        yield from all_assigns([b])
        # 传递闭包：体内由 load（直接 / 经设备函数 / 经中间量、dot、softmax）派生出来的名字
        ld = set()
        for _ in range(3):
            for s in all_assigns(body):
                if isinstance(s, ast.Assign):
                    tn = set()
                    for tt in s.targets:
                        tn |= stores(tt)
                    if rhs_has_load(s.value) or (names_in(s.value) & ld):
                        ld |= tn
                elif isinstance(s, ast.AugAssign):
                    if rhs_has_load(s.value) or (names_in(s.value) & ld):
                        ld |= stores(s.target)
        return assigned & reads_before, assign_rhs, ld, rhs_has_load

    def _walk_expr(self, node, scope, loop_stack, rec, runtime, consts, dtypes, depth, stmt=None):
        for n in ast.walk(node):
            if isinstance(n, ast.Call):
                cn = call_name(n)
                if cn in ("tl.load", "tl.store", "tl.gather"):
                    self._record(n, scope, loop_stack, rec, runtime, consts, dtypes, stmt)
                elif cn in self.jit and cn not in rec.setdefault("_active", set()):
                    helper = self.jit[cn]
                    rec["_active"].add(cn)
                    hparams = [a.arg for a in helper.args.args]
                    env = {}
                    for i, a in enumerate(n.args):
                        if i < len(hparams):
                            env[hparams[i]] = ast.unparse(a)
                    for kw in n.keywords:
                        if kw.arg:
                            env[kw.arg] = ast.unparse(kw.value)
                    hruntime = {p for p in self._param_runtime_names(helper, env) if p not in env}
                    hconsts = {p: v for p in hparams if p in env
                               and (v := lit(ast.parse(env[p], mode="eval").body)) is not None}
                    sub = Scope()
                    sub.defs = dict(scope.defs)
                    sub.taint = set(scope.taint)
                    sub.num_prog = set(scope.num_prog)
                    for p, e in env.items():
                        sub.defs[p] = e
                        if NAME_RE.fullmatch(e):
                            sub.env[p] = scope.env.get(e, e)
                    sub.env.update({k: v for k, v in scope.env.items() if k not in env})
                    self._walk_body(helper.body, sub, loop_stack, rec, hruntime | runtime, hconsts, dtypes, depth)
                    scope.taint |= sub.taint
                    rec["_active"].discard(cn)
                elif cn and "." not in cn and not cn.startswith("tl.") and cn not in (
                        "range", "print", "len", "min", "max", "int", "float", "isinstance", "bool", "abs"):
                    rec["unresolved_helpers"].add(cn)

    # ---------------- 地址表达式分析 ----------------
    def _const_eval(self, node, scope, consts, depth=0):
        """标量表达式折叠：字面量 / constexpr / 可折叠的中间变量；折不出返回 None。"""
        if depth > 8 or node is None:
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
            return int(node.value)
        if isinstance(node, ast.Name):
            if node.id in consts:
                v = consts[node.id]
                return v if isinstance(v, int) else None
            if node.id in scope.defs:
                try:
                    return self._const_eval(ast.parse(scope.defs[node.id], mode="eval").body, scope, consts, depth + 1)
                except Exception:  # noqa: BLE001
                    return None
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                                                                 ast.Mod, ast.LShift, ast.RShift)):
            l = self._const_eval(node.left, scope, consts, depth + 1)
            r = self._const_eval(node.right, scope, consts, depth + 1)
            if l is None or r is None:
                return None
            o = node.op
            try:
                if isinstance(o, ast.Add):
                    return l + r
                if isinstance(o, ast.Sub):
                    return l - r
                if isinstance(o, ast.Mult):
                    return l * r
                if isinstance(o, (ast.Div, ast.FloorDiv)):
                    return l // r
                if isinstance(o, ast.Mod):
                    return l % r
                if isinstance(o, ast.LShift):
                    return l << r
                if isinstance(o, ast.RShift):
                    return l >> r
            except Exception:  # noqa: BLE001
                return None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = self._const_eval(node.operand, scope, consts, depth + 1)
            return None if v is None else -v
        return None

    def _expand(self, node, scope, rounds=12):
        """把 scope.defs 里的中间变量完整内联进表达式（自引用/taint 名不展开）。"""
        cur = node
        for _ in range(rounds):
            changed = False

            class T(ast.NodeTransformer):
                def visit_Name(self, n):
                    nonlocal changed
                    if (isinstance(n.ctx, ast.Load) and n.id in scope.defs and n.id not in scope.taint):
                        d = scope.defs[n.id]
                        if re.search(rf"\b{re.escape(n.id)}\b", d):
                            return n
                        try:
                            new = ast.parse(d, mode="eval").body
                        except Exception:  # noqa: BLE001
                            return n
                        changed = True
                        return new
                    return n
            cur = T().visit(cur)
            if not changed:
                break
        return cur

    def _distribute(self, node):
        """a * (b + c) -> a*b + a*c，使每个张量因子独立成项。"""
        if isinstance(node, ast.BinOp):
            node.left = self._distribute(node.left)
            node.right = self._distribute(node.right)
            if isinstance(node.op, ast.Mult):
                for a, b in ((node.left, node.right), (node.right, node.left)):
                    if isinstance(b, ast.BinOp) and isinstance(b.op, ast.Add):
                        return self._distribute(ast.BinOp(
                            op=ast.Add(),
                            left=ast.BinOp(op=ast.Mult(), left=a, right=b.left),
                            right=ast.BinOp(op=ast.Mult(), left=a, right=b.right)))
        return node

    @staticmethod
    def _split_adds(node):
        terms = []

        def rec(n):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
                rec(n.left)
                rec(n.right)
            else:
                terms.append(n)
        rec(node)
        return terms

    def _tensor_factor(self, term, scope, consts):
        """项里的张量因子：(extent, broadcast 'row'/'col'/None, coef)。无 arange 返回 None。"""
        if not has_arange(term):
            return None
        others, node = [], term
        while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            l, r = node.left, node.right
            if has_arange(l) and has_arange(r):
                return None
            if has_arange(l):
                others.append(r)
                node = l
            else:
                others.append(l)
                node = r
        coef = 1
        for o in others:
            v = self._const_eval(o, scope, consts)
            if v is None:
                coef = None
                break
            coef *= v
        subs = [n for n in ast.walk(node) if isinstance(n, ast.Subscript) and has_arange(n.value)]
        ar = [n for n in ast.walk(node) if isinstance(n, ast.Call) and call_name(n) == "tl.arange"]
        if not ar:
            return None
        bc = None
        if subs:
            sl = ast.unparse(subs[0].slice).strip().strip("()").strip()
            bc = "row" if sl.startswith("None") else "col"
        ext = None
        if len(ar[0].args) >= 2:
            ext = self._const_eval(ar[0].args[1], scope, consts)
        return (ext, bc, coef)

    def _record(self, call, scope, loop_stack, rec, runtime, consts, dtypes, stmt=None):
        cn = call_name(call)
        is_store = cn == "tl.store"
        if not call.args:
            return
        try:
            src = ast.unparse(call)[:160]
        except Exception:  # noqa: BLE001
            src = "?"
        ptr = call.args[0]
        # 基指针若是"指针表达式"中间变量（如 k_ptrs = k_ptr + ...），顺着定义展开
        expr = ptr
        for _ in range(8):
            if isinstance(expr, ast.Name) and expr.id in scope.defs and expr.id not in scope.taint:
                d = scope.defs[expr.id]
                try:
                    cand = ast.parse(d, mode="eval").body
                except Exception:  # noqa: BLE001
                    break
                if isinstance(cand, ast.BinOp) and isinstance(cand.op, ast.Add):
                    expr = cand
                    continue
            break
        tainted = bool(names_in(ptr) & scope.taint) or (expr is not ptr and bool(names_in(expr) & scope.taint))
        # 中间变量完整内联 + 乘法分配，使每个张量因子独立成项
        full = self._distribute(self._expand(expr, scope))
        terms = self._split_adds(full)
        if tainted:
            tainted = bool(names_in(full) & scope.taint)
        base_node = terms[0]
        base_txt = ast.unparse(base_node)
        base = scope.env.get(base_txt, base_txt)
        kind, note, row_ext, col_ext, n_elems = "other", "", None, None, None
        if isinstance(base_node, ast.Call) and call_name(base_node) in ("tl.make_tensor_ptr", "tl.make_block_ptr"):
            kind = "blockptr"
        elif not isinstance(base_node, ast.Name):
            kind = "indirect" if (tainted or has_arange(base_node)) else "other"
            if has_arange(base_node):
                f = self._tensor_factor(base_node, scope, consts)
                if f and f[1] is None and f[2] == 1:
                    kind = "contig_loaded_base" if tainted else "contig1d"
                    n_elems = f[0]
        else:
            factors = [f for t in terms[1:] if (f := self._tensor_factor(t, scope, consts))]
            if not factors and len(terms) == 1:
                kind = "scalar"
            elif not factors:
                kind = "indirect" if tainted else "scalar"
            else:
                row = [f for f in factors if f[1] == "row"]
                col = [f for f in factors if f[1] == "col"]
                plain = [f for f in factors if f[1] is None]
                inner = row[0] if row else (plain[0] if plain else None)
                inner_coef = inner[2] if inner else None
                row_ext = inner[0] if inner else None
                if inner_coef is not None and inner_coef != 1:
                    kind = "strided"
                    note = f"inner coef {inner_coef}"
                elif row and col:
                    col_ext = col[0][0]
                    if col[0][2] is not None and col[0][2] == row[0][0]:
                        kind = "contig2d_packed"
                    elif col[0][2] is not None:
                        kind = "strided2d"
                        note = f"row_len={row[0][0]} row_stride={col[0][2]}"
                    else:
                        kind = "rowcontig2d"
                elif inner is not None:
                    kind = "contig1d"
                else:
                    kind = "indirect" if tainted else "other"
                if tainted and kind in ("contig1d", "contig2d_packed", "rowcontig2d", "other"):
                    kind = "contig_loaded_base"
                if kind == "contig1d" and len(factors) > 1:
                    note = f"{len(factors)} tensor factors"
                if row_ext is not None:
                    n_elems = row_ext * (col_ext or 1)
        mask = "none"
        for kw in call.keywords:
            if kw.arg == "boundary_check" and kw.value is not None:
                mask = "static"
            if kw.arg == "mask" and kw.value is not None:
                mexp = self._expand(kw.value, scope)
                if names_in(mexp) & runtime:
                    mask = "dynamic"
                else:
                    mask = "static"
        dt = dtypes.get(base)
        nbytes = n_elems * TL_DTYPES[dt] if (dt in TL_DTYPES and isinstance(n_elems, int)) else None
        if loop_stack:
            cur = loop_stack[-1]
            ctx = ("while" if cur["kind"] == "while" else "loop_static_range" if cur.get("static")
                   else "loop_gridstride" if cur.get("grid_stride") else "loop")
            innermost = next((l for l in reversed(loop_stack) if l["kind"] == "loop" and not l.get("static")), None)
        else:
            ctx, innermost = "straight", None
        rec["accs"].append({
            "kind": kind, "dir": "S" if is_store else "L", "mask": mask, "ctx": ctx,
            "dtype": dt, "bytes": nbytes, "n_elems": n_elems, "row_ext": row_ext, "col_ext": col_ext,
            "base": base, "note": note, "src": src,
            "loop_id": next((i for i, l in enumerate(rec["loops"]) if l is innermost), None),
            "carried_acc": bool(innermost and innermost.get("carried_acc_from_load")),
            "addr_dep": bool(innermost and innermost.get("addr_depends_on_carried")),
            "true_dep": bool(innermost and innermost.get("true_addr_dep")),
            "num_stages": next((l.get("num_stages") for l in reversed(loop_stack) if l.get("num_stages")), None),
            "line": getattr(stmt, "lineno", None),
        })


def _bucket(b):
    edges = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
    for e in edges:
        if b <= e:
            return f"<={e}"
    return ">65536"


def _grid_class(g):
    g = g.strip()
    if g in ("1", "(1,)", "(1, 1)", "[1]", "(1, 1, 1)"):
        return "literal 1"
    if re.fullmatch(r"\(? *\d+ *,? *\)?", g):
        return "literal small"
    return "computed"


def main():
    root, out_json = sys.argv[1], sys.argv[2]
    out_md = sys.argv[3] if len(sys.argv) > 3 else None
    kernels, files = [], []
    for dp, _, fs in os.walk(root):
        if os.sep + ".git" in dp + os.sep:
            continue
        for f in fs:
            if f.endswith(".py"):
                files.append(os.path.join(dp, f))
    for p in sorted(files):
        try:
            src = open(p, encoding="utf-8", errors="replace").read()
        except Exception:  # noqa: BLE001
            continue
        an = Analyzer(p, src)
        if not an.jit or not an.launch_re:
            continue
        launched = set(an.launch_re.findall(src))
        launches = an.collect_launches()
        for k in sorted(launched):
            L = launches.get(k) or [{}]
            consts, dts = {}, {}
            for site in L:
                for kk, vv in site["consts"].items():
                    consts[kk] = vv if kk not in consts or consts[kk] == vv else None
                dts.update(site["argdtypes"])
            rec = an.analyze_kernel(k, consts, dts)
            rec["file"] = os.path.relpath(p, root)
            rec["n_launch_sites"] = len(L)
            rec["grids"] = sorted({s["grid"] for s in L})
            rec["consts"] = {k: v for k, v in consts.items() if v is not None}
            try:
                rec["body_hash"] = hashlib.md5(ast.dump(an.jit[k]).encode()).hexdigest()[:10]
            except Exception:  # noqa: BLE001
                rec["body_hash"] = None
            kernels.append(rec)
    # 跨文件去重（同一 kernel 体在多个文件里重复出现，如 顶层/ 与 customer_shape_autotune/）
    seen, uniq = {}, []
    for kr in kernels:
        h = (kr["name"], kr["body_hash"])
        if h in seen:
            seen[h]["dup_files"] = seen[h].get("dup_files", 0) + 1
            continue
        kr["dup_files"] = 0
        seen[h] = kr
        uniq.append(kr)
    kernels = uniq
    agg = collections.defaultdict(collections.Counter)
    agg["dedup"]["unique kernels"] = len(kernels)
    agg["dedup"]["duplicate copies removed"] = sum(k["dup_files"] for k in kernels)
    # grid 表达式与 host 侧 dtype（按文件）
    for kr in kernels:
        for g in kr["grids"]:
            agg["kernel_grid_expr"][re.sub(r"\s+", " ", g)[:80]] += 1
    for p in files:
        try:
            s = open(p, encoding="utf-8", errors="replace").read()
        except Exception:  # noqa: BLE001
            continue
        for m in re.finditer(r"torch\.(bfloat16|float16|float32|float64|int64|int32|int16|int8|uint8|float8_e4m3fn|bool)", s):
            agg["host_dtype_tokens"][m.group(1)] += 1
        for m in re.finditer(r"\.to\(tl\.(bfloat16|float16|float32|int64|int32|int8|uint8|float8e4nv|float8e4m3fn)\)", s):
            agg["kernel_cast_targets"][m.group(1)] += 1
    for kr in kernels:
        cnt = collections.Counter(f"{a['kind']}/{a['dir']}" for a in kr["accs"])
        kr["counts"] = dict(cnt)
        cls = []
        for key in ("contig1d", "contig2d_packed", "rowcontig2d", "strided2d", "strided",
                    "contig_loaded_base", "indirect", "scalar", "blockptr"):
            if any(k.split("/")[0] == key for k in cnt):
                cls.append(key)
        kr["kinds"] = cls or ["other/none"]
        agg["kernel_kind_combo"]["+".join(cls)] += 1
        n_c = sum(v for k, v in cnt.items() if k.split("/")[0] in ("contig1d", "contig2d_packed"))
        n_clb = sum(v for k, v in cnt.items() if k.split("/")[0] == "contig_loaded_base")
        agg["kernel_has_pure_contig"]["yes" if n_c else "no"] += 1
        agg["kernel_contig_plus_loadedbase"]["yes" if n_clb else "no"] += 1
        agg["kernel_unresolved_helper"]["yes" if kr["unresolved_helpers"] else "no"] += 1
        agg["kernel_nloops"][str(min(len(kr["loops"]), 5))] += 1
        agg["kernel_grid"][_grid_class(kr["grids"][0]) if len(kr["grids"]) == 1 else "multi-site"] += 1
        straight = [a for a in kr["accs"] if a["loop_id"] is None and a["ctx"] != "while"]
        if straight:
            sl = sum(1 for a in straight if a["dir"] == "L" and a["kind"] in CONTIG_KINDS)
            ss = sum(1 for a in straight if a["dir"] == "S" and a["kind"] in CONTIG_KINDS)
            if sl or ss:
                agg["straight_contig_shape"][f"L{min(sl, 4)}_S{min(ss, 4)}"] += 1
        for li, l in enumerate(kr["loops"]):
            if l["kind"] != "loop":
                agg["loop_kind"]["while"] += 1
                continue
            agg["loop_kind"]["static_range" if l.get("static") else
                             ("gridstride" if l.get("grid_stride") else "plain")] += 1
            if l.get("num_stages"):
                agg["loop_num_stages"][str(l["num_stages"])] += 1
            if l.get("static"):
                continue
            dep = ("true_addr_dep" if l.get("true_addr_dep") else
                   "acc_from_load" if l.get("carried_acc_from_load") else
                   "pointer_induction" if l.get("addr_depends_on_carried") else "independent")
            agg["loop_carried"][dep] += 1
            body = [a for a in kr["accs"] if a["loop_id"] == li]
            c = collections.Counter(f"{a['kind']}/{a['dir']}" for a in body)
            cl = sum(v for k, v in c.items() if k.endswith("/L") and k.split("/")[0] in CONTIG_KINDS)
            cs = sum(v for k, v in c.items() if k.endswith("/S") and k.split("/")[0] in CONTIG_KINDS)
            if cl or cs:
                g = "gstride" if l.get("grid_stride") else "plain"
                agg["loop_contig_shape"][f"{g}/{dep}/L{min(cl, 4)}_S{min(cs, 4)}"] += 1
                other = "+".join(sorted({k.split('/')[0] for k in c if k.split('/')[0] not in CONTIG_KINDS
                                         and k.split('/')[0] != 'scalar'}))
                agg["loop_contig_plus_other"][other or "pure_contig(+scalar)"] += 1
                agg["loop_contig_body_reduce"]["has_reduce_or_dot" if l.get("has_reduce_or_dot")
                                                 else "pure_memory(+elementwise)"] += 1
                both = ("acc" if l.get("carried_acc_from_load") else "") + \
                       ("addr" if l.get("addr_depends_on_carried") else "")
                agg["loop_contig_dep_flags"][both or "none"] += 1
        for a in kr["accs"]:
            agg["acc_kind_dir"][f"{a['kind']}/{a['dir']}"] += 1
            agg["acc_kind_ctx"][f"{a['kind']}/{a['ctx']}"] += 1
            if a["kind"] in CONTIG_KINDS + ("strided2d",):
                agg["c_mask"][f"{a['dir']}/{a['mask']}"] += 1
                agg["c_dtype"][f"{a['dir']}/{a['dtype'] or 'unknown'}"] += 1
                agg["c_bytes"][f"{a['dir']}/{_bucket(a['bytes']) if a['bytes'] else 'unknown'}"] += 1
    lines = ["# Triton kernel 连续访存 pattern 静态普查（AST 启发式）", "",
             f"- 根目录：`{root}`；py 文件 {len(files)} 个；被 launch 的 jit kernel {len(kernels)} 个",
             "- kind：contig1d=一维连续 run；contig2d_packed=二维紧排（静态可证）；rowcontig2d=二维块行内连续、"
             "行距运行时（紧排与否取决于张量）；strided2d=行内连续但行距≠行宽（行间有洞）；strided=最内维步长≠1；"
             "contig_loaded_base=连续 run 但地址依赖另一条 load；indirect=索引来自 load（gather/scatter）", ""]
    titles = [
        ("去重", "dedup", "同一 kernel 体出现在多个文件时只计一次"),
        ("kernel：访存种类组合", "kernel_kind_combo", ""),
        ("kernel：是否含纯连续访存（contig1d/contig2d_packed）", "kernel_has_pure_contig", ""),
        ("kernel：是否含'地址依赖 load 的连续段'", "kernel_contig_plus_loadedbase", "分页表/索引表→基址→连续段"),
        ("kernel：有未能内联的设备函数（计数可能偏少）", "kernel_unresolved_helper", ""),
        ("kernel：循环个数（≥5 记 5）", "kernel_nloops", ""),
        ("kernel：launch grid 形态", "kernel_grid", "字面量 1 / 其它字面量 / 计算得出"),
        ("kernel：grid 表达式（前 25 种）", "kernel_grid_expr", "lambda 原文，可看是按 B*S*H 还是按头/批 起 grid"),
        ("host 侧张量 dtype 出现次数（按文件）", "host_dtype_tokens", "torch.<dtype> 文本计数"),
        ("kernel 内 .to(tl.<dtype>) 目标类型计数", "kernel_cast_targets", "load 后转成什么算"),
        ("直线部分（不在动态循环内）的连续 load/store 条数", "straight_contig_shape", "≥4 记 4"),
        ("循环：种类", "loop_kind", ""),
        ("动态循环：携带依赖", "loop_carried", "independent=无；acc_from_load=acc+=load 类（load 本身不依赖前次）；"
         "pointer_induction=地址用了循环携带的指针/偏移（每轮加常数，良性）；true_addr_dep=地址依赖携带的数据值"),
        ("循环：tl.range 的 num_stages", "loop_num_stages", ""),
        ("含连续访存的动态循环体：种类/依赖/每迭代连续 L,S 条数", "loop_contig_shape", "≥4 记 4"),
        ("含连续访存的动态循环体：同体内还有哪些其它访存", "loop_contig_plus_other", ""),
        ("含连续访存的动态循环体：体内是否含归约/dot/scan", "loop_contig_body_reduce",
         "含则 load+计算在同一 stage（基线循环域 gate 拒绝曲线计价）"),
        ("含连续访存的动态循环体：携带依赖标志", "loop_contig_dep_flags", "acc=累加值来自 load；addr=地址用携带值"),
        ("访存条目：kind×方向", "acc_kind_dir", ""),
        ("访存条目：kind×上下文", "acc_kind_ctx", ""),
        ("连续类条目：方向×mask", "c_mask", "dynamic=启发式判定用到运行时参数"),
        ("连续类条目：方向×dtype（launch 站点推断）", "c_dtype", ""),
        ("连续类条目：方向×每条字节数", "c_bytes", "解析不出记 unknown"),
    ]
    for t, k, note in titles:
        lines += [f"## {t}", ""]
        if note:
            lines += [f"> {note}", ""]
        lines += ["| 取值 | 计数 |", "|---|---:|"]
        for kk, v in sorted(agg[k].items(), key=lambda kv: (-kv[1], str(kv[0])))[:25]:
            lines.append(f"| {kk} | {v} |")
        lines.append("")
    md = "\n".join(lines)
    print(md)
    json.dump({"kernels": kernels, "agg": {k: dict(v) for k, v in agg.items()}},
              open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=list)
    if out_md:
        open(out_md, "w", encoding="utf-8").write(md)


if __name__ == "__main__":
    main()
