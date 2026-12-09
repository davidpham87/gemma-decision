"""Parameterized CEL Decision Tree & Operating-Point Threshold Optimizer.

Compiles any boolean CEL expression referencing operating-point thresholds via
`op.<param_name>` directly from `cel-python`'s Lark AST into vectorized NumPy
with bit-exact `cel-python` parity verification.
"""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import celpy
import numpy as np
from lark import Token, Tree

_DEFAULT_SO_CACHE = Path.home() / ".cache" / "gemma_decision" / "cel_so"


@dataclass
class ParamBound:
    low: float = 0.0
    high: float = 1.0
    init: float | None = None
    group: str = "positive"


class ParameterizedCEL:
    """CEL expression with auto-discovered `op.<param>` operating thresholds.

    Supports four execution tiers with 100% bit-exact parity:
      1. `eval_celpy`:           Pure `cel-python` interpreter (ground-truth verifier)
      2. `eval_fast`:            Compiled closure-tree vectorized NumPy evaluator
      3. `eval_numpy_compiled`:  Fused Python-bytecode vectorized NumPy expression
      4. `eval_c` / `eval_c_matrix`: Native C99 JIT-compiled shared library (`gcc -O3 -march=native`)
    """

    def __init__(self, cel_expr: str, param_map_name: str = "op") -> None:
        self.cel_expr = cel_expr
        self.param_map_name = param_map_name
        self.env = celpy.Environment()
        self.ast = self.env.compile(cel_expr)
        self.prog = self.env.program(self.ast)

        op_params: list[str] = []
        features: list[str] = []
        self._compiled_fn = self._compile_node(self.ast, op_params, features)
        self.op_params: list[str] = list(dict.fromkeys(op_params))
        self.feature_names: list[str] = list(dict.fromkeys(features))
        self._feat_idx = {k: i for i, k in enumerate(self.feature_names)}
        self._op_idx = {k: i for i, k in enumerate(self.op_params)}

        # Precompile fused Python-bytecode NumPy expression
        self._py_expr_str = self._emit_numpy_expr(self.ast)
        self._py_code = compile(self._py_expr_str, "<cel_numpy>", "eval")

        # Optional native C99 compiled shared library handles
        self._c_lib: ctypes.CDLL | None = None
        self._c_src: str | None = None
        self._c_so_path: Path | None = None

    def _is_param_map_ident(self, node: Any) -> bool:
        cur = node
        while isinstance(cur, Tree) and len(cur.children) == 1:
            if cur.data == "ident":
                tok = cur.children[0]
                return isinstance(tok, Token) and str(tok.value) == self.param_map_name
            cur = cur.children[0]
        return False

    def _compile_node(
        self,
        node: Any,
        op_params: list[str],
        features: list[str],
    ) -> Callable[[dict[str, np.ndarray], dict[str, float]], Any]:
        if isinstance(node, Token):
            if node.type == "BOOL_LIT":
                val = str(node.value) == "true"
                return lambda f, p, v=val: v
            if node.type == "INT_LIT":
                val = int(str(node.value))
                return lambda f, p, v=val: v
            if node.type == "FLOAT_LIT":
                val = float(str(node.value))
                return lambda f, p, v=val: v
            raise ValueError(f"Unsupported CEL token: {node!r}")

        rule = str(node.data)
        ch = node.children

        if rule == "expr":
            if len(ch) == 1:
                return self._compile_node(ch[0], op_params, features)
            if len(ch) == 3:
                c_fn = self._compile_node(ch[0], op_params, features)
                t_fn = self._compile_node(ch[1], op_params, features)
                e_fn = self._compile_node(ch[2], op_params, features)
                return lambda f, p, c=c_fn, t=t_fn, e=e_fn: np.where(c(f, p), t(f, p), e(f, p))
            raise ValueError(f"Unexpected expr arity: {len(ch)}")

        if rule == "conditionalor":
            if len(ch) == 1:
                return self._compile_node(ch[0], op_params, features)
            fns = [self._compile_node(c, op_params, features) for c in ch]

            def _or(f, p, _fns=fns):
                acc = _fns[0](f, p)
                for fn in _fns[1:]:
                    acc = np.logical_or(acc, fn(f, p))
                return acc

            return _or

        if rule == "conditionaland":
            if len(ch) == 1:
                return self._compile_node(ch[0], op_params, features)
            fns = [self._compile_node(c, op_params, features) for c in ch]

            def _and(f, p, _fns=fns):
                acc = _fns[0](f, p)
                for fn in _fns[1:]:
                    acc = np.logical_and(acc, fn(f, p))
                return acc

            return _and

        if rule == "relation":
            if len(ch) == 1:
                return self._compile_node(ch[0], op_params, features)
            if len(ch) == 2 and isinstance(ch[0], Tree):
                op_rule = str(ch[0].data)
                lhs = self._compile_node(ch[0].children[0], op_params, features)
                rhs = self._compile_node(ch[1], op_params, features)
                ops = {
                    "relation_ge": lambda a, b: a >= b,
                    "relation_gt": lambda a, b: a > b,
                    "relation_le": lambda a, b: a <= b,
                    "relation_lt": lambda a, b: a < b,
                    "relation_eq": lambda a, b: a == b,
                    "relation_ne": lambda a, b: a != b,
                }
                if op_rule in ops:
                    op_fn = ops[op_rule]
                    return lambda f, p, l=lhs, r=rhs, o=op_fn: o(l(f, p), r(f, p))
            raise ValueError(f"Unsupported relation node: {node!r}")

        if rule == "addition":
            if len(ch) == 1:
                return self._compile_node(ch[0], op_params, features)
            if len(ch) == 2 and isinstance(ch[0], Tree):
                op_rule = str(ch[0].data)
                lhs = self._compile_node(ch[0].children[0], op_params, features)
                rhs = self._compile_node(ch[1], op_params, features)
                if op_rule == "addition_add":
                    return lambda f, p, l=lhs, r=rhs: l(f, p) + r(f, p)
                if op_rule == "addition_sub":
                    return lambda f, p, l=lhs, r=rhs: l(f, p) - r(f, p)
            raise ValueError(f"Unsupported addition node: {node!r}")

        if rule == "multiplication":
            if len(ch) == 1:
                return self._compile_node(ch[0], op_params, features)
            if len(ch) == 2 and isinstance(ch[0], Tree):
                op_rule = str(ch[0].data)
                lhs = self._compile_node(ch[0].children[0], op_params, features)
                rhs = self._compile_node(ch[1], op_params, features)
                if op_rule == "multiplication_mul":
                    return lambda f, p, l=lhs, r=rhs: l(f, p) * r(f, p)
                if op_rule == "multiplication_div":
                    return lambda f, p, l=lhs, r=rhs: l(f, p) / r(f, p)
            raise ValueError(f"Unsupported multiplication node: {node!r}")

        if rule == "unary":
            if len(ch) == 1:
                return self._compile_node(ch[0], op_params, features)
            if len(ch) == 2 and isinstance(ch[0], Tree):
                op_rule = str(ch[0].data)
                inner = self._compile_node(ch[1], op_params, features)
                if op_rule == "unary_not":
                    return lambda f, p, x=inner: np.logical_not(x(f, p))
                if op_rule == "unary_neg":
                    return lambda f, p, x=inner: -x(f, p)
            raise ValueError(f"Unsupported unary node: {node!r}")

        if rule in ("member", "primary", "paren_expr", "literal"):
            if len(ch) == 1:
                return self._compile_node(ch[0], op_params, features)
            raise ValueError(f"Unexpected {rule} children: {ch!r}")

        if rule == "member_dot":
            if len(ch) == 2 and self._is_param_map_ident(ch[0]):
                pname = str(ch[1].value)
                op_params.append(pname)
                return lambda f, p, k=pname: p[k]
            raise ValueError(f"Unsupported member_dot: {node!r}")

        if rule == "ident":
            name = str(ch[0].value)
            features.append(name)
            return lambda f, p, k=name: f[k]

        raise ValueError(f"Unsupported CEL AST rule: {rule}")

    def _emit_numpy_expr(self, node: Any) -> str:
        """Emit a single flat vectorized NumPy expression string from the CEL AST."""
        if isinstance(node, Token):
            if node.type == "BOOL_LIT":
                return "True" if str(node.value) == "true" else "False"
            if node.type in ("INT_LIT", "FLOAT_LIT"):
                return str(node.value)
            raise ValueError(f"Unsupported CEL token: {node!r}")

        rule = str(node.data)
        ch = node.children
        if rule == "expr":
            if len(ch) == 1:
                return self._emit_numpy_expr(ch[0])
            c, t, e = (self._emit_numpy_expr(x) for x in ch)
            return f"np.where({c}, {t}, {e})"
        if rule == "conditionalor":
            return "(" + " | ".join(self._emit_numpy_expr(c) for c in ch) + ")" if len(ch) > 1 else self._emit_numpy_expr(ch[0])
        if rule == "conditionaland":
            return "(" + " & ".join(self._emit_numpy_expr(c) for c in ch) + ")" if len(ch) > 1 else self._emit_numpy_expr(ch[0])
        if rule == "relation":
            if len(ch) == 1:
                return self._emit_numpy_expr(ch[0])
            op_map = {
                "relation_ge": ">=", "relation_gt": ">", "relation_le": "<=",
                "relation_lt": "<", "relation_eq": "==", "relation_ne": "!=",
            }
            return f"({self._emit_numpy_expr(ch[0].children[0])} {op_map[str(ch[0].data)]} {self._emit_numpy_expr(ch[1])})"
        if rule == "addition":
            if len(ch) == 1:
                return self._emit_numpy_expr(ch[0])
            op = "+" if str(ch[0].data) == "addition_add" else "-"
            return f"({self._emit_numpy_expr(ch[0].children[0])} {op} {self._emit_numpy_expr(ch[1])})"
        if rule == "multiplication":
            if len(ch) == 1:
                return self._emit_numpy_expr(ch[0])
            op = "*" if str(ch[0].data) == "multiplication_mul" else "/"
            return f"({self._emit_numpy_expr(ch[0].children[0])} {op} {self._emit_numpy_expr(ch[1])})"
        if rule == "unary":
            if len(ch) == 1:
                return self._emit_numpy_expr(ch[0])
            if str(ch[0].data) == "unary_not":
                return f"np.logical_not({self._emit_numpy_expr(ch[1])})"
            return f"(-({self._emit_numpy_expr(ch[1])}))"
        if rule in ("member", "primary", "paren_expr", "literal"):
            return self._emit_numpy_expr(ch[0])
        if rule == "member_dot":
            pname = str(ch[1].value)
            return f"_p[{self._op_idx[pname]}]"
        if rule == "ident":
            name = str(ch[0].value)
            return f"_f[{self._feat_idx[name]}]"
        raise ValueError(f"Unsupported CEL AST rule: {rule}")

    def _emit_c_expr(self, node: Any, row_mode: bool = False) -> str:
        """Emit pure C99 scalar expression using `(double)` feature loads for IEEE-754 celpy parity."""
        if isinstance(node, Token):
            if node.type == "BOOL_LIT":
                return "1" if str(node.value) == "true" else "0"
            if node.type == "INT_LIT":
                return f"({str(node.value)})"
            if node.type == "FLOAT_LIT":
                return f"({str(node.value)})"
            raise ValueError(f"Unsupported CEL token: {node!r}")

        rule = str(node.data)
        ch = node.children
        if rule == "expr":
            if len(ch) == 1:
                return self._emit_c_expr(ch[0], row_mode=row_mode)
            c, t, e = (self._emit_c_expr(x, row_mode=row_mode) for x in ch)
            return f"(({c}) ? ({t}) : ({e}))"
        if rule == "conditionalor":
            return "(" + " || ".join(self._emit_c_expr(c, row_mode=row_mode) for c in ch) + ")" if len(ch) > 1 else self._emit_c_expr(ch[0], row_mode=row_mode)
        if rule == "conditionaland":
            return "(" + " && ".join(self._emit_c_expr(c, row_mode=row_mode) for c in ch) + ")" if len(ch) > 1 else self._emit_c_expr(ch[0], row_mode=row_mode)
        if rule == "relation":
            if len(ch) == 1:
                return self._emit_c_expr(ch[0], row_mode=row_mode)
            op_map = {
                "relation_ge": ">=", "relation_gt": ">", "relation_le": "<=",
                "relation_lt": "<", "relation_eq": "==", "relation_ne": "!=",
            }
            return f"({self._emit_c_expr(ch[0].children[0], row_mode=row_mode)} {op_map[str(ch[0].data)]} {self._emit_c_expr(ch[1], row_mode=row_mode)})"
        if rule == "addition":
            if len(ch) == 1:
                return self._emit_c_expr(ch[0], row_mode=row_mode)
            op = "+" if str(ch[0].data) == "addition_add" else "-"
            return f"({self._emit_c_expr(ch[0].children[0], row_mode=row_mode)} {op} {self._emit_c_expr(ch[1], row_mode=row_mode)})"
        if rule == "multiplication":
            if len(ch) == 1:
                return self._emit_c_expr(ch[0], row_mode=row_mode)
            op = "*" if str(ch[0].data) == "multiplication_mul" else "/"
            return f"({self._emit_c_expr(ch[0].children[0], row_mode=row_mode)} {op} {self._emit_c_expr(ch[1], row_mode=row_mode)})"
        if rule == "unary":
            if len(ch) == 1:
                return self._emit_c_expr(ch[0], row_mode=row_mode)
            if str(ch[0].data) == "unary_not":
                return f"(!({self._emit_c_expr(ch[1], row_mode=row_mode)}))"
            return f"(-({self._emit_c_expr(ch[1], row_mode=row_mode)}))"
        if rule in ("member", "primary", "paren_expr", "literal"):
            return self._emit_c_expr(ch[0], row_mode=row_mode)
        if rule == "member_dot":
            pname = str(ch[1].value)
            return f"op_{self._op_idx[pname]}"
        if rule == "ident":
            idx = self._feat_idx[str(ch[0].value)]
            return f"((double)row[{idx}])" if row_mode else f"((double)c_{idx}[i])"
        raise ValueError(f"Unsupported CEL AST rule: {rule}")

    @property
    def is_c_compiled(self) -> bool:
        return self._c_lib is not None

    def compile_c(
        self,
        cache_dir: str | Path | None = None,
        use_openmp: bool = False,
        force_rebuild: bool = False,
    ) -> Path:
        """JIT-compile this CEL AST to a native C99 shared library (`gcc -O3 -march=native`).

        Cached on disk by SHA-256 of `(cel_expr, use_openmp)`. Operating-point thresholds
        `op.*` are passed at runtime — changing thresholds requires ZERO recompilation!
        """
        cdir = Path(cache_dir) if cache_dir is not None else _DEFAULT_SO_CACHE
        cdir.mkdir(parents=True, exist_ok=True)
        tag = hashlib.sha256(f"v2|{int(use_openmp)}|{self.cel_expr}".encode("utf-8")).hexdigest()[:16]
        so_path = cdir / f"cel_{tag}.so"
        c_path = cdir / f"cel_{tag}.c"

        col_expr = self._emit_c_expr(self.ast, row_mode=False)
        row_expr = self._emit_c_expr(self.ast, row_mode=True)
        op_decls = "\n".join(f"  const double op_{i} = op_vals[{i}];" for i in range(len(self.op_params)))
        col_decls = "\n".join(f"  const float* __restrict__ c_{i} = cols[{i}];" for i in range(len(self.feature_names)))
        omp_pragma = "#pragma omp parallel for schedule(static) if(n >= 4096)" if use_openmp else ""

        c_src = f"""#include <stddef.h>
#include <stdint.h>

void cel_eval_cols(
    const float* const* cols,
    int n,
    const double* __restrict__ op_vals,
    int64_t* __restrict__ out) {{
{op_decls}
{col_decls}
  {omp_pragma}
  for (int i = 0; i < n; ++i) {{
    out[i] = ({col_expr}) ? 1 : 0;
  }}
}}

void cel_eval_rowmajor(
    const float* __restrict__ mat,
    int n,
    int stride,
    const double* __restrict__ op_vals,
    int64_t* __restrict__ out) {{
{op_decls}
  {omp_pragma}
  for (int i = 0; i < n; ++i) {{
    const float* __restrict__ row = mat + (size_t)i * (size_t)stride;
    out[i] = ({row_expr}) ? 1 : 0;
  }}
}}

void cel_eval_confusion_rowmajor(
    const float* __restrict__ mat,
    int n,
    int stride,
    const int64_t* __restrict__ y_true,
    const double* __restrict__ op_vals,
    int64_t* __restrict__ counts4) {{
{op_decls}
  int64_t tp = 0, fp = 0, fn = 0, tn = 0;
  for (int i = 0; i < n; ++i) {{
    const float* __restrict__ row = mat + (size_t)i * (size_t)stride;
    int pred = ({row_expr}) ? 1 : 0;
    int yt = (int)y_true[i];
    if (pred) {{
      if (yt) tp++; else fp++;
    }} else {{
      if (yt) fn++; else tn++;
    }}
  }}
  counts4[0] = tp;
  counts4[1] = fp;
  counts4[2] = fn;
  counts4[3] = tn;
}}
"""
        self._c_src = c_src
        if force_rebuild or not so_path.exists():
            c_path.write_text(c_src, encoding="utf-8")
            cmd = ["gcc", "-O3", "-march=native", "-shared", "-fPIC"]
            if use_openmp:
                cmd.append("-fopenmp")
            cmd.extend([str(c_path), "-o", str(so_path)])
            subprocess.run(cmd, check=True)

        lib = ctypes.CDLL(str(so_path))
        lib.cel_eval_cols.argtypes = [
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.cel_eval_cols.restype = None

        lib.cel_eval_rowmajor.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.cel_eval_rowmajor.restype = None

        lib.cel_eval_confusion_rowmajor.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.cel_eval_confusion_rowmajor.restype = None

        self._c_lib = lib
        self._c_so_path = so_path
        return so_path

    def pack_score_matrix(self, scores_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Pack `scores_dict` into a contiguous `[N, Q]` float32 matrix ordered by `self.feature_names`."""
        cols = [np.asarray(scores_dict[k], dtype=np.float32) for k in self.feature_names]
        return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)

    def eval_c_matrix(
        self,
        score_matrix: np.ndarray,
        op_params: dict[str, float] | np.ndarray,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Zero-allocation native C evaluation directly on `[N, Q]` float32 matrix."""
        if self._c_lib is None:
            self.compile_c()
        assert self._c_lib is not None
        mat = np.ascontiguousarray(score_matrix, dtype=np.float32)
        n, stride = mat.shape
        if isinstance(op_params, np.ndarray):
            op_arr = np.ascontiguousarray(op_params, dtype=np.float64)
        else:
            op_arr = np.asarray([float(op_params[k]) for k in self.op_params], dtype=np.float64)
        res = out if (out is not None and out.shape == (n,) and out.dtype == np.int64) else np.empty(n, dtype=np.int64)
        self._c_lib.cel_eval_rowmajor(
            mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            stride,
            op_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        return res

    def eval_c(
        self,
        scores_dict: dict[str, np.ndarray],
        op_params: dict[str, float],
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Native C evaluation directly over column arrays in `scores_dict` (zero matrix copy)."""
        if self._c_lib is None:
            self.compile_c()
        assert self._c_lib is not None
        cols = [np.ascontiguousarray(scores_dict[k], dtype=np.float32) for k in self.feature_names]
        n = len(cols[0]) if cols else len(next(iter(scores_dict.values())))
        ptr_arr = (ctypes.POINTER(ctypes.c_float) * len(cols))(
            *(c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for c in cols)
        )
        op_arr = np.asarray([float(op_params[k]) for k in self.op_params], dtype=np.float64)
        res = out if (out is not None and out.shape == (n,) and out.dtype == np.int64) else np.empty(n, dtype=np.int64)
        self._c_lib.cel_eval_cols(
            ptr_arr,
            n,
            op_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        return res

    def eval_numpy_compiled(self, scores_dict: dict[str, np.ndarray], op_params: dict[str, float]) -> np.ndarray:
        """Fused Python-bytecode vectorized NumPy evaluation (zero closure-tree dispatch)."""
        f_list = [scores_dict[k] for k in self.feature_names]
        p_list = [float(op_params[k]) for k in self.op_params]
        out = eval(self._py_code, {"np": np, "_f": f_list, "_p": p_list})  # noqa: S307
        if np.ndim(out) == 0:
            n = len(f_list[0]) if f_list else len(next(iter(scores_dict.values())))
            return np.full(n, 1 if bool(out) else 0, dtype=np.int64)
        return np.asarray(out, dtype=np.bool_).astype(np.int64)

    def eval_fast(self, scores_dict: dict[str, np.ndarray], op_params: dict[str, float]) -> np.ndarray:
        """Vectorized NumPy closure-tree evaluation over N samples."""
        out = self._compiled_fn(scores_dict, op_params)
        if np.ndim(out) == 0:
            n = len(next(iter(scores_dict.values())))
            return np.full(n, 1 if bool(out) else 0, dtype=np.int64)
        return np.asarray(out, dtype=np.bool_).astype(np.int64)

    def eval_celpy(
        self,
        scores_dict: dict[str, np.ndarray],
        op_params: dict[str, float],
    ) -> tuple[np.ndarray, float]:
        """Ground-truth `cel-python` row-by-row evaluation with `op` MapType."""
        n = len(next(iter(scores_dict.values())))
        op_map = celpy.celtypes.MapType(
            {k: celpy.celtypes.DoubleType(float(v)) for k, v in op_params.items()}
        )
        preds = np.empty(n, dtype=np.int64)
        fnames = self.feature_names
        cols = [scores_dict[k] for k in fnames]

        t0 = time.perf_counter()
        for i in range(n):
            act: dict[str, Any] = {self.param_map_name: op_map}
            for k, col in zip(fnames, cols):
                act[k] = celpy.celtypes.DoubleType(float(col[i]))
            preds[i] = 1 if bool(self.prog.evaluate(act)) else 0
        ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / max(n, 1)
        return preds, ms_per_sample

    def verify_exact(
        self,
        scores_dict: dict[str, np.ndarray],
        op_params: dict[str, float],
    ) -> tuple[np.ndarray, float]:
        """Assert 100% bit-exact parity across all compiled tiers and `cel-python`."""
        exact, ms = self.eval_celpy(scores_dict, op_params)
        for tag, pred in [
            ("eval_fast", self.eval_fast(scores_dict, op_params)),
            ("eval_numpy_compiled", self.eval_numpy_compiled(scores_dict, op_params)),
        ]:
            diff = int(np.sum(pred != exact))
            if diff != 0:
                raise AssertionError(f"{tag} parity mismatch ({diff}/{len(exact)}) on: {self.cel_expr}")
        if self._c_lib is not None:
            c_pred = self.eval_c(scores_dict, op_params)
            diff = int(np.sum(c_pred != exact))
            if diff != 0:
                raise AssertionError(f"eval_c parity mismatch ({diff}/{len(exact)}) on: {self.cel_expr}")
        return exact, ms


def _score_from_counts(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
    objective: str = "max_f1",
    target_p: float = 0.95,
    target_r: float = 0.90,
    beta: float = 1.0,
) -> float:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) else 0.0
    np_ = tn / (tn + fn) if (tn + fn) else 0.0
    nr_ = tn / (tn + fp) if (tn + fp) else 0.0
    nf1 = (2.0 * np_ * nr_ / (np_ + nr_)) if (np_ + nr_) else 0.0
    macro_f1 = 0.5 * (f1 + nf1)

    if objective == "max_f1":
        return f1 + 1e-3 * macro_f1 + 1e-5 * p
    if objective == "f_beta":
        b2 = beta * beta
        fb = ((1.0 + b2) * p * r / (b2 * p + r)) if (b2 * p + r) else 0.0
        return fb + 1e-3 * macro_f1
    if objective == "high_precision":
        if tp > 0 and p >= target_p:
            return 2.0 + r + 0.05 * p + 1e-3 * macro_f1
        f05 = (1.25 * p * r / (0.25 * p + r)) if (0.25 * p + r) else 0.0
        return p + 0.5 * f05 - 0.5 * max(0.0, target_p - p)
    if objective == "high_recall":
        if tp > 0 and r >= target_r:
            return 2.0 + p + 0.05 * r + 1e-3 * macro_f1
        f2 = (5.0 * p * r / (4.0 * p + r)) if (4.0 * p + r) else 0.0
        return r + 0.5 * f2 - 0.5 * max(0.0, target_r - r)
    raise ValueError(f"Unknown objective: {objective}")


def score_operating_point(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    objective: str = "max_f1",
    target_p: float = 0.95,
    target_r: float = 0.90,
    beta: float = 1.0,
) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return _score_from_counts(tp, fp, fn, tn, objective=objective, target_p=target_p, target_r=target_r, beta=beta)


def _candidate_grid(bound: ParamBound, scores_dict: dict[str, np.ndarray], max_points: int = 80) -> np.ndarray:
    pts = [np.linspace(bound.low, bound.high, 41)]
    all_vals = np.concatenate([v for v in scores_dict.values()])
    in_range = all_vals[(all_vals >= bound.low) & (all_vals <= bound.high)]
    if len(in_range) > 0:
        pts.append(np.quantile(in_range, np.linspace(0.02, 0.995, 45)))
    if bound.high >= 0.95:
        pts.append(np.array([0.91, 0.93, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 1.001]))
    grid = np.unique(np.clip(np.concatenate(pts), bound.low, bound.high))
    if len(grid) > max_points:
        idx = np.linspace(0, len(grid) - 1, max_points).round().astype(int)
        grid = np.unique(grid[idx])
    return grid


def optimize_thresholds(
    cel: ParameterizedCEL,
    scores_dict: dict[str, np.ndarray],
    y_true: np.ndarray,
    bounds: dict[str, ParamBound] | None = None,
    objective: str = "max_f1",
    target_p: float = 0.95,
    target_r: float = 0.90,
    beta: float = 1.0,
    shrinkage: float = 0.0,
    n_restarts: int = 8,
    max_passes: int = 5,
    seed: int = 42,
) -> tuple[dict[str, float], float]:
    """Multi-start coordinate ascent over `cel.op_params` (auto-accelerated via C if compiled)."""
    bounds = bounds or {}
    pnames = cel.op_params
    pbounds = {k: bounds.get(k, ParamBound(0.05, 1.001)) for k in pnames}
    grids = {k: _candidate_grid(pbounds[k], scores_dict) for k in pnames}
    groups: dict[str, list[str]] = {}
    for k in pnames:
        groups.setdefault(pbounds[k].group, []).append(k)

    use_c = cel.is_c_compiled and cel._c_lib is not None
    if use_c:
        mat = cel.pack_score_matrix(scores_dict)
        y_c = np.ascontiguousarray(y_true, dtype=np.int64)
        n_rows, stride = mat.shape
        mat_ptr = mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        y_ptr = y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        op_buf = (ctypes.c_double * len(pnames))()
        cnt_buf = (ctypes.c_int64 * 4)()
        c_fn = cel._c_lib.cel_eval_confusion_rowmajor

        def eval_obj(params: dict[str, float]) -> float:
            for idx_k, k in enumerate(pnames):
                op_buf[idx_k] = params[k]
            c_fn(mat_ptr, n_rows, stride, y_ptr, op_buf, cnt_buf)
            val = _score_from_counts(
                cnt_buf[0], cnt_buf[1], cnt_buf[2], cnt_buf[3],
                objective=objective, target_p=target_p, target_r=target_r, beta=beta,
            )
            if shrinkage > 0.0:
                pen = sum(float(np.std([params[k] for k in ks])) for ks in groups.values() if len(ks) > 1)
                val -= shrinkage * pen
            return val
    else:
        def eval_obj(params: dict[str, float]) -> float:
            preds = cel.eval_numpy_compiled(scores_dict, params)
            val = score_operating_point(y_true, preds, objective=objective, target_p=target_p, target_r=target_r, beta=beta)
            if shrinkage > 0.0:
                pen = sum(float(np.std([params[k] for k in ks])) for ks in groups.values() if len(ks) > 1)
                val -= shrinkage * pen
            return val

    rng = np.random.default_rng(seed)
    starts: list[dict[str, float]] = []
    best_u_val, best_u = -1e9, None
    for q in np.linspace(0.05, 0.99, 30):
        cand = {k: float(grids[k][min(int(q * (len(grids[k]) - 1)), len(grids[k]) - 1)]) for k in pnames}
        v = eval_obj(cand)
        if v > best_u_val:
            best_u_val, best_u = v, cand
    assert best_u is not None
    starts.append(best_u)
    for q in (0.35, 0.55, 0.75, 0.90):
        starts.append({
            k: float(pbounds[k].init) if pbounds[k].init is not None else float(grids[k][min(int(q * (len(grids[k]) - 1)), len(grids[k]) - 1)])
            for k in pnames
        })
    for _ in range(max(0, n_restarts - len(starts))):
        starts.append({k: float(rng.choice(grids[k])) for k in pnames})

    best_val, best_params = -1e9, dict(starts[0])
    for s_idx, init_p in enumerate(starts[:n_restarts]):
        cur = dict(init_p)
        cur_val = eval_obj(cur)
        order = list(pnames)
        if s_idx > 0:
            rng.shuffle(order)
        for _ in range(max_passes):
            improved = False
            for k in order:
                bk_v, bk_obj = cur[k], cur_val
                for cand_v in grids[k]:
                    cur[k] = float(cand_v)
                    v = eval_obj(cur)
                    if v > bk_obj + 1e-12:
                        bk_obj, bk_v = v, float(cand_v)
                cur[k] = bk_v
                if bk_obj > cur_val + 1e-12:
                    cur_val = bk_obj
                    improved = True
            if not improved:
                break
        if cur_val > best_val + 1e-12:
            best_val, best_params = cur_val, dict(cur)
    return {k: round(float(v), 4) for k, v in best_params.items()}, float(best_val)


def optimize_thresholds_cv(
    cel: ParameterizedCEL,
    scores_dict: dict[str, np.ndarray],
    y_true: np.ndarray,
    bounds: dict[str, ParamBound] | None = None,
    objective: str = "max_f1",
    target_p: float = 0.95,
    target_r: float = 0.90,
    beta: float = 1.0,
    shrinkage_grid: tuple[float, ...] = (0.0, 0.05, 0.2, 0.6),
    n_folds: int = 5,
) -> tuple[dict[str, float], float, float]:
    """Select parameter-dispersion shrinkage via stratified K-fold CV on Eval, then refit."""
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    folds = np.zeros(len(y_true), dtype=np.int64)
    folds[pos_idx] = np.arange(len(pos_idx)) % n_folds
    folds[neg_idx] = np.arange(len(neg_idx)) % n_folds

    best_sh, best_cv = shrinkage_grid[0], -1e9
    for sh in shrinkage_grid:
        oof = np.zeros(len(y_true), dtype=np.int64)
        for f in range(n_folds):
            vm = folds == f
            pf, _ = optimize_thresholds(
                cel, {k: v[~vm] for k, v in scores_dict.items()}, y_true[~vm],
                bounds=bounds, objective=objective, target_p=target_p, target_r=target_r,
                beta=beta, shrinkage=sh, n_restarts=5, max_passes=3, seed=42 + f,
            )
            oof[vm] = cel.eval_fast({k: v[vm] for k, v in scores_dict.items()}, pf)
        sc = score_operating_point(y_true, oof, objective=objective, target_p=target_p, target_r=target_r, beta=beta)
        if sc > best_cv + 1e-12:
            best_cv, best_sh = sc, sh

    final_p, _ = optimize_thresholds(
        cel, scores_dict, y_true, bounds=bounds, objective=objective,
        target_p=target_p, target_r=target_r, beta=beta, shrinkage=best_sh,
        n_restarts=10, max_passes=5, seed=42,
    )
    return final_p, best_sh, float(best_cv)
