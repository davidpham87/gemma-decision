"""Parameterized CEL Decision Tree Compiler (Single Data IR -> NumPy Bytecode & Native C99)
and Operating-Point Threshold Optimizer.

Rich Hickey decomplecting applied:
  - Single validated Lark AST -> immutable tuple Data IR (`_lower_ast`), replacing 3 duplicated walkers.
  - Frozen `ParamBound` & immutable `_CompiledCKernel` with thread-safe atomic `.so` compilation.
  - `param_map_name` included in SHA-256 `.so` cache key (zero collision hazard).
  - Clean `make_confusion_counter(...)` seam sealing C-FFI pointers from `optimize_thresholds`.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import celpy
import numpy as np
from lark import Token, Tree

_DEFAULT_SO_CACHE = Path.home() / ".cache" / "gemma_decision" / "cel_so"

_REL_OPS = {
    "relation_ge": ">=",
    "relation_gt": ">",
    "relation_le": "<=",
    "relation_lt": "<",
    "relation_eq": "==",
    "relation_ne": "!=",
}


@dataclass(frozen=True)
class ParamBound:
    """Immutable search bounds and shrinkage group for a CEL `op.<param>` threshold."""

    low: float = 0.0
    high: float = 1.0
    init: float | None = None
    group: str = "positive"


@dataclass(frozen=True)
class _CompiledCKernel:
    lib: ctypes.CDLL
    so_path: Path
    c_src: str
    use_openmp: bool


# ---------------------------------------------------------------------------
# Pure CEL AST -> Immutable Tuple Data IR -> Code Emitters
# ---------------------------------------------------------------------------

def _is_param_map_ident(node: Any, param_map_name: str) -> bool:
    cur = node
    while isinstance(cur, Tree) and len(cur.children) == 1:
        if cur.data == "ident":
            tok = cur.children[0]
            return isinstance(tok, Token) and str(tok.value) == param_map_name
        cur = cur.children[0]
    return False


def _lower_ast(
    node: Any,
    param_map_name: str,
    feat_idx: dict[str, int],
    op_idx: dict[str, int],
) -> tuple[Any, ...]:
    """Lower a `cel-python` Lark AST once into a small, validated, immutable tuple IR."""
    if isinstance(node, Token):
        if node.type == "BOOL_LIT":
            return ("bool", str(node.value) == "true")
        if node.type == "INT_LIT":
            return ("int", int(str(node.value)))
        if node.type == "FLOAT_LIT":
            return ("float", float(str(node.value)))
        raise ValueError(f"Unsupported CEL token: {node!r}")

    rule = str(node.data)
    ch = node.children

    if rule == "expr":
        if len(ch) == 1:
            return _lower_ast(ch[0], param_map_name, feat_idx, op_idx)
        if len(ch) == 3:
            return (
                "cond",
                _lower_ast(ch[0], param_map_name, feat_idx, op_idx),
                _lower_ast(ch[1], param_map_name, feat_idx, op_idx),
                _lower_ast(ch[2], param_map_name, feat_idx, op_idx),
            )
        raise ValueError(f"Unexpected expr arity: {len(ch)}")

    if rule in ("conditionalor", "conditionaland"):
        if len(ch) == 1:
            return _lower_ast(ch[0], param_map_name, feat_idx, op_idx)
        tag = "or" if rule == "conditionalor" else "and"
        return (tag, tuple(_lower_ast(c, param_map_name, feat_idx, op_idx) for c in ch))

    if rule == "relation":
        if len(ch) == 1:
            return _lower_ast(ch[0], param_map_name, feat_idx, op_idx)
        if len(ch) == 2 and isinstance(ch[0], Tree) and str(ch[0].data) in _REL_OPS:
            return (
                "bin",
                _REL_OPS[str(ch[0].data)],
                _lower_ast(ch[0].children[0], param_map_name, feat_idx, op_idx),
                _lower_ast(ch[1], param_map_name, feat_idx, op_idx),
            )
        raise ValueError(f"Unsupported relation node: {node!r}")

    if rule == "addition":
        if len(ch) == 1:
            return _lower_ast(ch[0], param_map_name, feat_idx, op_idx)
        op = "+" if str(ch[0].data) == "addition_add" else "-"
        return (
            "bin",
            op,
            _lower_ast(ch[0].children[0], param_map_name, feat_idx, op_idx),
            _lower_ast(ch[1], param_map_name, feat_idx, op_idx),
        )

    if rule == "multiplication":
        if len(ch) == 1:
            return _lower_ast(ch[0], param_map_name, feat_idx, op_idx)
        op = "*" if str(ch[0].data) == "multiplication_mul" else "/"
        return (
            "bin",
            op,
            _lower_ast(ch[0].children[0], param_map_name, feat_idx, op_idx),
            _lower_ast(ch[1], param_map_name, feat_idx, op_idx),
        )

    if rule == "unary":
        if len(ch) == 1:
            return _lower_ast(ch[0], param_map_name, feat_idx, op_idx)
        op = "not" if str(ch[0].data) == "unary_not" else "neg"
        return ("un", op, _lower_ast(ch[1], param_map_name, feat_idx, op_idx))

    if rule in ("member", "primary", "paren_expr", "literal"):
        return _lower_ast(ch[0], param_map_name, feat_idx, op_idx)

    if rule == "member_dot":
        if len(ch) == 2 and _is_param_map_ident(ch[0], param_map_name):
            pname = str(ch[1].value)
            if pname not in op_idx:
                op_idx[pname] = len(op_idx)
            return ("op", op_idx[pname])
        raise ValueError(f"Unsupported member_dot (expected {param_map_name}.<param>): {node!r}")

    if rule == "ident":
        name = str(ch[0].value)
        if name not in feat_idx:
            feat_idx[name] = len(feat_idx)
        return ("feat", feat_idx[name])

    raise ValueError(f"Unsupported CEL AST rule: {rule}")


def _emit_numpy_from_ir(ir: tuple[Any, ...]) -> str:
    tag = ir[0]
    if tag == "bool":
        return "True" if ir[1] else "False"
    if tag in ("int", "float"):
        return repr(ir[1])
    if tag == "feat":
        return f"_f[{ir[1]}]"
    if tag == "op":
        return f"_p[{ir[1]}]"
    if tag == "un":
        inner = _emit_numpy_from_ir(ir[2])
        return f"np.logical_not({inner})" if ir[1] == "not" else f"(-({inner}))"
    if tag == "bin":
        return f"({_emit_numpy_from_ir(ir[2])} {ir[1]} {_emit_numpy_from_ir(ir[3])})"
    if tag == "and":
        return "(" + " & ".join(_emit_numpy_from_ir(x) for x in ir[1]) + ")"
    if tag == "or":
        return "(" + " | ".join(_emit_numpy_from_ir(x) for x in ir[1]) + ")"
    if tag == "cond":
        return f"np.where({_emit_numpy_from_ir(ir[1])}, {_emit_numpy_from_ir(ir[2])}, {_emit_numpy_from_ir(ir[3])})"
    raise ValueError(f"Unknown IR tag: {tag}")


def _emit_c_from_ir(ir: tuple[Any, ...], row_mode: bool = False) -> str:
    tag = ir[0]
    if tag == "bool":
        return "1" if ir[1] else "0"
    if tag in ("int", "float"):
        return f"({repr(ir[1])})"
    if tag == "feat":
        return f"((double)row[{ir[1]}])" if row_mode else f"((double)c_{ir[1]}[i])"
    if tag == "op":
        return f"op_{ir[1]}"
    if tag == "un":
        inner = _emit_c_from_ir(ir[2], row_mode=row_mode)
        return f"(!({inner}))" if ir[1] == "not" else f"(-({inner}))"
    if tag == "bin":
        return f"({_emit_c_from_ir(ir[2], row_mode=row_mode)} {ir[1]} {_emit_c_from_ir(ir[3], row_mode=row_mode)})"
    if tag == "and":
        return "(" + " && ".join(_emit_c_from_ir(x, row_mode=row_mode) for x in ir[1]) + ")"
    if tag == "or":
        return "(" + " || ".join(_emit_c_from_ir(x, row_mode=row_mode) for x in ir[1]) + ")"
    if tag == "cond":
        c = _emit_c_from_ir(ir[1], row_mode=row_mode)
        t = _emit_c_from_ir(ir[2], row_mode=row_mode)
        e = _emit_c_from_ir(ir[3], row_mode=row_mode)
        return f"(({c}) ? ({t}) : ({e}))"
    raise ValueError(f"Unknown IR tag: {tag}")


class ParameterizedCEL:
    """CEL expression with auto-discovered `op.<param>` operating thresholds.

    Execution tiers (all 100% bit-exact against `cel-python`):
      1. `eval_celpy`:            Pure `cel-python` interpreter (ground-truth verifier)
      2. `eval_numpy_compiled` / `eval_fast`: Fused Python-bytecode vectorized NumPy expression
      3. `eval_c` / `eval_c_matrix`: Native C99 JIT-compiled shared library (`gcc -O3 -march=native`)
    """

    def __init__(self, cel_expr: str, param_map_name: str = "op") -> None:
        self.cel_expr = cel_expr
        self.param_map_name = param_map_name
        self.env = celpy.Environment()
        self.ast = self.env.compile(cel_expr)
        self.prog = self.env.program(self.ast)

        feat_idx: dict[str, int] = {}
        op_idx: dict[str, int] = {}
        self._ir = _lower_ast(self.ast, param_map_name, feat_idx, op_idx)
        self._feat_idx = feat_idx
        self._op_idx = op_idx
        self.feature_names: list[str] = list(feat_idx.keys())
        self.op_params: list[str] = list(op_idx.keys())

        # Single flat vectorized NumPy expression compiled from IR
        self._py_expr_str = _emit_numpy_from_ir(self._ir)
        self._py_code = compile(self._py_expr_str, "<cel_numpy>", "eval")

        self._c_lock = threading.Lock()
        self._c_kernel: _CompiledCKernel | None = None

    @property
    def is_c_compiled(self) -> bool:
        return self._c_kernel is not None

    def compile_c(
        self,
        cache_dir: str | Path | None = None,
        use_openmp: bool = False,
        force_rebuild: bool = False,
    ) -> Path:
        """JIT-compile this CEL IR to a native C99 `.so` (atomic, SHA-256 disk-cached)."""
        cdir = Path(cache_dir) if cache_dir is not None else _DEFAULT_SO_CACHE
        cdir.mkdir(parents=True, exist_ok=True)
        tag = hashlib.sha256(
            f"v3|{self.param_map_name}|{int(use_openmp)}|{self.cel_expr}".encode("utf-8")
        ).hexdigest()[:16]
        so_path = cdir / f"cel_{tag}.so"
        c_path = cdir / f"cel_{tag}.c"

        col_expr = _emit_c_from_ir(self._ir, row_mode=False)
        row_expr = _emit_c_from_ir(self._ir, row_mode=True)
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
        with self._c_lock:
            if force_rebuild or not so_path.exists():
                pid = os.getpid()
                tmp_c = cdir / f"cel_{tag}_{pid}.tmp.c"
                tmp_so = cdir / f"cel_{tag}_{pid}.tmp.so"
                tmp_c.write_text(c_src, encoding="utf-8")
                cmd = ["gcc", "-O3", "-march=native", "-shared", "-fPIC"]
                if use_openmp:
                    cmd.append("-fopenmp")
                cmd.extend([str(tmp_c), "-o", str(tmp_so)])
                subprocess.run(cmd, check=True)
                os.replace(tmp_c, c_path)
                os.replace(tmp_so, so_path)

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

            self._c_kernel = _CompiledCKernel(lib=lib, so_path=so_path, c_src=c_src, use_openmp=use_openmp)
            return so_path

    def _ensure_c_kernel(self) -> _CompiledCKernel:
        k = self._c_kernel
        if k is None:
            self.compile_c()
            k = self._c_kernel
        assert k is not None
        return k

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
        kern = self._ensure_c_kernel()
        mat = np.ascontiguousarray(score_matrix, dtype=np.float32)
        n, stride = mat.shape
        if isinstance(op_params, np.ndarray):
            op_arr = np.ascontiguousarray(op_params, dtype=np.float64)
        else:
            op_arr = np.asarray([float(op_params[k]) for k in self.op_params], dtype=np.float64)
        res = out if (out is not None and out.shape == (n,) and out.dtype == np.int64) else np.empty(n, dtype=np.int64)
        kern.lib.cel_eval_rowmajor(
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
        """Native C evaluation directly over column arrays in `scores_dict`."""
        kern = self._ensure_c_kernel()
        cols = [np.ascontiguousarray(scores_dict[k], dtype=np.float32) for k in self.feature_names]
        n = len(cols[0]) if cols else len(next(iter(scores_dict.values())))
        ptr_arr = (ctypes.POINTER(ctypes.c_float) * len(cols))(
            *(c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for c in cols)
        )
        op_arr = np.asarray([float(op_params[k]) for k in self.op_params], dtype=np.float64)
        res = out if (out is not None and out.shape == (n,) and out.dtype == np.int64) else np.empty(n, dtype=np.int64)
        kern.lib.cel_eval_cols(
            ptr_arr,
            n,
            op_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        return res

    def eval_numpy_compiled(self, scores_dict: dict[str, np.ndarray], op_params: dict[str, float]) -> np.ndarray:
        """Fused Python-bytecode vectorized NumPy evaluation."""
        f_list = [scores_dict[k] for k in self.feature_names]
        p_list = [float(op_params[k]) for k in self.op_params]
        out = eval(self._py_code, {"np": np, "_f": f_list, "_p": p_list})  # noqa: S307
        if np.ndim(out) == 0:
            n = len(f_list[0]) if f_list else len(next(iter(scores_dict.values())))
            return np.full(n, 1 if bool(out) else 0, dtype=np.int64)
        return np.asarray(out, dtype=np.bool_).astype(np.int64)

    def eval_fast(self, scores_dict: dict[str, np.ndarray], op_params: dict[str, float]) -> np.ndarray:
        """Fast vectorized evaluation (uses C99 if compiled, otherwise fused NumPy bytecode)."""
        if self._c_kernel is not None:
            return self.eval_c(scores_dict, op_params)
        return self.eval_numpy_compiled(scores_dict, op_params)

    def make_confusion_counter(
        self,
        scores_dict: dict[str, np.ndarray],
        y_true: np.ndarray,
    ) -> Callable[[dict[str, float]], tuple[int, int, int, int]]:
        """Encapsulate C-FFI vs NumPy confusion counting cleanly behind one callable."""
        kern = self._c_kernel
        pnames = self.op_params
        if kern is not None:
            mat = self.pack_score_matrix(scores_dict)
            y_c = np.ascontiguousarray(y_true, dtype=np.int64)
            n_rows, stride = mat.shape
            mat_ptr = mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            y_ptr = y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            c_fn = kern.lib.cel_eval_confusion_rowmajor

            def _c_counter(params: dict[str, float]) -> tuple[int, int, int, int]:
                op_buf = (ctypes.c_double * len(pnames))(*(float(params[k]) for k in pnames))
                cnt_buf = (ctypes.c_int64 * 4)()
                c_fn(mat_ptr, n_rows, stride, y_ptr, op_buf, cnt_buf)
                return int(cnt_buf[0]), int(cnt_buf[1]), int(cnt_buf[2]), int(cnt_buf[3])

            return _c_counter

        def _np_counter(params: dict[str, float]) -> tuple[int, int, int, int]:
            preds = self.eval_numpy_compiled(scores_dict, params)
            tp = int(np.sum((y_true == 1) & (preds == 1)))
            fp = int(np.sum((y_true == 0) & (preds == 1)))
            fn = int(np.sum((y_true == 1) & (preds == 0)))
            tn = int(np.sum((y_true == 0) & (preds == 0)))
            return tp, fp, fn, tn

        return _np_counter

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
        np_pred = self.eval_numpy_compiled(scores_dict, op_params)
        diff = int(np.sum(np_pred != exact))
        if diff != 0:
            raise AssertionError(f"eval_numpy_compiled parity mismatch ({diff}/{len(exact)}) on: {self.cel_expr}")
        if self._c_kernel is not None:
            c_pred = self.eval_c(scores_dict, op_params)
            diff = int(np.sum(c_pred != exact))
            if diff != 0:
                raise AssertionError(f"eval_c parity mismatch ({diff}/{len(exact)}) on: {self.cel_expr}")
        return exact, ms


# ---------------------------------------------------------------------------
# Operating-Point Scoring & Coordinate-Ascent Threshold Optimization
# ---------------------------------------------------------------------------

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


def _apply_shrinkage(
    val: float,
    params: dict[str, float],
    groups: dict[str, list[str]],
    shrinkage: float,
) -> float:
    if shrinkage <= 0.0:
        return val
    pen = sum(float(np.std([params[k] for k in ks])) for ks in groups.values() if len(ks) > 1)
    return val - shrinkage * pen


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
    """Multi-start coordinate ascent over `cel.op_params` (auto-uses C99 kernel when compiled)."""
    bounds = bounds or {}
    pnames = cel.op_params
    pbounds = {k: bounds.get(k, ParamBound(0.05, 1.001)) for k in pnames}
    grids = {k: _candidate_grid(pbounds[k], scores_dict) for k in pnames}
    groups: dict[str, list[str]] = {}
    for k in pnames:
        groups.setdefault(pbounds[k].group, []).append(k)

    counter = cel.make_confusion_counter(scores_dict, y_true)

    def eval_obj(params: dict[str, float]) -> float:
        tp, fp, fn, tn = counter(params)
        val = _score_from_counts(tp, fp, fn, tn, objective=objective, target_p=target_p, target_r=target_r, beta=beta)
        return _apply_shrinkage(val, params, groups, shrinkage)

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
                    v = eval_obj({**cur, k: float(cand_v)})
                    if v > bk_obj + 1e-12:
                        bk_obj, bk_v = v, float(cand_v)
                if bk_obj > cur_val + 1e-12:
                    cur = {**cur, k: bk_v}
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


# ---------------------------------------------------------------------------
# XGBoost Booster -> ParameterizedCEL Transpiler (Zero XGBoost Import!)
# ---------------------------------------------------------------------------

def _xgb_node_to_cel(node: dict[str, Any], feat_map: dict[str, str]) -> str:
    if "leaf" in node:
        return f"({float(node['leaf']):.8f})"
    fname = feat_map.get(str(node["split"]), str(node["split"]))
    thresh = float(node["split_condition"])
    ch_by_id = {c["nodeid"]: c for c in node["children"]}
    yes_expr = _xgb_node_to_cel(ch_by_id[node["yes"]], feat_map)
    no_expr = _xgb_node_to_cel(ch_by_id[node["no"]], feat_map)
    return f"(({fname} < {thresh:.8f}) ? {yes_expr} : {no_expr})"


def xgboost_to_cel(
    booster: Any,
    feature_names: list[str] | tuple[str, ...],
    param_name: str = "t_score",
    param_map_name: str = "op",
) -> tuple[str, float]:
    """Transpile a trained XGBoost binary `Booster` into a valid `ParameterizedCEL` expression.

    Zero `xgboost` import required (uses duck-typed `get_dump(dump_format="json")` and
    `save_config()`). Returns `(cel_expr, base_margin)` where:
      `((tree_0) + (tree_1) + ... + (tree_{M-1})) >= op.t_score`
    matches `(booster.predict(dmat, output_margin=True) - base_margin) >= op.t_score`
    with 0-diff parity against both XGBoost C++ and `cel-python`.
    """
    import json

    feat_map = {f"f{i}": name for i, name in enumerate(feature_names)}
    for name in feature_names:
        feat_map[name] = name
    dumps = booster.get_dump(dump_format="json")
    tree_exprs = [_xgb_node_to_cel(json.loads(d), feat_map) for d in dumps]
    sum_expr = " + ".join(tree_exprs) if len(tree_exprs) > 1 else tree_exprs[0]

    cfg = json.loads(booster.save_config())
    raw_base = cfg["learner"]["learner_model_param"]["base_score"]
    if isinstance(raw_base, str):
        raw_base = raw_base.strip("[]")
    p0 = float(raw_base)
    base_margin = float(np.log(p0 / (1.0 - p0))) if 0.0 < p0 < 1.0 else 0.0
    return f"({sum_expr}) >= {param_map_name}.{param_name}", base_margin

