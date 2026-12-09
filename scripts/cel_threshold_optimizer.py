#!/usr/bin/env python3
"""First-class Parameterized CEL Compiler & Operating-Point Threshold Optimizer.

Compiles ANY boolean CEL expression containing operating-point threshold parameters
(referenced via the CEL map `op.<param_name>`, e.g., `s_obscene >= op.t_obscene`)
directly from `cel-python`'s Lark AST into:
  1. A fast vectorized NumPy evaluator (~10,000x faster than row-by-row celpy)
     with ZERO hand-written shadow lambdas.
  2. A bit-exact `cel-python` runtime verifier (`verify_exact`) guaranteeing 0 mismatches.
  3. An automatic multi-start, data-driven coordinate-ascent optimizer supporting
     arbitrary operating-point objectives:
       - `max_f1`          (Balanced operating point)
       - `high_precision`  (Auto-block: maximize Recall s.t. Precision >= target_p)
       - `high_recall`     (Triage queue: maximize Precision s.t. Recall >= target_r)
       - `f_beta`          (Generalized F_beta)
     with optional stratified K-fold Eval-CV shrinkage to prevent overfitting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import celpy
import numpy as np
from lark import Token, Tree


@dataclass
class ParamBound:
    low: float = 0.0
    high: float = 1.0
    init: float | None = None
    group: str = "positive"  # "positive" (higher -> stricter) or "veto" (higher -> looser)


class ParameterizedCEL:
    """CEL expression with automatically discovered `op.<param>` operating thresholds."""

    def __init__(self, cel_expr: str, param_map_name: str = "op") -> None:
        self.cel_expr = cel_expr
        self.param_map_name = param_map_name
        self.env = celpy.Environment()
        self.ast = self.env.compile(cel_expr)
        self.prog = self.env.program(self.ast)

        op_params: list[str] = []
        features: list[str] = []
        self._compiled_fn = self._compile_node(self.ast, op_params, features)
        # Preserve deterministic first-seen order
        self.op_params: list[str] = list(dict.fromkeys(op_params))
        self.feature_names: list[str] = list(dict.fromkeys(features))

    def _is_param_map_ident(self, node: Any) -> bool:
        """Return True iff `node` resolves to bare `ident(self.param_map_name)`."""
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
            raise ValueError(f"Unsupported member_dot (expected {self.param_map_name}.<param>): {node!r}")

        if rule == "ident":
            name = str(ch[0].value)
            features.append(name)
            return lambda f, p, k=name: f[k]

        raise ValueError(f"Unsupported CEL AST rule: {rule}")

    def eval_fast(self, scores_dict: dict[str, np.ndarray], op_params: dict[str, float]) -> np.ndarray:
        """Vectorized evaluation over N samples using the compiled CEL AST."""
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
        """Ground-truth row-by-row evaluation using `cel-python` with `op` MapType."""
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
        ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / n
        return preds, ms_per_sample

    def verify_exact(
        self,
        scores_dict: dict[str, np.ndarray],
        op_params: dict[str, float],
    ) -> tuple[np.ndarray, float]:
        """Assert 100% bit-exact parity between vectorized AST and `cel-python`."""
        fast = self.eval_fast(scores_dict, op_params)
        exact, ms = self.eval_celpy(scores_dict, op_params)
        mismatches = int(np.sum(fast != exact))
        if mismatches != 0:
            raise AssertionError(
                f"CEL AST parity mismatch ({mismatches} / {len(fast)} diffs) on expr: {self.cel_expr}"
            )
        return exact, ms


# ---------------------------------------------------------------------------
# Operating-Point Objectives
# ---------------------------------------------------------------------------

def fast_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fp, fn, tn


def score_operating_point(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    objective: str = "max_f1",
    target_p: float = 0.95,
    target_r: float = 0.90,
    beta: float = 1.0,
) -> float:
    """Scalar objective for an operating point on (y_true, y_pred)."""
    tp, fp, fn, tn = fast_confusion(y_true, y_pred)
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
        # Feasible region: Precision >= target_p (and tp > 0) -> maximize Recall (+ small P bonus)
        if tp > 0 and p >= target_p:
            return 2.0 + r + 0.05 * p + 1e-3 * macro_f1
        # Smooth climb toward precision target when infeasible
        b2 = 0.25  # F0.5
        f05 = ((1.0 + b2) * p * r / (b2 * p + r)) if (b2 * p + r) else 0.0
        return p + 0.5 * f05 - 0.5 * max(0.0, target_p - p)

    if objective == "high_recall":
        # Feasible region: Recall >= target_r -> maximize Precision (+ small R bonus)
        if tp > 0 and r >= target_r:
            return 2.0 + p + 0.05 * r + 1e-3 * macro_f1
        # Smooth climb toward recall target when infeasible
        b2 = 4.0  # F2
        f2 = ((1.0 + b2) * p * r / (b2 * p + r)) if (b2 * p + r) else 0.0
        return r + 0.5 * f2 - 0.5 * max(0.0, target_r - r)

    raise ValueError(f"Unknown objective: {objective}")


# ---------------------------------------------------------------------------
# Automatic Data-Driven Coordinate Ascent Optimizer for CEL Thresholds
# ---------------------------------------------------------------------------

def _candidate_grid_for_param(
    pname: str,
    bound: ParamBound,
    scores_dict: dict[str, np.ndarray],
    max_points: int = 80,
) -> np.ndarray:
    """Build exact data-driven cutpoints (quantiles + linear grid) in [low, high]."""
    pts = [np.linspace(bound.low, bound.high, 41)]
    # Add empirical quantiles across all features so clustered score ranges (e.g. [0.85, 0.999])
    # get fine resolution automatically!
    all_vals = np.concatenate([v for v in scores_dict.values()])
    in_range = all_vals[(all_vals >= bound.low) & (all_vals <= bound.high)]
    if len(in_range) > 0:
        qs = np.quantile(in_range, np.linspace(0.02, 0.995, 45))
        pts.append(qs)
    # Add fine top-end points (critical for high-precision zero-shot scores near 0.9-1.0)
    if bound.high >= 0.95:
        pts.append(np.array([0.91, 0.93, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.995, 0.999, 1.001]))
    grid = np.unique(np.clip(np.concatenate(pts), bound.low, bound.high))
    if len(grid) > max_points:
        idx = np.linspace(0, len(grid) - 1, max_points).round().astype(int)
        grid = np.unique(grid[idx])
    return grid


def optimize_cel_thresholds(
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
    """Optimize all `op.<param>` thresholds in `cel` via multi-start coordinate ascent.

    Args:
        cel: Compiled `ParameterizedCEL`.
        scores_dict: Feature name -> [N] float array on the tuning split (e.g., Eval).
        y_true: [N] binary ground truth on the tuning split.
        bounds: Optional per-parameter `ParamBound`. Missing params default to [0.05, 1.001].
        objective: `"max_f1"`, `"high_precision"`, `"high_recall"`, or `"f_beta"`.
        shrinkage: Optional L2 penalty on parameter spread within each parameter group
                   to prevent high-DOF overfitting on small Eval splits.
    """
    bounds = bounds or {}
    pnames = cel.op_params
    pbounds = {k: bounds.get(k, ParamBound(0.05, 1.001)) for k in pnames}
    grids = {k: _candidate_grid_for_param(k, pbounds[k], scores_dict) for k in pnames}

    # Group parameters for optional dispersion shrinkage
    groups: dict[str, list[str]] = {}
    for k in pnames:
        groups.setdefault(pbounds[k].group, []).append(k)

    def eval_obj(params: dict[str, float]) -> float:
        preds = cel.eval_fast(scores_dict, params)
        val = score_operating_point(
            y_true, preds, objective=objective, target_p=target_p, target_r=target_r, beta=beta
        )
        if shrinkage > 0.0:
            pen = 0.0
            for grp_keys in groups.values():
                if len(grp_keys) > 1:
                    arr = np.array([params[k] for k in grp_keys], dtype=np.float64)
                    pen += float(np.std(arr))
            val -= shrinkage * pen
        return val

    # Deterministic structured restarts: uniform sweeps + random restarts
    rng = np.random.default_rng(seed)
    starts: list[dict[str, float]] = []
    for q in (0.35, 0.50, 0.65, 0.80, 0.90, 0.95):
        s: dict[str, float] = {}
        for k in pnames:
            g = grids[k]
            s[k] = float(pbounds[k].init) if pbounds[k].init is not None else float(g[min(int(q * (len(g) - 1)), len(g) - 1)])
        starts.append(s)
    # Override first start with uniform sweep over all params simultaneously (great warm start)
    best_u_val = -1e9
    best_u_params = starts[0]
    for q in np.linspace(0.05, 0.99, 30):
        cand = {k: float(grids[k][min(int(q * (len(grids[k]) - 1)), len(grids[k]) - 1)]) for k in pnames}
        v = eval_obj(cand)
        if v > best_u_val:
            best_u_val, best_u_params = v, cand
    starts.insert(0, best_u_params)

    for _ in range(max(0, n_restarts - len(starts))):
        starts.append({k: float(rng.choice(grids[k])) for k in pnames})

    best_global_val = -1e9
    best_global_params = dict(starts[0])

    for s_idx, init_p in enumerate(starts[:n_restarts]):
        cur = dict(init_p)
        cur_val = eval_obj(cur)
        order = list(pnames)
        if s_idx > 0:
            rng.shuffle(order)

        for _ in range(max_passes):
            improved = False
            for k in order:
                orig_v = cur[k]
                best_k_v = orig_v
                best_k_obj = cur_val
                for cand_v in grids[k]:
                    cur[k] = float(cand_v)
                    v = eval_obj(cur)
                    if v > best_k_obj + 1e-12:
                        best_k_obj = v
                        best_k_v = float(cand_v)
                cur[k] = best_k_v
                if best_k_obj > cur_val + 1e-12:
                    cur_val = best_k_obj
                    improved = True
            if not improved:
                break

        if cur_val > best_global_val + 1e-12:
            best_global_val = cur_val
            best_global_params = dict(cur)

    return {k: round(float(v), 4) for k, v in best_global_params.items()}, float(best_global_val)


def optimize_cel_thresholds_cv(
    cel: ParameterizedCEL,
    scores_dict: dict[str, np.ndarray],
    y_true: np.ndarray,
    bounds: dict[str, ParamBound] | None = None,
    objective: str = "max_f1",
    target_p: float = 0.95,
    target_r: float = 0.90,
    beta: float = 1.0,
    shrinkage_grid: tuple[float, ...] = (0.0, 0.05, 0.15, 0.35, 1.0),
    n_folds: int = 5,
) -> tuple[dict[str, float], float, float]:
    """Select shrinkage penalty via stratified K-fold CV inside Eval, then refit on Eval.

    Prevents per-subquestion threshold overfitting while still letting strong
    subquestion-specific threshold offsets survive when they genuinely improve CV!
    """
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    folds = np.zeros(len(y_true), dtype=np.int64)
    folds[pos_idx] = np.arange(len(pos_idx)) % n_folds
    folds[neg_idx] = np.arange(len(neg_idx)) % n_folds

    best_shrink = shrinkage_grid[0]
    best_cv_score = -1e9

    for sh in shrinkage_grid:
        oof_preds = np.zeros(len(y_true), dtype=np.int64)
        for f in range(n_folds):
            vm = folds == f
            tm = ~vm
            tr_scores = {k: v[tm] for k, v in scores_dict.items()}
            va_scores = {k: v[vm] for k, v in scores_dict.items()}
            p_f, _ = optimize_cel_thresholds(
                cel,
                tr_scores,
                y_true[tm],
                bounds=bounds,
                objective=objective,
                target_p=target_p,
                target_r=target_r,
                beta=beta,
                shrinkage=sh,
                n_restarts=5,
                max_passes=3,
                seed=42 + f,
            )
            oof_preds[vm] = cel.eval_fast(va_scores, p_f)
        cv_sc = score_operating_point(
            y_true, oof_preds, objective=objective, target_p=target_p, target_r=target_r, beta=beta
        )
        if cv_sc > best_cv_score + 1e-12:
            best_cv_score = cv_sc
            best_shrink = sh

    final_params, _ = optimize_cel_thresholds(
        cel,
        scores_dict,
        y_true,
        bounds=bounds,
        objective=objective,
        target_p=target_p,
        target_r=target_r,
        beta=beta,
        shrinkage=best_shrink,
        n_restarts=10,
        max_passes=5,
        seed=42,
    )
    return final_params, best_shrink, float(best_cv_score)
