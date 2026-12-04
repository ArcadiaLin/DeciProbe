#!/usr/bin/env python3
"""Optimizer V3: Dependency-Aware, Budget-Reserved, Label-Isolated Restricted-DAG Optimizer.

Independent implementation preserving E10 optimizer_v2.py untouched.
Implements all Phase B requirements:
  1. HT-weighted Ridge cost regression + 2-stage adaptive proxy gate with explicit
     zero-positive / unestimable-AUC / insufficient-support path.
  2. Pre-call budget reservation (including Round 1 probes, dependent calls, and closure reserve)
     with explicit INFEASIBLE_BUDGET / INFEASIBLE_RECALL constraint statuses.
  3. Explicit, sourced, billed probe reference acquisition:
     - deployable mode ("local_reference_model"): NEVER accesses y_true; bills reference model calls.
     - offline upper-bound mode ("offline_oracle_y_true"): explicitly labeled non-deployable.
  4. Dependency-aware ExecutionState & stateful PlanExecutors:
     - Single-billing call_ledger deduplication across proxy, reference, probe, and execution.
     - OP-03 group plans bill full group calls (+ expansions) on probe.
     - OP-06 / OP-08 / OP-15b bill unique entity/review calls once and reuse across pairs + CPU combo cost.
     - OP-17 Active-EQ / Active-Ord drives base judge on-demand (NEVER full B0 then post-hoc closure).
  5. Typed, precondition-gated restricted DAG composite templates (L0-L3):
     - L0 B0-ShortCircuit + Active-Graph OP-17
     - L2 Single-side short view + full fine judge (OP-06 BinCascade)
     - L1 Proxy pre-screen + L2 Group judge (OP-14 -> OP-03, gated by residual sparsity)
     - OP-19 model selection axis + OP-20a (Score-VOI) & OP-20b (Logit-free 2-branch cascade) templates
  6. Online-evidence-only cluster-grouped OOF calibration (conditional on surviving items for pipelines).
  7. Empirical coverage & mis-elimination audit utilities (honestly labeled heuristic policy).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.stats import rankdata


# ---------------------------------------------------------------------------
# 1. Core Math Utilities (Self-Contained, Zero External Leakage)
# ---------------------------------------------------------------------------

def optimal_tau(obj: dict[str, float]) -> float:
    r_tp = float(obj["R_TP"])
    l_fp = float(obj["L_FP"])
    l_fn = float(obj["L_FN"])
    return l_fp / max(1e-12, r_tp + l_fp + l_fn)


def per_item_utility(y_true: np.ndarray, y_pred: np.ndarray, obj: dict[str, float]) -> np.ndarray:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    r_tp = float(obj["R_TP"])
    l_fp = float(obj["L_FP"])
    l_fn = float(obj["L_FN"])
    return (
        r_tp * ((y == 1) & (p == 1))
        - l_fp * ((y == 0) & (p == 1))
        - l_fn * ((y == 1) & (p == 0))
    ).astype(float)


def fast_auc(y: np.ndarray, scores: np.ndarray) -> float | None:
    y_arr = np.asarray(y, dtype=int)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(np.asarray(scores, dtype=float))
    pos_rank_sum = float(ranks[y_arr == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def ht_mean(vals: np.ndarray, weights: np.ndarray) -> float:
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-12:
        return 0.0
    return float(np.sum(vals * weights) / w_sum)


def apply_platt(p: np.ndarray, cal: dict[str, float]) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    x = np.log(pc / (1.0 - pc))
    z = np.clip(float(cal["a"]) * x + float(cal["b"]), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_weighted_platt(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """L2-regularized (C=1.0) 1D weighted logistic regression via 2x2 Newton-Raphson IRLS."""
    y_arr = np.asarray(y, dtype=float)
    w_arr = np.asarray(w, dtype=float)
    if len(y_arr) == 0:
        return {"a": 1.0, "b": 0.0, "degenerate": 1.0}
    w_mean = float(w_arr.mean())
    if w_mean > 1e-12:
        w_arr = w_arr / w_mean
    pos_sum = float((y_arr > 0.5).sum())
    if pos_sum <= 0.0 or pos_sum >= len(y_arr) or len(y_arr) < 4:
        pi = (float((y_arr * w_arr).sum()) + 0.5) / (float(w_arr.sum()) + 1.0)
        pi = min(max(pi, 1e-4), 1.0 - 1e-4)
        return {"a": 1.0, "b": math.log(pi / (1.0 - pi)), "degenerate": 1.0}

    pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    x = np.log(pc / (1.0 - pc))
    a, b, reg = 1.0, 0.0, 1.0
    for _ in range(15):
        z = np.clip(a * x + b, -30.0, 30.0)
        q = 1.0 / (1.0 + np.exp(-z))
        r = w_arr * (q - y_arr)
        g_a = float(np.dot(r, x)) + reg * a
        g_b = float(r.sum())
        s = w_arr * q * (1.0 - q)
        h_aa = float(np.dot(s, x * x)) + reg + 1e-9
        h_ab = float(np.dot(s, x))
        h_bb = float(s.sum()) + 1e-9
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-15:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-7:
            break
    return {"a": float(a), "b": float(b), "degenerate": 0.0}


def fit_weighted_emp_tau(p: np.ndarray, y: np.ndarray, w: np.ndarray, obj: dict[str, float]) -> float:
    p_arr = np.asarray(p, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    w_arr = np.asarray(w, dtype=float)
    if len(p_arr) == 0:
        return optimal_tau(obj)
    r_tp, l_fp, l_fn = float(obj["R_TP"]), float(obj["L_FP"]), float(obj["L_FN"])
    order = np.argsort(-p_arr, kind="mergesort")
    ps, ys, ws = p_arr[order], y_arr[order], w_arr[order]
    base_u = -float(np.sum(ws * l_fn * ys))
    gain = np.where(ys == 1, r_tp + l_fn, -l_fp) * ws
    cum_u = base_u + np.cumsum(gain)
    change = np.empty(len(ps), dtype=bool)
    change[:-1] = ps[:-1] != ps[1:]
    change[-1] = True
    best_u, best_t = base_u, 1.01
    cand_pos = np.flatnonzero(change)
    if len(cand_pos) > 0:
        cand_u = cum_u[cand_pos]
        j = int(np.argmax(cand_u))
        if float(cand_u[j]) > best_u + 1e-12:
            best_u = float(cand_u[j])
            best_t = float(ps[cand_pos[j]])
    return best_t


def fit_and_apply_cluster_oof_cal(
    cal_mode: str,
    p_probe: np.ndarray,
    y_probe: np.ndarray,
    w_probe: np.ndarray,
    clusters_probe: list[str],
    p_target: np.ndarray,
    obj: dict[str, float],
    *,
    is_null: bool = False,
    fixed_pred: int | None = None,
    eligible_mask_probe: np.ndarray | None = None,
    eligible_mask_target: np.ndarray | None = None,
    fixed_ineligible_pred_probe: np.ndarray | None = None,
    fixed_ineligible_pred_target: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster-aligned K-fold OOF calibration on probed items (supporting conditional surviving masks!)."""
    n_p = len(p_probe)
    n_t = len(p_target)
    if is_null:
        val = int(fixed_pred or 0)
        return np.full(n_p, val, dtype=int), np.full(n_t, val, dtype=int)

    # Conditional calibration: fit ONLY on surviving items if upstream filter/short-circuit decided some items!
    m_p = np.ones(n_p, dtype=bool) if eligible_mask_probe is None else np.asarray(eligible_mask_probe, dtype=bool)
    m_t = np.ones(n_t, dtype=bool) if eligible_mask_target is None else np.asarray(eligible_mask_target, dtype=bool)

    oof_pred = np.zeros(n_p, dtype=int) if fixed_ineligible_pred_probe is None else np.asarray(fixed_ineligible_pred_probe, dtype=int).copy()
    pred_t = np.zeros(n_t, dtype=int) if fixed_ineligible_pred_target is None else np.asarray(fixed_ineligible_pred_target, dtype=int).copy()

    if not m_p.any():
        return oof_pred, pred_t

    pp = p_probe[m_p]
    yp = y_probe[m_p]
    wp = w_probe[m_p]
    cp = [clusters_probe[i] for i in np.flatnonzero(m_p)]
    pt = p_target[m_t]
    tau = optimal_tau(obj)

    if cal_mode == "raw_tau":
        oof_pred[m_p] = (pp >= tau).astype(int)
        pred_t[m_t] = (pt >= tau).astype(int)
        return oof_pred, pred_t

    # Full fit on eligible probe items for target set
    if cal_mode == "platt_tau":
        cal_full = fit_weighted_platt(pp, yp, wp)
        pred_t[m_t] = (apply_platt(pt, cal_full) >= tau).astype(int)
    elif cal_mode == "emp_tau":
        t_full = fit_weighted_emp_tau(pp, yp, wp, obj)
        pred_t[m_t] = (pt >= t_full).astype(int)
    else:
        raise ValueError(f"Unknown cal_mode: {cal_mode}")

    # Cluster-grouped K-fold OOF on eligible probe items
    uniq_cl = sorted(set(cp))
    if len(pp) < 10 or len(np.unique(yp)) < 2 or len(uniq_cl) < 2:
        if cal_mode == "platt_tau":
            oof_pred[m_p] = (apply_platt(pp, cal_full) >= tau).astype(int)
        else:
            oof_pred[m_p] = (pp >= t_full).astype(int)
        return oof_pred, pred_t

    k_folds = min(5, len(uniq_cl))
    cl_to_fold = {c: idx % k_folds for idx, c in enumerate(uniq_cl)}
    fold_ids = np.asarray([cl_to_fold[c] for c in cp], dtype=int)
    elig_oof = np.zeros(len(pp), dtype=int)
    for f in range(k_folds):
        tr = fold_ids != f
        va = fold_ids == f
        if not tr.any() or not va.any():
            continue
        if cal_mode == "platt_tau":
            c_f = fit_weighted_platt(pp[tr], yp[tr], wp[tr])
            elig_oof[va] = (apply_platt(pp[va], c_f) >= tau).astype(int)
        else:
            t_f = fit_weighted_emp_tau(pp[tr], yp[tr], wp[tr], obj)
            elig_oof[va] = (pp[va] >= t_f).astype(int)
    oof_pred[m_p] = elig_oof
    return oof_pred, pred_t


# ---------------------------------------------------------------------------
# 2. Fix 1: Horvitz-Thompson Weighted Ridge Cost Regression
# ---------------------------------------------------------------------------

def predict_remaining_cost_ht_ridge(
    costs_probe: np.ndarray,
    weights_probe: np.ndarray,
    x_probe: np.ndarray,
    x_rem: np.ndarray,
    anchor_probe: np.ndarray | None = None,
    anchor_rem: np.ndarray | None = None,
    reg: float = 1.0,
) -> float:
    """Exact HT-weighted closed-form Ridge regression eliminating stratification bias."""
    if len(x_rem) == 0:
        return 0.0
    c_p = np.asarray(costs_probe, dtype=float)
    w_p = np.asarray(weights_probe, dtype=float)
    w_sum = float(w_p.sum())
    if w_sum <= 1e-12:
        w_norm = np.ones(len(c_p), dtype=float)
    else:
        w_norm = w_p * (len(c_p) / w_sum)

    c_mean = float(np.sum(w_norm * c_p) / max(1e-12, float(w_norm.sum())))
    if len(c_p) < 4:
        return max(0.0, c_mean) * len(x_rem)

    c_ctr = c_p - c_mean
    if anchor_probe is not None and anchor_rem is not None:
        Xp = np.column_stack([np.asarray(x_probe, dtype=float), np.asarray(anchor_probe, dtype=float)])
        Xr = np.column_stack([np.asarray(x_rem, dtype=float), np.asarray(anchor_rem, dtype=float)])
        xm = (w_norm[:, None] * Xp).sum(axis=0) / max(1e-12, float(w_norm.sum()))
        Xc = Xp - xm
        gram = (Xc.T * w_norm[None, :]) @ Xc + reg * np.eye(2)
        rhs = (Xc.T * w_norm[None, :]) @ c_ctr
        beta = np.linalg.solve(gram, rhs)
        pred = np.clip(c_mean + (Xr - xm) @ beta, 0.0, None)
        return float(pred.sum())

    xp = np.asarray(x_probe, dtype=float)
    xr = np.asarray(x_rem, dtype=float)
    xm = float(np.sum(w_norm * xp) / max(1e-12, float(w_norm.sum())))
    xc = xp - xm
    denom = float(np.sum(w_norm * xc * xc)) + reg
    if denom <= reg + 1e-9:
        return max(0.0, c_mean) * len(xr)
    beta = float(np.sum(w_norm * xc * c_ctr)) / denom
    pred = np.clip(c_mean + (xr - xm) * beta, 0.0, None)
    return float(pred.sum())


# ---------------------------------------------------------------------------
# 3. Dependency-Aware Execution State & Single-Billing Call Ledger
# ---------------------------------------------------------------------------

@dataclass
class ExecutionState:
    """Single source of truth for all paid model/proxy/reference/CPU calls and cached outputs."""

    call_ledger: dict[str, dict[str, Any]] = field(default_factory=dict)
    stage_costs: dict[str, float] = field(
        default_factory=lambda: {"proxy": 0.0, "reference": 0.0, "probe": 0.0, "exec": 0.0, "cpu": 0.0}
    )
    output_cache: dict[str, Any] = field(default_factory=dict)
    graph_states: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def total_cost(self) -> float:
        return float(sum(v["cost"] for v in self.call_ledger.values()))

    def is_paid(self, call_key: str) -> bool:
        return call_key in self.call_ledger

    def bill_once(
        self,
        call_key: str,
        cost: float,
        *,
        stage: str,
        tokens: float = 0.0,
        gpu_ms: float = 0.0,
        cpu_ms: float = 0.0,
    ) -> float:
        """Charge call_key at most once across the entire query lifecycle."""
        if call_key in self.call_ledger:
            return 0.0
        c = float(cost)
        self.call_ledger[call_key] = {
            "cost": c,
            "tokens": float(tokens),
            "gpu_ms": float(gpu_ms),
            "cpu_ms": float(cpu_ms),
            "stage": stage,
        }
        self.stage_costs[stage] = float(self.stage_costs.get(stage, 0.0) + c)
        return c


# ---------------------------------------------------------------------------
# 4. Probe Reference & Proxy Providers (Strict Label Isolation!)
# ---------------------------------------------------------------------------

@dataclass
class ProxyProvider:
    proxy_id: str
    scores_all: np.ndarray          # (N,) backing scores (from cache or live engine)
    item_costs: np.ndarray          # (N,) marginal cost per item (or entity-amortized)
    entity_keys: list[str] | None = None  # optional unique entity keys for O(n) Join embedding
    entity_costs: dict[str, float] | None = None
    cpu_score_cost_per_item: float = 0.0

    def estimate_cost(self, state: ExecutionState, indices: np.ndarray) -> float:
        inc = 0.0
        seen: set[str] = set()
        if self.entity_keys is not None and self.entity_costs is not None:
            for i in indices:
                ek = f"proxy_ent::{self.proxy_id}::{self.entity_keys[int(i)]}"
                if not state.is_paid(ek) and ek not in seen:
                    inc += float(self.entity_costs[self.entity_keys[int(i)]])
                    seen.add(ek)
                ck = f"proxy_cpu::{self.proxy_id}::{int(i)}"
                if not state.is_paid(ck) and ck not in seen:
                    inc += self.cpu_score_cost_per_item
                    seen.add(ck)
        else:
            for i in indices:
                ck = f"proxy_item::{self.proxy_id}::{int(i)}"
                if not state.is_paid(ck) and ck not in seen:
                    inc += float(self.item_costs[int(i)]) + self.cpu_score_cost_per_item
                    seen.add(ck)
        return inc

    def acquire(self, state: ExecutionState, indices: np.ndarray, stage: str = "proxy") -> np.ndarray:
        if self.entity_keys is not None and self.entity_costs is not None:
            for i in indices:
                ek = f"proxy_ent::{self.proxy_id}::{self.entity_keys[int(i)]}"
                state.bill_once(ek, float(self.entity_costs[self.entity_keys[int(i)]]), stage=stage)
                ck = f"proxy_cpu::{self.proxy_id}::{int(i)}"
                state.bill_once(ck, self.cpu_score_cost_per_item, stage="cpu")
        else:
            for i in indices:
                ck = f"proxy_item::{self.proxy_id}::{int(i)}"
                state.bill_once(ck, float(self.item_costs[int(i)]), stage=stage)
                if self.cpu_score_cost_per_item > 0:
                    state.bill_once(f"proxy_cpu::{self.proxy_id}::{int(i)}", self.cpu_score_cost_per_item, stage="cpu")
        return self.scores_all[indices]


@dataclass
class ReferenceProvider:
    """Explicit, sourced, billed probe reference acquisition.
    In deployable mode ('local_reference_model'), y_true is NEVER stored or read!
    """

    mode: str                         # "local_reference_model" | "offline_oracle_y_true"
    source_name: str                  # e.g., "t_decision_1_9b" | "qwen38_27b_nonthink" | "oracle_e2_y_true"
    deployable: bool
    ref_probs: np.ndarray | None = None        # used in local_reference_model mode
    ref_item_costs: np.ndarray | None = None   # marginal cost per reference call
    ref_model_call_prefix: str | None = None   # e.g. "model::t_decision_1_9b" (shares call_key with candidate!)
    oracle_y_true: np.ndarray | None = None    # ONLY set when mode == "offline_oracle_y_true"
    ref_threshold: float = 0.50

    def estimate_cost(self, state: ExecutionState, indices: np.ndarray) -> float:
        if self.mode == "offline_oracle_y_true":
            return 0.0
        assert self.ref_item_costs is not None and self.ref_model_call_prefix is not None
        inc = 0.0
        seen: set[str] = set()
        for i in indices:
            ck = f"{self.ref_model_call_prefix}::{int(i)}"
            if not state.is_paid(ck) and ck not in seen:
                inc += float(self.ref_item_costs[int(i)])
                seen.add(ck)
        return inc

    def acquire_labels(self, state: ExecutionState, indices: np.ndarray) -> np.ndarray:
        if self.mode == "offline_oracle_y_true":
            if self.oracle_y_true is None:
                raise RuntimeError("offline_oracle_y_true requested without oracle labels")
            return np.asarray(self.oracle_y_true[indices], dtype=int)

        if self.mode == "local_reference_model":
            assert self.ref_probs is not None and self.ref_item_costs is not None and self.ref_model_call_prefix is not None
            for i in indices:
                ck = f"{self.ref_model_call_prefix}::{int(i)}"
                state.bill_once(ck, float(self.ref_item_costs[int(i)]), stage="reference")
            return (self.ref_probs[indices] >= self.ref_threshold).astype(int)

        raise ValueError(f"Unknown reference mode: {self.mode}")


# ---------------------------------------------------------------------------
# 5. Dependency-Aware Stateful Plan Executors (Atomic & Composite Templates)
# ---------------------------------------------------------------------------

class PlanExecutor:
    """Base interface for dependency-aware physical plans and restricted-DAG composite templates."""

    def __init__(
        self,
        name: str,
        *,
        operator_family: str,
        model_family: str,
        static_len: np.ndarray,
        is_null: bool = False,
        fixed_pred: int | None = None,
        is_composite: bool = False,
        layers: tuple[str, ...] = (),
        anchor_len: np.ndarray | None = None,
        static_unit_cost_lb: float = 0.0,
    ):
        self.name = name
        self.operator_family = operator_family
        self.model_family = model_family
        self.static_len = np.asarray(static_len, dtype=float)
        self.is_null = is_null
        self.fixed_pred = fixed_pred
        self.is_composite = is_composite
        self.layers = layers
        self.anchor_len = np.asarray(anchor_len, dtype=float) if anchor_len is not None else None
        self.static_unit_cost_lb = float(static_unit_cost_lb)

    def static_cost_lower_bound(self) -> float:
        return 0.0 if self.is_null else float(self.static_unit_cost_lb * len(self.static_len))

    def estimate_probe_increment_cost(self, state: ExecutionState, target_idxs: np.ndarray) -> float:
        raise NotImplementedError

    def materialize_on_indices(
        self, state: ExecutionState, target_idxs: np.ndarray, *, stage: str
    ) -> dict[str, Any]:
        """Pay only newly-triggered dependency calls in state and return:
        {'probs': np.ndarray (len(target_idxs),),
         'item_costs': np.ndarray (len(target_idxs),),  # true per-item cost for cost regression
         'eligible_mask': np.ndarray bool,              # True if routed to downstream calibration
         'fixed_pred': np.ndarray int}                  # deterministic decision where eligible_mask is False
        """
        raise NotImplementedError

    def predict_remaining_cost(
        self,
        state: ExecutionState,
        probe_idx: np.ndarray,
        probe_item_costs: np.ndarray,
        weights_probe: np.ndarray,
        rem_idx: np.ndarray,
    ) -> float:
        if self.is_null or len(rem_idx) == 0:
            return 0.0
        return predict_remaining_cost_ht_ridge(
            probe_item_costs,
            weights_probe,
            self.static_len[probe_idx],
            self.static_len[rem_idx],
            anchor_probe=self.anchor_len[probe_idx] if self.anchor_len is not None else None,
            anchor_rem=self.anchor_len[rem_idx] if self.anchor_len is not None else None,
        )

    def execute_remaining(
        self,
        state: ExecutionState,
        rem_idx: np.ndarray,
    ) -> dict[str, Any]:
        return self.materialize_on_indices(state, rem_idx, stage="exec")


class NullPlanExecutor(PlanExecutor):
    def __init__(self, name: str, n: int, fixed_pred: int):
        super().__init__(
            name=name,
            operator_family="null",
            model_family="null",
            static_len=np.zeros(n, dtype=float),
            is_null=True,
            fixed_pred=fixed_pred,
            layers=("NULL",),
        )

    def estimate_probe_increment_cost(self, state: ExecutionState, target_idxs: np.ndarray) -> float:
        return 0.0

    def materialize_on_indices(self, state: ExecutionState, target_idxs: np.ndarray, *, stage: str) -> dict[str, Any]:
        k = len(target_idxs)
        val = int(self.fixed_pred or 0)
        return {
            "probs": np.full(k, float(val), dtype=float),
            "item_costs": np.zeros(k, dtype=float),
            "eligible_mask": np.zeros(k, dtype=bool),
            "fixed_pred": np.full(k, val, dtype=int),
        }


class ItemWisePlanExecutor(PlanExecutor):
    """Per-item plan: B0, OP-01, B0-ShortCircuit, OP-14/15b pre-screen, OP-20a/b cascades."""

    def __init__(
        self,
        name: str,
        *,
        operator_family: str,
        model_family: str,
        call_prefix: str,
        probs: np.ndarray,
        item_costs: np.ndarray,
        static_len: np.ndarray,
        anchor_len: np.ndarray | None = None,
        short_circuit_vals: list[int | None] | None = None,
        cpu_sc_cost_per_item: float = 0.0,
        pre_proxy: ProxyProvider | None = None,
        pre_keep_mask: np.ndarray | None = None,
        secondary_call_prefix: str | None = None,
        secondary_probs: np.ndarray | None = None,
        secondary_costs: np.ndarray | None = None,
        secondary_mask: np.ndarray | None = None,
        is_composite: bool = False,
        layers: tuple[str, ...] = ("L2",),
    ):
        lb = float(np.quantile(item_costs, 0.10)) * 0.5 if len(item_costs) > 0 else 0.0
        super().__init__(
            name=name,
            operator_family=operator_family,
            model_family=model_family,
            static_len=static_len,
            anchor_len=anchor_len,
            is_composite=is_composite,
            layers=layers,
            static_unit_cost_lb=lb,
        )
        self.call_prefix = call_prefix
        self.probs = np.asarray(probs, dtype=float)
        self.item_costs = np.asarray(item_costs, dtype=float)
        self.short_circuit_vals = short_circuit_vals
        self.cpu_sc_cost_per_item = float(cpu_sc_cost_per_item)
        self.pre_proxy = pre_proxy
        self.pre_keep_mask = np.asarray(pre_keep_mask, dtype=bool) if pre_keep_mask is not None else None
        self.secondary_call_prefix = secondary_call_prefix
        self.secondary_probs = np.asarray(secondary_probs, dtype=float) if secondary_probs is not None else None
        self.secondary_costs = np.asarray(secondary_costs, dtype=float) if secondary_costs is not None else None
        self.secondary_mask = np.asarray(secondary_mask, dtype=bool) if secondary_mask is not None else None

    def _item_call_keys_and_costs(self, idx: int) -> list[tuple[str, float, str]]:
        calls: list[tuple[str, float, str]] = []
        if self.short_circuit_vals is not None:
            if self.cpu_sc_cost_per_item > 0:
                calls.append((f"cpu_sc::{self.name}::{idx}", self.cpu_sc_cost_per_item, "cpu"))
            if self.short_circuit_vals[idx] is not None:
                return calls
        if self.pre_proxy is not None:
            # Handled via ProxyProvider
            pass
        if self.pre_keep_mask is not None and not self.pre_keep_mask[idx]:
            return calls
        calls.append((f"{self.call_prefix}::{idx}", float(self.item_costs[idx]), "main"))
        if (
            self.secondary_call_prefix is not None
            and self.secondary_costs is not None
            and self.secondary_mask is not None
            and self.secondary_mask[idx]
        ):
            calls.append((f"{self.secondary_call_prefix}::{idx}", float(self.secondary_costs[idx]), "main"))
        return calls

    def estimate_probe_increment_cost(self, state: ExecutionState, target_idxs: np.ndarray) -> float:
        inc = 0.0
        if self.pre_proxy is not None:
            inc += self.pre_proxy.estimate_cost(state, target_idxs)
        seen: set[str] = set()
        for i in target_idxs:
            for ck, cost, _ in self._item_call_keys_and_costs(int(i)):
                if not state.is_paid(ck) and ck not in seen:
                    inc += cost
                    seen.add(ck)
        return inc

    def materialize_on_indices(self, state: ExecutionState, target_idxs: np.ndarray, *, stage: str) -> dict[str, Any]:
        k = len(target_idxs)
        if self.pre_proxy is not None:
            self.pre_proxy.acquire(state, target_idxs, stage="proxy" if stage == "probe" else stage)

        out_p = np.zeros(k, dtype=float)
        out_c = np.zeros(k, dtype=float)
        elig = np.ones(k, dtype=bool)
        fixed = np.zeros(k, dtype=int)

        for pos, raw_i in enumerate(target_idxs):
            i = int(raw_i)
            # Track true per-item cost (independent of whether another plan paid it) for cost regression!
            c_i = 0.0
            if self.pre_proxy is not None:
                c_i += float(self.pre_proxy.item_costs[i]) + self.pre_proxy.cpu_score_cost_per_item

            if self.short_circuit_vals is not None and self.short_circuit_vals[i] is not None:
                val = int(self.short_circuit_vals[i])  # type: ignore[arg-type]
                if self.cpu_sc_cost_per_item > 0:
                    state.bill_once(f"cpu_sc::{self.name}::{i}", self.cpu_sc_cost_per_item, stage="cpu")
                    c_i += self.cpu_sc_cost_per_item
                out_p[pos] = float(val)
                out_c[pos] = c_i
                elig[pos] = False
                fixed[pos] = val
                continue

            if self.pre_keep_mask is not None and not self.pre_keep_mask[i]:
                out_p[pos] = 0.001
                out_c[pos] = c_i
                elig[pos] = False
                fixed[pos] = 0
                continue

            for ck, cost, kind in self._item_call_keys_and_costs(i):
                state.bill_once(ck, cost, stage="cpu" if kind == "cpu" else stage)
                c_i += cost

            p_val = float(self.probs[i])
            if (
                self.secondary_probs is not None
                and self.secondary_mask is not None
                and self.secondary_mask[i]
            ):
                p_val = float(self.secondary_probs[i])

            out_p[pos] = p_val
            out_c[pos] = c_i
        return {"probs": out_p, "item_costs": out_c, "eligible_mask": elig, "fixed_pred": fixed}


class GroupTestPlanExecutor(PlanExecutor):
    """Dependency-aware OP-03 (Binary Group Existence OR Multi-State Count-Witness CW-k),
    optionally composed with an L1 proxy pre-screen (Template T3).
    Probing ANY item in group g bills the ENTIRE group call g (+ item expansions if opened)!
    """

    def __init__(
        self,
        name: str,
        *,
        model_family: str,
        group_call_prefix: str,
        item_call_prefix: str,
        group_of_item: np.ndarray,           # (N,) int group id
        group_members: dict[int, list[int]],
        group_open_mask: np.ndarray,         # (n_groups,) bool whether group opens for item expansion
        group_costs: np.ndarray,             # (n_groups,) full cost of 1 group forward pass
        item_probs: np.ndarray,              # (N,) item-level judge probability (used if group opens)
        item_costs: np.ndarray,              # (N,) item-level judge cost
        cw_direct_probs: np.ndarray | None = None,  # for native CW-k when group doesn't need full expansion!
        static_len: np.ndarray | None = None,
        pre_proxy: ProxyProvider | None = None,
        pre_keep_mask: np.ndarray | None = None,
        is_composite: bool = False,
        layers: tuple[str, ...] = ("L2",),
    ):
        n = len(item_probs)
        super().__init__(
            name=name,
            operator_family="OP03_group_cw" if cw_direct_probs is not None else "OP03_group_binary",
            model_family=model_family,
            static_len=np.ones(n, dtype=float) if static_len is None else static_len,
            is_composite=is_composite,
            layers=layers,
            static_unit_cost_lb=float(group_costs.sum() / max(1, n)) * 0.5,
        )
        self.group_call_prefix = group_call_prefix
        self.item_call_prefix = item_call_prefix
        self.group_of_item = np.asarray(group_of_item, dtype=int)
        self.group_members = group_members
        self.group_open_mask = np.asarray(group_open_mask, dtype=bool)
        self.group_costs = np.asarray(group_costs, dtype=float)
        self.item_probs = np.asarray(item_probs, dtype=float)
        self.item_costs = np.asarray(item_costs, dtype=float)
        self.cw_direct_probs = np.asarray(cw_direct_probs, dtype=float) if cw_direct_probs is not None else None
        self.pre_proxy = pre_proxy
        self.pre_keep_mask = np.asarray(pre_keep_mask, dtype=bool) if pre_keep_mask is not None else None

    def estimate_probe_increment_cost(self, state: ExecutionState, target_idxs: np.ndarray) -> float:
        inc = 0.0
        if self.pre_proxy is not None:
            inc += self.pre_proxy.estimate_cost(state, target_idxs)
        seen_keys: set[str] = set()
        for raw_i in target_idxs:
            i = int(raw_i)
            if self.pre_keep_mask is not None and not self.pre_keep_mask[i]:
                continue
            g = int(self.group_of_item[i])
            gk = f"{self.group_call_prefix}::{g}"
            if not state.is_paid(gk) and gk not in seen_keys:
                inc += float(self.group_costs[g])
                seen_keys.add(gk)
            if self.group_open_mask[g]:
                # Group opened -> must pay item-level verification calls for the items in this group!
                for m in self.group_members[g]:
                    if self.pre_keep_mask is not None and not self.pre_keep_mask[m]:
                        continue
                    ik = f"{self.item_call_prefix}::{m}"
                    if not state.is_paid(ik) and ik not in seen_keys:
                        inc += float(self.item_costs[m])
                        seen_keys.add(ik)
        return inc

    def materialize_on_indices(self, state: ExecutionState, target_idxs: np.ndarray, *, stage: str) -> dict[str, Any]:
        k = len(target_idxs)
        if self.pre_proxy is not None:
            self.pre_proxy.acquire(state, target_idxs, stage="proxy" if stage == "probe" else stage)
        out_p = np.zeros(k, dtype=float)
        out_c = np.zeros(k, dtype=float)
        elig = np.ones(k, dtype=bool)
        fixed = np.zeros(k, dtype=int)

        for pos, raw_i in enumerate(target_idxs):
            i = int(raw_i)
            c_proxy = (float(self.pre_proxy.item_costs[i]) + self.pre_proxy.cpu_score_cost_per_item) if self.pre_proxy is not None else 0.0
            if self.pre_keep_mask is not None and not self.pre_keep_mask[i]:
                out_p[pos] = 0.001
                out_c[pos] = c_proxy
                elig[pos] = False
                fixed[pos] = 0
                continue

            g = int(self.group_of_item[i])
            members = [m for m in self.group_members[g] if (self.pre_keep_mask is None or self.pre_keep_mask[m])]
            g_size = max(1, len(members))
            state.bill_once(f"{self.group_call_prefix}::{g}", float(self.group_costs[g]), stage=stage)

            if self.group_open_mask[g]:
                for m in members:
                    state.bill_once(f"{self.item_call_prefix}::{m}", float(self.item_costs[m]), stage=stage)
                out_p[pos] = float(self.item_probs[i])
                out_c[pos] = c_proxy + float(self.group_costs[g]) / g_size + float(self.item_costs[i])
            else:
                out_p[pos] = float(self.cw_direct_probs[i]) if self.cw_direct_probs is not None else 0.001
                out_c[pos] = c_proxy + float(self.group_costs[g]) / g_size
                if self.cw_direct_probs is None:
                    elig[pos] = False
                    fixed[pos] = 0
        return {"probs": out_p, "item_costs": out_c, "eligible_mask": elig, "fixed_pred": fixed}

    def predict_remaining_cost(
        self,
        state: ExecutionState,
        probe_idx: np.ndarray,
        probe_item_costs: np.ndarray,
        weights_probe: np.ndarray,
        rem_idx: np.ndarray,
    ) -> float:
        """Group-aware remaining cost: subtract already-paid groups and predict unopened groups via HT open rate."""
        if len(rem_idx) == 0:
            return 0.0
        # Items whose groups are NOT yet paid
        unpaid_rem = []
        for raw_i in rem_idx:
            i = int(raw_i)
            g = int(self.group_of_item[i])
            if not state.is_paid(f"{self.group_call_prefix}::{g}"):
                unpaid_rem.append(i)
        if not unpaid_rem:
            return 0.0
        unpaid_arr = np.asarray(unpaid_rem, dtype=int)
        return predict_remaining_cost_ht_ridge(
            probe_item_costs,
            weights_probe,
            self.static_len[probe_idx],
            self.static_len[unpaid_arr],
        )


class EntityFactorizedPlanExecutor(PlanExecutor):
    """Dependency-aware row/entity-level plan:
    - OP-06 Cross-Table BinCascade: bills unique review screen ONCE, then full fine judge on surviving pairs!
    - OP-08 Entity Score Convolution: bills unique entities ONCE + CPU outer-product scoring cost!
    """

    def __init__(
        self,
        name: str,
        *,
        operator_family: str,
        model_family: str,
        entity_call_prefix: str,
        item_entity_ids: list[tuple[str, ...]],  # entity IDs required to score item i (e.g., (rid,) for OP-06 or (lid, rid) for OP-08)
        entity_costs: dict[str, float],
        probs: np.ndarray,
        static_len: np.ndarray,
        survive_mask: np.ndarray | None = None,      # for OP-06: True if item survives short-view screen
        fine_call_prefix: str | None = None,
        fine_item_costs: np.ndarray | None = None,
        cpu_combo_cost_per_item: float = 0.0,
        is_composite: bool = False,
        layers: tuple[str, ...] = ("L2",),
    ):
        super().__init__(
            name=name,
            operator_family=operator_family,
            model_family=model_family,
            static_len=static_len,
            is_composite=is_composite,
            layers=layers,
            static_unit_cost_lb=float(sum(entity_costs.values()) / max(1, len(probs))) * 0.5,
        )
        self.entity_call_prefix = entity_call_prefix
        self.item_entity_ids = item_entity_ids
        self.entity_costs = entity_costs
        self.probs = np.asarray(probs, dtype=float)
        self.survive_mask = np.asarray(survive_mask, dtype=bool) if survive_mask is not None else None
        self.fine_call_prefix = fine_call_prefix
        self.fine_item_costs = np.asarray(fine_item_costs, dtype=float) if fine_item_costs is not None else None
        self.cpu_combo_cost_per_item = float(cpu_combo_cost_per_item)

    def estimate_probe_increment_cost(self, state: ExecutionState, target_idxs: np.ndarray) -> float:
        inc = 0.0
        seen: set[str] = set()
        for raw_i in target_idxs:
            i = int(raw_i)
            for eid in self.item_entity_ids[i]:
                ek = f"{self.entity_call_prefix}::{eid}"
                if not state.is_paid(ek) and ek not in seen:
                    inc += float(self.entity_costs[eid])
                    seen.add(ek)
            if self.cpu_combo_cost_per_item > 0:
                ck = f"cpu_combo::{self.name}::{i}"
                if not state.is_paid(ck) and ck not in seen:
                    inc += self.cpu_combo_cost_per_item
                    seen.add(ck)
            if (
                self.survive_mask is not None
                and self.survive_mask[i]
                and self.fine_call_prefix is not None
                and self.fine_item_costs is not None
            ):
                fk = f"{self.fine_call_prefix}::{i}"
                if not state.is_paid(fk) and fk not in seen:
                    inc += float(self.fine_item_costs[i])
                    seen.add(fk)
        return inc

    def materialize_on_indices(self, state: ExecutionState, target_idxs: np.ndarray, *, stage: str) -> dict[str, Any]:
        k = len(target_idxs)
        out_p = np.zeros(k, dtype=float)
        out_c = np.zeros(k, dtype=float)
        elig = np.ones(k, dtype=bool)
        fixed = np.zeros(k, dtype=int)

        for pos, raw_i in enumerate(target_idxs):
            i = int(raw_i)
            for eid in self.item_entity_ids[i]:
                state.bill_once(f"{self.entity_call_prefix}::{eid}", float(self.entity_costs[eid]), stage=stage)
            if self.cpu_combo_cost_per_item > 0:
                state.bill_once(f"cpu_combo::{self.name}::{i}", self.cpu_combo_cost_per_item, stage="cpu")

            # Per-item fine cost (for OP-06) + cpu cost; entity build cost is accounted explicitly in predict_remaining_cost!
            fine_c = 0.0
            if self.survive_mask is not None:
                if self.survive_mask[i]:
                    if self.fine_call_prefix is not None and self.fine_item_costs is not None:
                        state.bill_once(f"{self.fine_call_prefix}::{i}", float(self.fine_item_costs[i]), stage=stage)
                        fine_c = float(self.fine_item_costs[i])
                    out_p[pos] = float(self.probs[i])
                else:
                    out_p[pos] = 0.001
                    elig[pos] = False
                    fixed[pos] = 0
            else:
                out_p[pos] = float(self.probs[i])
            out_c[pos] = fine_c + self.cpu_combo_cost_per_item

        return {"probs": out_p, "item_costs": out_c, "eligible_mask": elig, "fixed_pred": fixed}

    def predict_remaining_cost(
        self,
        state: ExecutionState,
        probe_idx: np.ndarray,
        probe_item_costs: np.ndarray,
        weights_probe: np.ndarray,
        rem_idx: np.ndarray,
    ) -> float:
        """Exact unpaid unique-entity build cost + HT-weighted prediction of remaining fine/CPU calls."""
        if len(rem_idx) == 0:
            return 0.0
        unpaid_ents: set[str] = set()
        for raw_i in rem_idx:
            for eid in self.item_entity_ids[int(raw_i)]:
                if not state.is_paid(f"{self.entity_call_prefix}::{eid}"):
                    unpaid_ents.add(eid)
        ent_rem_cost = sum(float(self.entity_costs[e]) for e in unpaid_ents)
        fine_rem_cost = predict_remaining_cost_ht_ridge(
            probe_item_costs,
            weights_probe,
            self.static_len[probe_idx],
            self.static_len[rem_idx],
        )
        return ent_rem_cost + fine_rem_cost


class ActiveGraphPlanExecutor(PlanExecutor):
    """Stateful OP-17 Active-EQ (with optional L0 B0-ShortCircuit prefix -> Template T1!).
    NEVER executes full B0 then post-hoc closure!
    Drives base judge on-demand and bills EVERY queried edge individually in ExecutionState.call_ledger.
    """

    def __init__(
        self,
        name: str,
        *,
        model_family: str,
        judge_call_prefix: str,
        left_ids: list[str],
        right_ids: list[str],
        base_probs: np.ndarray,         # backing judge probabilities (only revealed on active query!)
        base_costs: np.ndarray,         # backing judge per-edge cost
        static_len: np.ndarray,
        mode: str = "active_eq",        # "active_eq" | "active_ord"
        short_circuit_vals: list[int | None] | None = None,
        cpu_cost_per_edge: float = 0.0,
        t_eq_hi: float = 0.70,
        t_eq_lo: float = 0.30,
        is_composite: bool = False,
        layers: tuple[str, ...] = ("L3_active_graph",),
    ):
        super().__init__(
            name=name,
            operator_family=f"OP17_{mode}",
            model_family=model_family,
            static_len=static_len,
            is_composite=is_composite,
            layers=layers,
            static_unit_cost_lb=float(np.mean(base_costs)) * 0.05 if len(base_costs) > 0 else 0.0,
        )
        self.judge_call_prefix = judge_call_prefix
        self.left_ids = left_ids
        self.right_ids = right_ids
        self.base_probs = np.asarray(base_probs, dtype=float)
        self.base_costs = np.asarray(base_costs, dtype=float)
        self.mode = mode
        self.short_circuit_vals = short_circuit_vals
        self.cpu_cost_per_edge = float(cpu_cost_per_edge)
        self.t_eq_hi = float(t_eq_hi)
        self.t_eq_lo = float(t_eq_lo)
        self._pair_to_idx: dict[tuple[str, str], int] = {
            (u, v): i for i, (u, v) in enumerate(zip(left_ids, right_ids))
        }

    def _get_gstate(self, state: ExecutionState) -> dict[str, Any]:
        if self.name not in state.graph_states:
            state.graph_states[self.name] = {
                "parent": {},            # Union-Find for active_eq
                "neq": set(),            # set of frozenset({rep_u, rep_v})
                "gt_adj": {},            # directed edges u -> set(v) for active_ord
                "queried_probs": {},     # edge_idx -> float
                "inferred_probs": {},    # edge_idx -> float
                "n_queries_done": 0,
                "n_edges_processed": 0,
            }
        return state.graph_states[self.name]

    @staticmethod
    def _find(parent: dict[str, str], x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _reachable(self, adj: dict[str, set[str]], src: str, dst: str) -> bool:
        if src == dst:
            return True
        seen = {src}
        stack = [src]
        while stack:
            cur = stack.pop()
            for nxt in adj.get(cur, ()):
                if nxt == dst:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    def _query_edge(self, state: ExecutionState, gs: dict[str, Any], idx: int, stage: str) -> float:
        if idx in gs["queried_probs"]:
            return float(gs["queried_probs"][idx])
        u, v = self.left_ids[idx], self.right_ids[idx]
        # Canonical undirected key for symmetric EQ (so (u,v) & (v,u) bill ONCE!)
        if self.mode == "active_eq":
            a, b = (u, v) if u <= v else (v, u)
            ck = f"{self.judge_call_prefix}::eq::{a}::{b}"
        else:
            ck = f"{self.judge_call_prefix}::{idx}"
        state.bill_once(ck, float(self.base_costs[idx]), stage=stage)
        p = float(self.base_probs[idx])
        gs["queried_probs"][idx] = p
        gs["n_queries_done"] += 1

        if self.mode == "active_eq":
            ru, rv = self._find(gs["parent"], u), self._find(gs["parent"], v)
            if p >= self.t_eq_hi and ru != rv and frozenset((ru, rv)) not in gs["neq"]:
                gs["parent"][ru] = rv
                # Propagate neq sets safely
                new_neq = set()
                for pair in gs["neq"]:
                    ps = [self._find(gs["parent"], x) for x in pair]
                    if ps[0] != ps[1]:
                        new_neq.add(frozenset(ps))
                gs["neq"] = new_neq
            elif p <= self.t_eq_lo and ru != rv:
                gs["neq"].add(frozenset((ru, rv)))
            # Also populate reverse edge in cache
            rev = self._pair_to_idx.get((v, u))
            if rev is not None and rev not in gs["queried_probs"]:
                gs["inferred_probs"][rev] = p
        elif self.mode == "active_ord":
            if p >= self.t_eq_hi and not self._reachable(gs["gt_adj"], v, u):
                gs["gt_adj"].setdefault(u, set()).add(v)
            elif p <= self.t_eq_lo and not self._reachable(gs["gt_adj"], u, v):
                gs["gt_adj"].setdefault(v, set()).add(u)
        return p

    def _can_infer(self, gs: dict[str, Any], idx: int) -> float | None:
        if idx in gs["queried_probs"]:
            return float(gs["queried_probs"][idx])
        if idx in gs["inferred_probs"]:
            return float(gs["inferred_probs"][idx])
        u, v = self.left_ids[idx], self.right_ids[idx]
        if self.mode == "active_eq":
            ru, rv = self._find(gs["parent"], u), self._find(gs["parent"], v)
            if ru == rv:
                return 0.92
            if frozenset((ru, rv)) in gs["neq"]:
                return 0.05
            return None
        if self.mode == "active_ord":
            if self._reachable(gs["gt_adj"], u, v):
                return 0.92
            if self._reachable(gs["gt_adj"], v, u):
                return 0.05
            return None
        return None

    def estimate_probe_increment_cost(self, state: ExecutionState, target_idxs: np.ndarray) -> float:
        """Conservative pre-call upper bound: un-inferred, non-short-circuited edges pay direct judge cost."""
        gs = self._get_gstate(state)
        inc = 0.0
        seen: set[str] = set()
        for raw_i in target_idxs:
            i = int(raw_i)
            if self.short_circuit_vals is not None and self.short_circuit_vals[i] is not None:
                continue
            if self._can_infer(gs, i) is not None:
                continue
            u, v = self.left_ids[i], self.right_ids[i]
            if self.mode == "active_eq":
                a, b = (u, v) if u <= v else (v, u)
                ck = f"{self.judge_call_prefix}::eq::{a}::{b}"
            else:
                ck = f"{self.judge_call_prefix}::{i}"
            if not state.is_paid(ck) and ck not in seen:
                inc += float(self.base_costs[i])
                seen.add(ck)
        return inc

    def materialize_on_indices(self, state: ExecutionState, target_idxs: np.ndarray, *, stage: str) -> dict[str, Any]:
        gs = self._get_gstate(state)
        k = len(target_idxs)
        out_p = np.zeros(k, dtype=float)
        out_c = np.zeros(k, dtype=float)
        elig = np.ones(k, dtype=bool)
        fixed = np.zeros(k, dtype=int)

        for pos, raw_i in enumerate(target_idxs):
            i = int(raw_i)
            gs["n_edges_processed"] += 1
            if self.cpu_cost_per_edge > 0:
                state.bill_once(f"cpu_graph::{self.name}::{i}", self.cpu_cost_per_edge, stage="cpu")

            if self.short_circuit_vals is not None and self.short_circuit_vals[i] is not None:
                val = int(self.short_circuit_vals[i])  # type: ignore[arg-type]
                out_p[pos] = float(val)
                out_c[pos] = self.cpu_cost_per_edge
                elig[pos] = False
                fixed[pos] = val
                # Short-circuit positive/negative can ALSO safely enrich graph state!
                u, v = self.left_ids[i], self.right_ids[i]
                if self.mode == "active_eq":
                    ru, rv = self._find(gs["parent"], u), self._find(gs["parent"], v)
                    if val == 1 and ru != rv and frozenset((ru, rv)) not in gs["neq"]:
                        gs["parent"][ru] = rv
                    elif val == 0 and ru != rv:
                        gs["neq"].add(frozenset((ru, rv)))
                continue

            inf = self._can_infer(gs, i)
            if inf is not None:
                out_p[pos] = inf
                out_c[pos] = self.cpu_cost_per_edge
            else:
                before = state.total_cost
                p = self._query_edge(state, gs, i, stage)
                delta_c = state.total_cost - before
                out_p[pos] = p
                out_c[pos] = delta_c + self.cpu_cost_per_edge
        return {"probs": out_p, "item_costs": out_c, "eligible_mask": elig, "fixed_pred": fixed}

    def predict_remaining_cost(
        self,
        state: ExecutionState,
        probe_idx: np.ndarray,
        probe_item_costs: np.ndarray,
        weights_probe: np.ndarray,
        rem_idx: np.ndarray,
    ) -> float:
        """Graph-aware remaining cost prediction:
        Counts remaining unresolved, non-inferred edges and estimates active query fraction
        using a conservative upper bound (max of empirical active query fraction and O(n*c / |E|) bound).
        """
        if len(rem_idx) == 0:
            return 0.0
        gs = self._get_gstate(state)
        unresolved = []
        for raw_i in rem_idx:
            i = int(raw_i)
            if self.short_circuit_vals is not None and self.short_circuit_vals[i] is not None:
                continue
            if self._can_infer(gs, i) is not None:
                continue
            unresolved.append(i)
        if not unresolved:
            return float(len(rem_idx) * self.cpu_cost_per_edge)
        # Active EQ/Ord on a graph of V entities queries at most ~0.5 * |E_unresolved| (symmetry) and typically
        # scales as O(V * k / |E|) once components form. Estimate conservatively from observed query fraction
        # capped at symmetry factor 0.50!
        n_ent = len(set(self.left_ids) | set(self.right_ids))
        mean_edge_cost = float(np.mean(self.base_costs[probe_idx])) if len(probe_idx) > 0 else float(np.mean(self.base_costs))
        if self.mode == "active_eq":
            # Symmetry already cuts directed pairs by 0.5; clustering further reduces
            est_frac = min(0.50, max(float(2.5 * n_ent / max(1, len(self.base_costs))), 0.25))
            # Blend with observed unresolved probe query rate
            obs_rate = float(np.mean(probe_item_costs > self.cpu_cost_per_edge + 1e-12)) if len(probe_item_costs) > 0 else 0.5
            q_frac = min(0.50, max(est_frac, 0.5 * obs_rate))
        else:
            # Active-Ord: binary insertion ~ V log2(V) comparisons
            est_frac = min(0.50, float(1.5 * n_ent * math.log2(max(2, n_ent)) / max(1, len(self.base_costs))))
            q_frac = min(0.50, max(est_frac, 0.15))
        return float(len(unresolved) * q_frac * mean_edge_cost + len(rem_idx) * self.cpu_cost_per_edge)


# ---------------------------------------------------------------------------
# 6. Query Environment & Restricted DAG Compiler
# ---------------------------------------------------------------------------

@dataclass
class QueryExecutionEnv:
    """Strictly label-isolated execution environment passed to Optimizer V3.
    Notice: y_true is NOT a field here! Only ReferenceProvider can supply probe labels.
    """

    qid: str
    n_total: int
    op_type: str                     # "filter" | "join"
    clusters: list[str]
    right_clusters: list[str] | None
    static_len: np.ndarray
    b0_plan_name: str
    plans: dict[str, PlanExecutor]
    reference: ReferenceProvider
    proxy: ProxyProvider | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def compile_admissible_plans(
    all_plans: dict[str, PlanExecutor],
    *,
    allowed_model_families: set[str] | None = None,
    query_meta: dict[str, Any] | None = None,
    include_null_plans: bool = True,
) -> tuple[dict[str, PlanExecutor], list[dict[str, str]]]:
    """Static zero-cost compiler enforcing typed preconditions & banning anti-patterns."""
    qmeta = query_meta or {}
    admissible: dict[str, PlanExecutor] = {}
    rejected: list[dict[str, str]] = []

    single_model_mode = allowed_model_families is not None and len(allowed_model_families) == 1

    for pname, plan in all_plans.items():
        if plan.is_null:
            if include_null_plans:
                admissible[pname] = plan
            else:
                rejected.append({"plan": pname, "reason": "null_plans_disabled"})
            continue

        # Model catalog restriction (|M| = 1 closes cross-model axis E)
        if allowed_model_families is not None and plan.model_family not in allowed_model_families:
            if not (plan.model_family == "hybrid" and not single_model_mode):
                rejected.append({"plan": pname, "reason": f"model_not_in_catalog:{plan.model_family}"})
                continue
        if single_model_mode and plan.operator_family in ("OP19", "OP20a_voi", "OP20b_logitfree"):
            rejected.append({"plan": pname, "reason": "single_model_mode_closes_axis_E"})
            continue

        # Structural precondition gates
        if plan.operator_family == "OP08" and not qmeta.get("is_1d_order", False):
            rejected.append({"plan": pname, "reason": "precondition_failed:not_1d_order"})
            continue
        if plan.operator_family == "OP17_active_eq" and not qmeta.get("is_equivalence", False):
            rejected.append({"plan": pname, "reason": "precondition_failed:not_equivalence"})
            continue
        if plan.operator_family == "OP17_active_ord" and not qmeta.get("is_1d_order", False):
            rejected.append({"plan": pname, "reason": "precondition_failed:not_strict_order"})
            continue
        if plan.operator_family == "OP06" and qmeta.get("op_type") == "filter" and not qmeta.get("allow_single_table_op06", False):
            rejected.append({"plan": pname, "reason": "antipattern_banned:single_table_high_expansion_op06"})
            continue
        if plan.operator_family in ("OP03_group_binary", "OP03_group_cw") and qmeta.get("op_type") != "filter":
            rejected.append({"plan": pname, "reason": "precondition_failed:op03_filter_only"})
            continue

        admissible[pname] = plan

    return admissible, rejected


# ---------------------------------------------------------------------------
# 7. Two-Stage Adaptive Proxy Gate & Post-Stratified HT Sampling
# ---------------------------------------------------------------------------

@dataclass
class ProbeSampleV3:
    indices: np.ndarray
    weights: np.ndarray            # Full-population HT weights N_h / n_h (sum = N) for utility
    rem_weights: np.ndarray        # Remaining-population weights (N_h - n_h) / n_h (sum = N - n_p) for remaining cost!
    strata: np.ndarray
    stratum_sizes: dict[int, int]
    strategy: str
    gate_state: str
    proxy_auc_est: float | None = None
    pi_hat_stage1: float | None = None


def assign_proxy_strata(proxy_scores: np.ndarray, quantiles: tuple[float, float] = (0.65, 0.90)) -> tuple[np.ndarray, dict[int, int]]:
    q1, q2 = np.quantile(proxy_scores, quantiles)
    s = np.asarray(proxy_scores, dtype=float)
    st = np.zeros(len(s), dtype=int)
    st[s >= q1] = 1
    st[s >= q2] = 2
    sizes = {h: int((st == h).sum()) for h in (0, 1, 2)}
    return st, sizes


def recompute_post_stratified_ht_weights(
    indices: np.ndarray,
    full_strata: np.ndarray,
    stratum_sizes: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact conditional-on-counts HT weights:
    - full_weights: N_h / m_h (unbiased for full population T)
    - rem_weights:  (N_h - m_h) / m_h (unbiased for remaining unprobed population T \\ P!)
    """
    st = full_strata[indices]
    w_full = np.zeros(len(indices), dtype=float)
    w_rem = np.zeros(len(indices), dtype=float)
    for h in (0, 1, 2):
        mask = st == h
        if mask.any():
            mh = float(mask.sum())
            nh = float(stratum_sizes[h])
            w_full[mask] = nh / mh
            w_rem[mask] = max(0.0, nh - mh) / mh
    return st, w_full, w_rem


def extend_probe_v3(
    prev: ProbeSampleV3,
    n_total: int,
    add_n: int,
    rng: np.random.Generator,
    full_strata: np.ndarray | None = None,
    stratum_sizes: dict[int, int] | None = None,
    alloc_fracs: tuple[float, float, float] = (0.20, 0.30, 0.50),
) -> tuple[ProbeSampleV3, np.ndarray]:
    """Extend probe either uniformly or with stratified top-enrichment, returning (new_probe, newly_added_idxs)."""
    used = set(prev.indices.tolist())
    if prev.strategy == "uniform" or full_strata is None or stratum_sizes is None:
        avail = np.array([i for i in range(n_total) if i not in used], dtype=int)
        k_add = min(add_n, len(avail))
        if k_add <= 0:
            return prev, np.array([], dtype=int)
        new_i = rng.choice(avail, size=k_add, replace=False)
        all_i = np.concatenate([prev.indices, new_i])
        return (
            ProbeSampleV3(
                indices=all_i,
                weights=np.full(len(all_i), float(n_total) / len(all_i), dtype=float),
                rem_weights=np.full(len(all_i), float(max(0, n_total - len(all_i))) / len(all_i), dtype=float),
                strata=np.zeros(len(all_i), dtype=int),
                stratum_sizes={0: n_total},
                strategy="uniform",
                gate_state=prev.gate_state,
                proxy_auc_est=prev.proxy_auc_est,
                pi_hat_stage1=prev.pi_hat_stage1,
            ),
            new_i,
        )

    avail_by_h = {h: np.array([i for i in np.flatnonzero(full_strata == h) if i not in used], dtype=int) for h in (0, 1, 2)}
    add_h = {h: min(len(avail_by_h[h]), int(round(add_n * alloc_fracs[h]))) for h in (0, 1, 2)}
    # Guarantee at least 1 sample in any stratum currently missing from prev.indices so HT covers entire domain!
    cur_st = full_strata[prev.indices]
    for h in (0, 1, 2):
        if stratum_sizes[h] > 0 and not np.any(cur_st == h) and add_h[h] == 0 and len(avail_by_h[h]) > 0:
            add_h[h] = 1
    tot_avail = sum(len(v) for v in avail_by_h.values())
    target_add = min(add_n, tot_avail)
    while sum(add_h.values()) < target_add:
        progressed = False
        for h in (2, 1, 0):
            if sum(add_h.values()) < target_add and add_h[h] < len(avail_by_h[h]):
                add_h[h] += 1
                progressed = True
        if not progressed:
            break
    while sum(add_h.values()) > target_add:
        progressed = False
        for h in (0, 1, 2):
            min_keep = 1 if (stratum_sizes[h] > 0 and not np.any(cur_st == h)) else 0
            if sum(add_h.values()) > target_add and add_h[h] > min_keep:
                add_h[h] -= 1
                progressed = True
        if not progressed:
            break

    new_parts = []
    for h in (0, 1, 2):
        if add_h[h] > 0:
            new_parts.append(rng.choice(avail_by_h[h], size=add_h[h], replace=False))
    new_i = np.concatenate(new_parts) if new_parts else np.array([], dtype=int)
    if len(new_i) == 0:
        return prev, new_i
    all_i = np.concatenate([prev.indices, new_i])
    st_arr, w_arr, w_rem_arr = recompute_post_stratified_ht_weights(all_i, full_strata, stratum_sizes)
    return (
        ProbeSampleV3(
            indices=all_i,
            weights=w_arr,
            rem_weights=w_rem_arr,
            strata=st_arr,
            stratum_sizes=stratum_sizes,
            strategy="adaptive_stratified",
            gate_state=prev.gate_state,
            proxy_auc_est=prev.proxy_auc_est,
            pi_hat_stage1=prev.pi_hat_stage1,
        ),
        new_i,
    )


# ---------------------------------------------------------------------------
# 8. Paired Stratified Entity-Cluster Bootstrap Estimator
# ---------------------------------------------------------------------------

def estimate_paired_stats_v3(
    u_matrix: np.ndarray,
    y_ref: np.ndarray,
    pred_matrix: np.ndarray,
    probe: ProbeSampleV3,
    clusters_probe: list[str],
    *,
    alpha: float = 0.10,
    n_draws: int = 400,
    seed: int = 20261203,
) -> dict[str, Any]:
    m_cands, n_p = u_matrix.shape
    w = probe.weights
    rng = np.random.default_rng(seed)

    u_point = np.array([ht_mean(u_matrix[k], w) for k in range(m_cands)], dtype=float)
    pos_w = float(np.sum(w[y_ref == 1]))
    rec_point = np.zeros(m_cands, dtype=float)
    for k in range(m_cands):
        tp_w = float(np.sum(w[(y_ref == 1) & (pred_matrix[k] == 1)]))
        rec_point[k] = tp_w / pos_w if pos_w > 1e-12 else 0.0

    u_draws = np.zeros((n_draws, m_cands), dtype=float)
    tp_draws = np.zeros((n_draws, m_cands), dtype=float)
    pos_draws = np.zeros((n_draws, 1), dtype=float)
    tp_mat = ((pred_matrix == 1) & (y_ref[None, :] == 1)).astype(float)

    stratum_ids = sorted(set(probe.strata.tolist()))
    tot_N = sum(float(probe.stratum_sizes[h]) for h in stratum_ids)

    for h in stratum_ids:
        h_idx = np.flatnonzero(probe.strata == h)
        if len(h_idx) == 0:
            continue
        cl_map: dict[str, list[int]] = {}
        for pos in h_idx:
            cl_map.setdefault(clusters_probe[pos], []).append(int(pos))
        cl_keys = sorted(cl_map.keys())
        n_cl = len(cl_keys)
        cl_u = np.zeros((n_cl, m_cands), dtype=float)
        cl_tp = np.zeros((n_cl, m_cands), dtype=float)
        cl_pos = np.zeros((n_cl, 1), dtype=float)
        cl_sz = np.zeros((n_cl, 1), dtype=float)
        for ci, ck in enumerate(cl_keys):
            arr = np.asarray(cl_map[ck], dtype=int)
            cl_u[ci] = u_matrix[:, arr].sum(axis=1)
            cl_tp[ci] = tp_mat[:, arr].sum(axis=1)
            cl_pos[ci, 0] = float(y_ref[arr].sum())
            cl_sz[ci, 0] = float(len(arr))
        counts = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=n_draws).astype(float)
        denom = np.clip(counts @ cl_sz, 1e-12, None)
        w_h = float(probe.stratum_sizes[h]) / max(1e-12, tot_N)
        u_draws += w_h * ((counts @ cl_u) / denom)
        tp_draws += w_h * ((counts @ cl_tp) / denom)
        pos_draws += w_h * ((counts @ cl_pos) / denom)

    r_draws = np.where(pos_draws > 1e-12, tp_draws / np.clip(pos_draws, 1e-12, None), 0.0)
    diffs = u_draws[:, :, None] - u_draws[:, None, :]
    diff_lcb = np.quantile(diffs, alpha, axis=0)
    diff_ucb = np.quantile(diffs, 1.0 - alpha, axis=0)
    np.fill_diagonal(diff_lcb, 0.0)
    np.fill_diagonal(diff_ucb, 0.0)

    return {
        "u_point": u_point,
        "u_lcb": np.quantile(u_draws, alpha, axis=0),
        "u_ucb": np.quantile(u_draws, 1.0 - alpha, axis=0),
        "rec_point": rec_point,
        "rec_lcb": np.quantile(r_draws, alpha, axis=0),
        "diff_lcb": diff_lcb,
        "diff_ucb": diff_ucb,
        "zero_pos_ref": bool(pos_w <= 1e-12),
    }


# ---------------------------------------------------------------------------
# 9. Optimizer V3 Config & Main Execution Loop
# ---------------------------------------------------------------------------

@dataclass
class OptimizerV3Config:
    name: str = "OptV3_Adaptive"
    probe_mode: str = "adaptive_gated"   # "adaptive_gated" | "uniform_seq" | "fixed_uniform"
    n_probe_stage1: int = 20             # Stage-1 uniform probe for adaptive proxy gate
    n_probe_step: int = 20
    n_probe_max: int = 120
    min_probe_size: int = 10
    min_pos_stop: int = 5
    proxy_auc_threshold: float = 0.65
    proxy_pi_threshold: float = 0.15
    proxy_min_n: int = 1000
    allow_zero_pos_enrichment: bool = True
    successive_elimination: bool = True
    cal_modes: tuple[str, ...] = ("raw_tau", "platt_tau", "emp_tau")
    include_null_plans: bool = True
    safety_margin: float = 0.02          # delta_B
    probe_budget_cap_frac: float = 0.45  # hard pre-call cap on probe fraction of budget
    alpha: float = 0.10
    objective_mode: str = "budget"       # "budget" | "net_utility" | "min_recall"
    lam_net: float = 0.15
    min_recall: float = 0.50
    n_boot_draws: int = 400
    enable_precall_pruning: bool = True


def run_optimizer_v3(
    env: QueryExecutionEnv,
    budget_abs: float,
    obj: dict[str, float],
    cfg: OptimizerV3Config,
    seed: int,
    *,
    c_b0_ref: float | None = None,
) -> dict[str, Any]:
    """End-to-end Optimizer V3 execution with pre-call budget reservation,
    dependency-aware state billing, and zero y_true access in deployable mode.
    """
    rng = np.random.default_rng(seed)
    n_total = env.n_total
    state = ExecutionState()
    eff_budget = (1.0 - cfg.safety_margin) * budget_abs
    probe_cap = cfg.probe_budget_cap_frac * budget_abs if cfg.objective_mode in ("budget", "min_recall") else float("inf")

    base_plans = [p for p in env.plans.values() if (cfg.include_null_plans or not p.is_null)]
    non_null_plans = [p for p in base_plans if not p.is_null]

    # Step 0: Zero-cost pre-call static pruning of plans whose static lower bound alone exceeds budget!
    active_names: set[str] = set()
    pruned_static: list[str] = []
    for p in non_null_plans:
        if cfg.enable_precall_pruning and cfg.objective_mode in ("budget", "min_recall"):
            if p.static_cost_lower_bound() > budget_abs * 1.05 + 1e-9:
                pruned_static.append(p.name)
                continue
        active_names.add(p.name)

    # Always keep at least the cheapest non-null plan if budget allows anything > 0
    if not active_names and non_null_plans and budget_abs > 0:
        cheapest = min(non_null_plans, key=lambda p: p.static_cost_lower_bound())
        if cheapest.static_cost_lower_bound() <= budget_abs * 1.05 + 1e-9:
            active_names.add(cheapest.name)

    # Step 1: Pre-call budget reservation for Round-1 uniform probe!
    # If ZERO non-null plans can fit in budget, do NOT waste any probe/reference/proxy calls!
    if not active_names:
        cand_stage1_idx = np.array([], dtype=int)
    else:
        n_stage1 = min(cfg.n_probe_stage1 if cfg.probe_mode == "adaptive_gated" else max(cfg.n_probe_stage1, 40), n_total)
        if cfg.probe_mode == "fixed_uniform":
            n_stage1 = min(cfg.n_probe_max, n_total)
        cand_stage1_idx = rng.choice(n_total, size=n_stage1, replace=False) if n_stage1 > 0 else np.array([], dtype=int)

    if cfg.objective_mode in ("budget", "min_recall") and len(cand_stage1_idx) > 0:
        while len(cand_stage1_idx) > 0:
            est_r1 = env.reference.estimate_cost(state, cand_stage1_idx)
            for pn in active_names:
                est_r1 += env.plans[pn].estimate_probe_increment_cost(state, cand_stage1_idx)
            if env.proxy is not None and cfg.probe_mode == "adaptive_gated":
                est_r1 += env.proxy.estimate_cost(state, cand_stage1_idx)
            if est_r1 <= probe_cap + 1e-9:
                break
            if len(active_names) > 1:
                most_exp = max(active_names, key=lambda pn: env.plans[pn].estimate_probe_increment_cost(state, cand_stage1_idx))
                active_names.remove(most_exp)
                pruned_static.append(f"precall_r1:{most_exp}")
                continue
            if len(cand_stage1_idx) > cfg.min_probe_size:
                new_k = max(cfg.min_probe_size, len(cand_stage1_idx) // 2)
                cand_stage1_idx = cand_stage1_idx[:new_k]
                continue
            cand_stage1_idx = np.array([], dtype=int)
            break

    # Handle immediate budget infeasibility / null-only regime (zero calls wasted!)
    if len(cand_stage1_idx) == 0:
        pred_final = np.zeros(n_total, dtype=int)
        recall_infeasible = bool(cfg.objective_mode == "min_recall" and cfg.min_recall > 0)
        is_budget_inf = (not cfg.include_null_plans) or recall_infeasible or (len(active_names) > 0)
        status = "INFEASIBLE_BUDGET" if is_budget_inf else "OK_NULL_ONLY"
        return {
            "chosen_plan": "NULL_ALL_REJECT",
            "chosen_cal": "raw_tau",
            "pred_final": pred_final,
            "n_probe": 0,
            "probe_pos_ref": 0,
            "rounds": 0,
            "gate_state": "skipped_budget_infeasible" if is_budget_inf else "skipped_null_only",
            "proxy_auc_est": None,
            "constraint_status": status,
            "budget_infeasible": is_budget_inf,
            "recall_infeasible": recall_infeasible,
            "best_effort_unmet_sla": is_budget_inf or recall_infeasible,
            "reference_mode": env.reference.mode,
            "reference_source": env.reference.source_name,
            "deployable": env.reference.deployable,
            "pruned_static": pruned_static,
            "actual_total_cost": state.total_cost,
            "stage_costs": dict(state.stage_costs),
            "pred_cost": 0.0,
            "pred_u": 0.0,
            "n_unique_calls": len(state.call_ledger),
            "call_keys": sorted(state.call_ledger.keys()),
            "statistical_guarantee": "empirical_heuristic_only",
        }

    # Acquire Round-1 uniform probe
    probe = ProbeSampleV3(
        indices=cand_stage1_idx,
        weights=np.full(len(cand_stage1_idx), float(n_total) / len(cand_stage1_idx), dtype=float),
        rem_weights=np.full(len(cand_stage1_idx), float(max(0, n_total - len(cand_stage1_idx))) / len(cand_stage1_idx), dtype=float),
        strata=np.zeros(len(cand_stage1_idx), dtype=int),
        stratum_sizes={0: n_total},
        strategy="uniform",
        gate_state="uniform_only" if cfg.probe_mode != "adaptive_gated" else "pending_stage1",
    )
    y_ref_map: dict[int, int] = {}
    plan_probe_cache: dict[str, dict[int, tuple[float, float, bool, int]]] = {p.name: {} for p in base_plans}

    def materialize_batch(batch_idx: np.ndarray, plans_to_run: set[str]) -> None:
        if len(batch_idx) == 0:
            return
        y_batch = env.reference.acquire_labels(state, batch_idx)
        for i, yv in zip(batch_idx.tolist(), y_batch.tolist()):
            y_ref_map[int(i)] = int(yv)
        for pn in sorted(plans_to_run):
            res = env.plans[pn].materialize_on_indices(state, batch_idx, stage="probe")
            cache = plan_probe_cache[pn]
            for pos, i in enumerate(batch_idx.tolist()):
                cache[int(i)] = (
                    float(res["probs"][pos]),
                    float(res["item_costs"][pos]),
                    bool(res["eligible_mask"][pos]),
                    int(res["fixed_pred"][pos]),
                )

    materialize_batch(probe.indices, active_names)

    # Step 2: Two-stage Adaptive Proxy Gate (Fix 2 + explicit zero-positive / unestimable-AUC path!)
    full_strata: np.ndarray | None = None
    stratum_sizes: dict[int, int] | None = None
    if cfg.probe_mode == "adaptive_gated" and env.proxy is not None:
        y_s1 = np.asarray([y_ref_map[int(i)] for i in probe.indices], dtype=int)
        n_pos_s1 = int(y_s1.sum())
        n_neg_s1 = len(y_s1) - n_pos_s1
        pi_hat = float(y_s1.mean())
        probe.pi_hat_stage1 = pi_hat

        # Score proxy ONLY on Stage-1 uniform items first (tiny cost!)
        p_s1 = env.proxy.acquire(state, probe.indices, stage="proxy")
        auc_est = fast_auc(y_s1, p_s1)
        probe.proxy_auc_est = auc_est

        # Check if full-table proxy scoring fits in remaining probe budget
        all_idx = np.arange(n_total, dtype=int)
        full_proxy_inc = env.proxy.estimate_cost(state, all_idx)
        proxy_affordable = (state.total_cost + full_proxy_inc <= probe_cap + 1e-9)

        if n_pos_s1 == 0:
            # Explicit insufficient-support path: DO NOT declare proxy invalid or reject-safe!
            probe.gate_state = "insufficient_support_zero_pos"
            if (
                cfg.allow_zero_pos_enrichment
                and n_total >= cfg.proxy_min_n
                and proxy_affordable
            ):
                s_all = env.proxy.acquire(state, all_idx, stage="proxy")
                full_strata, stratum_sizes = assign_proxy_strata(s_all)
                st_arr, w_arr, w_rem_arr = recompute_post_stratified_ht_weights(probe.indices, full_strata, stratum_sizes)
                probe.strata = st_arr
                probe.weights = w_arr
                probe.rem_weights = w_rem_arr
                probe.stratum_sizes = stratum_sizes
                probe.strategy = "adaptive_stratified"
                probe.gate_state = "insufficient_support_zero_pos_enriched"
        elif n_neg_s1 == 0:
            probe.gate_state = "insufficient_support_all_pos"
        elif (
            n_total >= cfg.proxy_min_n
            and auc_est is not None
            and auc_est >= cfg.proxy_auc_threshold
            and pi_hat < cfg.proxy_pi_threshold
            and proxy_affordable
        ):
            s_all = env.proxy.acquire(state, all_idx, stage="proxy")
            full_strata, stratum_sizes = assign_proxy_strata(s_all)
            st_arr, w_arr, w_rem_arr = recompute_post_stratified_ht_weights(probe.indices, full_strata, stratum_sizes)
            probe.strata = st_arr
            probe.weights = w_arr
            probe.rem_weights = w_rem_arr
            probe.stratum_sizes = stratum_sizes
            probe.strategy = "adaptive_stratified"
            probe.gate_state = "proxy_activated"
        else:
            probe.gate_state = "proxy_rejected_weak_or_dense_or_small"

    # Evaluation helper for current probe state
    def eval_probe_state(cur_probe: ProbeSampleV3) -> tuple[list[tuple[str, str]], dict[str, Any], dict[str, float]]:
        p_idx = cur_probe.indices
        rem_mask = np.ones(n_total, dtype=bool)
        rem_mask[p_idx] = False
        rem_idx = np.flatnonzero(rem_mask)

        y_p = np.asarray([y_ref_map[int(i)] for i in p_idx], dtype=int)
        w_p = cur_probe.weights
        cl_p = [env.clusters[int(i)] for i in p_idx]

        cand_list: list[tuple[str, str]] = []
        u_rows: list[np.ndarray] = []
        pred_rows: list[np.ndarray] = []
        pred_tot_cost: dict[str, float] = {}

        for plan in base_plans:
            if not plan.is_null and plan.name not in active_names:
                continue
            modes = ("raw_tau",) if plan.is_null else cfg.cal_modes
            if plan.is_null:
                p_arr = np.full(len(p_idx), float(plan.fixed_pred or 0), dtype=float)
                c_arr = np.zeros(len(p_idx), dtype=float)
                elig_p = np.zeros(len(p_idx), dtype=bool)
                fixed_p = np.full(len(p_idx), int(plan.fixed_pred or 0), dtype=int)
                rem_c = 0.0
            else:
                cache = plan_probe_cache[plan.name]
                p_arr = np.asarray([cache[int(i)][0] for i in p_idx], dtype=float)
                c_arr = np.asarray([cache[int(i)][1] for i in p_idx], dtype=float)
                elig_p = np.asarray([cache[int(i)][2] for i in p_idx], dtype=bool)
                fixed_p = np.asarray([cache[int(i)][3] for i in p_idx], dtype=int)
                rem_c = plan.predict_remaining_cost(state, p_idx, c_arr, cur_probe.rem_weights, rem_idx)

            tot_c_est = state.total_cost + rem_c
            for cm in modes:
                cid = f"{plan.name}__{cm}"
                oof_p, _ = fit_and_apply_cluster_oof_cal(
                    cm,
                    p_arr,
                    y_p,
                    w_p,
                    cl_p,
                    p_arr[:1],
                    obj,
                    is_null=plan.is_null,
                    fixed_pred=plan.fixed_pred,
                    eligible_mask_probe=elig_p,
                    eligible_mask_target=elig_p[:1],
                    fixed_ineligible_pred_probe=fixed_p,
                    fixed_ineligible_pred_target=fixed_p[:1],
                )
                u_p = per_item_utility(y_p, oof_p, obj)
                cand_list.append((plan.name, cm))
                u_rows.append(u_p)
                pred_rows.append(oof_p)
                pred_tot_cost[cid] = tot_c_est

        stats = estimate_paired_stats_v3(
            np.vstack(u_rows),
            y_p,
            np.vstack(pred_rows),
            cur_probe,
            cl_p,
            alpha=cfg.alpha,
            n_draws=cfg.n_boot_draws,
            seed=(seed + 1009 * len(p_idx)) & 0xFFFFFFFF,
        )
        stats["cand_ids"] = [f"{pn}__{cm}" for pn, cm in cand_list]
        return cand_list, stats, pred_tot_cost

    cand_list, stats, pred_tot_cost = eval_probe_state(probe)

    # Step 3: Sequential Stopping + Successive Elimination with Pre-Call Budget Reservation
    rounds = 1
    c_b0_norm = max(1e-9, float(c_b0_ref if c_b0_ref is not None else budget_abs))
    while cfg.probe_mode != "fixed_uniform" and len(probe.indices) < cfg.n_probe_max:
        y_p = np.asarray([y_ref_map[int(i)] for i in probe.indices], dtype=int)
        n_pos = int(y_p.sum())
        cand_ids = stats["cand_ids"]

        if cfg.objective_mode in ("budget", "min_recall"):
            feas = [i for i, cid in enumerate(cand_ids) if pred_tot_cost[cid] <= eff_budget + 1e-9]
        else:
            feas = list(range(len(cand_ids)))
        if not feas:
            break

        if cfg.objective_mode == "net_utility":
            best_pos = max(feas, key=lambda i: stats["u_lcb"][i] - cfg.lam_net * (pred_tot_cost[cand_ids[i]] / c_b0_norm))
        else:
            best_pos = max(feas, key=lambda i: stats["u_lcb"][i])

        # Successive elimination: NEVER eliminate plans during zero-positive insufficient support!
        if cfg.successive_elimination and len(active_names) > 1 and n_pos >= 2:
            to_drop = set()
            for pname in list(active_names):
                p_cands = [i for i, (pn, _) in enumerate(cand_list) if pn == pname]
                if p_cands and all(stats["diff_ucb"][i, best_pos] < -0.005 for i in p_cands):
                    if pred_tot_cost[cand_ids[p_cands[0]]] >= pred_tot_cost[cand_ids[best_pos]] - 1e-9:
                        to_drop.add(pname)
            active_names -= to_drop

        # Stop if sufficient positives AND top feasible separates cleanly (or <= 1 feasible non-null)
        separated = all((i == best_pos) or (stats["diff_lcb"][best_pos, i] > -0.01) for i in feas)
        if n_pos >= cfg.min_pos_stop and (len(feas) <= 1 or separated):
            break

        # Propose next probe batch and run PRE-CALL BUDGET CHECK before spending!
        next_step = min(cfg.n_probe_step, cfg.n_probe_max - len(probe.indices))
        proposed_probe, new_items = extend_probe_v3(
            probe, n_total, next_step, rng, full_strata=full_strata, stratum_sizes=stratum_sizes
        )
        if len(new_items) == 0:
            break

        inc_cost = env.reference.estimate_cost(state, new_items)
        for pn in active_names:
            inc_cost += env.plans[pn].estimate_probe_increment_cost(state, new_items)
        if cfg.objective_mode in ("budget", "min_recall") and (state.total_cost + inc_cost > probe_cap + 1e-9):
            break

        probe = proposed_probe
        materialize_batch(new_items, active_names)
        rounds += 1
        cand_list, stats, pred_tot_cost = eval_probe_state(probe)

    # Step 4: Final Selection with Explicit Budget & Recall Infeasibility Statuses!
    cand_ids = stats["cand_ids"]
    if cfg.objective_mode in ("budget", "min_recall"):
        feas = [i for i, cid in enumerate(cand_ids) if pred_tot_cost[cid] <= eff_budget + 1e-9]
    else:
        feas = list(range(len(cand_ids)))

    budget_infeasible = False
    recall_infeasible = False
    best_effort_unmet_sla = False
    constraint_status = "OK"

    if not feas:
        budget_infeasible = True
        best_effort_unmet_sla = True
        constraint_status = "INFEASIBLE_BUDGET"
        chosen_i = int(np.argmin([pred_tot_cost[cid] for cid in cand_ids]))
    else:
        if cfg.objective_mode == "min_recall":
            rec_feas = [i for i in feas if stats["rec_lcb"][i] >= cfg.min_recall]
            if rec_feas:
                pool = rec_feas
            else:
                # Explicit recall infeasibility! Still provide best-effort execution but NEVER claim SLA met!
                recall_infeasible = True
                best_effort_unmet_sla = True
                constraint_status = "INFEASIBLE_RECALL"
                pool = [max(feas, key=lambda i: (stats["rec_point"][i], stats["u_lcb"][i]))]
        else:
            pool = feas

        if cfg.objective_mode == "net_utility":
            chosen_i = max(pool, key=lambda i: stats["u_lcb"][i] - cfg.lam_net * (pred_tot_cost[cand_ids[i]] / c_b0_norm))
        else:
            best_lcb = max(pool, key=lambda i: stats["u_lcb"][i])
            b0_in_pool = [i for i in pool if cand_list[i][0] == env.b0_plan_name]
            if b0_in_pool:
                best_b0 = max(b0_in_pool, key=lambda i: stats["u_lcb"][i])
                if best_lcb != best_b0 and stats["diff_lcb"][best_lcb, best_b0] > 0.0:
                    chosen_i = best_lcb
                else:
                    chosen_i = best_b0
            else:
                chosen_i = best_lcb

    chosen_plan_name, chosen_cal = cand_list[chosen_i]
    chosen_cid = cand_ids[chosen_i]
    chosen_plan = env.plans[chosen_plan_name]

    # Step 5: Execute chosen plan on remaining items (reusing already-paid probe calls automatically via ExecutionState!)
    p_idx = probe.indices
    rem_mask = np.ones(n_total, dtype=bool)
    rem_mask[p_idx] = False
    rem_idx = np.flatnonzero(rem_mask)

    y_p = np.asarray([y_ref_map[int(i)] for i in p_idx], dtype=int)
    w_p = probe.weights
    cl_p = [env.clusters[int(i)] for i in p_idx]

    if chosen_plan.is_null:
        pred_final = np.full(n_total, int(chosen_plan.fixed_pred or 0), dtype=int)
    else:
        rem_res = chosen_plan.execute_remaining(state, rem_idx)
        cache = plan_probe_cache[chosen_plan.name]
        p_probe_arr = np.asarray([cache[int(i)][0] for i in p_idx], dtype=float)
        elig_probe = np.asarray([cache[int(i)][2] for i in p_idx], dtype=bool)
        fixed_probe = np.asarray([cache[int(i)][3] for i in p_idx], dtype=int)

        # Build full arrays in index order
        p_full = np.zeros(n_total, dtype=float)
        elig_full = np.ones(n_total, dtype=bool)
        fixed_full = np.zeros(n_total, dtype=int)

        p_full[p_idx] = p_probe_arr
        elig_full[p_idx] = elig_probe
        fixed_full[p_idx] = fixed_probe

        p_full[rem_idx] = rem_res["probs"]
        elig_full[rem_idx] = rem_res["eligible_mask"]
        fixed_full[rem_idx] = rem_res["fixed_pred"]

        _, pred_final = fit_and_apply_cluster_oof_cal(
            chosen_cal,
            p_probe_arr,
            y_p,
            w_p,
            cl_p,
            p_full,
            obj,
            is_null=False,
            eligible_mask_probe=elig_probe,
            eligible_mask_target=elig_full,
            fixed_ineligible_pred_probe=fixed_probe,
            fixed_ineligible_pred_target=fixed_full,
        )

    return {
        "chosen_plan": chosen_plan_name,
        "chosen_cal": chosen_cal,
        "pred_final": pred_final,
        "n_probe": int(len(p_idx)),
        "probe_pos_ref": int(y_p.sum()),
        "rounds": rounds,
        "gate_state": probe.gate_state,
        "proxy_auc_est": probe.proxy_auc_est,
        "constraint_status": constraint_status,
        "budget_infeasible": budget_infeasible,
        "recall_infeasible": recall_infeasible,
        "best_effort_unmet_sla": best_effort_unmet_sla,
        "reference_mode": env.reference.mode,
        "reference_source": env.reference.source_name,
        "deployable": env.reference.deployable,
        "pruned_static": pruned_static,
        "pred_u": float(stats["u_point"][chosen_i]),
        "pred_u_lcb": float(stats["u_lcb"][chosen_i]),
        "pred_cost": float(pred_tot_cost[chosen_cid]),
        "actual_total_cost": float(state.total_cost),
        "stage_costs": dict(state.stage_costs),
        "n_unique_calls": len(state.call_ledger),
        "call_keys": sorted(state.call_ledger.keys()),
        "statistical_guarantee": "empirical_heuristic_only",
    }


# ---------------------------------------------------------------------------
# 10. Separate Ground-Truth Evaluator (NEVER imported or called inside optimizer!)
# ---------------------------------------------------------------------------

def evaluate_trial_external(
    trial_out: dict[str, Any],
    y_true: np.ndarray,
    obj: dict[str, float],
    budget_abs: float,
    c_b0: float,
    *,
    objective_mode: str = "budget",
    min_recall: float = 0.50,
    penalty_gamma: float = 1.0,
    oracle_u: float | None = None,
) -> dict[str, Any]:
    """External evaluator consuming y_true ONLY AFTER optimizer finishes."""
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(trial_out["pred_final"], dtype=int)
    assert len(pred) == len(y), "Final prediction must cover 100% of domain!"

    actual_u = float(per_item_utility(y, pred, obj).mean())
    pos_tot = int(y.sum())
    actual_recall = float(((y == 1) & (pred == 1)).sum() / pos_tot) if pos_tot > 0 else 1.0
    tot_c = float(trial_out["actual_total_cost"])
    pred_c = float(trial_out["pred_cost"])
    violated = bool(tot_c > budget_abs + 1e-9) if objective_mode in ("budget", "min_recall") else False
    overshoot_frac = max(0.0, (tot_c - budget_abs) / max(1e-9, c_b0))
    cost_mape = abs(pred_c - tot_c) / max(1e-9, tot_c) if tot_c > 1e-12 else (0.0 if pred_c <= 1e-12 else 1.0)
    recall_violated = bool(objective_mode == "min_recall" and actual_recall < min_recall - 1e-9)

    out = {k: v for k, v in trial_out.items() if k not in ("pred_final", "call_keys")}
    out.update({
        "actual_u": actual_u,
        "actual_recall": actual_recall,
        "cost_ratio_b0": tot_c / max(1e-9, c_b0),
        "cost_mape": cost_mape,
        "violated": violated,
        "recall_violated": recall_violated,
        "overshoot_frac": overshoot_frac,
        "lcb_covered": bool(trial_out["pred_u_lcb"] <= actual_u + 1e-9) if "pred_u_lcb" in trial_out else None,
    })
    if oracle_u is not None:
        out["oracle_u"] = float(oracle_u)
        out["raw_regret"] = float(oracle_u - actual_u)
        out["pen_regret_g1"] = float((oracle_u - actual_u) + penalty_gamma * overshoot_frac)
    return out
