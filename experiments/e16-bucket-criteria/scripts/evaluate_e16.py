#!/usr/bin/env python3
"""Step 4 for E16: Complete selection (cal) and one-shot evaluation (test) pipeline.

Implements:
1. 5-fold grouped OOF Platt calibration on `cal`; `cal`-fitted Platt applied once to `test`
   (and pooled `cal` calibrator for unseen SemCEB D-confirm queries).
2. Single-bucket 5-tier quality/cost ladder and all 10 unordered tier-pair contrasts.
3. Bucketing discrimination diagnostics (variance share, 200x matched random control,
   quota scan, 25%-coverage upgrade concentration, descriptive k=4/8 group opportunity).
4. Exhaustive pool selection over all 10 two-tier pools, 10 three-tier pools, 5 single-tier,
   and all-5 control across [0.25x, 0.5x, 1.0x, 2.0x] of full 9B budget, comparing
   Single-Bucket vs Bucketed (with identical direct + cascade + skip action space).
5. Paired cluster bootstrap (1,000 resamples by shared source group) + BH correction.
6. Writes bucket_definitions.json, metrics_selection.csv, selected_policies.json,
   metrics_evaluation.csv, REPORT.md, and manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from scripts.launch_e16 import DEFAULT_LAUNCH_CONFIG, load_effective_config  # noqa: E402

TIERS = ["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b", "tdec_27b"]
TIER_LABELS = {
    "tdec_0p8b": "0.8B",
    "tdec_2b": "2B",
    "tdec_4b": "4B",
    "tdec_9b": "9B",
    "tdec_27b": "27B",
}
PRIMARY_FAMILIES = ["movie", "fever", "enron", "rotowire", "esci", "biodex"]
BUDGET_FRACTIONS = [0.25, 0.5, 1.0, 2.0]
OBJECTIVES = {
    "U_bal": (1.0, 1.0, 1.0),
    "U_hp": (1.0, 5.0, 1.0),
    "U_hr": (1.0, 1.0, 5.0),
    "U_htp": (3.0, 1.0, 1.0),
}
CASCADE_BANDS = [0.05, 0.12, 0.22, 0.35]  # half-width around tau in calibrated prob


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def fit_platt(probs: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    if len(y) < 4 or len(np.unique(y)) < 2:
        return None
    z = logit(probs).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=300)
    lr.fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def apply_platt(probs: np.ndarray, params: tuple[float, float] | None) -> np.ndarray:
    if params is None:
        return np.clip(probs, 1e-6, 1.0 - 1e-6)
    a, b = params
    z = np.clip(a * logit(probs) + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def grouped_oof_platt(
    probs: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    fallback_params: tuple[float, float] | None = None,
    n_splits: int = 5,
) -> np.ndarray:
    uniq_g = np.unique(groups)
    k = min(n_splits, len(uniq_g))
    if k < 2 or len(np.unique(y)) < 2:
        return apply_platt(probs, fallback_params)
    oof = np.zeros_like(probs, dtype=float)
    gkf = GroupKFold(n_splits=k)
    for tr, va in gkf.split(probs, y, groups):
        params = fit_platt(probs[tr], y[tr])
        if params is None:
            params = fallback_params
        oof[va] = apply_platt(probs[va], params)
    return oof


def utility_vec(pred: np.ndarray, y_raw: np.ndarray, labeled_mask: np.ndarray, obj_name: str) -> np.ndarray:
    r_tp, l_fp, l_fn = OBJECTIVES[obj_name]
    u = np.zeros(len(pred), dtype=float)
    m = labeled_mask
    y = np.where(m, y_raw, 0)
    u[m & (y == 1) & (pred == 1)] = r_tp
    u[m & (y == 0) & (pred == 1)] = -l_fp
    u[m & (y == 1) & (pred == 0)] = -l_fn
    return u


def prob_to_pred(probs: np.ndarray, obj_name: str) -> np.ndarray:
    r_tp, l_fp, l_fn = OBJECTIVES[obj_name]
    tau = l_fp / (r_tp + l_fp + l_fn)
    return (probs >= tau).astype(int)


def bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = pvals[idx] * m / (rank + 1)
        running = min(running, val)
        adj[idx] = min(1.0, running)
    return [round(float(x), 6) for x in adj]


# ---------------------------------------------------------------------------
# Bucketing helpers (fit strictly on cal, apply frozen cutpoints to test)
# ---------------------------------------------------------------------------

def fit_1d_bucket_spec(
    vals_cal: np.ndarray,
    groups_cal: np.ndarray,
    n_buckets: int,
    variant: str,
    min_items: int = 100,
    min_groups: int = 20,
) -> dict[str, Any] | None:
    valid_mask = np.isfinite(vals_cal)
    v_valid = vals_cal[valid_mask]
    if len(v_valid) < min_items or np.std(v_valid) < 1e-12:
        return None

    # Compute raw cutpoints (edges) on cal
    if variant == "zero_bucket_then_quantile" and (v_valid == 0).mean() >= 0.05:
        nz = v_valid[v_valid > 0]
        if len(nz) < min_items:
            edges = [0.0]
        else:
            qs = np.linspace(0, 1, n_buckets)[1:-1] if n_buckets > 2 else []
            q_edges = sorted(set(float(np.quantile(nz, q)) for q in qs if float(np.quantile(nz, q)) > 0.0))
            edges = [0.0] + q_edges
    else:
        qs = np.linspace(0, 1, n_buckets + 1)[1:-1]
        edges = sorted(set(float(np.quantile(v_valid, q)) for q in qs))

    # Merge adjacent buckets on cal if any non-missing bucket violates min_items or min_groups
    def _assign(arr: np.ndarray, ed: list[float], has_zero_sep: bool) -> np.ndarray:
        out = np.full(len(arr), -1, dtype=int)  # -1 = missing
        vm = np.isfinite(arr)
        if not vm.any():
            return out
        va = arr[vm]
        if has_zero_sep and ed and ed[0] == 0.0:
            b = np.zeros(len(va), dtype=int)
            pos = va > 0.0
            if pos.any():
                if len(ed) > 1:
                    b[pos] = np.searchsorted(ed[1:], va[pos], side="right") + 1
                else:
                    b[pos] = 1
            out[vm] = b
        else:
            out[vm] = np.searchsorted(ed, va, side="right")
        return out

    has_zero = (variant == "zero_bucket_then_quantile" and bool(edges) and edges[0] == 0.0)
    while len(edges) > 0:
        b_cal = _assign(vals_cal, edges, has_zero)
        uniq_b = sorted(b for b in np.unique(b_cal) if b >= 0)
        if len(uniq_b) < 2:
            return None
        bad = []
        for b in uniq_b:
            mask = (b_cal == b)
            cnt = int(mask.sum())
            gcnt = len(np.unique(groups_cal[mask]))
            if cnt < min_items or gcnt < min_groups:
                bad.append(b)
        if not bad:
            break
        # Drop the boundary adjacent to the first undersized bucket
        b0 = bad[0]
        drop_idx = min(b0, len(edges) - 1)
        edges.pop(drop_idx)
        if drop_idx == 0 and has_zero:
            has_zero = False

    b_cal = _assign(vals_cal, edges, has_zero)
    uniq_b = sorted(b for b in np.unique(b_cal) if b >= 0)
    if len(uniq_b) < 2:
        return None
    return {
        "kind": "1d",
        "variant": variant,
        "has_zero_bucket": has_zero,
        "edges": [float(e) for e in edges],
        "n_actual_buckets": len(uniq_b),
    }


def apply_bucket_spec(df_feat: pd.DataFrame, feat_name: str, spec: dict[str, Any]) -> np.ndarray:
    if spec["kind"] == "1d":
        arr = df_feat[feat_name].to_numpy(dtype=float)
        out = np.full(len(arr), -1, dtype=int)
        vm = np.isfinite(arr)
        va = arr[vm]
        ed = spec["edges"]
        if spec["has_zero_bucket"] and ed and ed[0] == 0.0:
            b = np.zeros(len(va), dtype=int)
            pos = va > 0.0
            if pos.any():
                b[pos] = (np.searchsorted(ed[1:], va[pos], side="right") + 1) if len(ed) > 1 else 1
            out[vm] = b
        else:
            out[vm] = np.searchsorted(ed, va, side="right")
        return out
    elif spec["kind"] == "2d":
        b1 = apply_bucket_spec(df_feat, spec["feat1"], spec["spec1"])
        b2 = apply_bucket_spec(df_feat, spec["feat2"], spec["spec2"])
        k2 = spec["spec2"]["n_actual_buckets"]
        out = np.where((b1 >= 0) & (b2 >= 0), b1 * k2 + b2, -1)
        return out
    raise ValueError(f"Unknown spec kind: {spec['kind']}")


def between_bucket_variance_share(scores: np.ndarray, buckets: np.ndarray) -> float:
    tot_var = float(np.var(scores))
    if tot_var < 1e-12:
        return 0.0
    mu = float(np.mean(scores))
    b_var = 0.0
    n = len(scores)
    for b in np.unique(buckets):
        m = (buckets == b)
        b_var += (m.sum() / n) * (float(scores[m].mean()) - mu) ** 2
    return float(b_var / tot_var)


def upgrade_gain_at_coverage(
    du: np.ndarray,
    buckets: np.ndarray,
    bucket_order: list[int],
    coverage: float = 0.25,
) -> tuple[float, float, float]:
    """Return (gain_at_cov, total_gain, gain_share) using frozen bucket_order and fixed item order tie-break."""
    tot_gain = float(du.sum())
    cap = int(round(coverage * len(du)))
    rem = cap
    gain = 0.0
    for b in bucket_order:
        idxs = np.flatnonzero(buckets == b)
        if len(idxs) == 0:
            continue
        take = min(rem, len(idxs))
        gain += float(du[idxs[:take]].sum())
        rem -= take
        if rem <= 0:
            break
    share = (gain / tot_gain) if tot_gain > 1e-9 else float("nan")
    return gain, tot_gain, share


def matched_random_controls(
    scores: np.ndarray,
    du: np.ndarray,
    buckets: np.ndarray,
    n_rep: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    """200x matched-size random bucket assignment -> return (97.5% quantile var_share, 97.5% quantile gain_share@25%)."""
    rng = np.random.default_rng(seed)
    n = len(scores)
    counts = [int((buckets == b).sum()) for b in sorted(np.unique(buckets))]
    tot_var = float(np.var(scores))
    mu = float(np.mean(scores))
    tot_gain = float(du.sum())
    cap = int(round(0.25 * n))

    vs_list = []
    gs_list = []
    for _ in range(n_rep):
        perm = rng.permutation(n)
        pos = 0
        b_var = 0.0
        b_means = []
        for c in counts:
            sl = perm[pos : pos + c]
            pos += c
            b_var += (c / n) * (float(scores[sl].mean()) - mu) ** 2
            b_means.append((float(du[sl].mean()), sl))
        vs_list.append(b_var / tot_var if tot_var > 1e-12 else 0.0)
        if tot_gain > 1e-9:
            b_means.sort(key=lambda x: -x[0])
            rem = cap
            g25 = 0.0
            for _, sl in b_means:
                take = min(rem, len(sl))
                g25 += float(du[sl[:take]].sum())
                rem -= take
                if rem <= 0:
                    break
            gs_list.append(g25 / tot_gain)
    vs_q975 = float(np.quantile(vs_list, 0.975))
    gs_q975 = float(np.quantile(gs_list, 0.975)) if gs_list else float("nan")
    return vs_q975, gs_q975


def quota_scan_position(
    diag_scores: np.ndarray,
    y: np.ndarray,
    buckets: np.ndarray,
    k_frac: float,
    pilot_per_bucket: int = 32,
) -> float:
    """Estimate bucket order using 32-item pilot per bucket (by diag_scores), return fraction of items scanned to reach k_frac of positives."""
    n = len(y)
    tot_pos = int(y.sum())
    target_pos = max(1, int(math.ceil(k_frac * tot_pos)))
    uniq_b = sorted(np.unique(buckets))

    pilot_idx = []
    b_est = []
    for b in uniq_b:
        idxs = np.flatnonzero(buckets == b)
        p_sl = idxs[: min(pilot_per_bucket, len(idxs))]
        pilot_idx.append(p_sl)
        b_est.append((float(diag_scores[p_sl].mean()), b, idxs[len(p_sl):]))

    # Scan pilot items first, then remaining buckets in descending pilot-mean order
    scan_order = list(np.concatenate(pilot_idx))
    b_est.sort(key=lambda x: -x[0])
    for _, _, rem_idxs in b_est:
        scan_order.extend(rem_idxs.tolist())

    cum_pos = np.cumsum(y[scan_order])
    hit = np.flatnonzero(cum_pos >= target_pos)
    return float((hit[0] + 1) / n) if len(hit) else 1.0


# ---------------------------------------------------------------------------
# Action execution & pool policy optimization (Single-Bucket vs Bucketed)
# ---------------------------------------------------------------------------

def eval_action_arrays(
    action: tuple,
    probs_by_tier: dict[str, np.ndarray],
    costs_by_tier: dict[str, np.ndarray],
    y_raw: np.ndarray,
    labeled_mask: np.ndarray,
    obj_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (per_item_utility, per_item_card_sec) for an action without budget truncation."""
    kind = action[0]
    n = len(y_raw)
    if kind == "skip":
        pred = np.zeros(n, dtype=int)
        return utility_vec(pred, y_raw, labeled_mask, obj_name), np.zeros(n, dtype=float)
    if kind == "direct":
        t = action[1]
        pred = prob_to_pred(probs_by_tier[t], obj_name)
        return utility_vec(pred, y_raw, labeled_mask, obj_name), costs_by_tier[t].copy()
    if kind == "cascade":
        _, cheap, strong, band = action
        r_tp, l_fp, l_fn = OBJECTIVES[obj_name]
        tau = l_fp / (r_tp + l_fp + l_fn)
        p_c = probs_by_tier[cheap]
        p_s = probs_by_tier[strong]
        upg = np.abs(p_c - tau) <= band
        final_p = np.where(upg, p_s, p_c)
        pred = (final_p >= tau).astype(int)
        cost = costs_by_tier[cheap] + np.where(upg, costs_by_tier[strong], 0.0)
        return utility_vec(pred, y_raw, labeled_mask, obj_name), cost
    raise ValueError(f"Unknown action: {action}")


def apply_budget_stop(
    u_vec: np.ndarray,
    c_vec: np.ndarray,
    y_raw: np.ndarray,
    labeled_mask: np.ndarray,
    obj_name: str,
    budget_card_sec: float,
    overhead_card_sec: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    """Enforce hard budget cap in frozen item order; unscored items return empty (pred=0)."""
    avail = max(0.0, budget_card_sec - overhead_card_sec)
    cum_c = np.cumsum(c_vec)
    scored = cum_c <= avail + 1e-12
    if scored.all():
        return u_vec.copy(), float(cum_c[-1] + overhead_card_sec) if len(cum_c) else overhead_card_sec, 1.0
    u_skip = utility_vec(np.zeros(len(y_raw), dtype=int), y_raw, labeled_mask, obj_name)
    u_eff = np.where(scored, u_vec, u_skip)
    spent = float(c_vec[scored].sum() + overhead_card_sec)
    return u_eff, spent, float(scored.mean())


def build_pool_actions(pool: tuple[str, ...]) -> list[tuple]:
    ordered = [t for t in TIERS if t in pool]
    actions: list[tuple] = [("skip",)]
    for t in ordered:
        actions.append(("direct", t))
    # Paid cascade: cheap -> strong for all ordered pairs in pool
    for i, c in enumerate(ordered):
        for s in ordered[i + 1 :]:
            for band in CASCADE_BANDS:
                actions.append(("cascade", c, s, band))
    return actions


def optimize_bucketed_knapsack(
    buckets: np.ndarray,
    action_u: dict[tuple, np.ndarray],
    action_c: dict[tuple, np.ndarray],
    budget_avail: float,
) -> dict[int, tuple]:
    """Select per-bucket action maximizing total utility under budget_avail via greedy marginal gain/cost."""
    uniq_b = sorted(np.unique(buckets))
    # Precompute (u_sum, c_sum) per (bucket, action)
    b_opts: dict[int, list[tuple[tuple, float, float]]] = {}
    choice: dict[int, tuple] = {}
    cur_c = 0.0
    for b in uniq_b:
        m = (buckets == b)
        opts = [(act, float(action_u[act][m].sum()), float(action_c[act][m].sum())) for act in action_u]
        b_opts[b] = opts
        # Initialize each bucket at skip (cost 0)
        choice[b] = ("skip",)

    # Greedy upgrade loop: pick (bucket, new_action) with highest positive ΔU / ΔC that fits budget
    while True:
        best_ratio = -1.0
        best_move = None
        for b in uniq_b:
            cur_act = choice[b]
            cur_u = next(u for a, u, _ in b_opts[b] if a == cur_act)
            cur_bc = next(c for a, _, c in b_opts[b] if a == cur_act)
            for act, u, c in b_opts[b]:
                if act == cur_act:
                    continue
                du = u - cur_u
                dc = c - cur_bc
                if du <= 1e-9:
                    continue
                if cur_c + dc > budget_avail + 1e-12:
                    continue
                ratio = du / max(dc, 1e-9)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_move = (b, act, dc)
        if best_move is None:
            break
        b, act, dc = best_move
        choice[b] = act
        cur_c += dc
    return choice


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="E16 Step 4: Full bucketing & 5-tier pool selection + one-shot evaluation.")
    ap.add_argument("--config", type=Path, default=DEFAULT_LAUNCH_CONFIG)
    ap.add_argument("--biodex-max-slice", default="250", choices=["100", "250", "1000"])
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    cfg = load_effective_config(args.config)
    run_dir = REPO_ROOT / cfg["paths"]["run_dir"]
    man_dir = run_dir / "sample_manifest"
    pred_dir = run_dir / "predictions"
    feat_dir = run_dir / "features"
    seed = int(cfg["seed"])

    tasks_list = json.loads((man_dir / "tasks.json").read_text(encoding="utf-8"))
    feat_cost_json = json.loads((feat_dir / "feature_cost_summary.json").read_text(encoding="utf-8"))
    bge_ms_by_task = {r["task_id"]: float(r["bge_m3_ms_per_item"]) for r in feat_cost_json["by_task"]}

    # Derive exact measured card_sec per 1M tokens per tier from cost_ledger.jsonl
    ledger = [json.loads(l) for l in (run_dir / "cost_ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tier_task_cs: dict[tuple[str, str], tuple[float, int]] = {}
    tier_global_rate: dict[str, float] = {}
    for t in TIERS:
        segs = [r for r in ledger if r.get("event_type") == "task_segment" and r.get("tier") == t]
        tot_cs = sum(float(r["gpu_card_sec"]) for r in segs)
        tot_tok = sum(int(r["input_tokens"]) for r in segs)
        tier_global_rate[t] = tot_cs / max(1e-6, tot_tok / 1e6)
        for tid in set(r["task_id"] for r in segs):
            t_segs = [r for r in segs if r["task_id"] == tid]
            tier_task_cs[(t, tid)] = (
                sum(float(r["gpu_card_sec"]) for r in t_segs),
                sum(int(r["input_tokens"]) for r in t_segs),
            )

    print("[LOAD] Loading manifest, 5-tier predictions, and observable features for 22 tasks ...", flush=True)
    task_data: dict[str, dict[str, Any]] = {}

    for tmeta in tasks_list:
        tid = tmeta["id"]
        df = pd.read_parquet(man_dir / tmeta["parquet_relpath"])
        if tid == "biodex_reaction":
            if args.biodex_max_slice == "100":
                df = df[df["nested_slice"] == "100"].reset_index(drop=True)
            elif args.biodex_max_slice == "250":
                df = df[df["nested_slice"].isin(["100", "250"])].reset_index(drop=True)

        fdf = pd.read_parquet(feat_dir / f"{tid}.parquet")
        m = df.merge(
            fdf.drop(columns=["candidate_id", "split"]),
            on="source_candidate_key",
            how="inner",
            validate="one_to_one",
        )
        assert len(m) == len(df), f"Feature merge mismatch on {tid}"

        for t in TIERS:
            p_path = pred_dir / t / f"{tid}.jsonl"
            recs = [json.loads(l) for l in p_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            pdf = pd.DataFrame(recs)[["source_candidate_key", "prob_true", "prompt_tokens"]].drop_duplicates(
                "source_candidate_key", keep="last"
            )
            m = m.merge(
                pdf.rename(columns={"prob_true": f"prob_{t}", "prompt_tokens": f"tok_{t}"}),
                on="source_candidate_key",
                how="inner",
                validate="one_to_one",
            )
            assert len(m) == len(df), f"Prediction merge mismatch on {tid}/{t}"
            # Exact per-item card_sec from measured ledger rate
            toks = m[f"tok_{t}"].to_numpy(dtype=float)
            if (t, tid) in tier_task_cs and tier_task_cs[(t, tid)][1] > 0:
                cs_tot, tok_tot = tier_task_cs[(t, tid)]
                rate_per_tok = cs_tot / tok_tot
            else:
                rate_per_tok = tier_global_rate[t] / 1e6
            m[f"cs_{t}"] = toks * rate_per_tok

        task_data[tid] = {"meta": tmeta, "df": m}

    # ------------------------------------------------------------------
    # 1. Strict Platt Calibration (cal: 5-fold grouped OOF; test: cal-fit)
    # ------------------------------------------------------------------
    print("[CAL] Fitting strict grouped OOF Platt on cal and frozen cal->test calibrators ...", flush=True)
    # Also fit pooled cal calibrator across the 5 SemCEB D-explore queries for unseen D-confirm queries
    semceb_cal_ids = [t["id"] for t in tasks_list if t["role"] == "semceb_regression" and (task_data[t["id"]]["df"]["split"] == "cal").all()]
    semceb_pooled_calibrator: dict[str, tuple[float, float] | None] = {}
    for t in TIERS:
        ps = np.concatenate([task_data[tid]["df"][f"prob_{t}"].to_numpy(dtype=float) for tid in semceb_cal_ids])
        ys = np.concatenate([task_data[tid]["df"]["label"].astype(int).to_numpy() for tid in semceb_cal_ids])
        semceb_pooled_calibrator[t] = fit_platt(ps, ys)

    for tid, obj in task_data.items():
        df = obj["df"]
        role = obj["meta"]["role"]
        cal_mask = (df["split"] == "cal").to_numpy()
        tst_mask = (df["split"] == "test").to_numpy()
        lbl_mask = df["label"].notna().to_numpy()
        y_raw = df["label"].fillna(-1).astype(int).to_numpy()
        groups = df["group_id"].astype(str).to_numpy()

        for t in TIERS:
            p_raw = df[f"prob_{t}"].to_numpy(dtype=float)
            p_cal = np.zeros(len(df), dtype=float)
            if role == "primary_external":
                c_lbl = cal_mask & lbl_mask
                full_cal_params = fit_platt(p_raw[c_lbl], y_raw[c_lbl])
                # 5-fold grouped OOF on cal (labeled rows get OOF; unlabeled cal rows get full_cal_params)
                oof_c = grouped_oof_platt(p_raw[c_lbl], y_raw[c_lbl], groups[c_lbl], fallback_params=full_cal_params, n_splits=5)
                p_cal[c_lbl] = oof_c
                if (cal_mask & ~lbl_mask).any():
                    p_cal[cal_mask & ~lbl_mask] = apply_platt(p_raw[cal_mask & ~lbl_mask], full_cal_params)
                # Frozen cal calibrator applied to test
                p_cal[tst_mask] = apply_platt(p_raw[tst_mask], full_cal_params)
            else:
                # SemCEB: cal queries (D-explore) use leave-one-query-out pooled calibrator; test queries (D-confirm) use frozen 5-query pooled calibrator
                if cal_mask.all():
                    other = [oid for oid in semceb_cal_ids if oid != tid]
                    ps_o = np.concatenate([task_data[oid]["df"][f"prob_{t}"].to_numpy(dtype=float) for oid in other])
                    ys_o = np.concatenate([task_data[oid]["df"]["label"].astype(int).to_numpy() for oid in other])
                    loqo_params = fit_platt(ps_o, ys_o)
                    p_cal[:] = apply_platt(p_raw, loqo_params)
                else:
                    p_cal[:] = apply_platt(p_raw, semceb_pooled_calibrator[t])
            df[f"calp_{t}"] = p_cal

    # ------------------------------------------------------------------
    # 2. Single-Bucket 5-Tier Ladder & All 10 Unordered Tier Pairs
    # ------------------------------------------------------------------
    print("[LADDER] Computing single-tier ladder & all 10 unordered tier-pair contrasts ...", flush=True)
    primary_tasks = [t["id"] for t in tasks_list if t["role"] == "primary_external"]
    semceb_tasks = [t["id"] for t in tasks_list if t["role"] == "semceb_regression"]

    ladder_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    for split_name in ("cal", "test"):
        for tid in primary_tasks + semceb_tasks:
            df = task_data[tid]["df"]
            sub = df[df["split"] == split_name]
            if len(sub) == 0:
                continue
            role = task_data[tid]["meta"]["role"]
            fam = task_data[tid]["meta"]["family"]
            lbl_m = sub["label"].notna().to_numpy()
            y_raw = sub["label"].fillna(-1).astype(int).to_numpy()
            n_lbl = int(lbl_m.sum())

            tier_u_vecs: dict[str, dict[str, np.ndarray]] = {}
            for t in TIERS:
                p = sub[f"calp_{t}"].to_numpy(dtype=float)
                cs = sub[f"cs_{t}"].to_numpy(dtype=float)
                auc = float(roc_auc_score(y_raw[lbl_m], p[lbl_m])) if len(np.unique(y_raw[lbl_m])) == 2 else float("nan")
                u_means = {}
                tier_u_vecs[t] = {}
                for oname in OBJECTIVES:
                    uv = utility_vec(prob_to_pred(p, oname), y_raw, lbl_m, oname)
                    tier_u_vecs[t][oname] = uv
                    u_means[oname] = round(float(uv[lbl_m].sum() / max(1, n_lbl)), 5)
                ladder_rows.append({
                    "split": split_name,
                    "role": role,
                    "family": fam,
                    "task_id": tid,
                    "tier": t,
                    "n_total": len(sub),
                    "n_labeled": n_lbl,
                    "auc": round(auc, 5),
                    **u_means,
                    "mean_card_ms": round(float(cs.mean() * 1000.0), 3),
                    "total_card_sec": round(float(cs.sum()), 3),
                })

            # All 10 unordered pairs (low -> high)
            for i, tl in enumerate(TIERS):
                for th in TIERS[i + 1 :]:
                    inc_cs = float((sub[f"cs_{th}"] - sub[f"cs_{tl}"]).sum())
                    ul = tier_u_vecs[tl]["U_bal"][lbl_m]
                    uh = tier_u_vecs[th]["U_bal"][lbl_m]
                    du = uh - ul
                    corr_loss = float(np.sum(du[du > 0]))
                    intr_loss = float(np.sum(-du[du < 0]))
                    net_gain = float(np.sum(du))
                    pair_rows.append({
                        "split": split_name,
                        "role": role,
                        "family": fam,
                        "task_id": tid,
                        "low_tier": tl,
                        "high_tier": th,
                        "corrected_loss": round(corr_loss, 2),
                        "introduced_loss": round(intr_loss, 2),
                        "absolute_net_gain": round(net_gain, 2),
                        "mean_net_gain_per_labeled": round(net_gain / max(1, n_lbl), 5),
                        "incremental_card_sec": round(inc_cs, 3),
                    })

    # ------------------------------------------------------------------
    # 3. Bucketing Criteria Diagnostics (fit on cal, evaluate on cal & test)
    # ------------------------------------------------------------------
    print("[BUCKETS] Fitting bucket criteria on cal and running 200x matched random controls ...", flush=True)
    # Candidate feature definitions from default.yaml
    cand_features_1d = [
        ("total_char_len", ["quantile"]),
        ("bm25", ["quantile", "zero_bucket_then_quantile"]),
        ("tfidf_cos", ["quantile", "zero_bucket_then_quantile"]),
        ("keyword_overlap", ["quantile", "zero_bucket_then_quantile"]),
        ("entity_name_overlap", ["quantile", "zero_bucket_then_quantile"]),
        ("negation_cnt", ["quantile"]),
        ("contrast_cnt", ["quantile"]),
        ("constraint_cnt", ["quantile"]),
        ("bge_m3_cos", ["quantile"]),
        ("left_candidate_degree", ["quantile"]),
        ("right_candidate_degree", ["quantile"]),
    ]

    bucket_defs: dict[str, dict[str, Any]] = {}
    diag_selection_rows: list[dict[str, Any]] = []
    diag_evaluation_rows: list[dict[str, Any]] = []

    for tid in primary_tasks:
        df = task_data[tid]["df"]
        fam = task_data[tid]["meta"]["family"]
        cal_df = df[df["split"] == "cal"].reset_index(drop=True)
        tst_df = df[df["split"] == "test"].reset_index(drop=True)

        cal_lbl = cal_df["label"].notna().to_numpy()
        tst_lbl = tst_df["label"].notna().to_numpy()
        cal_y = cal_df["label"].fillna(-1).astype(int).to_numpy()
        tst_y = tst_df["label"].fillna(-1).astype(int).to_numpy()
        cal_g = cal_df["group_id"].astype(str).to_numpy()

        # Diagnostic model = tdec_9b calibrated prob; upgrade pairs = 2B->9B (historical) & 0.8B->27B (full span)
        diag_cal = cal_df["calp_tdec_9b"].to_numpy(dtype=float)
        diag_tst = tst_df["calp_tdec_9b"].to_numpy(dtype=float)

        du_2_9_cal = (
            utility_vec(prob_to_pred(cal_df["calp_tdec_9b"].to_numpy(), "U_bal"), cal_y, cal_lbl, "U_bal")
            - utility_vec(prob_to_pred(cal_df["calp_tdec_2b"].to_numpy(), "U_bal"), cal_y, cal_lbl, "U_bal")
        )
        du_2_9_tst = (
            utility_vec(prob_to_pred(tst_df["calp_tdec_9b"].to_numpy(), "U_bal"), tst_y, tst_lbl, "U_bal")
            - utility_vec(prob_to_pred(tst_df["calp_tdec_2b"].to_numpy(), "U_bal"), tst_y, tst_lbl, "U_bal")
        )
        du_08_27_cal = (
            utility_vec(prob_to_pred(cal_df["calp_tdec_27b"].to_numpy(), "U_bal"), cal_y, cal_lbl, "U_bal")
            - utility_vec(prob_to_pred(cal_df["calp_tdec_0p8b"].to_numpy(), "U_bal"), cal_y, cal_lbl, "U_bal")
        )
        du_08_27_tst = (
            utility_vec(prob_to_pred(tst_df["calp_tdec_27b"].to_numpy(), "U_bal"), tst_y, tst_lbl, "U_bal")
            - utility_vec(prob_to_pred(tst_df["calp_tdec_0p8b"].to_numpy(), "U_bal"), tst_y, tst_lbl, "U_bal")
        )

        bucket_defs[tid] = {}

        # Build 1D specs + 2D (total_char_len x bm25, 2x2=4 buckets)
        specs_to_eval: list[tuple[str, str, dict[str, Any]]] = []
        for fname, variants in cand_features_1d:
            vals_c = cal_df[fname].to_numpy(dtype=float)
            for var in variants:
                for k in (2, 3, 4):
                    spec = fit_1d_bucket_spec(vals_c, cal_g, n_buckets=k, variant=var, min_items=100, min_groups=20)
                    if spec is None:
                        continue
                    cname = f"{fname}__{var}__k{k}"
                    specs_to_eval.append((cname, fname, spec))

        # 2D: total_char_len x bm25 (2x2)
        s1 = fit_1d_bucket_spec(cal_df["total_char_len"].to_numpy(dtype=float), cal_g, n_buckets=2, variant="quantile", min_items=100, min_groups=20)
        s2 = fit_1d_bucket_spec(cal_df["bm25"].to_numpy(dtype=float), cal_g, n_buckets=2, variant="zero_bucket_then_quantile", min_items=100, min_groups=20)
        if s1 is not None and s2 is not None:
            specs_to_eval.append((
                "total_char_len_x_bm25__2x2",
                "total_char_len_x_bm25",
                {"kind": "2d", "feat1": "total_char_len", "spec1": s1, "feat2": "bm25", "spec2": s2, "n_actual_buckets": s1["n_actual_buckets"] * s2["n_actual_buckets"]},
            ))

        for cname, fname, spec in specs_to_eval:
            b_cal = apply_bucket_spec(cal_df, fname, spec)
            b_tst = apply_bucket_spec(tst_df, fname, spec)
            uniq_b = sorted(np.unique(b_cal))
            if len(uniq_b) < 2:
                continue

            # Rank buckets on cal ONLY for upgrade routing
            order_2_9 = sorted(uniq_b, key=lambda b: -float(du_2_9_cal[b_cal == b].mean()))
            order_08_27 = sorted(uniq_b, key=lambda b: -float(du_08_27_cal[b_cal == b].mean()))

            spec_record = dict(spec)
            spec_record["feat_name"] = fname
            spec_record["order_2b_9b_cal"] = [int(x) for x in order_2_9]
            spec_record["order_0p8b_27b_cal"] = [int(x) for x in order_08_27]
            bucket_defs[tid][cname] = spec_record

            # Compute cal & test diagnostics
            for sp_name, b_arr, d_sc, y_arr, lm, du29, du0827, out_list in [
                ("cal", b_cal, diag_cal, cal_y, cal_lbl, du_2_9_cal, du_08_27_cal, diag_selection_rows),
                ("test", b_tst, diag_tst, tst_y, tst_lbl, du_2_9_tst, du_08_27_tst, diag_evaluation_rows),
            ]:
                vs = between_bucket_variance_share(d_sc[lm], b_arr[lm])
                g29, t29, s29 = upgrade_gain_at_coverage(du29[lm], b_arr[lm], order_2_9, 0.25)
                g0827, t0827, s0827 = upgrade_gain_at_coverage(du0827[lm], b_arr[lm], order_08_27, 0.25)
                vs_q975, gs29_q975 = matched_random_controls(d_sc[lm], du29[lm], b_arr[lm], n_rep=args.n_random, seed=seed)
                _, gs0827_q975 = matched_random_controls(d_sc[lm], du0827[lm], b_arr[lm], n_rep=args.n_random, seed=seed + 1)

                q05 = quota_scan_position(d_sc[lm], y_arr[lm], b_arr[lm], 0.05, 32)
                q20 = quota_scan_position(d_sc[lm], y_arr[lm], b_arr[lm], 0.20, 32)
                q50 = quota_scan_position(d_sc[lm], y_arr[lm], b_arr[lm], 0.50, 32)
                p99_max = max(float(np.quantile(d_sc[lm & (b_arr == b)], 0.99)) for b in np.unique(b_arr[lm]))

                # Descriptive k=4 idealized group cost ratio
                rng_g = np.random.default_rng(seed)
                ideal_k4 = 0.0
                n_lm = int(lm.sum())
                for b in np.unique(b_arr[lm]):
                    mb = lm & (b_arr == b)
                    pi_b = float(y_arr[mb].mean())
                    ideal_k4 += (mb.sum() / n_lm) * (0.25 + 1.0 - (1.0 - pi_b) ** 4)

                out_list.append({
                    "split": sp_name,
                    "family": fam,
                    "task_id": tid,
                    "criterion": cname,
                    "feature": fname,
                    "n_buckets": len(np.unique(b_arr[lm])),
                    "var_share": round(vs, 5),
                    "rand_q975_var_share": round(vs_q975, 5),
                    "pass_clustering": bool(vs >= 0.10 and vs > vs_q975),
                    "p99_max": round(p99_max, 4),
                    "quota_scan_05": round(q05, 4),
                    "quota_scan_20": round(q20, 4),
                    "quota_scan_50": round(q50, 4),
                    "ideal_group_cost_k4": round(ideal_k4, 4),
                    "upg_2b_9b_gain25": round(g29, 2),
                    "upg_2b_9b_tot": round(t29, 2),
                    "upg_2b_9b_share25": round(s29, 4) if math.isfinite(s29) else None,
                    "rand_q975_share25_2b_9b": round(gs29_q975, 4) if math.isfinite(gs29_q975) else None,
                    "pass_upg_2b_9b": bool(math.isfinite(s29) and s29 >= 0.40 and (not math.isfinite(gs29_q975) or s29 > gs29_q975)),
                    "upg_08b_27b_gain25": round(g0827, 2),
                    "upg_08b_27b_tot": round(t0827, 2),
                    "upg_08b_27b_share25": round(s0827, 4) if math.isfinite(s0827) else None,
                    "pass_upg_08b_27b": bool(math.isfinite(s0827) and s0827 >= 0.40 and (not math.isfinite(gs0827_q975) or s0827 > gs0827_q975)),
                })

    # ------------------------------------------------------------------
    # 4. Exhaustive 5-Tier Pool Selection (Single-Bucket vs Bucketed)
    # ------------------------------------------------------------------
    print("[POOL] Running exhaustive 5C2 / 5C3 / single / all-5 pool selection on cal -> frozen test eval ...", flush=True)
    pools: list[tuple[str, tuple[str, ...]]] = []
    for t in TIERS:
        pools.append(("single", (t,)))
    for comb in itertools.combinations(TIERS, 2):
        pools.append(("two_tier", comb))
    for comb in itertools.combinations(TIERS, 3):
        pools.append(("three_tier", comb))
    pools.append(("all_five", tuple(TIERS)))

    # Pick top-4 best-clustering/best-upgrade criteria per task on cal (strictly cal-only!) to keep knapsack search fast & clean
    top_criteria_by_task: dict[str, list[str]] = {}
    diag_cal_df = pd.DataFrame(diag_selection_rows)
    for tid in primary_tasks:
        sub = diag_cal_df[diag_cal_df["task_id"] == tid]
        by_vs = sub.sort_values("var_share", ascending=False)["criterion"].head(3).tolist()
        by_ug = sub.sort_values("upg_08b_27b_share25", ascending=False)["criterion"].head(2).tolist()
        top_criteria_by_task[tid] = list(dict.fromkeys(by_vs + by_ug))

    # Precompute action utility & cost vectors on cal & test for every task & objective
    task_cache: dict[str, dict[str, Any]] = {}
    all_possible_actions = build_pool_actions(tuple(TIERS))

    for tid in primary_tasks:
        df = task_data[tid]["df"]
        cal_df = df[df["split"] == "cal"].reset_index(drop=True)
        tst_df = df[df["split"] == "test"].reset_index(drop=True)
        bge_cs_per_item = bge_ms_by_task[tid] / 1000.0

        cal_p = {t: cal_df[f"calp_{t}"].to_numpy(dtype=float) for t in TIERS}
        cal_c = {t: cal_df[f"cs_{t}"].to_numpy(dtype=float) for t in TIERS}
        tst_p = {t: tst_df[f"calp_{t}"].to_numpy(dtype=float) for t in TIERS}
        tst_c = {t: tst_df[f"cs_{t}"].to_numpy(dtype=float) for t in TIERS}

        cal_lbl = cal_df["label"].notna().to_numpy()
        tst_lbl = tst_df["label"].notna().to_numpy()
        cal_y = cal_df["label"].fillna(-1).astype(int).to_numpy()
        tst_y = tst_df["label"].fillna(-1).astype(int).to_numpy()

        cal_act_u = {act: eval_action_arrays(act, cal_p, cal_c, cal_y, cal_lbl, "U_bal")[0] for act in all_possible_actions}
        cal_act_c = {act: eval_action_arrays(act, cal_p, cal_c, cal_y, cal_lbl, "U_bal")[1] for act in all_possible_actions}
        tst_act_u = {
            oname: {act: eval_action_arrays(act, tst_p, tst_c, tst_y, tst_lbl, oname)[0] for act in all_possible_actions}
            for oname in OBJECTIVES
        }
        tst_act_c = {act: eval_action_arrays(act, tst_p, tst_c, tst_y, tst_lbl, "U_bal")[1] for act in all_possible_actions}

        # Precompute bucket arrays for top criteria
        b_arrays_cal = {}
        b_arrays_tst = {}
        b_overhead_cal = {}
        b_overhead_tst = {}
        for cname in top_criteria_by_task[tid]:
            spec = bucket_defs[tid][cname]
            fname = spec["feat_name"]
            b_arrays_cal[cname] = apply_bucket_spec(cal_df, fname, spec)
            b_arrays_tst[cname] = apply_bucket_spec(tst_df, fname, spec)
            uses_bge = (fname == "bge_m3_cos")
            b_overhead_cal[cname] = bge_cs_per_item * len(cal_df) if uses_bge else 0.0
            b_overhead_tst[cname] = bge_cs_per_item * len(tst_df) if uses_bge else 0.0

        task_cache[tid] = {
            "family": task_data[tid]["meta"]["family"],
            "cal_df": cal_df,
            "tst_df": tst_df,
            "cal_y": cal_y,
            "tst_y": tst_y,
            "cal_lbl": cal_lbl,
            "tst_lbl": tst_lbl,
            "n_cal_lbl": int(cal_lbl.sum()),
            "n_tst_lbl": int(tst_lbl.sum()),
            "ref9b_cs_cal": float(cal_c["tdec_9b"].sum()),
            "ref9b_cs_tst": float(tst_c["tdec_9b"].sum()),
            "cal_act_u": cal_act_u,
            "cal_act_c": cal_act_c,
            "tst_act_u": tst_act_u,
            "tst_act_c": tst_act_c,
            "b_arrays_cal": b_arrays_cal,
            "b_arrays_tst": b_arrays_tst,
            "b_overhead_cal": b_overhead_cal,
            "b_overhead_tst": b_overhead_tst,
        }

    # Evaluate every (pool_group, pool, mode={single_bucket, bucketed}, budget_frac, task)
    pool_eval_rows: list[dict[str, Any]] = []
    frozen_policies: dict[str, Any] = {}
    # Store per-item test utility vectors for paired cluster bootstrap on winner contrasts
    test_u_store: dict[tuple[str, str, float, str], np.ndarray] = {}

    for pgroup, pool in pools:
        pool_id = "+".join(TIER_LABELS[t] for t in pool)
        p_actions = build_pool_actions(pool)

        for bf in BUDGET_FRACTIONS:
            for tid in primary_tasks:
                tc = task_cache[tid]
                b_cal = bf * tc["ref9b_cs_cal"]
                b_tst = bf * tc["ref9b_cs_tst"]
                n_cl = tc["n_cal_lbl"]
                n_tl = tc["n_tst_lbl"]

                # --- Mode 1: Single-Bucket ---
                best_sb_u = -1e9
                best_sb_act = ("skip",)
                best_sb_cs_cal = 0.0
                for act in p_actions:
                    u_eff, spent, _ = apply_budget_stop(
                        tc["cal_act_u"][act], tc["cal_act_c"][act], tc["cal_y"], tc["cal_lbl"], "U_bal", b_cal
                    )
                    score = float(u_eff[tc["cal_lbl"]].sum() / n_cl)
                    if score > best_sb_u + 1e-12 or (abs(score - best_sb_u) <= 1e-12 and spent < best_sb_cs_cal):
                        best_sb_u = score
                        best_sb_act = act
                        best_sb_cs_cal = spent

                # Evaluate frozen Single-Bucket on test across all 4 objectives
                sb_tst_metrics = {}
                for oname in OBJECTIVES:
                    u_eff, spent_t, cov_t = apply_budget_stop(
                        tc["tst_act_u"][oname][best_sb_act], tc["tst_act_c"][best_sb_act], tc["tst_y"], tc["tst_lbl"], oname, b_tst
                    )
                    sb_tst_metrics[oname] = float(u_eff[tc["tst_lbl"]].sum() / n_tl)
                    if oname == "U_bal":
                        test_u_store[(pool_id, "single_bucket", bf, tid)] = u_eff
                        sb_spent_t = spent_t
                        sb_cov_t = cov_t

                pool_eval_rows.append({
                    "pool_group": pgroup,
                    "pool_id": pool_id,
                    "mode": "single_bucket",
                    "budget_frac": bf,
                    "family": tc["family"],
                    "task_id": tid,
                    "cal_U_bal": round(best_sb_u, 5),
                    "cal_card_sec": round(best_sb_cs_cal, 3),
                    "test_U_bal": round(sb_tst_metrics["U_bal"], 5),
                    "test_U_hp": round(sb_tst_metrics["U_hp"], 5),
                    "test_U_hr": round(sb_tst_metrics["U_hr"], 5),
                    "test_U_htp": round(sb_tst_metrics["U_htp"], 5),
                    "test_card_sec": round(sb_spent_t, 3),
                    "test_scored_frac": round(sb_cov_t, 4),
                    "chosen_criterion": "none",
                    "chosen_action_summary": str(best_sb_act),
                })

                # --- Mode 2: Bucketed (select best criterion + per-bucket actions on cal -> freeze -> test) ---
                best_bk_u = best_sb_u
                best_bk_cs_cal = best_sb_cs_cal
                best_bk_cname = "single_bucket_fallback"
                best_bk_map: dict[int, tuple] | None = None

                p_cal_u = {a: tc["cal_act_u"][a] for a in p_actions}
                p_cal_c = {a: tc["cal_act_c"][a] for a in p_actions}

                for cname in top_criteria_by_task[tid]:
                    ov_cal = tc["b_overhead_cal"][cname]
                    if ov_cal >= b_cal:
                        continue
                    b_arr = tc["b_arrays_cal"][cname]
                    b_map = optimize_bucketed_knapsack(b_arr, p_cal_u, p_cal_c, b_cal - ov_cal)
                    u_raw_bk = np.zeros(len(b_arr), dtype=float)
                    c_raw_bk = np.zeros(len(b_arr), dtype=float)
                    for b, act in b_map.items():
                        mb = (b_arr == b)
                        u_raw_bk[mb] = p_cal_u[act][mb]
                        c_raw_bk[mb] = p_cal_c[act][mb]
                    u_eff, spent, _ = apply_budget_stop(u_raw_bk, c_raw_bk, tc["cal_y"], tc["cal_lbl"], "U_bal", b_cal, overhead_card_sec=ov_cal)
                    score = float(u_eff[tc["cal_lbl"]].sum() / n_cl)
                    if score > best_bk_u + 1e-12 or (abs(score - best_bk_u) <= 1e-12 and spent < best_bk_cs_cal):
                        best_bk_u = score
                        best_bk_cs_cal = spent
                        best_bk_cname = cname
                        best_bk_map = b_map

                # Evaluate frozen Bucketed policy on test
                bk_tst_metrics = {}
                if best_bk_map is None:
                    # Fallback to single_bucket
                    for oname in OBJECTIVES:
                        bk_tst_metrics[oname] = sb_tst_metrics[oname]
                    test_u_store[(pool_id, "bucketed", bf, tid)] = test_u_store[(pool_id, "single_bucket", bf, tid)]
                    bk_spent_t = sb_spent_t
                    bk_cov_t = sb_cov_t
                    act_sum = f"fallback:{best_sb_act}"
                else:
                    b_arr_t = tc["b_arrays_tst"][best_bk_cname]
                    ov_tst = tc["b_overhead_tst"][best_bk_cname]
                    c_raw_t = np.zeros(len(b_arr_t), dtype=float)
                    for b in np.unique(b_arr_t):
                        act = best_bk_map.get(int(b), best_sb_act)
                        mb = (b_arr_t == b)
                        c_raw_t[mb] = tc["tst_act_c"][act][mb]
                    for oname in OBJECTIVES:
                        u_raw_t = np.zeros(len(b_arr_t), dtype=float)
                        for b in np.unique(b_arr_t):
                            act = best_bk_map.get(int(b), best_sb_act)
                            mb = (b_arr_t == b)
                            u_raw_t[mb] = tc["tst_act_u"][oname][act][mb]
                        u_eff, spent_t, cov_t = apply_budget_stop(u_raw_t, c_raw_t, tc["tst_y"], tc["tst_lbl"], oname, b_tst, overhead_card_sec=ov_tst)
                        bk_tst_metrics[oname] = float(u_eff[tc["tst_lbl"]].sum() / n_tl)
                        if oname == "U_bal":
                            test_u_store[(pool_id, "bucketed", bf, tid)] = u_eff
                            bk_spent_t = spent_t
                            bk_cov_t = cov_t
                    act_sum = json.dumps({str(k): str(v) for k, v in best_bk_map.items()})

                pool_eval_rows.append({
                    "pool_group": pgroup,
                    "pool_id": pool_id,
                    "mode": "bucketed",
                    "budget_frac": bf,
                    "family": tc["family"],
                    "task_id": tid,
                    "cal_U_bal": round(best_bk_u, 5),
                    "cal_card_sec": round(best_bk_cs_cal, 3),
                    "test_U_bal": round(bk_tst_metrics["U_bal"], 5),
                    "test_U_hp": round(bk_tst_metrics["U_hp"], 5),
                    "test_U_hr": round(bk_tst_metrics["U_hr"], 5),
                    "test_U_htp": round(bk_tst_metrics["U_htp"], 5),
                    "test_card_sec": round(bk_spent_t, 3),
                    "test_scored_frac": round(bk_cov_t, 4),
                    "chosen_criterion": best_bk_cname,
                    "chosen_action_summary": act_sum,
                })

    # Aggregate pool scores strictly per E16 rule:
    # mean_per_labeled_candidate -> equal_task_within_family -> equal_family_and_budget
    pe_df = pd.DataFrame(pool_eval_rows)
    fam_agg = pe_df.groupby(["pool_group", "pool_id", "mode", "budget_frac", "family"], as_index=False)[
        ["cal_U_bal", "test_U_bal", "test_U_hp", "test_U_hr", "test_U_htp", "cal_card_sec", "test_card_sec"]
    ].mean()
    pool_summary = fam_agg.groupby(["pool_group", "pool_id", "mode"], as_index=False)[
        ["cal_U_bal", "test_U_bal", "test_U_hp", "test_U_hr", "test_U_htp", "cal_card_sec", "test_card_sec"]
    ].mean()

    # Select best two-tier and best three-tier pools on cal_U_bal ONLY (tie-break: lower cal_card_sec, lexicographic pool_id)
    def _pick_best(pgroup: str, mode: str) -> dict[str, Any]:
        sub = pool_summary[(pool_summary["pool_group"] == pgroup) & (pool_summary["mode"] == mode)].copy()
        sub = sub.sort_values(by=["cal_U_bal", "cal_card_sec", "pool_id"], ascending=[False, True, True])
        return sub.iloc[0].to_dict()

    best_2_bk = _pick_best("two_tier", "bucketed")
    best_3_bk = _pick_best("three_tier", "bucketed")
    best_2_sb = _pick_best("two_tier", "single_bucket")
    best_3_sb = _pick_best("three_tier", "single_bucket")
    all5_bk = _pick_best("all_five", "bucketed")
    all5_sb = _pick_best("all_five", "single_bucket")

    third_tier_gain_cal = float(best_3_bk["cal_U_bal"] - best_2_bk["cal_U_bal"])
    selected_pool_size = "three_tier" if third_tier_gain_cal >= 0.005 else "two_tier"
    selected_winner = best_3_bk if selected_pool_size == "three_tier" else best_2_bk

    # ------------------------------------------------------------------
    # 5. Paired Cluster Bootstrap (1,000 resamples by shared source group)
    # ------------------------------------------------------------------
    print("[BOOT] Running 1,000 paired cluster bootstraps on test contrasts ...", flush=True)

    def paired_cluster_boot(pool_a: str, mode_a: str, pool_b: str, mode_b: str) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        # Pre-group test indices by family -> shared group_id -> list of task diffs
        fam_group_diffs: dict[str, list[np.ndarray]] = {}
        point_fam_diffs = []
        for fam in PRIMARY_FAMILIES:
            ftasks = [tid for tid in primary_tasks if task_cache[tid]["family"] == fam]
            # Shared groups within family on test split
            ref_df = task_cache[ftasks[0]]["tst_df"]
            uniq_groups = sorted(ref_df["group_id"].astype(str).unique().tolist())
            g_to_idx = {g: i for i, g in enumerate(uniq_groups)}
            n_g = len(uniq_groups)
            # Average delta across tasks in family and 4 budgets, weighted per labeled item
            g_num = np.zeros(n_g, dtype=float)
            g_den = np.zeros(n_g, dtype=float)
            task_deltas = []
            for tid in ftasks:
                tc = task_cache[tid]
                g_ids = tc["tst_df"]["group_id"].astype(str).map(g_to_idx).to_numpy()
                lm = tc["tst_lbl"]
                n_tl = tc["n_tst_lbl"]
                for bf in BUDGET_FRACTIONS:
                    ua = test_u_store[(pool_a, mode_a, bf, tid)]
                    ub = test_u_store[(pool_b, mode_b, bf, tid)]
                    d = ua - ub
                    task_deltas.append(float(d[lm].sum() / n_tl))
                    np.add.at(g_num, g_ids[lm], d[lm] / (len(ftasks) * len(BUDGET_FRACTIONS)))
                    np.add.at(g_den, g_ids[lm], 1.0 / (len(ftasks) * len(BUDGET_FRACTIONS)))
            point_fam_diffs.append(float(np.mean(task_deltas)))
            fam_group_diffs[fam] = [g_num, g_den]

        point_est = float(np.mean(point_fam_diffs))
        boot_vals = np.empty(args.n_boot, dtype=float)
        for bi in range(args.n_boot):
            f_vals = []
            for fam in PRIMARY_FAMILIES:
                gn, gd = fam_group_diffs[fam]
                idx = rng.integers(0, len(gn), size=len(gn))
                f_vals.append(float(gn[idx].sum() / max(1e-9, gd[idx].sum())))
            boot_vals[bi] = float(np.mean(f_vals))
        lo, hi = float(np.quantile(boot_vals, 0.025)), float(np.quantile(boot_vals, 0.975))
        pval = float(2.0 * min(np.mean(boot_vals <= 0.0), np.mean(boot_vals >= 0.0)))
        return {
            "contrast": f"({pool_a}, {mode_a}) - ({pool_b}, {mode_b})",
            "test_point_diff": round(point_est, 5),
            "ci95_low": round(lo, 5),
            "ci95_high": round(hi, 5),
            "two_sided_p": round(pval, 5),
        }

    boot_contrasts = [
        paired_cluster_boot(best_2_bk["pool_id"], "bucketed", best_2_bk["pool_id"], "single_bucket"),
        paired_cluster_boot(best_3_bk["pool_id"], "bucketed", best_3_bk["pool_id"], "single_bucket"),
        paired_cluster_boot(all5_bk["pool_id"], "bucketed", all5_bk["pool_id"], "single_bucket"),
        paired_cluster_boot(best_3_bk["pool_id"], "bucketed", best_2_bk["pool_id"], "bucketed"),
        paired_cluster_boot(best_3_sb["pool_id"], "single_bucket", best_2_sb["pool_id"], "single_bucket"),
    ]

    # ------------------------------------------------------------------
    # 6. Write all required E16 artifacts
    # ------------------------------------------------------------------
    bdef_path = run_dir / "bucket_definitions.json"
    bdef_path.write_text(json.dumps(bucket_defs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    msel_path = run_dir / "metrics_selection.csv"
    pd.DataFrame(diag_selection_rows).to_csv(msel_path, index=False)

    meval_path = run_dir / "metrics_evaluation.csv"
    pd.DataFrame(diag_evaluation_rows).to_csv(meval_path, index=False)

    pool_csv_path = run_dir / "pool_selection_metrics.csv"
    pe_df.to_csv(pool_csv_path, index=False)

    ladder_csv_path = run_dir / "single_tier_ladder.csv"
    pd.DataFrame(ladder_rows).to_csv(ladder_csv_path, index=False)

    pairs_csv_path = run_dir / "tier_pairs_contrasts.csv"
    pd.DataFrame(pair_rows).to_csv(pairs_csv_path, index=False)

    selected_policies_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "biodex_max_slice": args.biodex_max_slice,
        "selection_rule": "max cal_U_bal (equal task within family, equal 6 primary families & 4 budgets); third_tier_min_primary_gain=0.005",
        "best_two_tier_bucketed": best_2_bk,
        "best_three_tier_bucketed": best_3_bk,
        "best_two_tier_single_bucket": best_2_sb,
        "best_three_tier_single_bucket": best_3_sb,
        "all_five_bucketed": all5_bk,
        "all_five_single_bucket": all5_sb,
        "third_tier_gain_cal_U_bal": round(third_tier_gain_cal, 5),
        "selected_pool_size": selected_pool_size,
        "selected_winner": selected_winner,
        "paired_cluster_bootstrap_test": boot_contrasts,
        "all_pools_summary": pool_summary.sort_values(["pool_group", "mode", "cal_U_bal"], ascending=[True, True, False]).to_dict(orient="records"),
    }
    spol_path = run_dir / "selected_policies.json"
    spol_path.write_text(json.dumps(selected_policies_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Build concise, data-backed REPORT.md
    ladder_df = pd.DataFrame(ladder_rows)
    ext_test_ladder = (
        ladder_df[(ladder_df["split"] == "test") & (ladder_df["role"] == "primary_external")]
        .groupby(["tier", "family"], as_index=False)[["auc", "U_bal", "U_hp", "U_hr", "U_htp", "mean_card_ms"]]
        .mean()
        .groupby("tier", as_index=False)[["auc", "U_bal", "U_hp", "U_hr", "U_htp", "mean_card_ms"]]
        .mean()
    )
    sem_test_ladder = (
        ladder_df[(ladder_df["split"] == "test") & (ladder_df["role"] == "semceb_regression")]
        .groupby("tier", as_index=False)[["auc", "U_bal", "U_hp", "U_hr", "U_htp", "mean_card_ms"]]
        .mean()
    )

    diag_ev_df = pd.DataFrame(diag_evaluation_rows)
    # Count distinct families passing clustering / upgrade on test per criterion
    crit_pass_rows = []
    for cname, g in diag_ev_df.groupby("criterion"):
        cl_fams = sorted(g[g["pass_clustering"]]["family"].unique().tolist())
        ug29_fams = sorted(g[g["pass_upg_2b_9b"]]["family"].unique().tolist())
        ug0827_fams = sorted(g[g["pass_upg_08b_27b"]]["family"].unique().tolist())
        crit_pass_rows.append({
            "criterion": cname,
            "mean_var_share": round(float(g["var_share"].mean()), 4),
            "clustering_pass_families": len(cl_fams),
            "clustering_families": ",".join(cl_fams),
            "upg_2b_9b_pass_families": len(ug29_fams),
            "upg_08b_27b_pass_families": len(ug0827_fams),
        })
    crit_pass_df = pd.DataFrame(crit_pass_rows).sort_values(
        ["clustering_pass_families", "mean_var_share"], ascending=[False, False]
    )

    lines = [
        f"# E16 Report: Bucket Criteria & 5-Tier T-Decision-1 Selection (`{cfg.get('profile')}`)",
        "",
        f"- Generated: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Unified DM Protocol: `D2_famB_g5` across all 5 tiers (`0.8B / 2B / 4B / 9B / 27B`)",
        f"- BioDEX Slice: `{args.biodex_max_slice}` articles (`{int(args.biodex_max_slice) * 100:,}` pairs, 50/50 cal/test)",
        f"- SemCEB Regression Reference: `{cfg['sources']['semceb']['reference_label']}` (12 D queries: 5 D-explore cal / 7 D-confirm test)",
        "",
        "## 1. Single-Bucket 5-Tier Ladder (Test Split, Equal-Family Mean across 6 Primary External Families)",
        "",
        "| Tier | AUC | `U_bal` | `U_hp` | `U_hr` | `U_htp` | Mean Card-ms/item |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t in TIERS:
        r = ext_test_ladder[ext_test_ladder["tier"] == t].iloc[0]
        lines.append(
            f"| `{TIER_LABELS[t]}` | {r['auc']:.4f} | {r['U_bal']:+.4f} | {r['U_hp']:+.4f} | {r['U_hr']:+.4f} | {r['U_htp']:+.4f} | {r['mean_card_ms']:.2f} |"
        )

    lines += [
        "",
        "## 2. SemCEB Development Regression (7 Unseen D-Confirm Queries, Pooled Cal Calibrator)",
        "",
        "| Tier | AUC | `U_bal` | `U_hp` | `U_hr` | `U_htp` | Mean Card-ms/item |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t in TIERS:
        r = sem_test_ladder[sem_test_ladder["tier"] == t].iloc[0]
        lines.append(
            f"| `{TIER_LABELS[t]}` | {r['auc']:.4f} | {r['U_bal']:+.4f} | {r['U_hp']:+.4f} | {r['U_hr']:+.4f} | {r['U_htp']:+.4f} | {r['mean_card_ms']:.2f} |"
        )

    lines += [
        "",
        "## 3. Top Bucketing Criteria on Test Split (Passing `var_share >= 0.10` & `> rand_q975`)",
        "",
        "| Criterion | Mean `var_share` | Clustering Pass Families (≥2 req) | Families | 2B→9B Upg Pass | 0.8B→27B Upg Pass |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for r in crit_pass_df.head(12).itertuples(index=False):
        lines.append(
            f"| `{r.criterion}` | {r.mean_var_share:.4f} | {r.clustering_pass_families} | {r.clustering_families} | {r.upg_2b_9b_pass_families} | {r.upg_08b_27b_pass_families} |"
        )

    lines += [
        "",
        "## 4. Pool Selection Summary (Cal-Selected → One-Shot Test Evaluation, 6 Primary Families × 4 Budgets)",
        "",
        "| Category | Pool | Mode | Cal `U_bal` | Test `U_bal` | Test `U_hp` | Test `U_hr` | Test `U_htp` |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, d in [
        ("Best 2-Tier", best_2_sb),
        ("Best 2-Tier", best_2_bk),
        ("Best 3-Tier", best_3_sb),
        ("Best 3-Tier", best_3_bk),
        ("All 5 Control", all5_sb),
        ("All 5 Control", all5_bk),
    ]:
        lines.append(
            f"| {label} | `{d['pool_id']}` | `{d['mode']}` | {d['cal_U_bal']:+.4f} | {d['test_U_bal']:+.4f} | {d['test_U_hp']:+.4f} | {d['test_U_hr']:+.4f} | {d['test_U_htp']:+.4f} |"
        )

    lines += [
        "",
        f"- **Third-tier cal gain (`best_3_bk - best_2_bk`)**: `{third_tier_gain_cal:+.5f}` (threshold `0.005`) → **Selected pool size: `{selected_pool_size}` (`{selected_winner['pool_id']}`)**",
        "",
        "## 5. Paired Cluster Bootstrap Contrasts on Test (1,000 Resamples by Shared Source Group)",
        "",
        "| Contrast | Test Δ`U_bal` | 95% CI | Two-sided p |",
        "|---|---:|---|---:|",
    ]
    for bc in boot_contrasts:
        lines.append(
            f"| `{bc['contrast']}` | {bc['test_point_diff']:+.5f} | [{bc['ci95_low']:+.5f}, {bc['ci95_high']:+.5f}] | {bc['two_sided_p']:.4f} |"
        )

    report_path = run_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest_out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "profile": cfg.get("profile"),
        "biodex_max_slice": args.biodex_max_slice,
        "selected_pool_size": selected_pool_size,
        "selected_winner_pool": selected_winner["pool_id"],
        "files": {
            p.name: sha256_file(p)
            for p in [bdef_path, msel_path, meval_path, spol_path, pool_csv_path, ladder_csv_path, pairs_csv_path, report_path]
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] E16 Step 4 complete! Report written to {report_path}", flush=True)


if __name__ == "__main__":
    main()
