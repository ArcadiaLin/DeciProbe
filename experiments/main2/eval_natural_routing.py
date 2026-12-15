"""Evaluate §2.2 (full-coverage natural 8-task replay) and §2.4 (paid structure routing).

Operates on `runs/acquisition/external-natural-v1/` (100% test candidate coverage across
all 8 external human-gold tasks) plus an explicitly isolated constructed multi-bucket
routing verification on `runs/acquisition/selectivity-sweep-v1/` (never mixed into natural means).

Full cost accounting:
  - Test-prorated BGE-M3 GPU feature cost (`bge_full * n_test / (n_cal + n_test)`) charged
    whenever a BGE-M3 partitioned arm runs (even if it falls back to S0).
  - Lexical schemes (`keyword_overlap` on BioDEX, `bm25` on Enron): 0 GPU feature sec.
  - Every paid pilot group call, pilot S0 verification call, production group call, fallback
    S0 call, and singleton S0 call is billed once with zero double-charging.
  - Zero online access to ground-truth labels: pilot safety checks use only same-tier S0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.special import expit, logit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval.loaders import frozen_s0
from eval.loaders import manifest as load_manifest
from eval.metrics import OBJECTIVES
from eval.stats import paired_cluster_bootstrap
from experiments.main1.external_gold import EXT8_TASKS
from experiments.main2.eval_controlled_sparse import (
    ALL_TIERS,
    E16_DIR,
    E17_DIR,
    _configure_matplotlib,
)
from experiments.main2.external_gold import CANONICAL_B4_SCHEME
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.loaders.e16_e17 import read_rates

DEFAULT_SNAPSHOT = Path("runs/acquisition/external-natural-v1")
DEFAULT_SWEEP_SNAPSHOT = Path("runs/acquisition/selectivity-sweep-v1")
DEFAULT_SWEEP_DIR = Path("runs/main2/selectivity-sweep")
DEFAULT_OUT = Path("runs/main2/natural-routing-eval")
DEFAULT_FIG_DEST = Path("docs/experiments/main2/external-gold/figures")
ROUTING_SEEDS: tuple[int, ...] = (20261213, 20261214, 20261215)
E16_FEATURE_COSTS = E16_DIR / "features/feature_cost_summary.json"

EXT8_LABELS: dict[str, str] = {
    "biodex_reaction": "BioDEX\n(长Join)",
    "esci_exact": "ESCI\n(短Join)",
    "fever_supports": "FEVER+\n(Filter)",
    "fever_refutes": "FEVER−\n(Filter)",
    "movie_negative": "Movie−\n(Filter)",
    "movie_positive": "Movie+\n(Filter)",
    "enron_entity": "Enron实\n(Filter)",
    "enron_pipeline": "Enron管\n(Filter)",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _platt(p: np.ndarray, a: float, b: float) -> np.ndarray:
    c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return expit(a * logit(c) + b)


def _admit_u_bal(p: np.ndarray) -> np.ndarray:
    r, f, n = OBJECTIVES["U_bal"]
    return (r + n) * p - f * (1.0 - p) >= -1e-15


def _test_prorated_bge_fees() -> dict[str, float]:
    raw = {
        r["task_id"]: float(r["bge_m3_gpu_card_sec"])
        for r in json.loads(E16_FEATURE_COSTS.read_text(encoding="utf-8"))["by_task"]
    }
    fees: dict[str, float] = {}
    for task in EXT8_TASKS:
        scheme = CANONICAL_B4_SCHEME[task]
        if "bge_m3_cos" not in scheme:
            fees[task] = 0.0
            continue
        n_test = len(load_manifest(E16_DIR, E17_DIR, task, "test"))
        n_cal = len(load_manifest(E16_DIR, E17_DIR, task, "cal"))
        fees[task] = raw[task] * (n_test / (n_test + n_cal))
    return fees


def _eval_group_action(
    kind: str,
    row: dict[str, Any],
    s1_threshold: float = 0.5,
    s2_theta0: float = 0.90,
    s2_theta1: float = 0.95,
) -> tuple[int, ...]:
    """Return local indices inside `member_item_ids` that require S0 fallback."""
    mems = row["member_item_ids"]
    m = len(mems)
    if m == 1:
        return (0,)
    if kind == "S1":
        return tuple(range(m)) if float(row["p_group_positive"]) >= s1_threshold else ()
    if kind == "S2":
        probs = [float(x) for x in row["choice_probs"]]
        s_0 = probs[0]
        best = int(np.argmax(probs))
        if best == 0 and s_0 > s2_theta0:
            return ()
        if 1 <= best <= m and (s_0 + probs[best]) >= s2_theta1:
            return (best - 1,)
        return tuple(range(m))
    raise ValueError(f"Unknown structure {kind}")


def _simulate_slice_static(
    *,
    kind: str,
    group_rows: list[dict[str, Any]],
    s0_map: dict[str, dict[str, Any]],
    base_pred: dict[str, bool],
    y_map: dict[str, int],
    cluster_map: dict[str, str],
    op: str,
    tier_rate_steady: float,
    n_boot: int = 1000,
    boot_seed: int = 20261213,
    epsilon: float = 0.01,
) -> dict[str, Any]:
    """Evaluate static S1 or S2 on a list of disjoint group rows (incl. singletons)."""
    all_ids: list[str] = []
    grp_tok_sum = 0.0
    s0_tok_non_single = 0.0
    grp_cost_steady = 0.0
    grp_cost_raw = 0.0
    follow_set: set[str] = set()
    n_multi = 0
    n_closed = 0
    n_single_verify = 0
    n_false_close_pos = 0
    cluster_ids: list[str] = []

    for g_idx, gr in enumerate(group_rows):
        mems = [str(x) for x in gr["member_item_ids"]]
        all_ids.extend(mems)
        for m in mems:
            cluster_ids.append(cluster_map[m] if op == "join" else f"g{g_idx}")
        if len(mems) == 1:
            follow_set.add(mems[0])
            continue
        n_multi += 1
        gtok = float(gr["prompt_tokens"])
        grp_tok_sum += gtok
        s0_tok_non_single += sum(float(s0_map[m]["prompt_tokens"]) for m in mems)
        grp_cost_steady += gtok * tier_rate_steady / 1e6
        grp_cost_raw += gtok * float(gr["rate"]) / 1e6
        fb_idxs = _eval_group_action(kind, gr)
        if not fb_idxs:
            n_closed += 1
            n_false_close_pos += sum(y_map[m] for m in mems)
        elif len(fb_idxs) == 1 and kind == "S2":
            n_single_verify += 1
            follow_set.add(mems[fb_idxs[0]])
        else:
            for idx in fb_idxs:
                follow_set.add(mems[idx])

    n_items = len(all_ids)
    assert len(set(all_ids)) == n_items, "duplicate candidate in static slice"

    y = np.array([y_map[c] for c in all_ids], dtype=int)
    b_pred = np.array([base_pred[c] for c in all_ids], dtype=bool)
    f_mask = np.array([c in follow_set for c in all_ids], dtype=bool)
    pred = f_mask & b_pred

    s0_steady = np.array([float(s0_map[c]["prompt_tokens"]) * tier_rate_steady / 1e6 for c in all_ids])
    s0_raw = np.array([float(s0_map[c]["prompt_tokens"]) * float(s0_map[c]["rate"]) / 1e6 for c in all_ids])
    base_cost_steady = float(s0_steady.sum())
    total_cost_steady = grp_cost_steady + float(s0_steady[f_mask].sum())
    base_cost_raw = float(s0_raw.sum())
    total_cost_raw = grp_cost_raw + float(s0_raw[f_mask].sum())

    delta = (pred.astype(int) - b_pred.astype(int)) * (3 * y - 1)
    ci = paired_cluster_bootstrap(
        cluster_ids, delta.astype(float), np.zeros(n_items, dtype=float), n_boot=n_boot, seed=boot_seed
    )

    n_pos = int(y.sum())
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    s0_tp = int((b_pred & (y == 1)).sum())

    return {
        "n_items": n_items,
        "n_pos": n_pos,
        "prevalence": n_pos / n_items,
        "n_multi_groups": n_multi,
        "tok_ratio": grp_tok_sum / s0_tok_non_single if s0_tok_non_single > 0 else np.nan,
        "base_cost_steady": base_cost_steady,
        "total_cost_steady": total_cost_steady,
        "cr_steady": total_cost_steady / base_cost_steady,
        "cr_raw": total_cost_raw / base_cost_raw,
        "du": float(ci.difference),
        "ci_lo": float(ci.low),
        "ci_hi": float(ci.high),
        "passed": bool(ci.low >= -epsilon and total_cost_steady < base_cost_steady - 1e-9),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "s0_tp": s0_tp,
        "s0_recall": s0_tp / n_pos if n_pos else np.nan,
        "recall": tp / n_pos if n_pos else np.nan,
        "open_rate": (n_multi - n_closed) / n_multi if n_multi else np.nan,
        "false_close_item_rate": n_false_close_pos / n_pos if n_pos else np.nan,
        "s2_single_verify_rate": n_single_verify / n_multi if (kind == "S2" and n_multi) else 0.0,
        "fallback_item_rate": float(f_mask.mean()),
    }


def _run_paid_routing_query(
    *,
    task: str,
    op: str,
    tier: str,
    k: int,
    bucket_s1: dict[str, list[dict[str, Any]]],
    bucket_s2: dict[str, list[dict[str, Any]]],
    s0_map: dict[str, dict[str, Any]],
    base_pred: dict[str, bool],
    y_map: dict[str, int],
    cluster_map: dict[str, str],
    tier_rate_steady: float,
    feature_fee: float,
    seeds: tuple[int, ...] = ROUTING_SEEDS,
    pilot_cap: int = 4,
    max_ratio: float = 0.95,
    epsilon: float = 0.01,
) -> list[dict[str, Any]]:
    """Run matched-prefix Direct_S0, Paid_Uniform, Paid_PerBucket, Paid_PerBucket_PreScreen, and Oracles."""
    buckets = sorted(bucket_s1.keys())
    all_ids = sorted({str(m) for b in buckets for gr in bucket_s1[b] for m in gr["member_item_ids"]})
    n_items = len(all_ids)
    y_arr = np.array([y_map[c] for c in all_ids], dtype=int)
    b_arr = np.array([base_pred[c] for c in all_ids], dtype=bool)
    s0_cost = {c: float(s0_map[c]["prompt_tokens"]) * tier_rate_steady / 1e6 for c in all_ids}
    base_total = float(sum(s0_cost.values()))

    # Index aligned (s1_row, s2_row) pairs per bucket by exact ordered member tuple
    aligned_by_b: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    b_tok_ratio_s1: dict[str, float] = {}
    for b in buckets:
        m1 = {tuple(str(x) for x in r["member_item_ids"]): r for r in bucket_s1[b]}
        m2 = {tuple(str(x) for x in r["member_item_ids"]): r for r in bucket_s2[b]}
        if set(m1.keys()) != set(m2.keys()):
            raise ValueError(f"Misaligned S1/S2 groups in {task} {b}")
        pairs = [(m1[m], m2[m]) for m in sorted(m1.keys())]
        aligned_by_b[b] = pairs
        multi = [(r1, r2) for r1, r2 in pairs if len(r1["member_item_ids"]) > 1]
        if multi:
            g_tok = sum(float(r1["prompt_tokens"]) for r1, _ in multi)
            m_tok = sum(float(s0_map[str(c)]["prompt_tokens"]) for r1, _ in multi for c in r1["member_item_ids"])
            b_tok_ratio_s1[b] = g_tok / m_tok
        else:
            b_tok_ratio_s1[b] = 1.0

    # Precompute exact static bucket costs and ΔU sums for Oracle_Fixed and Oracle_PerBucket
    oracle_opts: dict[str, dict[str, tuple[float, float]]] = {}
    for b in buckets:
        oracle_opts[b] = {}
        b_cids = [str(c) for r1, _ in aligned_by_b[b] for c in r1["member_item_ids"]]
        oracle_opts[b]["S0"] = (sum(s0_cost[c] for c in b_cids), 0.0)
        for kind in ("S1", "S2"):
            cost_b = 0.0
            du_sum_b = 0.0
            for r1, r2 in aligned_by_b[b]:
                gr = r1 if kind == "S1" else r2
                mems = [str(x) for x in gr["member_item_ids"]]
                if len(mems) == 1:
                    cost_b += s0_cost[mems[0]]
                    continue
                cost_b += float(gr["prompt_tokens"]) * tier_rate_steady / 1e6
                fb = _eval_group_action(kind, gr)
                fb_set = {mems[i] for i in fb}
                for m in mems:
                    if m in fb_set:
                        cost_b += s0_cost[m]
                    else:
                        # Closed/skipped -> pred=False; delta vs base_pred
                        if base_pred[m]:
                            du_sum_b += -1.0 * (3 * y_map[m] - 1)
            oracle_opts[b][kind] = (cost_b, du_sum_b)

    def _choose_from_pilot(pilot_records: list[tuple[str, dict[str, Any]]]) -> str:
        """Online label-free admission rule (exact match with experiments/main2/routing.py:PaidChoice)."""
        if not pilot_records:
            return "S0"
        options = [(1.0, "S0")]
        for kind in ("S1", "S2"):
            sel = [gr for knd, gr in pilot_records if knd == kind]
            if not sel:
                continue
            pts_cost = 0.0
            grp_cost = 0.0
            fb_cost = 0.0
            unsafe = False
            for gr in sel:
                mems = [str(x) for x in gr["member_item_ids"]]
                grp_cost += float(gr["prompt_tokens"]) * tier_rate_steady / 1e6
                pts_cost += sum(s0_cost[m] for m in mems)
                fb = {mems[i] for i in _eval_group_action(kind, gr)}
                for m in mems:
                    if m in fb:
                        fb_cost += s0_cost[m]
                    elif base_pred[m]:
                        # Online safety check uses same-tier S0 admission (NEVER ground truth!)
                        unsafe = True
            ratio = (grp_cost + fb_cost) / pts_cost if pts_cost > 0 else 1.0
            if not unsafe and ratio <= max_ratio:
                options.append((ratio, kind))
        return min(options)[1]

    def _eval_arm(
        mode: str,
        seed: int,
        route_map: dict[str, str],
        exec_cost: float,
        pilot_cost: float,
        feat_cost: float,
        pred_map: dict[str, bool],
    ) -> dict[str, Any]:
        p_arr = np.array([pred_map[c] for c in all_ids], dtype=bool)
        delta = (p_arr.astype(int) - b_arr.astype(int)) * (3 * y_arr - 1)
        clusters = [cluster_map[c] if op == "join" else c for c in all_ids]
        ci = paired_cluster_bootstrap(
            clusters, delta.astype(float), np.zeros(n_items, dtype=float), n_boot=500, seed=seed or 20261213
        )
        total_cost = exec_cost + feat_cost
        n_pos = int(y_arr.sum())
        tp = int((p_arr & (y_arr == 1)).sum())
        fp = int((p_arr & (y_arr == 0)).sum())
        fn = int((~p_arr & (y_arr == 1)).sum())
        return {
            "task": task,
            "op": op,
            "tier": tier,
            "k": k,
            "mode": mode,
            "seed": seed,
            "route": json.dumps(route_map, sort_keys=True),
            "n_items": n_items,
            "baseline_cost": base_total,
            "feature_cost": feat_cost,
            "pilot_cost": pilot_cost,
            "total_cost": total_cost,
            "cr": total_cost / base_total,
            "du": float(ci.difference),
            "ci_lo": float(ci.low),
            "ci_hi": float(ci.high),
            "passed": bool(ci.low >= -epsilon and total_cost < base_total - 1e-9),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "recall": tp / n_pos if n_pos else np.nan,
        }

    out_rows: list[dict[str, Any]] = []
    # Direct S0 baseline
    out_rows.append(_eval_arm("Direct_S0", 0, dict.fromkeys(buckets, "S0"), base_total, 0.0, 0.0, base_pred))

    # Static S1 / S2 full-query (with feature fee = 0 since single structure doesn't need partitioning!)
    for kind in ("S1", "S2"):
        cost_tot = 0.0
        pred_m = dict(base_pred)
        for b in buckets:
            for r1, r2 in aligned_by_b[b]:
                gr = r1 if kind == "S1" else r2
                mems = [str(x) for x in gr["member_item_ids"]]
                if len(mems) == 1:
                    cost_tot += s0_cost[mems[0]]
                    continue
                cost_tot += float(gr["prompt_tokens"]) * tier_rate_steady / 1e6
                fb = {mems[i] for i in _eval_group_action(kind, gr)}
                for m in mems:
                    if m in fb:
                        cost_tot += s0_cost[m]
                    else:
                        pred_m[m] = False
        out_rows.append(
            _eval_arm(f"Static_{kind}", 0, dict.fromkeys(buckets, kind), cost_tot, 0.0, feature_fee, pred_m)
        )

    # Online paid routing arms across 3 seeds
    for seed in seeds:
        # Build matched pilot sample per bucket (shared by Paid_Uniform and Paid_PerBucket!)
        pilot_by_b: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        sampled_mems: set[tuple[str, ...]] = set()
        for b in buckets:
            usable = [(r1, r2) for r1, r2 in aligned_by_b[b] if len(r1["member_item_ids"]) > 1]
            usable.sort(key=lambda pr: hashlib.sha256(f"{seed}|{pr[0]['group_key']}".encode()).digest())
            m_b = min(pilot_cap, len(usable) // 10)
            if len(usable) >= 16 and m_b < 2:
                m_b = 2
            if len(usable) < 2 * m_b or m_b == 0:
                pilot_by_b[b] = []
                continue
            chosen_p = []
            for j, pr in enumerate(usable[: 2 * m_b]):
                knd = "S1" if j % 2 == 0 else "S2"
                gr = pr[0] if knd == "S1" else pr[1]
                chosen_p.append((knd, gr))
                sampled_mems.add(tuple(str(x) for x in gr["member_item_ids"]))
            pilot_by_b[b] = chosen_p

        all_pilot = [item for b in buckets for item in pilot_by_b[b]]

        for mode_name, is_local, prescreen in (
            ("Paid_Uniform", False, False),
            ("Paid_PerBucket", True, False),
            ("Paid_PerBucket_PreScreen", True, True),
        ):
            # If prescreen skips ALL buckets (tok_ratio > 0.90 everywhere, e.g., Enron), skip pilot & feature fee?
            # Note: bucket assignment still required partitioning feature_fee! Only pilot calls are skipped per bucket!
            active_pilot_by_b = {}
            active_sampled: set[tuple[str, ...]] = set()
            for b in buckets:
                if prescreen and b_tok_ratio_s1[b] > 0.90:
                    active_pilot_by_b[b] = []
                else:
                    active_pilot_by_b[b] = pilot_by_b[b]
                    for _, gr in pilot_by_b[b]:
                        active_sampled.add(tuple(str(x) for x in gr["member_item_ids"]))

            # Compute exact pilot cost (group judge + S0 verify on all pilot members; S0 members are paid once!)
            pilot_cost = 0.0
            for b in buckets:
                for _, gr in active_pilot_by_b[b]:
                    mems = [str(x) for x in gr["member_item_ids"]]
                    pilot_cost += float(gr["prompt_tokens"]) * tier_rate_steady / 1e6
                    pilot_cost += sum(s0_cost[m] for m in mems)

            # Decide structure per bucket
            route_map: dict[str, str] = {}
            pooled_choice = _choose_from_pilot(all_pilot) if not is_local else "S0"
            for b in buckets:
                if not is_local:
                    route_map[b] = pooled_choice
                elif not active_pilot_by_b[b]:
                    route_map[b] = "S0"
                else:
                    route_map[b] = _choose_from_pilot(active_pilot_by_b[b])

            # Execute remaining un-piloted candidates (pilot members already verified by S0 -> keep base_pred!)
            exec_cost = pilot_cost
            pred_m = dict(base_pred)
            for b in buckets:
                choice = route_map[b]
                for r1, r2 in aligned_by_b[b]:
                    mems = tuple(str(x) for x in r1["member_item_ids"])
                    if mems in active_sampled:
                        continue
                    if choice == "S0" or len(mems) == 1:
                        exec_cost += sum(s0_cost[m] for m in mems)
                    else:
                        gr = r1 if choice == "S1" else r2
                        exec_cost += float(gr["prompt_tokens"]) * tier_rate_steady / 1e6
                        fb = {mems[i] for i in _eval_group_action(choice, gr)}
                        for m in mems:
                            if m in fb:
                                exec_cost += s0_cost[m]
                            else:
                                pred_m[m] = False

            out_rows.append(_eval_arm(mode_name, seed, route_map, exec_cost, pilot_cost, feature_fee, pred_m))

    # Offline Oracles (Oracle_Fixed and Oracle_PerBucket, exact match with routing.py:oracle)
    limit = epsilon * n_items
    for uniform, mode_name in ((True, "Oracle_Fixed"), (False, "Oracle_PerBucket")):
        plans = []
        for combo in product(("S0", "S1", "S2"), repeat=len(buckets)):
            if uniform and len(set(combo)) != 1:
                continue
            c_sum = sum(oracle_opts[b][m][0] for b, m in zip(buckets, combo, strict=True))
            du_sum = sum(oracle_opts[b][m][1] for b, m in zip(buckets, combo, strict=True))
            if du_sum >= -limit - 1e-12:
                f_cost = feature_fee if any(m != "S0" for m in combo) else 0.0
                plans.append((c_sum + f_cost, -du_sum, combo, f_cost))
        best_cost, neg_du, best_combo, best_fee = min(plans)
        out_rows.append(
            {
                "task": task,
                "op": op,
                "tier": tier,
                "k": k,
                "mode": mode_name,
                "seed": 0,
                "route": json.dumps(dict(zip(buckets, best_combo, strict=True)), sort_keys=True),
                "n_items": n_items,
                "baseline_cost": base_total,
                "feature_cost": best_fee,
                "pilot_cost": 0.0,
                "total_cost": best_cost,
                "cr": best_cost / base_total,
                "du": (-neg_du) / n_items,
                "ci_lo": np.nan,
                "ci_hi": np.nan,
                "passed": bool(best_cost < base_total - 1e-9),
                "tp": np.nan,
                "fp": np.nan,
                "fn": np.nan,
                "recall": np.nan,
            }
        )
    return out_rows


def _run_synthetic_multibucket_routing(
    sweep_snap_dir: Path,
    sweep_dir: Path,
    e16_rates: dict[str, float],
) -> pd.DataFrame:
    """Separately verify Paid Routing on constructed 4-bucket heterogeneous sparse queries.

    Builds a 1,600-item 4-bucket query per task by combining 4 selectivity strata:
      b0 (0.0%), b1 (2.0%), b2 (15.0%), b3 (30.0% for BioDEX / 50.0% for others)
    (using distinct seeds / disjoint slices across buckets so every item is distinct, or
    disjoint 400-item slices tagged by bucket) — strictly isolated from natural tasks!
    """
    if not sweep_snap_dir.exists() or not (sweep_dir / "workloads_manifest.csv").exists():
        return pd.DataFrame()

    snap = Snapshot(sweep_snap_dir)
    w_df = pd.read_csv(sweep_dir / "workloads_manifest.csv")
    rows: list[dict[str, Any]] = []

    for task in ("biodex_reaction", "esci_exact", "movie_negative", "fever_supports"):
        op = "join" if task in ("biodex_reaction", "esci_exact") else "filter"
        test_meta = load_manifest(E16_DIR, E17_DIR, task, "test")
        y_map_raw = {str(r["candidate_id"]): int(r["label"]) for r in test_meta}
        cluster_map_raw = {str(r["candidate_id"]): str(r["group_id"]) for r in test_meta}

        s0_by_tier: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in ALL_TIERS}
        grp_by_key: dict[tuple[str, str, int], dict[tuple[str, ...], dict[str, Any]]] = {}
        for r in snap.rows(task):
            if r["split"] != "test":
                continue
            if r["structure"] == "S0":
                s0_by_tier[r["tier"]][r["candidate_id"]] = r
            elif r["structure"] in ("S1", "S2"):
                grp_by_key.setdefault((r["tier"], r["structure"], int(r["requested_k"])), {})[
                    tuple(r["member_item_ids"])
                ] = r

        s0_platt = {t: frozen_s0(E16_DIR, E17_DIR, task, t)[3:] for t in ALL_TIERS}
        b_rates = [0.0, 0.02, 0.15, 0.30 if task == "biodex_reaction" else 0.50]

        for k in (4, 8):
            # Build 4 buckets with bucket-namespaced candidate IDs so each bucket has N=400 (1,600 total)
            for tier in ALL_TIERS:
                bucket_s1: dict[str, list[dict[str, Any]]] = {}
                bucket_s2: dict[str, list[dict[str, Any]]] = {}
                s0_ns: dict[str, dict[str, Any]] = {}
                base_ns: dict[str, bool] = {}
                y_ns: dict[str, int] = {}
                cl_ns: dict[str, str] = {}
                for b_idx, rate in enumerate(b_rates):
                    b_name = f"b{b_idx}_p{round(rate * 100):02d}"
                    sub = w_df[
                        (w_df["task"] == task)
                        & (w_df["seed"] == 20261221)
                        & (np.isclose(w_df["target_selectivity"], rate))
                        & (w_df["k"] == k)
                    ]
                    b1_list, b2_list = [], []
                    for row in sub.itertuples(index=False):
                        orig_mems = tuple(str(row.member_ids).split("|"))
                        ns_mems = [f"{b_name}__{m}" for m in orig_mems]
                        for orig_m, ns_m in zip(orig_mems, ns_mems, strict=True):
                            s0_r = s0_by_tier[tier][orig_m]
                            s0_ns[ns_m] = s0_r
                            p_cal = float(_platt(np.array([float(s0_r["prob_true"])]), *s0_platt[tier])[0])
                            base_ns[ns_m] = bool(_admit_u_bal(np.array([p_cal]))[0])
                            y_ns[ns_m] = y_map_raw[orig_m]
                            cl_ns[ns_m] = f"{b_name}__{cluster_map_raw[orig_m]}"
                        r1_orig = grp_by_key[(tier, "S1", k)][orig_mems]
                        r2_orig = grp_by_key[(tier, "S2", k)][orig_mems]
                        b1_list.append(dict(r1_orig, member_item_ids=ns_mems, group_key=f"{b_name}__{r1_orig['group_key']}"))
                        b2_list.append(dict(r2_orig, member_item_ids=ns_mems, group_key=f"{b_name}__{r2_orig['group_key']}"))
                    bucket_s1[b_name] = b1_list
                    bucket_s2[b_name] = b2_list

                res = _run_paid_routing_query(
                    task=f"synthetic_4b_{task}",
                    op=op,
                    tier=tier,
                    k=k,
                    bucket_s1=bucket_s1,
                    bucket_s2=bucket_s2,
                    s0_map=s0_ns,
                    base_pred=base_ns,
                    y_map=y_ns,
                    cluster_map=cl_ns,
                    tier_rate_steady=float(e16_rates[tier]),
                    feature_fee=0.0,
                )
                rows.extend(res)
    return pd.DataFrame(rows)


def run_evaluation(
    snapshot_dir: Path = DEFAULT_SNAPSHOT,
    sweep_snapshot_dir: Path = DEFAULT_SWEEP_SNAPSHOT,
    sweep_dir: Path = DEFAULT_SWEEP_DIR,
    out_dir: Path = DEFAULT_OUT,
    fig_dest: Path = DEFAULT_FIG_DEST,
) -> dict[str, Any]:
    snap = Snapshot(snapshot_dir)
    snap.verify()
    e16_rates = read_rates(E16_DIR / "cost_ledger.jsonl", "task_segment")
    bge_fees = _test_prorated_bge_fees()

    s22_bucket_rows: list[dict[str, Any]] = []
    s22_full_rows: list[dict[str, Any]] = []
    s24_routing_rows: list[dict[str, Any]] = []

    for task in EXT8_TASKS:
        op = "join" if task in ("biodex_reaction", "esci_exact") else "filter"
        test_meta = load_manifest(E16_DIR, E17_DIR, task, "test")
        y_map = {str(r["candidate_id"]): int(r["label"]) for r in test_meta}
        cluster_map = {str(r["candidate_id"]): str(r["group_id"]) for r in test_meta}

        s0_by_tier: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in ALL_TIERS}
        by_tkb: dict[tuple[str, str, int, str], list[dict[str, Any]]] = {}
        for row in snap.rows(task):
            if row["split"] != "test":
                continue
            tier, st = row["tier"], row["structure"]
            if st == "S0":
                s0_by_tier[tier][row["candidate_id"]] = row
            elif st in ("S1", "S2"):
                b_short = str(row["bucket_id"]).rsplit("::", 1)[-1]
                by_tkb.setdefault((tier, st, int(row["requested_k"]), b_short), []).append(row)

        buckets = sorted({b for (_, _, _, b) in by_tkb})
        s0_platt = {t: frozen_s0(E16_DIR, E17_DIR, task, t)[3:] for t in ALL_TIERS}

        for tier in ALL_TIERS:
            s0_map = s0_by_tier[tier]
            cids_sorted = sorted(s0_map.keys())
            probs_raw = np.array([float(s0_map[c]["prob_true"]) for c in cids_sorted])
            probs_cal = _platt(probs_raw, *s0_platt[tier])
            admitted = _admit_u_bal(probs_cal)
            base_pred = dict(zip(cids_sorted, admitted.tolist(), strict=True))
            rate = float(e16_rates[tier])

            for k in (4, 8):
                # 1. §2.2 Per-bucket static replay
                all_s1_rows, all_s2_rows = [], []
                b_s1_map, b_s2_map = {}, {}
                for b in buckets:
                    g1 = by_tkb[(tier, "S1", k, b)]
                    g2 = by_tkb[(tier, "S2", k, b)]
                    b_s1_map[b] = g1
                    b_s2_map[b] = g2
                    all_s1_rows.extend(g1)
                    all_s2_rows.extend(g2)

                    r1 = _simulate_slice_static(
                        kind="S1",
                        group_rows=g1,
                        s0_map=s0_map,
                        base_pred=base_pred,
                        y_map=y_map,
                        cluster_map=cluster_map,
                        op=op,
                        tier_rate_steady=rate,
                        n_boot=500,
                    )
                    r2 = _simulate_slice_static(
                        kind="S2",
                        group_rows=g2,
                        s0_map=s0_map,
                        base_pred=base_pred,
                        y_map=y_map,
                        cluster_map=cluster_map,
                        op=op,
                        tier_rate_steady=rate,
                        n_boot=500,
                    )
                    cands = [(1.0, "S0")]
                    if r1["passed"]:
                        cands.append((r1["cr_steady"], "S1"))
                    if r2["passed"]:
                        cands.append((r2["cr_steady"], "S2"))
                    best_cr, winner = min(cands)
                    s22_bucket_rows.append(
                        {
                            "task": task,
                            "op": op,
                            "scheme_id": CANONICAL_B4_SCHEME[task],
                            "bucket": b,
                            "tier": tier,
                            "k": k,
                            "n_items": r1["n_items"],
                            "n_pos": r1["n_pos"],
                            "prevalence": r1["prevalence"],
                            "s1_tok_ratio": r1["tok_ratio"],
                            "s2_tok_ratio": r2["tok_ratio"],
                            "s1_cr": r1["cr_steady"],
                            "s2_cr": r2["cr_steady"],
                            "s1_cr_raw": r1["cr_raw"],
                            "s2_cr_raw": r2["cr_raw"],
                            "s1_du": r1["du"],
                            "s2_du": r2["du"],
                            "s1_ci_lo": r1["ci_lo"],
                            "s2_ci_lo": r2["ci_lo"],
                            "s1_passed": r1["passed"],
                            "s2_passed": r2["passed"],
                            "s0_recall": r1["s0_recall"],
                            "s1_recall": r1["recall"],
                            "s2_recall": r2["recall"],
                            "winner": winner,
                            "best_cr": best_cr,
                        }
                    )

                # 2. §2.2 Full-query static replay (100% coverage)
                f1 = _simulate_slice_static(
                    kind="S1",
                    group_rows=all_s1_rows,
                    s0_map=s0_map,
                    base_pred=base_pred,
                    y_map=y_map,
                    cluster_map=cluster_map,
                    op=op,
                    tier_rate_steady=rate,
                    n_boot=1000,
                )
                f2 = _simulate_slice_static(
                    kind="S2",
                    group_rows=all_s2_rows,
                    s0_map=s0_map,
                    base_pred=base_pred,
                    y_map=y_map,
                    cluster_map=cluster_map,
                    op=op,
                    tier_rate_steady=rate,
                    n_boot=1000,
                )
                cands_f = [(1.0, "S0")]
                if f1["passed"]:
                    cands_f.append((f1["cr_steady"], "S1"))
                if f2["passed"]:
                    cands_f.append((f2["cr_steady"], "S2"))
                best_f_cr, f_winner = min(cands_f)
                s22_full_rows.append(
                    {
                        "task": task,
                        "op": op,
                        "tier": tier,
                        "k": k,
                        "n_items": f1["n_items"],
                        "prevalence": f1["prevalence"],
                        "s1_cr": f1["cr_steady"],
                        "s2_cr": f2["cr_steady"],
                        "s1_du": f1["du"],
                        "s2_du": f2["du"],
                        "s1_passed": f1["passed"],
                        "s2_passed": f2["passed"],
                        "s0_recall": f1["s0_recall"],
                        "s1_recall": f1["recall"],
                        "s2_recall": f2["recall"],
                        "winner": f_winner,
                        "best_cr": best_f_cr,
                    }
                )

                # 3. §2.4 Full-query paid structure routing
                s24_routing_rows.extend(
                    _run_paid_routing_query(
                        task=task,
                        op=op,
                        tier=tier,
                        k=k,
                        bucket_s1=b_s1_map,
                        bucket_s2=b_s2_map,
                        s0_map=s0_map,
                        base_pred=base_pred,
                        y_map=y_map,
                        cluster_map=cluster_map,
                        tier_rate_steady=rate,
                        feature_fee=bge_fees[task],
                    )
                )

    df_s22_b = pd.DataFrame(s22_bucket_rows)
    df_s22_f = pd.DataFrame(s22_full_rows)
    df_s24 = pd.DataFrame(s24_routing_rows)
    df_s24_syn = _run_synthetic_multibucket_routing(sweep_snapshot_dir, sweep_dir, e16_rates)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dest.mkdir(parents=True, exist_ok=True)
    df_s22_b.to_csv(out_dir / "s22_full_ext8_per_bucket.csv", index=False)
    df_s22_f.to_csv(out_dir / "s22_full_ext8_queries.csv", index=False)
    df_s24.to_csv(out_dir / "s24_paid_routing_ext8.csv", index=False)
    if not df_s24_syn.empty:
        df_s24_syn.to_csv(out_dir / "s24_paid_routing_synthetic_4b.csv", index=False)

    # Render figures
    _plot_s22_full_buckets(df_s22_b, fig_dest / "s22-full-ext8-buckets.png")
    _plot_s24_paid_routing(df_s24, df_s24_syn, fig_dest / "s24-paid-routing-ext8.png")

    # Summary stats
    s24_mode_sum = (
        df_s24.groupby("mode", as_index=False)
        .agg(
            runs=("cr", "size"),
            mean_cr=("cr", "mean"),
            median_cr=("cr", "median"),
            min_cr=("cr", "min"),
            max_cr=("cr", "max"),
            mean_du=("du", "mean"),
            pass_rate=("passed", "mean"),
        )
    )
    s24_mode_sum.to_csv(out_dir / "s24_paid_routing_summary.csv", index=False)

    manifest_out = {
        "experiment": "main2_full_ext8_natural_and_routing",
        "snapshot": str(snapshot_dir),
        "snapshot_version": snap.version,
        "s22_bucket_cells": len(df_s22_b),
        "s22_bucket_winners": df_s22_b["winner"].value_counts().to_dict(),
        "s22_full_query_cells": len(df_s22_f),
        "s22_full_query_winners": df_s22_f["winner"].value_counts().to_dict(),
        "s24_natural_rows": len(df_s24),
        "s24_synthetic_rows": len(df_s24_syn),
        "bge_fees_test_prorated": {k: round(v, 4) for k, v in bge_fees.items()},
        "digests": {
            str(out_dir / fn): _sha256(out_dir / fn)
            for fn in (
                "s22_full_ext8_per_bucket.csv",
                "s22_full_ext8_queries.csv",
                "s24_paid_routing_ext8.csv",
                "s24_paid_routing_summary.csv",
            )
        },
    }
    if not df_s24_syn.empty:
        manifest_out["digests"][str(out_dir / "s24_paid_routing_synthetic_4b.csv")] = _sha256(
            out_dir / "s24_paid_routing_synthetic_4b.csv"
        )
    (out_dir / "manifest.json").write_text(json.dumps(manifest_out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest_out, indent=2, ensure_ascii=False))
    return manifest_out


def _plot_s22_full_buckets(df_b: pd.DataFrame, dest: Path) -> None:
    _configure_matplotlib()
    sub = df_b[(df_b["tier"] == "tdec_4b") & (df_b["k"] == 4)].copy()
    sub["label"] = sub["task"].map(lambda t: EXT8_LABELS[t].replace("\n", " ")) + " · " + sub["bucket"]
    sub = sub.sort_values(["prevalence", "task"]).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 7.6), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.28, left=0.20, right=0.97, top=0.88, bottom=0.12)

    y = np.arange(len(sub))
    ax1.barh(y - 0.18, sub["s1_cr"], height=0.34, color="#0f766e", label="S1 稳态成本比")
    ax1.barh(y + 0.18, sub["s2_cr"], height=0.34, color="#d97706", label="S2 稳态成本比")
    ax1.axvline(1.0, color="#475569", linestyle="--", linewidth=1.2)
    for i, row in sub.iterrows():
        if row["s1_passed"]:
            ax1.text(row["s1_cr"] + 0.02, i - 0.18, "★", va="center", fontsize=8, color="#0f766e")
        if row["s2_passed"]:
            ax1.text(row["s2_cr"] + 0.02, i + 0.18, "★", va="center", fontsize=8, color="#b45309")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r['label']} ({r['prevalence']*100:.1f}%)" for _, r in sub.iterrows()], fontsize=8.0)
    ax1.set_xlabel("稳态成本比 (相对同档 S0；★=过线)", fontsize=9.5)
    ax1.set_title("A  外部八题全部 28 个规范桶（4B, k=4，按阳性率升序）", fontsize=11, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.8)
    ax1.grid(axis="x", alpha=0.5)

    # Panel B: winner counts across all 224 bucket cells (28 buckets x 4 tiers x 2 k) grouped by task
    t_sum = (
        df_b.groupby("task")
        .agg(
            S0=("winner", lambda s: int((s == "S0").sum())),
            S1=("winner", lambda s: int((s == "S1").sum())),
            S2=("winner", lambda s: int((s == "S2").sum())),
        )
        .reindex(EXT8_TASKS)
    )
    x = np.arange(len(EXT8_TASKS))
    ax2.bar(x, t_sum["S0"], color="#cbd5e1", label="S0 胜出")
    ax2.bar(x, t_sum["S1"], bottom=t_sum["S0"], color="#0f766e", label="S1 胜出")
    ax2.bar(x, t_sum["S2"], bottom=t_sum["S0"] + t_sum["S1"], color="#d97706", label="S2 胜出")
    ax2.set_xticks(x)
    ax2.set_xticklabels([EXT8_LABELS[t] for t in EXT8_TASKS], fontsize=8.2)
    ax2.set_ylabel("桶×档×k 格子数（4 桶题共 32 格，Enron 16 格）", fontsize=9)
    ax2.set_title("B  全域 224 桶格最低成本胜出分布（四档 × k∈{4,8}）", fontsize=11, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.8)
    ax2.grid(axis="y", alpha=0.5)

    fig.suptitle(
        "§2.2 外部八题全覆盖自然分布重放（100% 候选覆盖 · 28 规范桶 · 224 配对格）",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def _plot_s24_paid_routing(df_nat: pd.DataFrame, df_syn: pd.DataFrame, dest: Path) -> None:
    _configure_matplotlib()
    modes = ["Paid_Uniform", "Paid_PerBucket", "Paid_PerBucket_PreScreen", "Oracle_Fixed", "Oracle_PerBucket"]
    mode_lbl = ["付费统一选", "付费逐桶选", "预筛+逐桶选", "Oracle 统一", "Oracle 逐桶"]
    colors = ["#64748b", "#0f766e", "#0284c7", "#a855f7", "#d97706"]

    has_syn = not df_syn.empty
    fig, axes = plt.subplots(1, 2 if has_syn else 1, figsize=(15.0 if has_syn else 10.5, 6.4), dpi=180)
    if not has_syn:
        axes = [axes]
    fig.subplots_adjust(wspace=0.22, top=0.85, bottom=0.18)

    # Panel A: Natural 8 external tasks (mean across 4 tiers x 2 k x seeds)
    ax = axes[0]
    nat_agg = df_nat[df_nat["mode"].isin(modes)].groupby(["task", "mode"], as_index=False)["cr"].mean()
    x = np.arange(len(EXT8_TASKS))
    w = 0.15
    for idx, (m, lbl, col) in enumerate(zip(modes, mode_lbl, colors, strict=True)):
        vals = [
            float(nat_agg[(nat_agg["task"] == t) & (nat_agg["mode"] == m)]["cr"].iloc[0]) for t in EXT8_TASKS
        ]
        ax.bar(x + (idx - 2) * w, vals, width=w * 0.92, color=col, label=lbl)
    ax.axhline(1.0, color="#334155", linestyle="--", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([EXT8_LABELS[t] for t in EXT8_TASKS], fontsize=8.2)
    ax.set_ylabel("全成本比 (含评测折算 BGE-M3 费 + 试探 + 回退)", fontsize=9.2)
    ax.set_title("A  外部八道自然全查询（100% 覆盖，四档×k 均值）", fontsize=11, fontweight="bold", pad=8)
    ax.set_ylim(0, max(1.35, float(nat_agg["cr"].max()) + 0.12))
    ax.grid(axis="y", alpha=0.5)

    if has_syn:
        ax2 = axes[1]
        syn_tasks = sorted(df_syn["task"].unique())
        syn_lbls = [t.replace("synthetic_4b_", "").replace("_reaction", "").replace("_exact", "").replace("_supports", "+").replace("_negative", "−") for t in syn_tasks]
        syn_agg = df_syn[df_syn["mode"].isin(modes)].groupby(["task", "mode"], as_index=False)["cr"].mean()
        x2 = np.arange(len(syn_tasks))
        for idx, (m, lbl, col) in enumerate(zip(modes, mode_lbl, colors, strict=True)):
            vals = [
                float(syn_agg[(syn_agg["task"] == t) & (syn_agg["mode"] == m)]["cr"].iloc[0]) for t in syn_tasks
            ]
            ax2.bar(x2 + (idx - 2) * w, vals, width=w * 0.92, color=col, label=lbl)
        ax2.axhline(1.0, color="#334155", linestyle="--", linewidth=1.2)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(syn_lbls, fontsize=9)
        ax2.set_ylabel("全成本比 (相对直接 S0)", fontsize=9.2)
        ax2.set_title("B  独立构造异质四桶稀疏查询（0%/2%/15%/高密，单列）", fontsize=11, fontweight="bold", pad=8)
        ax2.set_ylim(0, max(1.35, float(syn_agg["cr"].max()) + 0.12))
        ax2.grid(axis="y", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(
        "§2.4 付费结构选择：在线试探选型 vs 事后 Oracle（严格分列自然任务与构造异质负载）",
        fontsize=12.5,
        fontweight="bold",
        y=0.95,
    )
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate §2.2 full natural replay and §2.4 paid routing.")
    ap.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    ap.add_argument("--sweep-snapshot", type=Path, default=DEFAULT_SWEEP_SNAPSHOT)
    ap.add_argument("--sweep-dir", type=Path, default=DEFAULT_SWEEP_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fig-dest", type=Path, default=DEFAULT_FIG_DEST)
    args = ap.parse_args()
    run_evaluation(args.snapshot, args.sweep_snapshot, args.sweep_dir, args.out, args.fig_dest)


if __name__ == "__main__":
    main()
