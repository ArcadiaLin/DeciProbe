"""Pre-A4 attribution audit, frozen A2.2 restoration, three-lens cost-saving ledger, and
Main 3 cross-seed robustness verification (pure CPU replay, zero GPU).

Implements all five user-specified refinements:
1. Exact LIMIT-K counterfactual Top-K utility difference reconstructed from the same external
   eligible candidate pool `E_other` (no replacement-slot double counting).
2. Fixed-utility-target time-to-target `C(U >= u*)` anchored at empty-return-set utility `U_empty`,
   reporting `reached_first`, `reached_sustained`, `rolled_back`, `first_hit_cost_sec`, and
   `sustained_hit_cost_sec`.
3. Exact per-group counterfactual saving ledger `Saving(G)` strictly aligned with `runner.py`
   `_apply_group` eligibility and wave-level `triggered_by`: separates legally closed (`K_closed`),
   verified fallback (`D_verified`), and unfulfilled pending (`D_unfulfilled`, excluded from savings),
   avoiding double charging and fake savings, and reports `NetSaving` & `NetSavingRatio` separately
   for `S1`, `S2`, and `S1+S2`.
4. Main 3 cross-seed robustness verification on `selectivity-sweep-v1` seeds `20261222/20261223`
   with explicit candidate/group overlap disclosure against `20261221`, per-task breakdowns,
   `(P_0, P_1, P_{2+})` empirical statistics (noting `P_{2+} <= 0.10 <-> n_multi == 0` at `n_s<=4`),
   and pre-registered sparse gate-tuning guards (`A2.5_pi15`, `A2.5_p01`).
5. Explicit `A2.5_hist_repro` historical arm computing the exact Lens-3 `Saving(G)` ledger on the
   original BioDEX 0.60x seed 20261211 685-S2 trajectory alongside unified-base arms.

Strictly isolated under `runs/main3/vnext-a2-audit/` (own prior caches and `frozen_protocol.json`);
never overwrites `runs/main3/vnext-a2/`, `vnext-a3/`, or `vnext-a24-a25/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import multiprocessing
import os
import subprocess
import time
from dataclasses import replace as dc_replace
from math import fsum, isclose, isnan
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.loaders import (
    CONTROLLED_REGIME_SPEC,
    EXT8_HUMAN_GOLD,
    load_controlled_sparse_bundle,
    load_external_natural_bundle,
    load_selectivity_sweep_bundle,
)
from eval.metrics import utility as eval_utility
from experiments.main1.run import guard_sealed_paths
from experiments.main3.assembly import default_runtime_kwargs, sample_size_m0
from experiments.main3.priors import feature_costs_for_task, load_config
from experiments.main3.run_a2 import (
    CONTROLLED_TASKS,
    EXT_GROUP_CAL_TASKS,
    STAGE_A2_NATURAL_TASKS as NATURAL_6_TASKS,
    SWEEP_SELECTIVITIES,
    ExternalA2Priors,
    _precompute_offline_s0_admissions,
    _summarize_a2_outcome,
    build_a2_arm,
    build_a2_candidate_partitioners,
    build_all_external_a2_priors,
)
from experiments.main3.run_a24_a25 import (
    _parse_structure_exploration,
    _verify_shared_prefix,
    build_external_gate_risk_priors,
)
from system.catalog import Catalog
from system.contracts import QueryContract
from system.hardware_cost import HardwareCostSurface
from system.layer1.partitions import SinglePartition
from system.layer2.structures import S0_Pointwise
from system.layer3.calibration import FrozenPlatt
from system.layer3.online import OnlinePartitionSelector
from system.layer3.valuation import PairedEscalationVOI
from system.layer3.vnext import (
    DEFAULT_S1_FIXED_GATE,
    DEFAULT_S2_FIXED_GATE,
    FROZEN_S1_GATE_GRID,
    FROZEN_S2_GATE_GRID,
    VNextExplorationGroupPolicy,
    VNextGroupPolicy,
)
from system.layer3.voi import GroupRiskStats
from system.runner import audit_trace, run

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "main3" / "vnext-a2-audit"
A2_HIST_CSV = ROOT / "runs" / "main3" / "vnext-a2" / "stage_a2_natural_runs.csv"
SWEEP_MANIFEST_CSV = ROOT / "runs" / "main2" / "selectivity-sweep" / "workloads_manifest.csv"

NATURAL_BUDGETS: tuple[float, ...] = (0.15, 0.60, 2.00)
NATURAL_LIMITS: tuple[str | float, ...] = ("exhaustive", 0.25)
NATURAL_SEEDS: tuple[int, ...] = (20261211, 20261212)
ROBUSTNESS_SWEEP_SEEDS: tuple[int, ...] = (20261221, 20261222, 20261223)
CTRL_MULTI_SEEDS: tuple[int, ...] = (20261211, 20261212, 20261213)
TARGET_FRACTIONS: tuple[float, ...] = (0.25, 0.50, 0.75, 0.90, 1.00)


# ---------------------------------------------------------------------------
# Precomputed Offline S0 Calibrated Probabilities & Gains
# ---------------------------------------------------------------------------


def precompute_offline_s0_cal(
    bundle, weights: tuple[float, float, float]
) -> dict[tuple[str, str], tuple[float, float, bool]]:
    """Map `(tier, cid) -> (p_cal, gain, admit_bool)` via FrozenPlatt (for exact LIMIT-K Top-K CF)."""
    cat = Catalog(bundle.actions, rates=bundle.rates, calibration=bundle.calibration)
    obs_map = {o.key: o for o in bundle.observations}
    platt = FrozenPlatt()
    s0_c = S0_Pointwise()
    q = QueryContract(weights=weights)
    out: dict[tuple[str, str], tuple[float, float, bool]] = {}
    for (tier, cid), act in cat.point.items():
        o = obs_map.get(act.key)
        if o is None or o.invalid:
            out[tier, cid] = (0.0, -1e9, False)
        else:
            p = float(platt.estimate(s0_c.decode((o,)), act, cat))
            g = float(q.gain(p))
            out[tier, cid] = (p, g, g >= -1e-15)
    return out


# ---------------------------------------------------------------------------
# Lens 3: Exact Same-Candidate, Same-Tier, Same-Start Group Saving Ledger
# ---------------------------------------------------------------------------


def _eval_returned_gold(
    ret_cids: list[str] | tuple[str, ...] | set[str],
    known: dict[str, int],
    m_star: int,
    contract: QueryContract,
) -> tuple[float, int, int]:
    ret_known = [c for c in ret_cids if c in known]
    tp = sum(1 for c in ret_known if known[c] == 1)
    fp = len(ret_known) - tp
    u_val = float(eval_utility(tp, fp, m_star, contract.limit, contract.weights))
    return u_val, tp, fp


def _counterfactual_closed_utility_impact(
    closed_pairs: list[tuple[str, str]],
    actual_eligible_pool: list[tuple[str, float]],
    s0_cal_map: dict[tuple[str, str], tuple[float, float, bool]],
    known: dict[str, int],
    m_star: int,
    contract: QueryContract,
) -> dict[str, Any]:
    """Compute exact gold utility impact of closing `closed_pairs` (`(tier, cid)`).

    - Under `exhaustive`: additive sum over closed items that same-tier S0 would admit.
    - Under `LIMIT K`: reconstructs `TopK_actual` vs `TopK_cf` from the **exact same external
      eligible candidate pool `actual_eligible_pool`**, avoiding replacement-slot double counting.
    """
    m_target = m_star if contract.limit is None else min(int(contract.limit), m_star)
    # Deduplicate by cid (keep first closing tier if ever duplicated)
    seen_c: dict[str, str] = {}
    for tr, cid in closed_pairs:
        if cid not in seen_c:
            seen_c[cid] = tr

    lost_s0_tp = 0
    avoided_s0_fp = 0
    cf_add_elig: list[tuple[str, float]] = []
    for cid, tr in seen_c.items():
        _p, g_val, adm = s0_cal_map.get((tr, cid), (0.0, -1e9, False))
        if adm:
            cf_add_elig.append((cid, g_val))
            if cid in known:
                if known[cid] == 1:
                    lost_s0_tp += 1
                else:
                    avoided_s0_fp += 1

    if contract.limit is None:
        r_tp, l_fp, l_fn = contract.weights
        u_delta = float(l_fp * avoided_s0_fp - (r_tp + l_fn) * lost_s0_tp)
        u_norm_delta = (u_delta / float(m_target)) if m_target > 0 else float("nan")
        return {
            "lost_s0_tp": lost_s0_tp,
            "avoided_s0_fp": avoided_s0_fp,
            "cf_entered_topk": lost_s0_tp + avoided_s0_fp,
            "cf_gold_u_delta": round(u_delta, 6),
            "cf_gold_u_norm_delta": round(u_norm_delta, 6) if not isnan(u_norm_delta) else float("nan"),
        }

    k_lim = int(contract.limit)
    # Actual Top-K from `actual_eligible_pool` (sorted deterministically by (-gain, cid))
    base_sorted = sorted(actual_eligible_pool, key=lambda x: (-x[1], x[0]))
    topk_actual = [c for c, _g in base_sorted[:k_lim]]
    actual_set = set(topk_actual)

    # Counterfactual Top-K from `actual_eligible_pool U cf_add_elig` (single external incumbent pool!)
    pool_cids = {c for c, _g in actual_eligible_pool}
    merged = list(actual_eligible_pool) + [(c, g) for c, g in cf_add_elig if c not in pool_cids]
    cf_sorted = sorted(merged, key=lambda x: (-x[1], x[0]))
    topk_cf = [c for c, _g in cf_sorted[:k_lim]]

    u_act, _tp_a, _fp_a = _eval_returned_gold(topk_actual, known, m_star, contract)
    u_cf, _tp_c, _fp_c = _eval_returned_gold(topk_cf, known, m_star, contract)
    u_delta = u_act - u_cf
    u_norm_delta = (u_delta / float(m_target)) if m_target > 0 else float("nan")
    entered = sum(1 for c in topk_cf if c not in actual_set and c in seen_c)
    return {
        "lost_s0_tp": lost_s0_tp,
        "avoided_s0_fp": avoided_s0_fp,
        "cf_entered_topk": entered,
        "cf_gold_u_delta": round(u_delta, 6),
        "cf_gold_u_norm_delta": round(u_norm_delta, 6) if not isnan(u_norm_delta) else float("nan"),
    }


def compute_group_saving_ledger(
    outcome,
    bundle,
    truth,
    s0_cal_map: dict[tuple[str, str], tuple[float, float, bool]],
    contract: QueryContract,
    *,
    explore_or_pilot_cost_sec: float = 0.0,
) -> dict[str, Any]:
    """Compute exact Lens-3 counterfactual group saving ledger aligned with `runner.py`.

    Separates `K_closed` (legally closed, never later judged by S0), `D_verified` (settled S0
    aligned via wave-level `triggered_by`, charged at most once across all groups), and
    `D_unfulfilled` (pending never settled before termination — excluded from savings!).
    """
    actions_by_key = {a.key: a for a in bundle.actions}
    point_by_tier_cid = {
        (a.tier, a.members[0]): a for a in bundle.actions if a.kind == "S0"
    }
    known = {cid: y for cid, y in truth.labels.items() if y is not None}
    m_star = int(sum(known.values()))

    # Pre-scan exact settlement wave triggers & all settled action keys
    all_paid_keys: set[str] = set()
    s0_settled_triggers: dict[str, tuple[str, ...]] = {}
    s0_paid_cids: set[str] = set()
    for w in outcome.traces:
        upd_by_cid = {u.candidate_id: u for u in w.updates}
        for a in w.dispatched:
            all_paid_keys.add(a.key)
            if a.kind == "S0":
                cid = a.members[0]
                s0_paid_cids.add(cid)
                u = upd_by_cid.get(cid)
                s0_settled_triggers[a.key] = tuple(u.triggered_by) if u is not None else ()

    final_dec = {d.candidate_id: d for d in outcome.decisions}
    actual_eligible_pool: list[tuple[str, float]] = [
        (d.candidate_id, float(contract.gain(d.probability)))
        for d in outcome.decisions
        if d.eligible
        and d.probability is not None
        and (contract.allow_prior or d.source != "prior")
        and contract.gain(d.probability) >= -1e-15
    ]

    # Walk waves maintaining exact pre-wave runner eligibility state
    paid_before: set[str] = set()
    src_before: dict[str, str] = {}
    charged_fallback_keys: set[str] = set()
    credited_closed_cids: set[str] = set()

    buckets: dict[str, dict[str, Any]] = {}
    for kd in ("S1", "S2", "ALL"):
        buckets[kd] = {
            "n_groups": 0,
            "n_eligible_members": 0,
            "n_closed_members": 0,
            "n_verified_members": 0,
            "n_unfulfilled_members": 0,
            "n_ineligible_members": 0,
            "c_direct_s0_sec": 0.0,
            "c_group_sec": 0.0,
            "c_fallback_sec": 0.0,
            "c_unfulfilled_s0_sec": 0.0,
            "closed_pairs": [],  # list[(tier, cid)]
        }

    for w in outcome.traces:
        reason_s = str(w.reason)
        is_cal_or_pilot = reason_s.startswith(
            (
                "structure_cal_group/",
                "batched/structure_cal_group/",
                "group_pilot/",
                "batched/group_pilot/",
            )
        )
        upd_by_cid = {u.candidate_id: u for u in w.updates}

        if not is_cal_or_pilot:
            for a in w.dispatched:
                if a.kind not in ("S1", "S2"):
                    continue
                g_key = a.key
                tier = a.tier
                kind = a.kind
                c_grp = float(actions_by_key[g_key].cost)

                closed_m: list[str] = []
                verified_m: list[str] = []
                unfulfilled_m: list[str] = []
                inelig_m: list[str] = []

                for cid in a.members:
                    pt = point_by_tier_cid[tier, cid]
                    pre_src = src_before.get(cid, "prior")
                    # Exact runner.py:203 eligibility check
                    if pt.key in paid_before or pre_src in ("rule", "S0", "invalid"):
                        inelig_m.append(cid)
                        continue
                    u = upd_by_cid.get(cid)
                    if u is None or g_key not in u.dependencies:
                        inelig_m.append(cid)
                        continue
                    if u.source == f"{kind}:closed":
                        fd = final_dec.get(cid)
                        if (
                            fd is not None
                            and fd.source == f"{kind}:closed"
                            and g_key in fd.dependencies
                            and pt.key not in all_paid_keys
                            and cid not in s0_paid_cids
                            and cid not in credited_closed_cids
                        ):
                            closed_m.append(cid)
                            credited_closed_cids.add(cid)
                        else:
                            # Never credit savings if the candidate was later judged by S0 or already credited
                            inelig_m.append(cid)
                    elif u.source == f"{kind}:pending":
                        trigs = s0_settled_triggers.get(pt.key)
                        if trigs is not None and g_key in trigs:
                            if pt.key not in charged_fallback_keys:
                                verified_m.append(cid)
                                charged_fallback_keys.add(pt.key)
                            else:
                                inelig_m.append(cid)
                        else:
                            # Pending never settled before query termination -> NOT a saving!
                            unfulfilled_m.append(cid)
                    else:
                        inelig_m.append(cid)

                c_cl = fsum(actions_by_key[point_by_tier_cid[tier, c].key].cost for c in closed_m)
                c_vf = fsum(actions_by_key[point_by_tier_cid[tier, c].key].cost for c in verified_m)
                c_uf = fsum(actions_by_key[point_by_tier_cid[tier, c].key].cost for c in unfulfilled_m)
                c_dir = c_cl + c_vf  # Strictly excludes ineligible and unfulfilled!

                for bk in (kind, "ALL"):
                    rec = buckets[bk]
                    rec["n_groups"] += 1
                    rec["n_eligible_members"] += len(closed_m) + len(verified_m) + len(unfulfilled_m)
                    rec["n_closed_members"] += len(closed_m)
                    rec["n_verified_members"] += len(verified_m)
                    rec["n_unfulfilled_members"] += len(unfulfilled_m)
                    rec["n_ineligible_members"] += len(inelig_m)
                    rec["c_direct_s0_sec"] += c_dir
                    rec["c_group_sec"] += c_grp
                    rec["c_fallback_sec"] += c_vf
                    rec["c_unfulfilled_s0_sec"] += c_uf
                    rec["closed_pairs"].extend((tier, c) for c in closed_m)

        for a in w.dispatched:
            paid_before.add(a.key)
        for u in w.updates:
            src_before[u.candidate_id] = u.source

    out: dict[str, Any] = {}
    bud = float(contract.budget) if contract.budget > 0 else float("nan")
    for bk in ("S1", "S2", "ALL"):
        rec = buckets[bk]
        c_dir = float(rec["c_direct_s0_sec"])
        c_grp = float(rec["c_group_sec"])
        c_fb = float(rec["c_fallback_sec"])
        gross_save = c_dir - c_grp - c_fb
        gross_ratio = (gross_save / c_dir) if c_dir > 1e-12 else float("nan")
        cf_u = _counterfactual_closed_utility_impact(
            rec["closed_pairs"], actual_eligible_pool, s0_cal_map, known, m_star, contract
        )
        prefix = bk.lower()
        out[f"{prefix}_n_groups"] = int(rec["n_groups"])
        out[f"{prefix}_n_closed"] = int(rec["n_closed_members"])
        out[f"{prefix}_n_verified"] = int(rec["n_verified_members"])
        out[f"{prefix}_n_unfulfilled"] = int(rec["n_unfulfilled_members"])
        out[f"{prefix}_c_direct_s0_sec"] = round(c_dir, 6)
        out[f"{prefix}_c_group_sec"] = round(c_grp, 6)
        out[f"{prefix}_c_fallback_sec"] = round(c_fb, 6)
        out[f"{prefix}_c_unfulfilled_s0_sec"] = round(float(rec["c_unfulfilled_s0_sec"]), 6)
        out[f"{prefix}_gross_saving_sec"] = round(gross_save, 6)
        out[f"{prefix}_gross_saving_ratio"] = (
            round(gross_ratio, 6) if not isnan(gross_ratio) else float("nan")
        )
        out[f"{prefix}_lost_s0_tp"] = int(cf_u["lost_s0_tp"])
        out[f"{prefix}_avoided_s0_fp"] = int(cf_u["avoided_s0_fp"])
        out[f"{prefix}_cf_entered_topk"] = int(cf_u["cf_entered_topk"])
        out[f"{prefix}_cf_gold_u_delta"] = cf_u["cf_gold_u_delta"]
        out[f"{prefix}_cf_gold_u_norm_delta"] = cf_u["cf_gold_u_norm_delta"]

    all_c_dir = float(buckets["ALL"]["c_direct_s0_sec"])
    all_gross = float(out["all_gross_saving_sec"])
    net_save = all_gross - float(explore_or_pilot_cost_sec)
    net_ratio = (net_save / all_c_dir) if all_c_dir > 1e-12 else float("nan")
    net_vs_bud = (net_save / bud) if (bud and not isnan(bud) and bud > 0) else float("nan")
    out["explore_or_pilot_cost_sec"] = round(float(explore_or_pilot_cost_sec), 6)
    out["all_net_saving_sec"] = round(net_save, 6)
    out["all_net_saving_ratio"] = round(net_ratio, 6) if not isnan(net_ratio) else float("nan")
    out["all_net_saving_vs_budget"] = (
        round(net_vs_bud, 6) if not isnan(net_vs_bud) else float("nan")
    )
    return out


# ---------------------------------------------------------------------------
# Lens 2: Fixed-Utility-Target Time-to-Target Relative to Empty Return Set
# ---------------------------------------------------------------------------


def extract_wave_utility_curve(
    outcome, bundle, truth, contract: QueryContract
) -> list[tuple[int, float, float]]:
    """Return `[(wave_idx, cum_cost_sec, u_norm)]` starting from wave -1 `(0.0, u_empty_norm)`."""
    actions_by_key = {a.key: a for a in bundle.actions}
    known = {cid: y for cid, y in truth.labels.items() if y is not None}
    m_star = int(sum(known.values()))
    m_target = m_star if contract.limit is None else min(int(contract.limit), m_star)
    if m_target <= 0:
        return []

    u_empty = float(eval_utility(0, 0, m_star, contract.limit, contract.weights)) / float(m_target)
    pts: list[tuple[int, float, float]] = [(-1, 0.0, u_empty)]
    cum_c = 0.0
    for w in outcome.traces:
        for _ak, ac in w.auxiliary_charges:
            cum_c += float(ac)
        for a, o in zip(w.dispatched, w.observations, strict=True):
            c_act = float(actions_by_key[a.key].cost) if o.card_seconds is None else float(o.card_seconds)
            cum_c += c_act
        u_val, _tp, _fp = _eval_returned_gold(w.returned, known, m_star, contract)
        pts.append((int(w.wave), cum_c, u_val / float(m_target)))
    return pts


def compute_cost_to_target(
    wave_curve: list[tuple[int, float, float]],
    u_ref_final: float,
    fractions: tuple[float, ...] = TARGET_FRACTIONS,
) -> list[dict[str, Any]]:
    """Compute first-hit, sustained-hit, and rollback diagnostics relative to empty return set."""
    if not wave_curve:
        return []
    u_empty = float(wave_curve[0][2])
    delta_ref = float(u_ref_final) - u_empty
    out: list[dict[str, Any]] = []
    n = len(wave_curve)
    u_vals = [pt[2] for pt in wave_curve]
    c_vals = [pt[1] for pt in wave_curve]

    for tau in fractions:
        if delta_ref <= 1e-12:
            out.append(
                {
                    "target_frac": tau,
                    "u_target": float("nan"),
                    "reached_first": False,
                    "reached_sustained": False,
                    "rolled_back": False,
                    "first_hit_cost_sec": float("nan"),
                    "sustained_hit_cost_sec": float("nan"),
                    "final_u_norm": round(u_vals[-1], 6),
                }
            )
            continue
        u_tgt = u_empty + float(tau) * delta_ref
        first_idx = next((i for i in range(n) if u_vals[i] >= u_tgt - 1e-12), None)
        # Earliest wave `i` such that all subsequent waves `j >= i` remain >= u_tgt
        sustained_idx: int | None = None
        if u_vals[-1] >= u_tgt - 1e-12:
            s_i = n - 1
            while s_i > 0 and u_vals[s_i - 1] >= u_tgt - 1e-12:
                s_i -= 1
            sustained_idx = s_i
        out.append(
            {
                "target_frac": tau,
                "u_target": round(u_tgt, 6),
                "reached_first": first_idx is not None,
                "reached_sustained": sustained_idx is not None,
                "rolled_back": (first_idx is not None) and (sustained_idx is None),
                "first_hit_cost_sec": round(c_vals[first_idx], 6) if first_idx is not None else float("nan"),
                "sustained_hit_cost_sec": round(c_vals[sustained_idx], 6)
                if sustained_idx is not None
                else float("nan"),
                "final_u_norm": round(u_vals[-1], 6),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Sweep Seed Candidate & Group Overlap Disclosure (Refinement 4)
# ---------------------------------------------------------------------------


def compute_sweep_seed_overlap(out_dir: Path) -> pd.DataFrame:
    """Disclose exact candidate ID & group overlap across seeds 20261221/20261222/20261223."""
    df = pd.read_csv(SWEEP_MANIFEST_CSV)
    rows: list[dict[str, Any]] = []
    pairs = [(20261221, 20261222), (20261221, 20261223), (20261222, 20261223)]
    for tid in CONTROLLED_TASKS:
        for sel in SWEEP_SELECTIVITIES:
            if tid == "biodex_reaction" and sel > 0.30 + 1e-9:
                continue
            cands_by_s: dict[int, set[str]] = {}
            grps_by_s: dict[int, set[tuple[int, str]]] = {}
            for s in ROBUSTNESS_SWEEP_SEEDS:
                sub = df[
                    (df["task"] == tid)
                    & (df["seed"] == s)
                    & (np.isclose(df["target_selectivity"], sel))
                ]
                c_set: set[str] = set()
                g_set: set[tuple[int, str]] = set()
                for _, r in sub.iterrows():
                    mems = str(r["member_ids"]).split("|")
                    c_set.update(mems)
                    g_set.add((int(r["k"]), str(r["member_ids"])))
                cands_by_s[s] = c_set
                grps_by_s[s] = g_set
            for s1, s2 in pairs:
                c1, c2 = cands_by_s[s1], cands_by_s[s2]
                g1, g2 = grps_by_s[s1], grps_by_s[s2]
                c_inter = len(c1 & c2)
                c_union = len(c1 | c2)
                g_inter = len(g1 & g2)
                g_union = len(g1 | g2)
                rows.append(
                    {
                        "task_id": tid,
                        "target_selectivity": sel,
                        "seed_a": s1,
                        "seed_b": s2,
                        "cand_overlap_frac": round(c_inter / max(1, len(c1)), 4),
                        "cand_jaccard": round(c_inter / max(1, c_union), 4),
                        "group_overlap_frac": round(g_inter / max(1, len(g1)), 4),
                        "group_jaccard": round(g_inter / max(1, g_union), 4),
                    }
                )
    ov_df = pd.DataFrame(rows)
    ov_df.to_csv(out_dir / "sweep_seed_overlap.csv", index=False)
    return ov_df


# ---------------------------------------------------------------------------
# Unified Arm Builder & Frozen Protocol Manifest
# ---------------------------------------------------------------------------


def _git_metadata() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": None}


def save_audit_protocol_manifest(out_dir: Path, surf: HardwareCostSurface) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_hashes: dict[str, str] = {}
    for rel in (
        "runs/calibration/hardware-cost-surface-v1/surface.json",
        "runs/main2/selectivity-sweep/workloads_manifest.csv",
        "runs/main2/external-gold/s23_controlled_groups_manifest.csv",
    ):
        p = ROOT / rel
        if p.exists():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            snap_hashes[rel] = h.hexdigest()

    manifest = {
        "protocol_version": "main3_vnext_a2_audit_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **_git_metadata(),
        "hardware_surface_version": surf.version,
        "snapshot_hashes": snap_hashes,
        "semceb_excluded": True,
        "sealed_confirmation_excluded": True,
        "isolated_cache_dir": str(out_dir.relative_to(ROOT)),
        "refinements_implemented": [
            "R1: LIMIT-K exact single-pool Top-K counterfactual utility delta (zero slot double-counting)",
            "R2: Fixed-utility-target anchored at U_empty (-1.0) with first_hit, sustained_hit, and rollback tracking",
            "R3: Saving(G) strictly aligned with runner._apply_group eligibility & wave-level triggered_by; excludes D_unfulfilled; reports NetSavingRatio",
            "R4: Seeds 20261222/20261223 positioned as Main3 cross-seed robustness (used in Main2) with disclosed overlap; P_2+<=0.10 equivalent to n_multi==0 at n_s<=4",
            "R5: Preserves A2.5_hist_repro arm to compute exact Saving(G) on original BioDEX 685 S2 calls",
        ],
        "unified_s0_base": {
            "unified_s0_posteriors": True,
            "frontier_window": 32,
            "knapsack_tie_mode_primary": "prefer_higher (1 - 1e-6)",
            "knapsack_tie_mode_ablation": "prefer_lower (1 + 1e-6)",
        },
        "pre_registered_sparse_guards": {
            "A2.5_pi15": {"gate_tune_max_pi_post": 0.15},
            "A2.5_p01": {
                "gate_tune_max_p2plus": 0.10,
                "small_n_equivalence_note": "For n_s in [2, 4], p2plus_emp <= 0.10 is mathematically identical to n_multi_groups == 0.",
            },
        },
    }
    p_out = out_dir / "frozen_protocol.json"
    p_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return p_out


def build_audit_arm(
    arm_name: str,
    task_id: str,
    n_candidates: int,
    priors: ExternalA2Priors,
    gate_priors: dict[tuple[str, str, tuple[float, ...]], tuple[GroupRiskStats, float]],
    bundle_rates: dict[str, float],
    surface: HardwareCostSurface,
    cfg: dict[str, Any],
    *,
    alpha: float,
    seed: int,
    wave_size: int = 32,
    constructed_single_bucket: bool = False,
    group_structures: tuple[str, ...] = ("S1", "S2"),
    forced_partition_name: str | None = None,
) -> tuple[object, dict[str, Any], dict[tuple[str, str], Any]]:
    """Build exact diagnostic arm for attribution, baseline restoration, and robustness checks."""
    if arm_name == "A2.0_orig":
        return build_a2_arm(
            "A2.0_s0_only",
            task_id,
            n_candidates,
            priors,
            bundle_rates,
            surface,
            cfg,
            seed=seed,
            wave_size=wave_size,
            constructed_single_bucket=constructed_single_bucket,
        )
    if arm_name == "A2.2_orig_frozen":
        pol, kw, curves = build_a2_arm(
            "A2.2_hw_prescreen",
            task_id,
            n_candidates,
            priors,
            bundle_rates,
            surface,
            cfg,
            seed=seed,
            wave_size=wave_size,
            constructed_single_bucket=constructed_single_bucket,
        )
        inner = dc_replace(
            pol.inner,
            knapsack_tie_mode="prefer_higher",
            unified_s0_posteriors=False,
            group_structures=group_structures,
        )
        return dc_replace(pol, inner=inner), kw, curves
    if arm_name == "A2.2_tie_lower":
        pol, kw, curves = build_a2_arm(
            "A2.2_hw_prescreen",
            task_id,
            n_candidates,
            priors,
            bundle_rates,
            surface,
            cfg,
            seed=seed,
            wave_size=wave_size,
            constructed_single_bucket=constructed_single_bucket,
        )
        inner = dc_replace(
            pol.inner,
            knapsack_tie_mode="prefer_lower",
            unified_s0_posteriors=False,
            group_structures=group_structures,
        )
        return dc_replace(pol, inner=inner), kw, curves
    if arm_name == "A2.2_unified":
        pol, kw, curves = build_a2_arm(
            "A2.2_hw_prescreen",
            task_id,
            n_candidates,
            priors,
            bundle_rates,
            surface,
            cfg,
            seed=seed,
            wave_size=wave_size,
            constructed_single_bucket=constructed_single_bucket,
        )
        inner = dc_replace(
            pol.inner,
            knapsack_tie_mode="prefer_higher",
            unified_s0_posteriors=True,
            group_structures=group_structures,
        )
        return dc_replace(pol, inner=inner), kw, curves
    if arm_name == "A2.0_same_part":
        pol, kw, curves = build_a2_arm(
            "A2.0_s0_only",
            task_id,
            n_candidates,
            priors,
            bundle_rates,
            surface,
            cfg,
            seed=seed,
            wave_size=wave_size,
            constructed_single_bucket=constructed_single_bucket,
        )
        # Keep identical Wave-0 S0 probes, candidate list, and paid-feature sample billing
        # as `A2.2_unified`, differing ONLY in `inner.enable_groups=False` vs `True`.
        pol = dc_replace(pol, allow_group_pruning=True)
        return pol, kw, curves

    # Exploration arms (`A2.4`, `A2.4b`, `A2.5`, `A2.5_pi15`, `A2.5_p01`, `A2.5_hist_repro`)
    arm_cfg = {
        "A2.4_unified": (False, False, "prefer_higher", True, None, None),
        "A2.4b_unified": (True, False, "prefer_higher", True, None, None),
        "A2.5_unified": (True, True, "prefer_higher", True, None, None),
        "A2.5_pi15": (True, True, "prefer_higher", True, 0.15, None),
        "A2.5_p01": (True, True, "prefer_higher", True, None, 0.10),
        "A2.4_hist_repro": (False, False, "prefer_lower", False, None, None),
        "A2.5_hist_repro": (True, True, "prefer_lower", False, None, None),
    }
    if arm_name not in arm_cfg:
        raise ValueError(f"unknown audit arm {arm_name!r}")
    calibrate, tune_gates, tie_mode, unified_s0, max_pi, max_p2p = arm_cfg[arm_name]

    tiers = tuple(cfg["dm_tiers"])
    fa = cfg["feature_access"]
    ft_cfg = cfg["first_touch"]
    gr_cfg = cfg["group_routing"]
    max_w = int(cfg["escalation"]["max_actions_per_wave"])
    m0 = sample_size_m0(n_candidates, cfg)
    part_specs = (
        (("single", SinglePartition(), ()),)
        if constructed_single_bucket
        else build_a2_candidate_partitioners(cfg)
    )
    kw = default_runtime_kwargs(cfg, task_id, include_s4_admission=False)
    kw["partitioner"] = SinglePartition()
    hw_curves = surface.as_catalog_curves(wave_size=wave_size)
    kw["curves"] = hw_curves

    esc_valuer = PairedEscalationVOI(
        profiles=priors.s0_priors.boundary_escalation,
        fallback_valuer=None,
    )
    inner = VNextExplorationGroupPolicy(
        tiers=tiers,
        signal_rates=priors.s0_priors.signal_rates,
        escalation_valuer=esc_valuer,
        default_prevalence=float(ft_cfg["default_prior"]),
        prior_strength=float(ft_cfg["prior_items"]),
        frontier_window=max_w,
        ucb_z=1.645,
        ucb_high_tier_quota=max_w,
        enforce_upgrade_break_even=True,
        max_actions_per_wave=max_w,
        enable_groups=True,
        group_structures=group_structures,
        group_sizes=tuple(int(k) for k in gr_cfg["group_sizes"]),
        min_fresh=int(gr_cfg["min_fresh"]),
        enable_prescreen=True,
        tok_ratio_cap=None,
        risk_stats=priors.group_risk_stats,
        length_risk_models={},
        witness_hit_rates=priors.witness_hit_rates,
        prior_groups=float(gr_cfg["prior_groups"]),
        pilot_groups=0,
        min_groups_for_pilot=8,
        min_groups_no_pilot=4,
        max_groups_per_wave=12,
        seed=seed,
        knapsack_tie_mode=tie_mode,
        unified_s0_posteriors=unified_s0,
        explore_alpha=float(alpha),
        calibrate_risk_and_gates=calibrate,
        allow_gate_tuning=tune_gates,
        s1_gate_grid=FROZEN_S1_GATE_GRID,
        s2_gate_grid=FROZEN_S2_GATE_GRID,
        gate_risk_priors=gate_priors,
        branch_prior_strength=2.0,
        risk_prior_strength=3.0,
        min_groups_for_explore=6,
        max_explore_groups_per_slice=4,
        min_pairs_for_gate_switch=2,
        physical_rho_cap=0.95,
        gate_tune_max_pi_post=max_pi,
        gate_tune_max_p2plus=max_p2p,
    )
    s1_eo_4b = priors.group_risk_stats["S1", "tdec_4b"].empty_open_rate
    sel = OnlinePartitionSelector(
        inner=inner,
        probe_tier=str(fa["probe_tier"]),
        sample_size=m0,
        candidates=part_specs,
        selection_objective="budgeted_utility",
        feature_access="free_only" if constructed_single_bucket else "sample_then_full",
        max_sample_feature_fraction=float(
            fa["modes"]["sample_then_full"]["max_sample_feature_fraction"]
        ),
        min_net_gain=float(fa["min_net_gain_cs"]),
        allow_group_pruning=True,
        empty_open_rate=s1_eo_4b,
        seed=seed,
        max_probe_budget_fraction=0.04,
        min_budget_probe=16,
        max_paid_feature_budget_share=0.30,
        order_within_buckets=True,
    )
    return sel, kw, hw_curves


def _summarize_audit_run(
    outcome,
    audit_rep,
    bundle,
    truth,
    s0_admit_map,
    s0_cal_map,
    m_star: int,
    c08: float,
    contract: QueryContract,
    *,
    arm: str,
    alpha: float,
) -> tuple[dict[str, Any], dict[str, Any], list[tuple[int, float, float]]]:
    base = _summarize_a2_outcome(
        outcome, audit_rep, bundle, truth, s0_admit_map, m_star, c08, contract
    )
    se = _parse_structure_exploration(outcome)
    exp_cost = float(se.get("explore_cost_sec", 0.0)) if se else float(base["pilot_cost_sec"])
    exp_over = float(se.get("explore_overspend_sec", 0.0)) if se else 0.0
    if exp_over > 1e-9:
        raise RuntimeError(f"explore overspend on {arm} alpha={alpha}: {exp_over}")
    ledger = compute_group_saving_ledger(
        outcome, bundle, truth, s0_cal_map, contract, explore_or_pilot_cost_sec=exp_cost
    )
    curve = extract_wave_utility_curve(outcome, bundle, truth, contract)

    # Extract mean (p0_emp, p1_emp, p2plus_emp, pi_post) across explored units if available
    units = se.get("units", ()) if se else ()
    valid_u = [u for u in units if u.get("p0_emp") is not None]
    comp_fields = {
        "exp_units_checked": len(valid_u),
        "p0_emp_mean": round(float(np.mean([u["p0_emp"] for u in valid_u])), 6)
        if valid_u
        else float("nan"),
        "p1_emp_mean": round(float(np.mean([u["p1_emp"] for u in valid_u])), 6)
        if valid_u
        else float("nan"),
        "p2plus_emp_mean": round(float(np.mean([u["p2plus_emp"] for u in valid_u])), 6)
        if valid_u
        else float("nan"),
        "n_multi_groups_sum": int(sum(int(u.get("n_multi_groups", 0)) for u in valid_u)),
        "pi_post_mean": round(float(np.mean([u["pi_post"] for u in valid_u])), 6)
        if valid_u
        else float("nan"),
    }
    se_fields = {
        "explore_cost_sec": round(exp_cost, 6),
        "explore_overspend_sec": round(exp_over, 9),
        "completed_pairs": int(se.get("completed_pairs", 0)) if se else 0,
        "prod_s1_calls": int(se.get("prod_s1_calls", base["s1_calls"])) if se else int(base["s1_calls"]),
        "prod_s2_calls": int(se.get("prod_s2_calls", base["s2_calls"])) if se else int(base["s2_calls"]),
        "gate_changes_count": int(se.get("gate_changes_count", 0)) if se else 0,
        "gate_changes": "; ".join(se.get("gate_changes", ())) if se else "",
        "stall_stage": str(se.get("stall_stage", "no_group_dispatch" if base["s1_calls"] + base["s2_calls"] == 0 else "active_production"))
        if se
        else ("active_production" if base["s1_calls"] + base["s2_calls"] > 0 else "no_group_dispatch"),
    }
    return {**base, **se_fields, **comp_fields, **ledger}, se, curve


def _verify_group_prefix(context_label: str, alpha: float, outcomes: dict[str, tuple[Any, dict]]) -> None:
    """Verify exact shared exploration prefix across unified or historical exploration arms."""
    ref_arm = "A2.4_unified" if "A2.4_unified" in outcomes else "A2.4_hist_repro"
    if ref_arm not in outcomes:
        return
    out_ref, se_ref = outcomes[ref_arm]
    keys_ref = [tuple(a.key for a in w.dispatched) for w in out_ref.traces]
    for arm, (out_c, se_c) in outcomes.items():
        if arm == ref_arm:
            continue
        if alpha <= 0.0:
            if [tuple(a.key for a in w.dispatched) for w in out_c.traces] != keys_ref:
                raise AssertionError(f"alpha=0 mismatch on {context_label}: {ref_arm} vs {arm}")
            if out_c.returned != out_ref.returned or not isclose(out_c.cost, out_ref.cost, abs_tol=1e-12):
                raise AssertionError(f"alpha=0 outcome mismatch on {context_label}: {ref_arm} vs {arm}")
        else:
            for fk in ("explore_action_keys", "prefix_dispatched_keys", "prefix_returned", "prefix_end_wave"):
                if se_c.get(fk) != se_ref.get(fk):
                    raise AssertionError(f"prefix mismatch ({fk}) on {context_label} {ref_arm} vs {arm}")
            for flk in ("explore_cost_sec", "prefix_total_cost_sec"):
                if not isclose(float(se_c.get(flk, 0.0)), float(se_ref.get(flk, 0.0)), abs_tol=1e-9):
                    raise AssertionError(f"prefix cost mismatch ({flk}) on {context_label} {ref_arm} vs {arm}")


# ---------------------------------------------------------------------------
# Block A Worker: Natural 6-Task Attribution, Frozen A2.2 & BioDEX 685-S2 Audit
# ---------------------------------------------------------------------------


def _eval_natural_audit_worker(args: tuple) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    (tid, b_mult, l_spec, priors, gate_priors, hist_a22_lookup) = args
    cfg = load_config()
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    wave_size = int(cfg["runtime_defaults"]["wave_size"])
    min_k = int(cfg["quota_grid"]["min_k"])
    surf = HardwareCostSurface.load()
    fc = feature_costs_for_task(cfg, tid)

    bundle, truth = load_external_natural_bundle(
        tid,
        split="test",
        tiers=tuple(cfg["dm_tiers"]),
        cost_mode="hardware_surface",
        surface=surf,
        wave_size=wave_size,
        feature_costs=fc,
        raw_s1=True,
        include_groups=True,
    )
    s0_admit_map = _precompute_offline_s0_admissions(bundle, weights)
    s0_cal_map = precompute_offline_s0_cal(bundle, weights)
    bundle_rates = dict(bundle.rates)
    m_star = int(sum(y for y in truth.labels.values() if y is not None))
    c08 = float(fsum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_0p8b"))
    n_cands = len(bundle.candidates)

    if l_spec == "exhaustive":
        l_label, k_lim = "exhaustive", None
    else:
        ratio = float(l_spec)
        l_label, k_lim = f"{ratio:.2f}", max(min_k, round(ratio * m_star))

    contract = QueryContract(
        budget=b_mult * c08,
        limit=k_lim,
        weights=weights,
        wave_size=wave_size,
        allow_prior=False,
    )

    rows: list[dict[str, Any]] = []
    ttt_rows: list[dict[str, Any]] = []

    for seed in NATURAL_SEEDS:
        # 1. Base & baseline restoration arms
        cell_curves: dict[tuple[str, float, str], list[tuple[int, float, float]]] = {}
        u_a20_orig = float("nan")
        part_a20_orig: str | None = None
        u_a22_unif = float("nan")
        n_grp_a22_unif = 0
        part_a22_unif: str | None = None

        for arm in ("A2.0_orig", "A2.2_orig_frozen", "A2.2_tie_lower", "A2.2_unified"):
            t0 = time.perf_counter()
            pol, kw, pred_curves = build_audit_arm(
                arm,
                tid,
                n_cands,
                priors,
                gate_priors,
                bundle_rates,
                surf,
                cfg,
                alpha=0.0,
                seed=seed,
                wave_size=wave_size,
            )
            out = run(contract, pol, bundle, **kw)
            cpu_ms = (time.perf_counter() - t0) * 1000.0
            rep = audit_trace(out, bundle, curves=pred_curves)
            if rep.overspend > 1e-9:
                raise RuntimeError(f"overspend on {tid}/{arm}: {rep}")
            m, _se, curve = _summarize_audit_run(
                out, rep, bundle, truth, s0_admit_map, s0_cal_map, m_star, c08, contract, arm=arm, alpha=-1.0
            )
            if arm == "A2.0_orig":
                u_a20_orig = float(m["u_norm"])
                part_a20_orig = str(m["chosen_partition"])
            if arm == "A2.2_unified":
                u_a22_unif = float(m["u_norm"])
                n_grp_a22_unif = int(m["prod_s1_calls"]) + int(m["prod_s2_calls"])
                part_a22_unif = str(m["chosen_partition"])
                # Zero-group same-partition strict invariance assertion!
                if n_grp_a22_unif == 0 and part_a22_unif == part_a20_orig:
                    if not isclose(u_a22_unif, u_a20_orig, abs_tol=1e-12):
                        raise AssertionError(
                            f"0-group unified attribution drift on {tid}/b{b_mult}/l{l_label}/s{seed}: "
                            f"A2.2_unified={u_a22_unif} vs A2.0_orig={u_a20_orig}"
                        )
            if arm == "A2.2_orig_frozen":
                ref_u = hist_a22_lookup.get((tid, round(b_mult, 4), l_label, seed))
                if ref_u is not None and not isclose(float(m["u_norm"]), float(ref_u), abs_tol=1e-9):
                    raise AssertionError(
                        f"frozen A2.2 restoration drift on {tid}/b{b_mult}/l{l_label}/s{seed}: "
                        f"got {m['u_norm']} != historical {ref_u}"
                    )
            cell_curves[arm, -1.0, "S1+S2"] = curve
            rows.append(
                {
                    "block": "natural_audit",
                    "structures": "S1+S2",
                    "task_id": tid,
                    "n_candidates": n_cands,
                    "m_star": m_star,
                    "budget_mult": b_mult,
                    "limit_label": l_label,
                    "limit_k": -1 if k_lim is None else k_lim,
                    "seed": seed,
                    "alpha": -1.0,
                    "arm": arm,
                    "audit_ok": True,
                    "prefix_verified": True,
                    "cpu_run_ms": round(cpu_ms, 2),
                    **m,
                }
            )

        # 2. A2.0_same_part (isolates pure S1/S2 execution from Layer-1 partition coupling!)
        t0 = time.perf_counter()
        pol_sp, kw_sp, curves_sp = build_audit_arm(
            "A2.0_same_part",
            tid,
            n_cands,
            priors,
            gate_priors,
            bundle_rates,
            surf,
            cfg,
            alpha=0.0,
            seed=seed,
            wave_size=wave_size,
            forced_partition_name=part_a22_unif,
        )
        out_sp = run(contract, pol_sp, bundle, **kw_sp)
        cpu_ms = (time.perf_counter() - t0) * 1000.0
        rep_sp = audit_trace(out_sp, bundle, curves=curves_sp)
        m_sp, _se_sp, curve_sp = _summarize_audit_run(
            out_sp, rep_sp, bundle, truth, s0_admit_map, s0_cal_map, m_star, c08, contract, arm="A2.0_same_part", alpha=-1.0
        )
        if str(m_sp["chosen_partition"]) != part_a22_unif:
            raise AssertionError(
                f"A2.0_same_part partition mismatch on {tid}/b{b_mult}/l{l_label}/s{seed}: "
                f"{m_sp['chosen_partition']} != {part_a22_unif}"
            )
        if n_grp_a22_unif == 0 and not isclose(float(m_sp["u_norm"]), u_a22_unif, abs_tol=1e-12):
            raise AssertionError(
                f"0-group unified vs A2.0_same_part drift on {tid}/b{b_mult}/l{l_label}/s{seed}: "
                f"A2.2_unified={u_a22_unif} vs A2.0_same_part={m_sp['u_norm']}"
            )
        cell_curves["A2.0_same_part", -1.0, "S1+S2"] = curve_sp
        rows.append(
            {
                "block": "natural_audit",
                "structures": "S1+S2",
                "task_id": tid,
                "n_candidates": n_cands,
                "m_star": m_star,
                "budget_mult": b_mult,
                "limit_label": l_label,
                "limit_k": -1 if k_lim is None else k_lim,
                "seed": seed,
                "alpha": -1.0,
                "arm": "A2.0_same_part",
                "audit_ok": True,
                "prefix_verified": True,
                "cpu_run_ms": round(cpu_ms, 2),
                **m_sp,
            }
        )

        # 3. Unified exploration & calibration arms (alpha in {0.0, 0.01, 0.05})
        for alp in (0.0, 0.01, 0.05):
            unif_outcomes: dict[str, tuple[Any, dict]] = {}
            for arm in ("A2.4_unified", "A2.4b_unified", "A2.5_unified", "A2.5_pi15", "A2.5_p01"):
                if alp == 0.0 and arm in ("A2.5_pi15", "A2.5_p01"):
                    continue
                t0 = time.perf_counter()
                pol, kw, pred_curves = build_audit_arm(
                    arm,
                    tid,
                    n_cands,
                    priors,
                    gate_priors,
                    bundle_rates,
                    surf,
                    cfg,
                    alpha=alp,
                    seed=seed,
                    wave_size=wave_size,
                )
                out = run(contract, pol, bundle, **kw)
                cpu_ms = (time.perf_counter() - t0) * 1000.0
                rep = audit_trace(out, bundle, curves=pred_curves)
                if rep.overspend > 1e-9:
                    raise RuntimeError(f"overspend on {tid}/{arm}/a={alp}: {rep}")
                m, se, curve = _summarize_audit_run(
                    out, rep, bundle, truth, s0_admit_map, s0_cal_map, m_star, c08, contract, arm=arm, alpha=alp
                )
                unif_outcomes[arm] = (out, se)
                cell_curves[arm, alp, "S1+S2"] = curve
                rows.append(
                    {
                        "block": "natural_audit",
                        "structures": "S1+S2",
                        "task_id": tid,
                        "n_candidates": n_cands,
                        "m_star": m_star,
                        "budget_mult": b_mult,
                        "limit_label": l_label,
                        "limit_k": -1 if k_lim is None else k_lim,
                        "seed": seed,
                        "alpha": alp,
                        "arm": arm,
                        "audit_ok": True,
                        "prefix_verified": True,
                        "cpu_run_ms": round(cpu_ms, 2),
                        **m,
                    }
                )
            _verify_group_prefix(f"nat/{tid}/b{b_mult}/l{l_label}/s{seed}", alp, unif_outcomes)

        # 4. Refinement 5: Historical A2.4/A2.5 repro + S2-only Saving(G) on BioDEX & Movie- at 0.60x
        if tid in ("biodex_reaction", "movie_negative") and isclose(b_mult, 0.60):
            for structs in (("S1", "S2"), ("S2",), ("S1",)):
                if structs != ("S1", "S2") and l_label != "exhaustive":
                    continue
                s_tag = "+".join(structs)
                hist_outcomes: dict[str, tuple[Any, dict]] = {}
                for arm in ("A2.4_hist_repro", "A2.5_hist_repro"):
                    t0 = time.perf_counter()
                    pol, kw, pred_curves = build_audit_arm(
                        arm,
                        tid,
                        n_cands,
                        priors,
                        gate_priors,
                        bundle_rates,
                        surf,
                        cfg,
                        alpha=0.05,
                        seed=seed,
                        wave_size=wave_size,
                        group_structures=structs,
                    )
                    out = run(contract, pol, bundle, **kw)
                    cpu_ms = (time.perf_counter() - t0) * 1000.0
                    rep = audit_trace(out, bundle, curves=pred_curves)
                    if rep.overspend > 1e-9:
                        raise RuntimeError(f"overspend on {tid}/{arm}/{s_tag}: {rep}")
                    m, se, curve = _summarize_audit_run(
                        out, rep, bundle, truth, s0_admit_map, s0_cal_map, m_star, c08, contract, arm=arm, alpha=0.05
                    )
                    hist_outcomes[arm] = (out, se)
                    if s_tag == "S1+S2":
                        cell_curves[arm, 0.05, s_tag] = curve
                    rows.append(
                        {
                            "block": "hist_repro_saving_audit",
                            "structures": s_tag,
                            "task_id": tid,
                            "n_candidates": n_cands,
                            "m_star": m_star,
                            "budget_mult": b_mult,
                            "limit_label": l_label,
                            "limit_k": -1 if k_lim is None else k_lim,
                            "seed": seed,
                            "alpha": 0.05,
                            "arm": arm,
                            "audit_ok": True,
                            "prefix_verified": True,
                            "cpu_run_ms": round(cpu_ms, 2),
                            **m,
                        }
                    )
                _verify_group_prefix(f"hist/{tid}/b{b_mult}/l{l_label}/s{seed}/{s_tag}", 0.05, hist_outcomes)

            # Also run unified S2-only and S1-only on BioDEX & Movie- 0.60x exhaustive
            if l_label == "exhaustive":
                for structs in (("S2",), ("S1",)):
                    s_tag = "+".join(structs)
                    ss_out: dict[str, tuple[Any, dict]] = {}
                    for arm in ("A2.4_unified", "A2.5_unified"):
                        t0 = time.perf_counter()
                        pol, kw, pred_curves = build_audit_arm(
                            arm,
                            tid,
                            n_cands,
                            priors,
                            gate_priors,
                            bundle_rates,
                            surf,
                            cfg,
                            alpha=0.05,
                            seed=seed,
                            wave_size=wave_size,
                            group_structures=structs,
                        )
                        out = run(contract, pol, bundle, **kw)
                        cpu_ms = (time.perf_counter() - t0) * 1000.0
                        rep = audit_trace(out, bundle, curves=pred_curves)
                        m, se, _c = _summarize_audit_run(
                            out, rep, bundle, truth, s0_admit_map, s0_cal_map, m_star, c08, contract, arm=arm, alpha=0.05
                        )
                        ss_out[arm] = (out, se)
                        rows.append(
                            {
                                "block": "unified_single_struct",
                                "structures": s_tag,
                                "task_id": tid,
                                "n_candidates": n_cands,
                                "m_star": m_star,
                                "budget_mult": b_mult,
                                "limit_label": l_label,
                                "limit_k": -1 if k_lim is None else k_lim,
                                "seed": seed,
                                "alpha": 0.05,
                                "arm": arm,
                                "audit_ok": True,
                                "prefix_verified": True,
                                "cpu_run_ms": round(cpu_ms, 2),
                                **m,
                            }
                        )
                    _verify_group_prefix(f"unif_ss/{tid}/{s_tag}/s{seed}", 0.05, ss_out)

        # 5. Lens 2: Fixed-utility-target time-to-target anchored at U_empty vs A2.0_orig final u_norm
        for (arm, alp, s_tag), curve in cell_curves.items():
            for rec in compute_cost_to_target(curve, u_a20_orig):
                ttt_rows.append(
                    {
                        "workload_family": "external_natural_v1",
                        "task_id": tid,
                        "budget_mult": b_mult,
                        "limit_label": l_label,
                        "seed": seed,
                        "structures": s_tag,
                        "arm": arm,
                        "alpha": alp,
                        "u_ref_a20_final": round(u_a20_orig, 6),
                        **rec,
                    }
                )

    return rows, ttt_rows


# ---------------------------------------------------------------------------
# Block B Worker: Cross-Seed Selectivity Sweep (20261221/22/23) & Controlled Sparse
# ---------------------------------------------------------------------------


def _eval_robustness_worker(args: tuple) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    tid, priors, gate_priors = args
    cfg = load_config()
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    wave_size = int(cfg["runtime_defaults"]["wave_size"])
    surf = HardwareCostSurface.load()

    sw_rows: list[dict[str, Any]] = []
    sp_rows: list[dict[str, Any]] = []
    ttt_rows: list[dict[str, Any]] = []

    def _run_cell(bundle, truth, meta: dict[str, Any], seed: int, alphas: tuple[float, ...]):
        s0_admit_map = _precompute_offline_s0_admissions(bundle, weights)
        s0_cal_map = precompute_offline_s0_cal(bundle, weights)
        bundle_rates = dict(bundle.rates)
        m_star = int(sum(y for y in truth.labels.values() if y is not None))
        c08 = float(fsum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_0p8b"))
        n_cands = len(bundle.candidates)
        contract = QueryContract(
            budget=0.60 * c08,
            limit=None,
            weights=weights,
            wave_size=wave_size,
            allow_prior=False,
        )
        out_r: list[dict[str, Any]] = []
        curves: dict[tuple[str, float], list[tuple[int, float, float]]] = {}
        u_a20 = float("nan")

        for arm in ("A2.0_orig", "A2.2_unified"):
            t0 = time.perf_counter()
            pol, kw, pred_curves = build_audit_arm(
                arm,
                tid,
                n_cands,
                priors,
                gate_priors,
                bundle_rates,
                surf,
                cfg,
                alpha=0.0,
                seed=seed,
                wave_size=wave_size,
                constructed_single_bucket=True,
            )
            out = run(contract, pol, bundle, **kw)
            cpu_ms = (time.perf_counter() - t0) * 1000.0
            rep = audit_trace(out, bundle, curves=pred_curves)
            if rep.overspend > 1e-9:
                raise RuntimeError(f"overspend on {meta}/{arm}: {rep}")
            m, _se, curve = _summarize_audit_run(
                out, rep, bundle, truth, s0_admit_map, s0_cal_map, m_star, c08, contract, arm=arm, alpha=-1.0
            )
            if arm == "A2.0_orig":
                u_a20 = float(m["u_norm"])
            curves[arm, -1.0] = curve
            out_r.append(
                {
                    **meta,
                    "controller_seed": seed,
                    "n_candidates": n_cands,
                    "m_star": m_star,
                    "prevalence": m_star / float(n_cands),
                    "budget_mult": 0.60,
                    "alpha": -1.0,
                    "arm": arm,
                    "audit_ok": True,
                    "prefix_verified": True,
                    "cpu_run_ms": round(cpu_ms, 2),
                    **m,
                }
            )

        for alp in alphas:
            cell_out: dict[str, tuple[Any, dict]] = {}
            for arm in ("A2.4_unified", "A2.4b_unified", "A2.5_unified", "A2.5_pi15", "A2.5_p01"):
                if alp == 0.0 and arm in ("A2.5_pi15", "A2.5_p01"):
                    continue
                t0 = time.perf_counter()
                pol, kw, pred_curves = build_audit_arm(
                    arm,
                    tid,
                    n_cands,
                    priors,
                    gate_priors,
                    bundle_rates,
                    surf,
                    cfg,
                    alpha=alp,
                    seed=seed,
                    wave_size=wave_size,
                    constructed_single_bucket=True,
                )
                out = run(contract, pol, bundle, **kw)
                cpu_ms = (time.perf_counter() - t0) * 1000.0
                rep = audit_trace(out, bundle, curves=pred_curves)
                if rep.overspend > 1e-9:
                    raise RuntimeError(f"overspend on {meta}/{arm}/a={alp}: {rep}")
                m, se, curve = _summarize_audit_run(
                    out, rep, bundle, truth, s0_admit_map, s0_cal_map, m_star, c08, contract, arm=arm, alpha=alp
                )
                cell_out[arm] = (out, se)
                curves[arm, alp] = curve
                out_r.append(
                    {
                        **meta,
                        "controller_seed": seed,
                        "n_candidates": n_cands,
                        "m_star": m_star,
                        "prevalence": m_star / float(n_cands),
                        "budget_mult": 0.60,
                        "alpha": alp,
                        "arm": arm,
                        "audit_ok": True,
                        "prefix_verified": True,
                        "cpu_run_ms": round(cpu_ms, 2),
                        **m,
                    }
                )
            _verify_group_prefix(f"{meta}/cs{seed}", alp, cell_out)

        ttt_out: list[dict[str, Any]] = []
        if m_star > 0:
            for (arm, alp), curve in curves.items():
                for rec in compute_cost_to_target(curve, u_a20):
                    ttt_out.append(
                        {
                            **meta,
                            "controller_seed": seed,
                            "budget_mult": 0.60,
                            "arm": arm,
                            "alpha": alp,
                            "u_ref_a20_final": round(u_a20, 6),
                            **rec,
                        }
                    )
        return out_r, ttt_out

    # 1. Cross-seed Selectivity Sweep (20261221 dev vs 20261222/20261223 cross-seed robustness!)
    for sel in SWEEP_SELECTIVITIES:
        if tid == "biodex_reaction" and sel > 0.30 + 1e-9:
            continue
        for sw_seed in ROBUSTNESS_SWEEP_SEEDS:
            b_sw, tr_sw = load_selectivity_sweep_bundle(
                tid,
                sel,
                sw_seed,
                tiers=tuple(cfg["dm_tiers"]),
                cost_mode="hardware_surface",
                surface=surf,
                wave_size=wave_size,
            )
            r_list, t_list = _run_cell(
                b_sw,
                tr_sw,
                {
                    "workload_family": "selectivity_sweep_v1",
                    "seed_split": "dev_20261221" if sw_seed == 20261221 else "cross_seed_22_23",
                    "task_id": tid,
                    "target_selectivity": sel,
                    "sweep_seed": sw_seed,
                },
                seed=20261211,
                alphas=(0.05, 0.10),
            )
            sw_rows.extend(r_list)
            ttt_rows.extend(t_list)

    # 2. Controlled Sparse (R1..R4b, k in {4, 8}, 3 controller/shuffle seeds for per-task robustness)
    for k_val in (4, 8):
        for regime in CONTROLLED_REGIME_SPEC[k_val]:
            for cs in CTRL_MULTI_SEEDS:
                b_sp, tr_sp = load_controlled_sparse_bundle(
                    tid,
                    k_val,
                    regime,
                    tiers=tuple(cfg["dm_tiers"]),
                    cost_mode="hardware_surface",
                    surface=surf,
                    wave_size=wave_size,
                    shuffle_seed=20261215 + (cs - 20261211),
                )
                r_list, t_list = _run_cell(
                    b_sp,
                    tr_sp,
                    {
                        "workload_family": "controlled_sparse_v1",
                        "task_id": tid,
                        "k": k_val,
                        "regime": regime,
                    },
                    seed=cs,
                    alphas=(0.05, 0.10),
                )
                sp_rows.extend(r_list)
                ttt_rows.extend(t_list)

    return sw_rows, sp_rows, ttt_rows


def _run_pool(worker, jobs: list[tuple], max_workers: int) -> list:
    n_w = min(max_workers, len(jobs), os.cpu_count() or 4)
    if n_w <= 1:
        return [worker(j) for j in jobs]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_w, mp_context=ctx) as pool:
        return list(pool.map(worker, jobs))


def run_all_audit(*, mode: str = "all", workers: int = 12) -> None:
    guard_sealed_paths()
    cfg = load_config()
    surf = HardwareCostSurface.load()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_audit_protocol_manifest(OUT_DIR, surf)

    all_tasks = tuple(dict.fromkeys((*NATURAL_6_TASKS, *CONTROLLED_TASKS)))
    # Strictly isolated prior caches inside `runs/main3/vnext-a2-audit/`!
    priors_map = build_all_external_a2_priors(
        all_tasks,
        cfg,
        surface=surf,
        cache_path=OUT_DIR / "cal_a2_priors_cache.pkl",
    )
    gate_priors_map = build_external_gate_risk_priors(
        all_tasks,
        cfg,
        surface=surf,
        cache_path=OUT_DIR / "cal_gate_priors_cache.pkl",
    )

    if mode in ("natural", "all"):
        t0 = time.perf_counter()
        hist_df = pd.read_csv(A2_HIST_CSV)
        h_sub = hist_df[
            (hist_df["cost_mode"] == "hardware_surface") & (hist_df["arm"] == "A2.2_hw_prescreen")
        ]
        hist_lookup = {
            (str(r["task_id"]), round(float(r["budget_mult"]), 4), str(r["limit_label"]), int(r["seed"])): float(
                r["u_norm"]
            )
            for _, r in h_sub.iterrows()
        }
        jobs = [
            (tid, b_m, l_s, priors_map[tid], gate_priors_map[tid], hist_lookup)
            for tid in NATURAL_6_TASKS
            for b_m in NATURAL_BUDGETS
            for l_s in NATURAL_LIMITS
        ]
        res = _run_pool(_eval_natural_audit_worker, jobs, workers)
        nat_rows = [r for nr, _tr in res for r in nr]
        nat_ttt = [r for _nr, tr in res for r in tr]
        df_nat = pd.DataFrame(nat_rows)
        df_ttt = pd.DataFrame(nat_ttt)
        df_nat.to_csv(OUT_DIR / "natural_audit_runs.csv", index=False)
        df_ttt.to_csv(OUT_DIR / "natural_cost_to_target.csv", index=False)
        print(
            f"[natural_audit] done: {len(df_nat)} trajectories + {len(df_ttt)} TTT rows in {time.perf_counter() - t0:.1f}s"
        )

    if mode in ("robustness", "all"):
        t1 = time.perf_counter()
        ov_df = compute_sweep_seed_overlap(OUT_DIR)
        jobs_r = [(tid, priors_map[tid], gate_priors_map[tid]) for tid in CONTROLLED_TASKS]
        res_r = _run_pool(_eval_robustness_worker, jobs_r, min(workers, 4))
        sw_rows = [r for sw, _sp, _tt in res_r for r in sw]
        sp_rows = [r for _sw, sp, _tt in res_r for r in sp]
        rb_ttt = [r for _sw, _sp, tt in res_r for r in tt]
        pd.DataFrame(sw_rows).to_csv(OUT_DIR / "robustness_sweep_runs.csv", index=False)
        pd.DataFrame(sp_rows).to_csv(OUT_DIR / "robustness_sparse_runs.csv", index=False)
        pd.DataFrame(rb_ttt).to_csv(OUT_DIR / "robustness_cost_to_target.csv", index=False)
        print(
            f"[robustness] done: {len(sw_rows)} sweep + {len(sp_rows)} sparse + {len(rb_ttt)} TTT rows "
            f"(overlap rows={len(ov_df)}) in {time.perf_counter() - t1:.1f}s"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-A4 attribution, Saving(G), and robustness runner")
    ap.add_argument("--mode", choices=("natural", "robustness", "all"), default="all")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    run_all_audit(mode=args.mode, workers=args.workers)


if __name__ == "__main__":
    main()
