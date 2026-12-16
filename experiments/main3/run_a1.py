"""Main 3 vNext Stage A1 verification: multi-tier S0 scheduling, probe budget cap, and UCB stop guard.

Strictly adheres to `docs/experiments/main3/vnext-optimization-plan.md` (§1.1, §3.1, §3.3, §4):
- External human-gold tasks only (zero SemCEB priors or evaluation tasks; zero sealed-holdout access).
- Evaluates paired trajectories across `static_s0_0p8b`, `static_bm25_0p8b`, `unibays_two_stage`,
  `legacy_joint_s0_only`, and `vnext_s0_only` under identical budgets and settlement ledgers.
- Supports both primary physical settlement (`hardware_surface`, A800 calibrated `(tier, L, W)`)
  and historical steady-state linear settlement (`e16_linear`) sensitivity checks.
- Every trajectory is independently verified via `system.runner.audit_trace`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from math import fsum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.loaders import EXT8_HUMAN_GOLD, load_external_natural_bundle
from eval.metrics import utility as eval_utility
from experiments.main1.run import guard_sealed_paths
from system.catalog import Catalog
from system.contracts import QueryContract
from system.hardware_cost import HardwareCostSurface
from system.layer1.partitions import SinglePartition
from system.layer2.structures import S0_Pointwise
from system.layer3.baselines import QuotaScan
from system.layer3.calibration import FrozenPlatt
from system.layer3.online import OnlinePartitionSelector
from system.layer3.policies import GlobalWaveJoint, Option, StaticS0
from system.layer3.valuation import (
    EscalationBin,
    FirstTouchVOI,
    PairedEscalationVOI,
    fit_paired_escalation_profile,
)
from system.layer3.vnext import VNextS0Policy, fit_boundary_escalation_profile
from system.layer3.voi import DensityAwareGroupCost
from system.runner import audit_trace, run

from .assembly import (
    UniBaysTwoStagePolicy,
    build_candidate_partitioners,
    default_runtime_kwargs,
    parse_partition_selection,
    sample_size_m0,
)
from .priors import feature_costs_for_task, load_config
from .provenance import git_commit

STAGE_A1_TASKS: tuple[str, ...] = (
    "biodex_reaction",
    "fever_supports",
    "fever_refutes",
    "movie_negative",
    "enron_entity",
    "enron_pipeline",
)
SMOKE_TASKS: tuple[str, ...] = (
    "biodex_reaction",
    "fever_refutes",
    "enron_entity",
)
STAGE_A1_BUDGETS: tuple[float, ...] = (0.15, 0.60, 2.00)
STAGE_A1_LIMITS: tuple[str | float, ...] = ("exhaustive", 0.25)
STAGE_A1_SEEDS: tuple[int, ...] = (20261211, 20261212)
STAGE_A1_ARMS: tuple[str, ...] = (
    "static_s0_0p8b",
    "static_bm25_0p8b",
    "unibays_two_stage",
    "legacy_joint_s0_only",
    "vnext_s0_only",
)
OUT_DIR = Path("runs/main3/vnext-a1")


@dataclass(frozen=True)
class ExternalS0Priors:
    task_id: str
    cal_source: str
    signal_rates: dict[str, tuple[float, float]]
    legacy_escalation: dict[str, tuple[EscalationBin, ...]]
    boundary_escalation: dict[str, tuple[EscalationBin, ...]]


def fit_external_s0_priors(
    task_id: str,
    cfg: dict[str, Any],
    *,
    cost_mode: str = "hardware_surface",
    surface: HardwareCostSurface | None = None,
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> ExternalS0Priors:
    """Fit S0 signal rates and escalation profiles strictly on `task_id`'s own external `cal` split."""
    if task_id.startswith("semceb_") or task_id not in EXT8_HUMAN_GOLD:
        raise ValueError(f"SemCEB or non-EXT8 task forbidden in vNext priors: {task_id!r}")
    cal_bundle, cal_truth = load_external_natural_bundle(
        task_id,
        split="cal",
        tiers=tuple(cfg["dm_tiers"]),
        cost_mode=cost_mode,
        surface=surface,
        feature_costs=(),
        include_groups=False,
    )
    cat = Catalog(
        cal_bundle.actions,
        rates=cal_bundle.rates,
        calibration=cal_bundle.calibration,
    )
    obs_map = {o.key: o for o in cal_bundle.observations}
    platt = FrozenPlatt()
    s0_codec = S0_Pointwise()
    probs: dict[tuple[str, str], float] = {}
    for (tier, cid), act in cat.point.items():
        o = obs_map.get(act.key)
        if o is not None and not o.invalid:
            probs[tier, cid] = float(platt.estimate(s0_codec.decode((o,)), act, cat))

    q = QueryContract(weights=weights)
    tiers = tuple(cfg["dm_tiers"])
    counts = {t: [0, 0, 0, 0] for t in tiers}
    for cid, y in cal_truth.labels.items():
        if y is None:
            continue
        for t in tiers:
            p = probs.get((t, cid))
            if p is None:
                continue
            pred = q.gain(p) >= -1e-15
            if y == 1:
                counts[t][1] += 1
                counts[t][0] += int(pred)
            else:
                counts[t][3] += 1
                counts[t][2] += int(pred)
    sig_rates = {
        t: (
            float((counts[t][0] + 1.0) / (counts[t][1] + 2.0)) if counts[t][1] > 0 else 0.85,
            float((counts[t][2] + 1.0) / (counts[t][3] + 2.0)) if counts[t][3] > 0 else 0.15,
        )
        for t in tiers
    }

    pairs = [tuple(p) for p in cfg["escalation"]["allowed_pairs"]]
    n_bins_legacy = int(cfg["escalation"]["profile_bins"])
    legacy_esc: dict[str, tuple[EscalationBin, ...]] = {}
    boundary_esc: dict[str, tuple[EscalationBin, ...]] = {}
    for lo, hi in pairs:
        recs = [
            (probs[lo, cid], probs[hi, cid], float(y))
            for cid, y in cal_truth.labels.items()
            if y is not None and (lo, cid) in probs and (hi, cid) in probs
        ]
        k_pair = f"{lo}->{hi}"
        if recs:
            legacy_esc[k_pair] = fit_paired_escalation_profile(
                recs, bins=n_bins_legacy, weights=weights
            )
            boundary_esc[k_pair] = fit_boundary_escalation_profile(recs, weights=weights)
        else:
            empty_bin = (EscalationBin(0.0, 1.0),)
            legacy_esc[k_pair] = empty_bin
            boundary_esc[k_pair] = empty_bin

    return ExternalS0Priors(
        task_id=task_id,
        cal_source=task_id,
        signal_rates=sig_rates,
        legacy_escalation=legacy_esc,
        boundary_escalation=boundary_esc,
    )


def build_a1_arm(
    arm_name: str,
    task_id: str,
    n_candidates: int,
    priors: ExternalS0Priors,
    cfg: dict[str, Any],
    *,
    limit: int | None,
    seed: int,
) -> tuple[object, dict[str, Any]]:
    tiers = tuple(cfg["dm_tiers"])
    fa = cfg["feature_access"]
    ft_cfg = cfg["first_touch"]
    part_specs = build_candidate_partitioners(cfg)
    m0 = sample_size_m0(n_candidates, cfg)
    max_w = int(cfg["escalation"]["max_actions_per_wave"])
    kw = default_runtime_kwargs(cfg, task_id, include_s4_admission=False)
    kw["partitioner"] = SinglePartition()

    if arm_name == "static_s0_0p8b":
        return StaticS0("tdec_0p8b"), kw

    if arm_name == "static_bm25_0p8b":
        pol = QuotaScan(
            tier="tdec_0p8b",
            order="proxy",
            feature="bm25",
            stopping="heuristic" if limit is not None else "full",
            threshold=0.0,
            seed=seed,
        )
        return pol, kw

    if arm_name == "unibays_two_stage":
        tgts = tuple(cfg["arms"]["unibays_two_stage"]["stage2"]["target_tiers"])
        return UniBaysTwoStagePolicy("tdec_0p8b", tgts, max_actions_per_wave=max_w), kw

    if arm_name == "legacy_joint_s0_only":
        cost_pred = DensityAwareGroupCost(
            default_prevalence=float(ft_cfg["default_prior"]),
            prior_items=float(ft_cfg["prior_items"]),
            prior_groups=float(cfg["group_routing"]["prior_groups"]),
        )
        ft_valuer = FirstTouchVOI(
            signal_rates=priors.signal_rates,
            cost_predictor=cost_pred,
            default_prior=float(ft_cfg["default_prior"]),
            prior_items=float(ft_cfg["prior_items"]),
        )
        esc_valuer = PairedEscalationVOI(
            profiles=priors.legacy_escalation,
            fallback_valuer=ft_valuer,
        )
        gwj = GlobalWaveJoint(
            options=tuple(Option(t, "S0") for t in tiers),
            valuer=esc_valuer,
            predictor=cost_pred,
            upgrade_order=tuple(cfg["escalation"]["ordered_tiers"]),
            enforce_upgrade_break_even=True,
            max_actions_per_wave=max_w,
        )
        sel = OnlinePartitionSelector(
            inner=gwj,
            probe_tier=str(fa["probe_tier"]),
            sample_size=m0,
            candidates=part_specs,
            selection_objective="budgeted_utility",
            feature_access="sample_then_full",
            max_sample_feature_fraction=float(
                fa["modes"]["sample_then_full"]["max_sample_feature_fraction"]
            ),
            min_net_gain=float(fa["min_net_gain_cs"]),
            allow_group_pruning=False,
            seed=seed,
        )
        return sel, kw

    if arm_name == "vnext_s0_only":
        esc_valuer = PairedEscalationVOI(
            profiles=priors.boundary_escalation,
            fallback_valuer=None,
        )
        inner = VNextS0Policy(
            tiers=tiers,
            signal_rates=priors.signal_rates,
            escalation_valuer=esc_valuer,
            default_prevalence=float(ft_cfg["default_prior"]),
            prior_strength=float(ft_cfg["prior_items"]),
            frontier_window=max_w,
            ucb_z=1.645,
            ucb_high_tier_quota=max_w,
            enforce_upgrade_break_even=True,
            max_actions_per_wave=max_w,
        )
        sel = OnlinePartitionSelector(
            inner=inner,
            probe_tier=str(fa["probe_tier"]),
            sample_size=m0,
            candidates=part_specs,
            selection_objective="budgeted_utility",
            feature_access="sample_then_full",
            max_sample_feature_fraction=float(
                fa["modes"]["sample_then_full"]["max_sample_feature_fraction"]
            ),
            min_net_gain=float(fa["min_net_gain_cs"]),
            allow_group_pruning=False,
            seed=seed,
            max_probe_budget_fraction=0.04,
            min_budget_probe=16,
            max_paid_feature_budget_share=0.30,
            order_within_buckets=True,
        )
        return sel, kw

    raise ValueError(f"unknown A1 arm {arm_name!r}")


def _summarize_outcome(
    outcome,
    truth,
    m_star: int,
    c08: float,
    contract: QueryContract,
) -> dict[str, Any]:
    known = {cid: y for cid, y in truth.labels.items() if y is not None}
    ret = [cid for cid in outcome.returned if cid in known]
    tp = sum(1 for cid in ret if known[cid] == 1)
    fp = len(ret) - tp
    m_target = m_star if contract.limit is None else min(int(contract.limit), m_star)
    u_val = float(eval_utility(tp, fp, m_star, contract.limit, contract.weights))
    u_norm = u_val / max(m_target, 1)

    tier_calls = {"tdec_0p8b": 0, "tdec_2b": 0, "tdec_4b": 0, "tdec_9b": 0}
    ucb_waves = 0
    upgrade_waves = 0
    for w in outcome.traces:
        if "ucb_explore/" in w.reason:
            ucb_waves += 1
        if "upgrade/" in w.reason:
            upgrade_waves += 1
        for a in w.dispatched:
            if a.tier in tier_calls:
                tier_calls[a.tier] += 1

    sel = parse_partition_selection(outcome)
    return {
        "utility": u_val,
        "u_norm": u_norm,
        "tp": tp,
        "fp": fp,
        "returned_count": len(ret),
        "precision": (tp / len(ret)) if ret else 0.0,
        "recall_vs_target": (tp / m_target) if m_target > 0 else 0.0,
        "cost_sec": float(outcome.cost),
        "budget_sec": float(contract.budget),
        "budget_utilization": float(outcome.cost / contract.budget) if contract.budget > 0 else 0.0,
        "c08_sec": c08,
        "stop_reason": outcome.stop_reason,
        "early_stop_no_gain": int(outcome.stop_reason == "no positive gain"),
        "waves": len(outcome.traces),
        "ucb_explore_waves": ucb_waves,
        "upgrade_lead_waves": upgrade_waves,
        "probe_count": int(sel["observed_count"]) if sel else 0,
        "chosen_partition": str(sel["chosen_name"]) if sel else "none",
        "feature_fee_sec": float(sel["feature_fee"]) if sel else 0.0,
        "sample_feature_fee_sec": float(sel["sample_feature_fee"]) if sel else 0.0,
        "calls_0p8b": tier_calls["tdec_0p8b"],
        "calls_2b": tier_calls["tdec_2b"],
        "calls_4b": tier_calls["tdec_4b"],
        "calls_9b": tier_calls["tdec_9b"],
    }


def run_a1_suite(
    *,
    tasks: tuple[str, ...],
    budgets: tuple[float, ...],
    limits: tuple[str | float, ...],
    seeds: tuple[int, ...],
    arms: tuple[str, ...] = STAGE_A1_ARMS,
    cost_mode: str = "hardware_surface",
) -> pd.DataFrame:
    guard_sealed_paths()
    cfg = load_config()
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    wave_size = int(cfg["runtime_defaults"]["wave_size"])
    min_k = int(cfg["quota_grid"]["min_k"])
    surface = HardwareCostSurface.load() if cost_mode == "hardware_surface" else None

    rows: list[dict[str, Any]] = []
    for tid in tasks:
        fc = feature_costs_for_task(cfg, tid)
        bundle, truth = load_external_natural_bundle(
            tid,
            split="test",
            tiers=tuple(cfg["dm_tiers"]),
            cost_mode=cost_mode,
            surface=surface,
            wave_size=wave_size,
            feature_costs=fc,
            include_groups=False,
        )
        priors = fit_external_s0_priors(
            tid, cfg, cost_mode=cost_mode, surface=surface, weights=weights
        )
        m_star = int(sum(y for y in truth.labels.values() if y is not None))
        c08 = float(
            fsum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
        )
        n_cands = len(bundle.candidates)

        for b_mult in budgets:
            budget = b_mult * c08
            for l_spec in limits:
                if l_spec == "exhaustive":
                    l_label = "exhaustive"
                    k_lim = None
                else:
                    ratio = float(l_spec)
                    l_label = f"{ratio:.2f}"
                    k_lim = max(min_k, round(ratio * m_star))

                contract = QueryContract(
                    budget=budget,
                    limit=k_lim,
                    weights=weights,
                    wave_size=wave_size,
                    allow_prior=False,
                )
                for seed in seeds:
                    for arm in arms:
                        t0 = time.perf_counter()
                        pol, kw = build_a1_arm(
                            arm, tid, n_cands, priors, cfg, limit=k_lim, seed=seed
                        )
                        out = run(contract, pol, bundle, **kw)
                        audit_rep = audit_trace(out, bundle)
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        if audit_rep.overspend > 1e-9:
                            raise RuntimeError(f"offline replay overspend on {tid}/{arm}: {audit_rep}")
                        metrics = _summarize_outcome(out, truth, m_star, c08, contract)
                        rows.append(
                            {
                                "cost_mode": cost_mode,
                                "task_id": tid,
                                "n_candidates": n_cands,
                                "m_star": m_star,
                                "budget_mult": b_mult,
                                "limit_label": l_label,
                                "limit_k": -1 if k_lim is None else k_lim,
                                "seed": seed,
                                "arm": arm,
                                "audit_ok": True,
                                "run_ms": round(elapsed_ms, 2),
                                **metrics,
                            }
                        )
    return pd.DataFrame(rows)


def _aggregate_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    """Task-equal-weighted paired comparison of `vnext_s0_only` against all baseline arms."""
    key_cols = ["cost_mode", "task_id", "budget_mult", "limit_label", "seed"]
    piv = df.pivot(index=key_cols, columns="arm", values="u_norm")
    rows: list[dict[str, Any]] = []
    for (cm, l_lbl, bm), sub in piv.groupby(level=["cost_mode", "limit_label", "budget_mult"]):
        # Equal weight across tasks (average over seeds within each task first)
        by_task = sub.groupby(level="task_id").mean()
        vnext_mean = float(by_task["vnext_s0_only"].mean())
        rec: dict[str, Any] = {
            "cost_mode": cm,
            "limit_label": l_lbl,
            "budget_mult": bm,
            "n_tasks": len(by_task),
            "vnext_s0_only": round(vnext_mean, 4),
        }
        for ref in STAGE_A1_ARMS:
            if ref == "vnext_s0_only" or ref not in by_task.columns:
                continue
            ref_mean = float(by_task[ref].mean())
            diff = by_task["vnext_s0_only"] - by_task[ref]
            rec[ref] = round(ref_mean, 4)
            rec[f"delta_vs_{ref}"] = round(float(diff.mean()), 4)
            rec[f"wins_vs_{ref}"] = f"{int((diff > 1e-6).sum())}/{len(diff)}"
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "stage_a1"), default="stage_a1")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.mode == "smoke":
        df = run_a1_suite(
            tasks=SMOKE_TASKS,
            budgets=(0.15, 2.00),
            limits=("exhaustive", 0.25),
            seeds=(20261211,),
            cost_mode="hardware_surface",
        )
        summary = _aggregate_contrasts(df)
        print("=== STEP 0 SMOKE CONTRASTS (hardware_surface) ===")
        print(summary.to_string(index=False))
        print("\n=== STEP 0 BIODEX & FEVER_REFUTES DIAGNOSTICS ===")
        cols = [
            "task_id",
            "budget_mult",
            "limit_label",
            "arm",
            "u_norm",
            "tp",
            "fp",
            "budget_utilization",
            "stop_reason",
            "probe_count",
            "chosen_partition",
            "calls_0p8b",
            "calls_2b",
            "calls_4b",
            "calls_9b",
        ]
        print(
            df[df["arm"].isin(["static_bm25_0p8b", "unibays_two_stage", "legacy_joint_s0_only", "vnext_s0_only"])][
                cols
            ].to_string(index=False)
        )
        print(f"\n[smoke] {len(df)} runs passed audit_trace in {time.perf_counter() - t0:.2f}s")
        return

    # Full Stage A1 across both primary physical ledger and steady-state linear ledger
    frames = []
    for cm in ("hardware_surface", "e16_linear"):
        frames.append(
            run_a1_suite(
                tasks=STAGE_A1_TASKS,
                budgets=STAGE_A1_BUDGETS,
                limits=STAGE_A1_LIMITS,
                seeds=STAGE_A1_SEEDS,
                cost_mode=cm,
            )
        )
    df_all = pd.concat(frames, ignore_index=True)
    contrasts = _aggregate_contrasts(df_all)
    by_task = (
        df_all.groupby(["cost_mode", "task_id", "budget_mult", "limit_label", "arm"], as_index=False)[
            [
                "u_norm",
                "tp",
                "fp",
                "budget_utilization",
                "early_stop_no_gain",
                "probe_count",
                "feature_fee_sec",
                "calls_0p8b",
                "calls_2b",
                "calls_4b",
                "calls_9b",
            ]
        ]
        .mean()
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_csv = out_dir / "stage_a1_runs.csv"
    contrasts_csv = out_dir / "stage_a1_contrasts.csv"
    tasks_csv = out_dir / "stage_a1_by_task.csv"
    df_all.to_csv(runs_csv, index=False)
    contrasts.to_csv(contrasts_csv, index=False)
    by_task.to_csv(tasks_csv, index=False)

    manifest = {
        "stage": "A1",
        "git_commit": git_commit(),
        "tasks": list(STAGE_A1_TASKS),
        "budgets": list(STAGE_A1_BUDGETS),
        "limits": [str(x) for x in STAGE_A1_LIMITS],
        "seeds": list(STAGE_A1_SEEDS),
        "arms": list(STAGE_A1_ARMS),
        "total_trajectories": len(df_all),
        "all_audit_ok": bool(df_all["audit_ok"].all()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "artifacts": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (runs_csv, contrasts_csv, tasks_csv)
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"=== STAGE A1 SUMMARY ({len(df_all)} runs in {manifest['elapsed_sec']}s) ===")
    print(contrasts.to_string(index=False))


if __name__ == "__main__":
    main()
