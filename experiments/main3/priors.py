"""Frozen configuration loading, explicit feature-cost injection, and cal/LOTO prior fitting.

Strictly enforces zero test-label leakage for all `cal_loto` priors:
- Tasks with an own `cal` split fit S0 signal rates, paired escalation profiles (retaining raw
  `(p_low, p_high, y_cal)` tuples for dynamic `tau_K*` updates), BandCascade thresholds, and
  conditional empty/non-empty S1/S2 group risk statistics on their own `cal` split.
- SemCEB transfer tasks without an own `cal` split pool the SemCEB `cal` tasks
  (`semceb_Q000`, `semceb_Q047`, `semceb_Q071`, `semceb_Q063`, `semceb_Q064`) for S0 priors,
  and pool all `cal`-group tasks (LOTO-excluding the evaluated task) for S1/S2 conditional rates.
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from math import fsum
from pathlib import Path
from typing import Any

import yaml

from eval import load_e16_e17_bundle
from eval.forecast import fit_forecast
from eval.metrics import utility as eval_utility
from system.catalog import Catalog
from system.contracts import QueryContract
from system.layer1.partitions import SinglePartition
from system.layer2.structures import S0_Pointwise, S1_Existence, S2_Witness
from system.layer3.baselines import BandCascade
from system.layer3.calibration import FrozenPlatt
from system.layer3.gates import ExistenceGate, SelectiveVerifyGate
from system.layer3.valuation import EscalationBin, fit_paired_escalation_profile
from system.layer3.voi import (
    COLD_START_GROUP_RISK_STATS,
    MAIN1_POOLED_GROUP_RISK_STATS,
    GroupRiskStats,
)
from system.runner import run

from .provenance import digest, fingerprint

DEV_YAML = Path("experiments/main3/development.yaml")

SEMCEB_CAL_TASKS = ("semceb_Q000", "semceb_Q047", "semceb_Q071", "semceb_Q063", "semceb_Q064")
GROUP_CAL_TASKS = (
    "biodex_reaction",
    "esci_exact",
    "fever_supports",
    "movie_negative",
    "enron_entity",
    "enron_pipeline",
    "semceb_Q047",
)
TASKS_WITH_OWN_CAL = frozenset(
    {
        "biodex_reaction",
        "esci_exact",
        "fever_supports",
        "fever_refutes",
        "movie_negative",
        "movie_positive",
        "enron_entity",
        "enron_pipeline",
        "rotowire_points20",
        "enron_nonnews",
        "semceb_Q063",
        "semceb_Q064",
    }
)


@dataclass(frozen=True)
class TaskMeta:
    task_id: str
    group: str
    n_total: int
    n_known: int
    m_star: int
    m_hat_0p8b_full: int
    m_hat_9b_full: int
    m_hat_0p8b_known: int
    m_hat_9b_known: int
    c08: float
    bge_fee: float
    available_structures: tuple[str, ...]
    k_by_ratio: dict[float, int]


@dataclass(frozen=True)
class CalLotoPriors:
    """All cal/LOTO-fitted priors for one evaluation task (zero test-label leakage)."""

    task_id: str
    s0_sources: tuple[str, ...]
    group_sources: tuple[str, ...]
    group_risk_stats: dict[tuple[str, str], GroupRiskStats]
    signal_rates_by_obj: dict[str, dict[str, tuple[float, float]]]
    escalation_profiles: dict[str, tuple[EscalationBin, ...]]
    band_cascade_by_obj: dict[str, tuple[float, float]]
    empirical_forecast: object


def load_config(path: Path = DEV_YAML) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def expand_task_groups(cfg: dict[str, Any], names: list[str] | tuple[str, ...]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    groups = cfg["task_groups"]
    for name in names:
        items = groups.get(name, [name])
        for t in items:
            if t not in seen:
                seen.add(t)
                out.append(t)
    return out


def task_group_name(cfg: dict[str, Any], task_id: str) -> str:
    for grp in (
        "external_complete",
        "external_partial_label",
        "semceb_entity_split",
        "semceb_transfer",
    ):
        if task_id in cfg["task_groups"][grp]:
            return grp
    return "unknown"


def feature_costs_for_task(cfg: dict[str, Any], task_id: str) -> dict[str, float]:
    inj = cfg["feature_access"]["explicit_feature_costs_injection"]
    costs = {str(k): float(v) for k, v in inj["free_features"].items()}
    paid_map = inj["paid_bge_m3_cos_test_slice_card_sec"]
    if task_id in paid_map:
        costs["bge_m3_cos"] = float(paid_map[task_id])
    return costs


def load_task_bundle(
    task_id: str,
    cfg: dict[str, Any],
    *,
    split: str = "test",
    tiers: tuple[str, ...] | list[str] | None = None,
    inject_feature_costs: bool = True,
):
    snap = Path(cfg["inputs"]["snapshot"])
    use_tiers = tuple(tiers) if tiers is not None else tuple(cfg["dm_tiers"])
    fc = feature_costs_for_task(cfg, task_id) if (inject_feature_costs and split == "test") else ()
    return load_e16_e17_bundle(
        task_id,
        split=split,
        tiers=use_tiers,
        snapshot=snap,
        feature_costs=fc,
    )


def compute_task_meta(task_id: str, cfg: dict[str, Any], bundle=None, truth=None) -> TaskMeta:
    if bundle is None or truth is None:
        bundle, truth = load_task_bundle(task_id, cfg, split="test")
    n_total = len(bundle.candidates)
    known = {cid: y for cid, y in truth.labels.items() if y is not None}
    n_known = len(known)
    m_star = int(sum(known.values()))
    c08 = float(fsum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_0p8b"))
    cat = Catalog(bundle.actions, rates=bundle.rates, calibration=bundle.calibration)
    obs_map = {o.key: o for o in bundle.observations}
    platt = FrozenPlatt()
    s0 = S0_Pointwise()
    q_bal = QueryContract(weights=tuple(cfg["objectives"]["U_bal"]))
    full_c: dict[str, int] = {}
    known_c: dict[str, int] = {}
    for tr in ("tdec_0p8b", "tdec_9b"):
        fc = kc = 0
        for c in bundle.candidates:
            act = cat.point.get((tr, c.candidate_id))
            if act is None:
                continue
            o = obs_map[act.key]
            if o.invalid:
                continue
            p = platt.estimate(s0.decode((o,)), act, cat)
            if q_bal.gain(p) >= -1e-15:
                fc += 1
                if c.candidate_id in known:
                    kc += 1
        full_c[tr] = fc
        known_c[tr] = kc

    ratios = [float(r) for r in cfg["quota_grid"]["supply_ratios"]]
    min_k = int(cfg["quota_grid"]["min_k"])
    k_by_ratio = {r: max(min_k, round(r * m_star)) for r in ratios}
    bge_fee = float(
        cfg["feature_access"]["explicit_feature_costs_injection"][
            "paid_bge_m3_cos_test_slice_card_sec"
        ][task_id]
    )
    structures = tuple(sorted({a.kind for a in bundle.actions}))
    return TaskMeta(
        task_id=task_id,
        group=task_group_name(cfg, task_id),
        n_total=n_total,
        n_known=n_known,
        m_star=m_star,
        m_hat_0p8b_full=full_c["tdec_0p8b"],
        m_hat_9b_full=full_c["tdec_9b"],
        m_hat_0p8b_known=known_c["tdec_0p8b"],
        m_hat_9b_known=known_c["tdec_9b"],
        c08=c08,
        bge_fee=bge_fee,
        available_structures=structures,
        k_by_ratio=k_by_ratio,
    )


def _calibrated_s0_probs(bundle) -> dict[tuple[str, str], float]:
    cat = Catalog(bundle.actions, rates=bundle.rates, calibration=bundle.calibration)
    obs_map = {o.key: o for o in bundle.observations}
    platt = FrozenPlatt()
    s0 = S0_Pointwise()
    out: dict[tuple[str, str], float] = {}
    for (tier, cid), act in cat.point.items():
        o = obs_map.get(act.key)
        if o is None or o.invalid:
            continue
        out[tier, cid] = float(platt.estimate(s0.decode((o,)), act, cat))
    return out


def _fit_group_risk_from_cal_bundles(
    cal_bundles: list[tuple[str, object, object]],
    cfg: dict[str, Any],
) -> dict[tuple[str, str], GroupRiskStats]:
    """Compute exact conditional empty/non-empty group risk stats across cal bundles."""
    s1_gate = ExistenceGate(float(cfg["group_routing"]["s1_gate_threshold"]))
    s2_lo, s2_hi = (float(x) for x in cfg["group_routing"]["s2_gate_thresholds"])
    s2_gate = SelectiveVerifyGate(s2_lo, s2_hi)
    platt = FrozenPlatt()
    s1_codec = S1_Existence()
    s2_codec = S2_Witness()

    # Equal-weighted across non-zero-denominator (task, k) slices per (kind, tier),
    # matching Main 1's valid-denominator conditional rate estimator.
    accum: dict[tuple[str, str, str], list[float]] = {}
    for _tid, bundle, truth in cal_bundles:
        cat = Catalog(bundle.actions, rates=bundle.rates, calibration=bundle.calibration)
        obs_map = {o.key: o for o in bundle.observations}
        by_slice: dict[tuple[str, str, int], list[object]] = {}
        for act in bundle.actions:
            if act.kind in ("S1", "S2") and len(act.members) > 1:
                by_slice.setdefault((act.kind, act.tier, act.k), []).append(act)

        for (kind, tier, _k), acts in by_slice.items():
            n_empty = empty_open = empty_single = 0
            n_nonempty = nonempty_close = nonempty_single = 0
            for act in acts:
                ys = [truth.labels.get(cid) for cid in act.members]
                if any(y is None for y in ys):
                    continue
                is_nonempty = any(y == 1 for y in ys)
                o = obs_map.get(act.key)
                if o is None or o.invalid or o.overflow:
                    ver_n = len(act.members)
                elif kind == "S1":
                    p_g = float(platt.estimate(s1_codec.decode((o,)), act, cat))
                    ver_n = len(s1_gate.decide(p_g, len(act.members)))
                else:
                    p0, p_m, p_ge2 = s2_codec.decode((o,))
                    ver_n = len(s2_gate.decide(p0, p_m, p_ge2))

                if is_nonempty:
                    n_nonempty += 1
                    if ver_n == 0:
                        nonempty_close += 1
                    elif kind == "S2" and ver_n == 1:
                        nonempty_single += 1
                else:
                    n_empty += 1
                    if ver_n > 0:
                        empty_open += 1
                        if kind == "S2" and ver_n == 1:
                            empty_single += 1

            if n_empty > 0:
                accum.setdefault((kind, tier, "empty_open"), []).append(empty_open / n_empty)
                if kind == "S2":
                    accum.setdefault((kind, tier, "empty_single"), []).append(
                        empty_single / n_empty
                    )
            if n_nonempty > 0:
                accum.setdefault((kind, tier, "nonempty_close"), []).append(
                    nonempty_close / n_nonempty
                )
                if kind == "S2":
                    accum.setdefault((kind, tier, "nonempty_single"), []).append(
                        nonempty_single / n_nonempty
                    )

    stats: dict[tuple[str, str], GroupRiskStats] = dict(COLD_START_GROUP_RISK_STATS)
    for kind in ("S1", "S2"):
        for tier in cfg["dm_tiers"]:
            fallback = COLD_START_GROUP_RISK_STATS[kind, tier]
            eo_list = accum.get((kind, tier, "empty_open"))
            nc_list = accum.get((kind, tier, "nonempty_close"))
            es_list = accum.get((kind, tier, "empty_single"))
            ns_list = accum.get((kind, tier, "nonempty_single"))
            eo = fsum(eo_list) / len(eo_list) if eo_list else fallback.empty_open_rate
            nc = fsum(nc_list) / len(nc_list) if nc_list else fallback.nonempty_close_rate
            if kind == "S2":
                es = fsum(es_list) / len(es_list) if es_list else fallback.empty_single_rate
                ns = fsum(ns_list) / len(ns_list) if ns_list else fallback.nonempty_single_rate
                es = min(es, eo)
                if nc + ns > 1.0:
                    ns = max(0.0, 1.0 - nc)
            else:
                es = 0.0
                ns = 0.0
            stats[kind, tier] = GroupRiskStats(
                empty_open_rate=float(eo),
                nonempty_close_rate=float(nc),
                nonempty_single_rate=float(ns),
                empty_single_rate=float(es),
            )
    return stats


def _fit_signal_rates_from_cal_bundles(
    cal_bundles: list[tuple[str, object, object]],
    weights: tuple[float, float, float],
    tiers: tuple[str, ...],
) -> dict[str, tuple[float, float]]:
    q = QueryContract(weights=weights)
    counts = {t: [0, 0, 0, 0] for t in tiers}  # [tp, pos, fp, neg]
    for _tid, bundle, truth in cal_bundles:
        probs = _calibrated_s0_probs(bundle)
        for cid, y in truth.labels.items():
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
    out: dict[str, tuple[float, float]] = {}
    for t in tiers:
        tp, pos, fp, neg = counts[t]
        tpr = (tp + 1.0) / (pos + 2.0) if pos > 0 else 0.85
        fpr = (fp + 1.0) / (neg + 2.0) if neg > 0 else 0.15
        out[t] = (float(tpr), float(fpr))
    return out


def _fit_escalation_profiles_from_cal_bundles(
    cal_bundles: list[tuple[str, object, object]],
    cfg: dict[str, Any],
) -> dict[str, tuple[EscalationBin, ...]]:
    pairs = [tuple(p) for p in cfg["escalation"]["allowed_pairs"]]
    n_bins = int(cfg["escalation"]["profile_bins"])
    recs_by_pair: dict[tuple[str, str], list[tuple[float, float, float]]] = {p: [] for p in pairs}
    for _tid, bundle, truth in cal_bundles:
        probs = _calibrated_s0_probs(bundle)
        for cid, y in truth.labels.items():
            if y is None:
                continue
            yf = float(y)
            for lo, hi in pairs:
                pl = probs.get((lo, cid))
                ph = probs.get((hi, cid))
                if pl is not None and ph is not None:
                    recs_by_pair[lo, hi].append((pl, ph, yf))
    out: dict[str, tuple[EscalationBin, ...]] = {}
    for lo, hi in pairs:
        recs = recs_by_pair[lo, hi]
        if recs:
            out[f"{lo}->{hi}"] = fit_paired_escalation_profile(
                recs, bins=n_bins, weights=tuple(cfg["objectives"]["U_bal"])
            )
        else:
            out[f"{lo}->{hi}"] = (EscalationBin(0.0, 1.0),)
    return out


def _fit_band_cascade_from_cal_bundles(
    cal_bundles: list[tuple[str, object, object]],
    weights: tuple[float, float, float],
    cfg: dict[str, Any],
) -> tuple[float, float]:
    arm_cfg = cfg["arms"]["interleaved_band_cascade"]
    cand_bands = [tuple(map(float, b)) for b in arm_cfg["candidate_bands"]]
    fallback = tuple(map(float, arm_cfg["fallback_band"]))
    lo_tier = str(arm_cfg["tier"])
    hi_tier = str(arm_cfg["upgrade"])
    enforce = bool(arm_cfg["enforce_cost_break_even"])
    if not cal_bundles:
        return fallback
    best_band = fallback
    best_score = -float("inf")
    for lo, hi in cand_bands:
        pol = BandCascade(
            tier=lo_tier,
            low=lo,
            high=hi,
            upgrade=hi_tier,
            enforce_cost_break_even=enforce,
            order_by_risk_per_cost=True,
        )
        scores: list[float] = []
        for _tid, bundle, truth in cal_bundles:
            c08 = fsum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == lo_tier)
            known = {cid: y for cid, y in truth.labels.items() if y is not None}
            m_pos = sum(known.values())
            if m_pos <= 0 or c08 <= 0:
                continue
            q = QueryContract(budget=1.5 * c08, weights=weights, wave_size=32)
            out = run(q, pol, bundle)
            ret = set(out.returned)
            tp = sum(known[c] for c in ret & known.keys())
            fp = len(ret & known.keys()) - tp
            u = eval_utility(tp, fp, m_pos, None, weights)
            scores.append(u / m_pos)
        if scores:
            mean_s = fsum(scores) / len(scores)
            if mean_s > best_score + 1e-12:
                best_score = mean_s
                best_band = (lo, hi)
    return best_band


def build_all_cal_loto_priors(
    cfg: dict[str, Any],
    tasks: list[str] | tuple[str, ...],
    *,
    cache_path: Path | None = None,
) -> dict[str, CalLotoPriors]:
    """Fit and optionally cache cal/LOTO priors for every task (zero test-label leakage)."""
    stamp = digest(fingerprint(cfg)) if cache_path is not None else None
    if cache_path is not None and cache_path.exists():
        with cache_path.open("rb") as f:
            cached = pickle.load(f)
        # A cache without a matching stamp (including the legacy bare dict) was fitted by other
        # code or another frozen YAML: refit instead of silently mixing versions.
        if (
            isinstance(cached, dict)
            and cached.get("__stamp__") == stamp
            and set(tasks) <= set(cached["priors"])
        ):
            return cached["priors"]
        print(f"[priors] cache {cache_path} is stale or incomplete; refitting", flush=True)

    cal_pool: dict[str, tuple[object, object]] = {}
    needed_cal = set(SEMCEB_CAL_TASKS) | set(GROUP_CAL_TASKS) | (set(tasks) & TASKS_WITH_OWN_CAL)
    for ct in sorted(needed_cal):
        cal_pool[ct] = load_task_bundle(ct, cfg, split="cal", inject_feature_costs=False)

    tiers = tuple(cfg["dm_tiers"])
    objectives = {k: tuple(map(float, v)) for k, v in cfg["objectives"].items()}
    priors_by_task: dict[str, CalLotoPriors] = {}

    for tid in tasks:
        if tid in TASKS_WITH_OWN_CAL:
            s0_srcs = (tid,)
        else:
            s0_srcs = tuple(t for t in SEMCEB_CAL_TASKS if t != tid)

        if tid in GROUP_CAL_TASKS:
            grp_srcs = (tid,)
        else:
            grp_srcs = tuple(t for t in GROUP_CAL_TASKS if t != tid)

        s0_bundles = [(t, *cal_pool[t]) for t in s0_srcs]
        grp_bundles = [(t, *cal_pool[t]) for t in grp_srcs]

        # Ensure every (kind, tier) has valid denominators by backing up with LOTO cal group pool
        # if own cal split misses a denominator (never touching test splits).
        grp_stats_own = _fit_group_risk_from_cal_bundles(grp_bundles, cfg)
        if tid in GROUP_CAL_TASKS:
            loto_grp_bundles = [(t, *cal_pool[t]) for t in GROUP_CAL_TASKS if t != tid]
            grp_stats_loto = _fit_group_risk_from_cal_bundles(loto_grp_bundles, cfg)
            merged_grp: dict[tuple[str, str], GroupRiskStats] = {}
            for k_gt, val in grp_stats_own.items():
                merged_grp[k_gt] = (
                    grp_stats_loto[k_gt] if val == COLD_START_GROUP_RISK_STATS[k_gt] else val
                )
            grp_stats = merged_grp
        else:
            grp_stats = grp_stats_own

        sig_by_obj = {
            obj_name: _fit_signal_rates_from_cal_bundles(s0_bundles, w, tiers)
            for obj_name, w in objectives.items()
        }
        esc_profiles = _fit_escalation_profiles_from_cal_bundles(s0_bundles, cfg)
        band_by_obj = {
            obj_name: _fit_band_cascade_from_cal_bundles(s0_bundles, w, cfg)
            for obj_name, w in objectives.items()
        }

        # Fit EmpiricalForecast strictly on cal split(s): own cal + LOTO group cal when needed
        fc_srcs = list(s0_srcs)
        if not any(any(a.kind in ("S1", "S2") for a in cal_pool[t][0].actions) for t in fc_srcs):
            for gt in grp_srcs:
                if gt not in fc_srcs:
                    fc_srcs.append(gt)
        emp_forecast = fit_forecast(
            [cal_pool[t][0] for t in fc_srcs],
            partitioner=SinglePartition(),
            samples=64,
            seed=int(cfg["seeds"]["bootstrap_seed"]),
            reference="tdec_9b",
        )

        priors_by_task[tid] = CalLotoPriors(
            task_id=tid,
            s0_sources=s0_srcs,
            group_sources=grp_srcs,
            group_risk_stats=grp_stats,
            signal_rates_by_obj=sig_by_obj,
            escalation_profiles=esc_profiles,
            band_cascade_by_obj=band_by_obj,
            empirical_forecast=emp_forecast,
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(f".{os.getpid()}.tmp.pkl")
        with tmp_path.open("wb") as f:
            pickle.dump({"__stamp__": stamp, "priors": priors_by_task}, f)
        tmp_path.replace(cache_path)
        summary_path = cache_path.with_suffix(".summary.json")
        summary_payload = {
            tid: {
                "s0_sources": list(p.s0_sources),
                "group_sources": list(p.group_sources),
                "signal_rates_U_bal": {
                    t: [round(v[0], 6), round(v[1], 6)]
                    for t, v in p.signal_rates_by_obj["U_bal"].items()
                },
                "band_cascade_U_bal": list(p.band_cascade_by_obj["U_bal"]),
                "group_risk_stats": {
                    f"{k[0]}:{k[1]}": {
                        "empty_open_rate": round(v.empty_open_rate, 6),
                        "nonempty_close_rate": round(v.nonempty_close_rate, 6),
                        "nonempty_single_rate": round(v.nonempty_single_rate, 6),
                        "empty_single_rate": round(v.empty_single_rate, 6),
                    }
                    for k, v in sorted(p.group_risk_stats.items())
                },
            }
            for tid, p in sorted(priors_by_task.items())
        }
        tmp_summary = summary_path.with_suffix(f".{os.getpid()}.tmp.json")
        tmp_summary.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        tmp_summary.replace(summary_path)

    return priors_by_task


def group_risk_stats_for_mode(
    mode: str, cal_priors: CalLotoPriors
) -> dict[tuple[str, str], GroupRiskStats]:
    if mode == "cold_start":
        return dict(COLD_START_GROUP_RISK_STATS)
    if mode == "cal_loto":
        return dict(cal_priors.group_risk_stats)
    if mode == "main1_pooled":
        return dict(MAIN1_POOLED_GROUP_RISK_STATS)
    raise ValueError(f"unknown group risk prior mode {mode!r}")
