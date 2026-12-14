"""Main 3 CPU replay runner covering frozen sub-experiments 3.1, 3.2a, 3.2b, 3.3, 3.4a, and 3.4b.

Strictly adheres to `experiments/main3/development.yaml` and `docs/experiments/main3/protocol.md`.
- Every trajectory is verified with `system.runner.audit_trace`.
- Zero access to sealed confirmation sets (`sealed_fresh_holdout`, `frozen_splits.json`, `old_V`).
- Failed/truncated/not_started runs are retained in the denominator with their realized output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import isnan
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from eval.metrics import frozen_proxy, paired_difference
from eval.report import certificate_check, soft_proxy_delta
from system.catalog import Catalog
from system.contracts import Decision, QueryContract
from system.layer1.partitions import (
    QuantilePartition,
    ResidualFrozenGroups,
    SinglePartition,
    ZeroBucketPartition,
)
from system.layer1.views import ScoreVecView
from system.layer2.structures import (
    S0_Pointwise,
    S1_Existence,
    S2_Witness,
    S4_Score1D,
    UtilityBoundaryConvolution,
)
from system.layer3.admission import MarginalAdmission
from system.layer3.calibration import FrozenPlatt
from system.layer3.certification import AuditSpec
from system.layer3.gates import ExistenceGate, SelectiveVerifyGate
from system.layer3.online import CrossPartitionPolicy, PartitionSelectionRecord
from system.layer3.policies import Option, StaticS0, _build_bucket_candidates
from system.layer3.valuation import FirstTouchVOI, PairedEscalationVOI
from system.layer3.voi import ActionFeasibility, DensityAwareGroupCost
from system.runner import audit_frozen, audit_trace, registry, run

from .assembly import (
    GlobalRiskValuer,
    PerfectVOIKValuer,
    build_arm_31,
    build_arm_32b,
    build_arm_33,
    build_arm_34a,
    compute_group_coverage_funnel,
    extract_run_row,
    parse_calibration_records,
    parse_partition_selection,
)
from .priors import (
    CalLotoPriors,
    TaskMeta,
    build_all_cal_loto_priors,
    compute_task_meta,
    expand_task_groups,
    group_risk_stats_for_mode,
    load_config,
    load_task_bundle,
)
from .provenance import digest, fingerprint, git_commit
from .validation import validate_shard

OUT_DIR = Path("runs/main3")
SHARDS_DIR = OUT_DIR / "shards"


_REUSABLE = {"3_2a", "3_2b", "3_3_runs", "3_3_funnel", "3_4a"}
_STAMP_OVERRIDES: dict[str, str] = {}
_INPUTS: dict[str, str] = {}


def _code_and_config_stamp(part: str) -> str:
    if not _INPUTS:
        _INPUTS.update(fingerprint(load_config(), "assembly", "run_cpu", "validation"))
    family = "3_3" if part in ("3_3_runs", "3_3_funnel") else part
    return digest([family, _INPUTS])[:12]


def _shard_path(part: str, shard_key: str) -> Path:
    """All writes are scoped to the current source and frozen inputs."""
    return SHARDS_DIR / f"{part}__{_code_and_config_stamp(part)}" / f"{shard_key}.parquet"


def _read_path(part: str, shard_key: str) -> Path:
    current = _shard_path(part, shard_key)
    if part not in _REUSABLE or current.exists() or part not in _STAMP_OVERRIDES:
        return current
    return SHARDS_DIR / f"{part}__{_STAMP_OVERRIDES[part]}" / current.name


def _configure_reuse(items: list[str]) -> None:
    overrides = {}
    for item in items:
        part, _, stamp = item.partition("=")
        if part not in _REUSABLE or part in overrides or not re.fullmatch("[0-9a-f]{12}", stamp):
            raise ValueError(f"Invalid --reuse-shards {item!r}. 3_4b requires current shards")
        if not (SHARDS_DIR / f"{part}__{stamp}").is_dir():
            raise ValueError(f"No shard directory for {item!r}")
        overrides[part] = stamp
    if overrides.get("3_3_runs") != overrides.get("3_3_funnel"):
        raise ValueError("Reuse 3_3_runs and 3_3_funnel together with the same stamp")
    _STAMP_OVERRIDES.clear()
    _STAMP_OVERRIDES.update(overrides)


def _save_shard(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.parquet")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.replace(path)


def _load_shard(path: Path, job: tuple) -> list[dict[str, Any]]:
    df = pd.read_parquet(path)
    validate_shard(df, path.parent.name.split("__")[0], job)
    return df.to_dict("records")


# Worker-local bundle/meta cache so each worker process loads a task JSONL at most once.
_WORKER_CACHE: dict[str, tuple[Any, Any, TaskMeta]] = {}


def _get_worker_task(task_id: str, cfg: dict[str, Any]) -> tuple[Any, Any, TaskMeta]:
    if task_id not in _WORKER_CACHE:
        bundle, truth = load_task_bundle(task_id, cfg, split="test", inject_feature_costs=True)
        meta = compute_task_meta(task_id, cfg, bundle=bundle, truth=truth)
        _WORKER_CACHE[task_id] = (bundle, truth, meta)
    return _WORKER_CACHE[task_id]


def _resolve_limit(spec: Any, meta: TaskMeta) -> tuple[str, int | None]:
    if spec is None or spec == "exhaustive":
        return "exhaustive", None
    ratio = float(spec)
    return f"{ratio:.2f}", meta.k_by_ratio[ratio]


# ---------------------------------------------------------------------------
# Sub-experiment 3.1: Online Partition Selection & 3-State Feature Materialization
# ---------------------------------------------------------------------------


def _run_31_task_chunk(args: tuple) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    task_id, seeds_chunk, cfg = args
    bundle, truth, meta = _get_worker_task(task_id, cfg)
    sub = cfg["subexperiments"]["part3_1_online_partition"]
    budgets = [float(b) for b in cfg["budget_multipliers"][sub["budgets"]]]
    ratios = [float(r) for r in cfg["quota_grid"]["supply_ratios"]]
    limit_specs: list[Any] = ["exhaustive", *ratios]
    arms = list(sub["arms"])
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    wave_size = int(cfg["runtime_defaults"]["wave_size"])
    fa = cfg["feature_access"]

    rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []

    static_parts = [
        ("single", SinglePartition()),
        ("bm25_z4", ZeroBucketPartition("bm25", 4)),
        ("keyword_z4", ZeroBucketPartition("keyword_overlap", 4)),
        ("bge_q4", QuantilePartition("bge_m3_cos", 4)),
    ]

    for b_mult in budgets:
        budget = b_mult * meta.c08
        for l_spec in limit_specs:
            l_label, k_lim = _resolve_limit(l_spec, meta)
            contract = QueryContract(
                budget=budget,
                limit=k_lim,
                weights=weights,
                wave_size=wave_size,
                allow_prior=bool(cfg["runtime_defaults"]["allow_prior"]),
            )
            for seed in seeds_chunk:
                for arm in arms:
                    pol, kw = build_arm_31(arm, meta, cfg, limit=k_lim, seed=seed, bundle=bundle)
                    out = run(contract, pol, bundle, **kw)
                    audit_trace(out, bundle)
                    row = extract_run_row(out, truth, meta, contract, audit_ok=True)
                    row.update(
                        subexperiment="3.1",
                        task_id=task_id,
                        task_group=meta.group,
                        budget_mult=b_mult,
                        limit_ratio=l_label,
                        limit_k=-1 if k_lim is None else int(k_lim),
                        objective="U_bal",
                        arm=arm,
                        seed=seed,
                    )
                    rows.append(row)

                # Post-hoc label-oracle upper bound over all 4 legal static partitioners
                best_row = None
                best_part = ""
                for p_name, p_obj in static_parts:
                    pol_o = CrossPartitionPolicy(
                        tier="tdec_0p8b",
                        mode=str(fa["propagation_mode"]),
                        ucb_weight=float(fa["ucb_weight"]),
                        stop_when_quota_met=True,
                        seed=seed,
                    )
                    out_o = run(contract, pol_o, bundle, partitioner=p_obj)
                    audit_trace(out_o, bundle)
                    r_o = extract_run_row(out_o, truth, meta, contract, audit_ok=True)
                    if best_row is None or r_o["utility"] > best_row["utility"] + 1e-12:
                        best_row = r_o
                        best_part = p_name
                assert best_row is not None
                best_row.update(
                    subexperiment="3.1_oracle",
                    task_id=task_id,
                    task_group=meta.group,
                    budget_mult=b_mult,
                    limit_ratio=l_label,
                    limit_k=-1 if k_lim is None else int(k_lim),
                    objective="U_bal",
                    arm="posthoc_label_partition_oracle",
                    oracle_best_partition=best_part,
                    seed=seed,
                )
                oracle_rows.append(best_row)

    return rows, oracle_rows


def run_part_3_1(cfg: dict[str, Any], *, workers: int, task_filter: set[str] | None = None) -> None:
    sub = cfg["subexperiments"]["part3_1_online_partition"]
    tasks = expand_task_groups(cfg, sub["primary_tasks"] + sub["supplementary_tasks"])
    if task_filter is not None:
        tasks = [t for t in tasks if t in task_filter]
    seeds = [int(s) for s in cfg["seeds"]["execution_seeds"]]

    size_order = {"esci_exact": 0, "biodex_reaction": 1, "fever_supports": 2, "fever_refutes": 3}
    tasks_sorted = sorted(tasks, key=lambda t: (size_order.get(t, 10), t))
    jobs = [(t, [s], cfg) for t in tasks_sorted for s in seeds]
    all_rows: list[dict[str, Any]] = []
    all_oracle: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    done_n = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_31_task_chunk, j) for j in jobs]
        for fut in as_completed(futs):
            r_list, o_list = fut.result()
            all_rows.extend(r_list)
            all_oracle.extend(o_list)
            done_n += 1
            if done_n % 15 == 0 or done_n == len(jobs):
                print(
                    f"[3.1] {done_n}/{len(jobs)} chunks ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    df = pd.DataFrame(all_rows).sort_values(["task_id", "budget_mult", "limit_k", "arm", "seed"])
    df_o = pd.DataFrame(all_oracle).sort_values(["task_id", "budget_mult", "limit_k", "seed"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "part3_1_online_partition.csv", index=False)
    df_o.to_csv(OUT_DIR / "part3_1_posthoc_oracle.csv", index=False)
    print(
        f"[3.1] done in {time.perf_counter() - t0:.1f}s: {len(df)} runs + {len(df_o)} oracle rows",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Sub-experiment 3.2a: Same-History Action Valuation Verification
# ---------------------------------------------------------------------------


def _reconstruct_state_at_wave(
    outcome,
    wave_idx: int,
    bundle,
    cfg: dict[str, Any],
    *,
    include_s4_admission: bool,
):
    """Deterministically reconstruct exact (state, catalog) right after `outcome.traces[wave_idx]`."""
    from system.layer3.state import ControllerState

    gr = cfg["group_routing"]
    s2_lo, s2_hi = (float(x) for x in gr["s2_gate_thresholds"])
    s1_gate = ExistenceGate(float(gr["s1_gate_threshold"]))
    s2_gate = SelectiveVerifyGate(s2_lo, s2_hi)
    r_tp, l_fp, l_fn = outcome.contract.weights
    denom = float(r_tp + l_fp + l_fn)
    tau = (float(l_fp) / denom) if denom > 0 else 0.5
    combiner = UtilityBoundaryConvolution(width=float(gr["s4_combiner"]["width"]), threshold=tau)

    admissions = {}
    if include_s4_admission:
        tid = dict(bundle.provenance).get("task", "")
        adm = gr.get("task_admissions", {}).get(tid)
        if adm:
            admissions = dict(adm)

    cat = Catalog(
        bundle.actions,
        rates=bundle.rates,
        calibration=bundle.calibration,
        admissions=admissions,
        bucket_specs=bundle.bucket_specs,
        feature_costs=bundle.feature_costs,
    )
    items = {c.candidate_id: c for c in bundle.candidates}

    # Reconstruct active partition from PartitionSelectionRecord if probe completed by wave_idx
    sel = parse_partition_selection(outcome)
    part_specs = {
        str(nm): registry.build(sp)
        for nm, sp, _rf in cfg["feature_access"]["candidate_partitioners"]
    }
    selected_part = SinglePartition()
    probe_done_by_wave = False
    if sel is not None and sel.get("chosen_name") in part_specs:
        # Check if partition probe waves completed on or before wave_idx
        probe_waves = [
            w.wave for w in outcome.traces if str(w.reason).startswith("partition probe")
        ]
        last_probe_w = max(probe_waves, default=-1)
        if last_probe_w <= wave_idx:
            probe_done_by_wave = True
            selected_part = part_specs[sel["chosen_name"]]
    parts = selected_part.partition(
        bundle.candidates, {c.candidate_id: dict(c.features) for c in bundle.candidates}, cat
    )
    assembler = ResidualFrozenGroups(min_fresh=int(gr["min_fresh"]))
    score_view = ScoreVecView()
    feas = ActionFeasibility(reservation_mode=str(cfg["runtime_defaults"]["reservation_mode"]))
    state = ControllerState(
        items,
        parts,
        outcome.contract.budget,
        assembler,
        score_view,
        FrozenPlatt(),
        s1_gate,
        s2_gate,
        feas,
    )

    for w in outcome.traces[: wave_idx + 1]:
        state.wave = w.wave + 1
        for a, o in zip(w.dispatched, w.observations, strict=True):
            cat.record(o)
            state.requested.add(a.key)
            if a.kind in ("S1", "S2"):
                follow = tuple(
                    cat.point[a.tier, d.candidate_id].key
                    for d in w.updates
                    if d.source == f"{a.kind}:pending"
                    and a.key in d.dependencies
                    and (a.tier, d.candidate_id) in cat.point
                )
                state.fallbacks[a.key] = follow
        for d in w.updates:
            state.update(d)
        state.returned = w.returned
        state.available = max(
            0.0, outcome.contract.budget - w.settled.settled - w.settled.committed
        )
        state.pending = {k: cat.actions[k] for k in w.pending}
    if sel is not None and probe_done_by_wave:
        state.memory["partition_posteriors"] = {
            str(b_name): float(rate) for b_name, _cnt, rate in sel.get("bucket_posteriors", ())
        }
        state.memory["partition_selection"] = PartitionSelectionRecord(
            probe_tier=str(sel.get("probe_tier", "")),
            sample_ids=tuple(str(x) for x in sel.get("sample_ids", ())),
            observed_count=int(sel.get("observed_count", 0)),
            global_posterior_rate=float(sel.get("global_posterior_rate", 0.25)),
            chosen_name=str(sel.get("chosen_name", "single")),
            feature_fee=float(sel.get("feature_fee", 0.0)),
            expected_baseline_cost=float(sel.get("expected_baseline_cost", 0.0)),
            expected_chosen_exec_cost=float(sel.get("expected_chosen_exec_cost", 0.0)),
            expected_net_saving=float(sel.get("expected_net_saving", 0.0)),
            candidates_evaluated=tuple(
                (str(r[0]), float(r[1]), float(r[2]), float(r[3]))
                for r in sel.get("candidates_evaluated", ())
            ),
            bucket_posteriors=tuple(
                (str(r[0]), int(r[1]), float(r[2])) for r in sel.get("bucket_posteriors", ())
            ),
            selection_objective=str(sel.get("selection_objective", "budgeted_utility")),
            feature_access=str(sel.get("feature_access", "sample_then_full")),
            sample_feature_fee=float(sel.get("sample_feature_fee", 0.0)),
            expected_baseline_utility=float(sel.get("expected_baseline_utility", 0.0)),
            expected_chosen_utility=float(sel.get("expected_chosen_utility", 0.0)),
        )
    return state, cat, s1_gate, s2_gate, combiner


def _build_s0_diff_context(state, contract: QueryContract) -> dict[str, Any]:
    """Precompute O(1) Top-K boundary context for exact single-item counterfactual diffs."""
    r_before = state.returned
    r_set = frozenset(r_before)
    k_lim = contract.limit
    kth_cid = None
    kth_key = None
    runner_up_cid = None
    if k_lim is not None and len(r_before) == k_lim and k_lim > 0:
        kth_cid = r_before[-1]
        kth_p = float(state.decisions[kth_cid].probability)
        kth_key = (-kth_p, kth_cid)
        best_ru = None
        for cid, d in state.decisions.items():
            if (
                cid not in r_set
                and d.eligible
                and d.probability is not None
                and (contract.allow_prior or d.source != "prior")
                and contract.gain(d.probability) >= -1e-15
            ):
                cand_key = (-float(d.probability), cid)
                if best_ru is None or cand_key < best_ru:
                    best_ru = cand_key
                    runner_up_cid = cid
    return {
        "r_set": r_set,
        "k_lim": k_lim,
        "full_k": k_lim is not None and len(r_before) >= k_lim,
        "kth_cid": kth_cid,
        "kth_key": kth_key,
        "runner_up_cid": runner_up_cid,
    }


def _replay_action_outcome(
    action,
    state,
    cat: Catalog,
    obs_map: dict[str, Any],
    truth,
    contract: QueryContract,
    s1_gate: ExistenceGate,
    s2_gate: SelectiveVerifyGate,
    combiner: UtilityBoundaryConvolution,
    s0_ctx: dict[str, Any] | None = None,
) -> tuple[float, float, float, float]:
    """Compute exact (delta_u_imm, c_imm, delta_u_unit, c_unit) from frozen history state."""
    platt = FrozenPlatt()
    s0_codec = S0_Pointwise()
    s1_codec = S1_Existence()
    s2_codec = S2_Witness()
    s4_codec = S4_Score1D(combiner)
    admission = MarginalAdmission()

    r_before = state.returned
    c_imm = float(cat.estimate(action))
    obs = obs_map[action.key]

    def _delta_from_overrides(overrides: dict[str, Decision]) -> float:
        if not overrides:
            return 0.0
        saved = {cid: state.decisions[cid] for cid in overrides}
        for cid, dec in overrides.items():
            state.decisions[cid] = dec
        r_after = admission.admit(state, contract)
        for cid, dec in saved.items():
            state.decisions[cid] = dec
        diff_set = set(r_after) ^ set(r_before)
        if not diff_set:
            return 0.0
        if any(truth.labels.get(cid) is None for cid in diff_set):
            return float("nan")
        return float(paired_difference(r_after, r_before, truth.labels, contract.weights))

    if action.kind == "S0":
        cid = action.members[0]
        if obs.invalid:
            return 0.0, c_imm, 0.0, c_imm
        p = float(platt.estimate(s0_codec.decode((obs,)), action, cat))
        if s0_ctx is not None:
            # Exact O(1) Top-K symmetric-difference update for modifying one candidate `cid`.
            r_set = s0_ctx["r_set"]
            was_in = cid in r_set
            now_elig = contract.gain(p) >= -1e-15
            k_lim = s0_ctx["k_lim"]
            entering: list[str] = []
            leaving: list[str] = []
            if k_lim == 0:
                pass
            elif k_lim is None or not s0_ctx["full_k"]:
                if not was_in and now_elig:
                    entering.append(cid)
                elif was_in and not now_elig:
                    leaving.append(cid)
            else:
                if not was_in:
                    if now_elig and (-p, cid) < s0_ctx["kth_key"]:
                        entering.append(cid)
                        leaving.append(s0_ctx["kth_cid"])
                else:
                    ru_cid = s0_ctx["runner_up_cid"]
                    if not now_elig:
                        leaving.append(cid)
                        if ru_cid is not None:
                            entering.append(ru_cid)
                    elif ru_cid is not None:
                        ru_p = float(state.decisions[ru_cid].probability)
                        if (-ru_p, ru_cid) < (-p, cid):
                            leaving.append(cid)
                            entering.append(ru_cid)
            if not entering and not leaving:
                return 0.0, c_imm, 0.0, c_imm
            if any(truth.labels.get(x) is None for x in (*entering, *leaving)):
                return float("nan"), c_imm, float("nan"), c_imm
            r_w, f_w, n_w = contract.weights
            a_w = r_w + n_w
            du = 0.0
            for x in entering:
                du += a_w if truth.labels[x] else -f_w
            for x in leaving:
                du -= a_w if truth.labels[x] else -f_w
            return float(du), c_imm, float(du), c_imm
        dec = Decision(cid, p, "S0", (action.key,), True)
        du = _delta_from_overrides({cid: dec})
        return du, c_imm, du, c_imm

    if action.kind in ("S1", "S2"):
        fresh = [
            cid
            for cid in action.members
            if state.decisions[cid].source == "prior"
            and cat.point[action.tier, cid].key not in cat.paid
            and cat.point[action.tier, cid].key not in state.pending
        ]
        if obs.invalid or obs.overflow:
            ver_indices = list(range(len(action.members)))
        elif action.kind == "S1":
            p_g = float(platt.estimate(s1_codec.decode((obs,)), action, cat))
            ver_indices = list(s1_gate.decide(p_g, len(action.members)))
        else:
            p0, p_m, p_ge2 = s2_codec.decode((obs,))
            ver_indices = list(s2_gate.decide(p0, p_m, p_ge2))

        # Immediate step: S1/S2 produces closed or pending (never directly eligible).
        du_imm = 0.0

        # Follow-up-inclusive decision unit: execute triggered same-tier S0 verifications.
        c_unit = c_imm
        overrides: dict[str, Decision] = {}
        fresh_set = set(fresh)
        for idx in ver_indices:
            cid = action.members[idx]
            if cid not in fresh_set:
                continue
            pt_act = cat.point[action.tier, cid]
            pt_obs = obs_map[pt_act.key]
            c_unit += float(cat.estimate(pt_act))
            if not pt_obs.invalid:
                p_i = float(platt.estimate(s0_codec.decode((pt_obs,)), pt_act, cat))
                overrides[cid] = Decision(cid, p_i, "S0", (pt_act.key,), True)
        du_unit = _delta_from_overrides(overrides)
        return du_imm, c_imm, du_unit, c_unit

    if action.kind == "S4":
        imm_overrides: dict[str, Decision] = {}
        unit_overrides: dict[str, Decision] = {}
        c_unit = c_imm
        for cid in action.members:
            if state.decisions[cid].source != "prior":
                continue
            ents = state.candidates[cid].entities
            if not all(
                e == action.entity_key or cat.entities[action.tier, e].key in cat.paid for e in ents
            ):
                continue
            vecs = [
                obs if e == action.entity_key else cat.paid[cat.entities[action.tier, e].key]
                for e in ents
            ]
            deps = tuple(cat.entities[action.tier, e].key for e in ents)
            if any(v.invalid for v in vecs):
                needs_fb = True
                p_pair = 0.0
            else:
                p_pair, needs_fb = s4_codec.decode(vecs)
            if not needs_fb:
                dec = Decision(cid, float(p_pair), "S4", deps, True)
                imm_overrides[cid] = dec
                unit_overrides[cid] = dec
            else:
                pt_act = cat.point[action.tier, cid]
                pt_obs = obs_map[pt_act.key]
                c_unit += float(cat.estimate(pt_act))
                if not pt_obs.invalid:
                    p_i = float(platt.estimate(s0_codec.decode((pt_obs,)), pt_act, cat))
                    unit_overrides[cid] = Decision(cid, p_i, "S0", (pt_act.key,), True)
        du_imm = _delta_from_overrides(imm_overrides)
        du_unit = _delta_from_overrides(unit_overrides)
        return du_imm, c_imm, du_unit, c_unit

    return 0.0, c_imm, 0.0, c_imm


def _run_32a_task(args: tuple) -> list[dict[str, Any]]:
    if len(args) == 4:
        task_id, scope, priors, cfg = args
        sub = cfg["subexperiments"]["part3_2a_same_history_voi"]
        objectives = list(sub["objectives"])
        limits = list(sub["limits"])
    else:
        task_id, scope, objectives, limits, priors, cfg = args
        sub = cfg["subexperiments"]["part3_2a_same_history_voi"]
    bundle, truth, meta = _get_worker_task(task_id, cfg)
    b_mult = float(sub["reference_budget_mult"])
    budget = b_mult * meta.c08
    seed = int(sub["history_seed"])
    checkpoints = [float(f) for f in sub["checkpoint_budget_fractions"]]
    wave_size = int(cfg["runtime_defaults"]["wave_size"])
    obs_map = {o.key: o for o in bundle.observations}
    tier_order = tuple(cfg["escalation"]["ordered_tiers"])
    tier_rank = {t: i for i, t in enumerate(tier_order)}
    ft_cfg = cfg["first_touch"]
    include_s4 = (scope == "multi_structure_actions") and (
        task_id in cfg["group_routing"].get("task_admissions", {})
    )

    rows: list[dict[str, Any]] = []
    for obj_name in objectives:
        weights = tuple(map(float, cfg["objectives"][obj_name]))
        cost_pred = DensityAwareGroupCost(
            risk_stats=group_risk_stats_for_mode("cal_loto", priors),
            default_prevalence=float(ft_cfg["default_prior"]),
            prior_items=float(ft_cfg["prior_items"]),
            prior_groups=float(cfg["group_routing"]["prior_groups"]),
        )
        ft_valuer = FirstTouchVOI(
            signal_rates=priors.signal_rates_by_obj[obj_name],
            cost_predictor=cost_pred,
            default_prior=float(ft_cfg["default_prior"]),
            prior_items=float(ft_cfg["prior_items"]),
            s4_fallback_rate=float(ft_cfg["s4_fallback_rate"]),
            uncompleted_s4_amortization=float(ft_cfg["uncompleted_s4_amortization"]),
        )
        valuers = {
            "global_risk": GlobalRiskValuer(fallback_valuer=ft_valuer),
            "perfect_voi_k": PerfectVOIKValuer(fallback_valuer=ft_valuer),
            "paired_voi": PairedEscalationVOI(
                profiles=priors.escalation_profiles, fallback_valuer=ft_valuer
            ),
        }

        for l_spec in limits:
            l_label, k_lim = _resolve_limit(l_spec, meta)
            contract = QueryContract(
                budget=budget,
                limit=k_lim,
                weights=weights,
                wave_size=wave_size,
                allow_prior=False,
            )
            if scope == "s0_cross_tier_upgrades":
                pol, kw = build_arm_32b(
                    "paired_voi_guarded", meta, priors, obj_name, cfg, seed=seed
                )
            else:
                pol, kw = build_arm_33("joint_full", meta, priors, obj_name, cfg, seed=seed)
            out = run(contract, pol, bundle, **kw)
            audit_trace(out, bundle)

            for frac in checkpoints:
                target_cost = frac * budget
                # Frozen checkpoint_wave_rule: first_settled_wave_reaching_or_exceeding_fraction
                cp_idx = None
                for idx, w in enumerate(out.traces):
                    if w.settled.settled >= target_cost - 1e-12:
                        cp_idx = idx
                        break
                if cp_idx is None:
                    for eval_unit in sub["replay_evaluation_units"]:
                        for v_name in valuers:
                            rows.append(
                                {
                                    "subexperiment": "3.2a",
                                    "task_id": task_id,
                                    "task_group": meta.group,
                                    "action_scope": scope,
                                    "objective": obj_name,
                                    "limit_ratio": l_label,
                                    "limit_k": -1 if k_lim is None else int(k_lim),
                                    "checkpoint_frac": frac,
                                    "checkpoint_status": "early_stopped_unreached",
                                    "checkpoint_wave": -1,
                                    "checkpoint_pending_count": 0,
                                    "eval_unit": eval_unit,
                                    "valuer": v_name,
                                    "n_candidate_actions": 0,
                                    "spearman_rho": float("nan"),
                                    "top1_abstained": 0,
                                    "top1_positive_hit": float("nan"),
                                    "top1_nonnegative_hit": float("nan"),
                                    "top1_negative_harm": float("nan"),
                                    "top1_realized_roi": float("nan"),
                                    "oracle_best_roi": float("nan"),
                                    "top1_regret_per_cost": float("nan"),
                                    "top1_agree_vs_global_risk": float("nan"),
                                    "top1_agree_vs_perfect_voi_k": float("nan"),
                                }
                            )
                    continue

                state, cat, s1_g, s2_g, comb = _reconstruct_state_at_wave(
                    out, cp_idx, bundle, cfg, include_s4_admission=include_s4
                )
                cp_pending_cnt = len(state.pending)
                avail = state.available

                # Distinguish `verification_only` (mandatory pending verification drain, where Layer 3
                # dispatches pointwise verification before free scheduling) from `active` free decisions.
                cp_committed = float(out.traces[cp_idx].settled.committed)
                next_is_ver = (
                    cp_idx + 1 < len(out.traces)
                    and out.traces[cp_idx + 1].reason == "pointwise verification"
                )
                has_mandatory_verification = next_is_ver or bool(
                    state.pending
                    and any(
                        cat.estimate(p_act) <= avail + cp_committed + 1e-12
                        for p_act in state.pending.values()
                        if p_act.key not in cat.paid
                    )
                )
                if has_mandatory_verification:
                    for eval_unit in sub["replay_evaluation_units"]:
                        for v_name in valuers:
                            rows.append(
                                {
                                    "subexperiment": "3.2a",
                                    "task_id": task_id,
                                    "task_group": meta.group,
                                    "action_scope": scope,
                                    "objective": obj_name,
                                    "limit_ratio": l_label,
                                    "limit_k": -1 if k_lim is None else int(k_lim),
                                    "checkpoint_frac": frac,
                                    "checkpoint_status": "verification_only",
                                    "checkpoint_wave": cp_idx,
                                    "checkpoint_pending_count": cp_pending_cnt,
                                    "eval_unit": eval_unit,
                                    "valuer": v_name,
                                    "n_candidate_actions": 0,
                                    "spearman_rho": float("nan"),
                                    "top1_abstained": 0,
                                    "top1_positive_hit": float("nan"),
                                    "top1_nonnegative_hit": float("nan"),
                                    "top1_negative_harm": float("nan"),
                                    "top1_realized_roi": float("nan"),
                                    "oracle_best_roi": float("nan"),
                                    "top1_regret_per_cost": float("nan"),
                                    "top1_agree_vs_global_risk": float("nan"),
                                    "top1_agree_vs_perfect_voi_k": float("nan"),
                                }
                            )
                    continue

                pool_actions: list[Any] = []
                seen_pool_keys: set[str] = set()
                # Collect ALL legal S0 cross-tier upgrades (100% aligned with GlobalWaveJoint)
                for cid, d in state.decisions.items():
                    if d.source != "S0" or d.probability is None or not d.dependencies:
                        continue
                    prev_t = cat.actions[d.dependencies[0]].tier
                    prev_r = tier_rank.get(prev_t, -1)
                    if prev_r < 0:
                        continue
                    for tgt_t in tier_order[prev_r + 1 :]:
                        act = cat.point.get((tgt_t, cid))
                        if (
                            act is not None
                            and act.key not in state.requested
                            and act.key not in cat.paid
                            and act.key not in state.pending
                            and act.key not in seen_pool_keys
                            and cat.estimate(act) <= avail + 1e-12
                        ):
                            pool_actions.append(act)
                            seen_pool_keys.add(act.key)

                if scope == "multi_structure_actions":
                    # Reuse system's exact `_build_bucket_candidates` + `ActionFeasibility` +
                    # `ResidualFrozenGroups` + `exit_ratio` with ZERO S0 truncation and ZERO
                    # cross-bucket illegal groups!
                    group_sizes = tuple(int(k) for k in cfg["group_routing"]["group_sizes"])
                    avail_structs = set(meta.available_structures)
                    ms_opts: list[Option] = []
                    for t in tier_order:
                        ms_opts.append(Option(t, "S0"))
                        for st in ("S1", "S2"):
                            if st in avail_structs:
                                for gk in group_sizes:
                                    ms_opts.append(Option(t, st, gk))
                        if include_s4 and "S4" in avail_structs:
                            ms_opts.append(Option(t, "S4"))
                    ms_opts_t = tuple(ms_opts)
                    remaining = {x for x, d in state.decisions.items() if d.source == "prior"}
                    exit_r = float(cfg["group_routing"]["exit_ratio"])
                    for b_idx, (b_name, part) in enumerate(state.partitions.items()):
                        cur_b = remaining.intersection(part)
                        if not cur_b:
                            continue
                        b_entries, _, _ = _build_bucket_candidates(
                            b_name,
                            b_idx,
                            part,
                            cur_b,
                            ms_opts_t,
                            state,
                            cat,
                            contract,
                            gate_feas=state.feasibility,
                            predictor_override=cost_pred,
                            forecaster=None,
                            exit_ratio=exit_r,
                            compute_plan_cost=False,
                            fast_s0_cap=None,
                            s0_order_map=None,
                            skip_redundant_s0=True,
                        )
                        for ent in b_entries:
                            for act in ent.exec_actions:
                                if act.key not in seen_pool_keys:
                                    pool_actions.append(act)
                                    seen_pool_keys.add(act.key)

                if not pool_actions:
                    for eval_unit in sub["replay_evaluation_units"]:
                        for v_name in valuers:
                            rows.append(
                                {
                                    "subexperiment": "3.2a",
                                    "task_id": task_id,
                                    "task_group": meta.group,
                                    "action_scope": scope,
                                    "objective": obj_name,
                                    "limit_ratio": l_label,
                                    "limit_k": -1 if k_lim is None else int(k_lim),
                                    "checkpoint_frac": frac,
                                    "checkpoint_status": "no_legal_actions",
                                    "checkpoint_wave": cp_idx,
                                    "checkpoint_pending_count": cp_pending_cnt,
                                    "eval_unit": eval_unit,
                                    "valuer": v_name,
                                    "n_candidate_actions": 0,
                                    "spearman_rho": float("nan"),
                                    "top1_abstained": 0,
                                    "top1_positive_hit": float("nan"),
                                    "top1_nonnegative_hit": float("nan"),
                                    "top1_negative_harm": float("nan"),
                                    "top1_realized_roi": float("nan"),
                                    "oracle_best_roi": float("nan"),
                                    "top1_regret_per_cost": float("nan"),
                                    "top1_agree_vs_global_risk": float("nan"),
                                    "top1_agree_vs_perfect_voi_k": float("nan"),
                                }
                            )
                    continue

                # Score and replay 100% of legal candidate actions (no subsampling bias!)
                pred_roi: dict[str, list[float]] = {vn: [] for vn in valuers}
                for act in pool_actions:
                    for vn, v_obj in valuers.items():
                        est = v_obj.estimate_step(act, state, cat, contract)
                        if est is None or est[1] <= 0:
                            pred_roi[vn].append(0.0)
                        else:
                            pred_roi[vn].append(float(est[0]) / max(float(est[1]), 1e-12))

                s0_ctx = _build_s0_diff_context(state, contract)
                real_imm: list[float] = []
                real_unit: list[float] = []
                for act in pool_actions:
                    du_i, ci, du_u, cu = _replay_action_outcome(
                        act, state, cat, obs_map, truth, contract, s1_g, s2_g, comb, s0_ctx=s0_ctx
                    )
                    real_imm.append(du_i / max(ci, 1e-12) if not isnan(du_i) else float("nan"))
                    real_unit.append(du_u / max(cu, 1e-12) if not isnan(du_u) else float("nan"))

                top1_idx: dict[str, int] = {}
                for vn in valuers:
                    top1_idx[vn] = max(
                        range(len(pool_actions)),
                        key=lambda i: (pred_roi[vn][i], pool_actions[i].key),
                    )

                for eval_unit, real_arr in (
                    ("strict_immediate_step", real_imm),
                    ("followup_inclusive_decision_unit", real_unit),
                ):
                    valid_idx = [i for i, v in enumerate(real_arr) if not isnan(v)]
                    oracle_best = max((real_arr[i] for i in valid_idx), default=float("nan"))
                    for vn in valuers:
                        p_vals = np.array([pred_roi[vn][i] for i in valid_idx], dtype=float)
                        r_vals = np.array([real_arr[i] for i in valid_idx], dtype=float)
                        if len(valid_idx) >= 3 and np.std(p_vals) > 0 and np.std(r_vals) > 0:
                            rho = float(spearmanr(p_vals, r_vals).statistic)
                        else:
                            rho = float("nan")
                        t_i = top1_idx[vn]
                        t_roi = real_arr[t_i]
                        # If top-1 predicted gain <= 0, the controller abstains (0 gain, 0 cost).
                        abstains = pred_roi[vn][t_i] <= 1e-15
                        eff_roi = 0.0 if abstains else t_roi
                        rows.append(
                            {
                                "subexperiment": "3.2a",
                                "task_id": task_id,
                                "task_group": meta.group,
                                "action_scope": scope,
                                "objective": obj_name,
                                "limit_ratio": l_label,
                                "limit_k": -1 if k_lim is None else int(k_lim),
                                "checkpoint_frac": frac,
                                "checkpoint_status": "active",
                                "checkpoint_wave": cp_idx,
                                "checkpoint_pending_count": cp_pending_cnt,
                                "eval_unit": eval_unit,
                                "valuer": vn,
                                "n_candidate_actions": len(valid_idx),
                                "spearman_rho": rho,
                                "top1_abstained": int(abstains),
                                "top1_positive_hit": (
                                    float(eff_roi > 1e-12) if not isnan(eff_roi) else float("nan")
                                ),
                                "top1_nonnegative_hit": (
                                    float(eff_roi >= -1e-12) if not isnan(eff_roi) else float("nan")
                                ),
                                "top1_negative_harm": (
                                    float(eff_roi < -1e-12) if not isnan(eff_roi) else float("nan")
                                ),
                                "top1_realized_roi": eff_roi,
                                "oracle_best_roi": max(0.0, oracle_best)
                                if not isnan(oracle_best)
                                else float("nan"),
                                "top1_regret_per_cost": (
                                    max(0.0, oracle_best) - eff_roi
                                    if (not isnan(oracle_best) and not isnan(eff_roi))
                                    else float("nan")
                                ),
                                "top1_agree_vs_global_risk": float(
                                    pool_actions[t_i].key
                                    == pool_actions[top1_idx["global_risk"]].key
                                    and abstains
                                    == (pred_roi["global_risk"][top1_idx["global_risk"]] <= 1e-15)
                                ),
                                "top1_agree_vs_perfect_voi_k": float(
                                    pool_actions[t_i].key
                                    == pool_actions[top1_idx["perfect_voi_k"]].key
                                    and abstains
                                    == (
                                        pred_roi["perfect_voi_k"][top1_idx["perfect_voi_k"]]
                                        <= 1e-15
                                    )
                                ),
                            }
                        )
    return rows


def run_part_3_2a(
    cfg: dict[str, Any],
    priors_map: dict[str, CalLotoPriors],
    *,
    workers: int,
    task_filter: set[str] | None = None,
) -> None:
    sub = cfg["subexperiments"]["part3_2a_same_history_voi"]
    s0_tasks = expand_task_groups(cfg, sub["tasks"])
    ms_tasks = expand_task_groups(cfg, ["multi_structure_10"])
    if task_filter is not None:
        s0_tasks = [t for t in s0_tasks if t in task_filter]
        ms_tasks = [t for t in ms_tasks if t in task_filter]

    objectives = list(sub["objectives"])
    limits = list(sub["limits"])
    size_order = {"esci_exact": 0, "biodex_reaction": 1, "fever_supports": 2, "fever_refutes": 3}
    s0_tasks = sorted(s0_tasks, key=lambda t: (size_order.get(t, 10), t))
    ms_tasks = sorted(ms_tasks, key=lambda t: (size_order.get(t, 10), t))
    jobs_with_keys: list[tuple[str, tuple]] = []
    for t in ms_tasks:
        for obj in objectives:
            for lim in limits:
                sk = f"ms__{t}__{obj}__{lim}"
                jobs_with_keys.append(
                    (sk, (t, "multi_structure_actions", [obj], [lim], priors_map[t], cfg))
                )
    for t in s0_tasks:
        for obj in objectives:
            for lim in limits:
                sk = f"s0__{t}__{obj}__{lim}"
                jobs_with_keys.append(
                    (sk, (t, "s0_cross_tier_upgrades", [obj], [lim], priors_map[t], cfg))
                )

    all_rows: list[dict[str, Any]] = []
    todo_jobs: list[tuple[str, tuple]] = []
    for sk, j in jobs_with_keys:
        sp = _read_path("3_2a", sk)
        if sp.exists():
            all_rows.extend(_load_shard(sp, j))
        else:
            todo_jobs.append((sk, j))

    t0 = time.perf_counter()
    resumed_n = len(jobs_with_keys) - len(todo_jobs)
    if resumed_n:
        print(f"[3.2a] resumed {resumed_n}/{len(jobs_with_keys)} shards from disk", flush=True)
    done_n = resumed_n
    if todo_jobs:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut_to_sk = {ex.submit(_run_32a_task, j): sk for sk, j in todo_jobs}
            for fut in as_completed(fut_to_sk):
                sk = fut_to_sk[fut]
                chunk_rows = fut.result()
                _save_shard(_shard_path("3_2a", sk), chunk_rows)
                all_rows.extend(chunk_rows)
                done_n += 1
                if done_n % 20 == 0 or done_n == len(jobs_with_keys):
                    print(
                        f"[3.2a] {done_n}/{len(jobs_with_keys)} shards ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
    df = pd.DataFrame(all_rows).sort_values(
        [
            "action_scope",
            "task_id",
            "objective",
            "limit_k",
            "checkpoint_frac",
            "eval_unit",
            "valuer",
        ]
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_csv = OUT_DIR / "part3_2a_same_history_voi.tmp.csv"
    df.to_csv(tmp_csv, index=False)
    tmp_csv.replace(OUT_DIR / "part3_2a_same_history_voi.csv")
    print(f"[3.2a] done in {time.perf_counter() - t0:.1f}s: {len(df)} rows", flush=True)


# ---------------------------------------------------------------------------
# Sub-experiment 3.2b: Five-Arm Quota Replacement & Noisy Escalation Ladder
# ---------------------------------------------------------------------------


def _run_32b_chunk(args: tuple) -> list[dict[str, Any]]:
    task_id, obj_name, seed, priors, cfg = args
    bundle, truth, meta = _get_worker_task(task_id, cfg)
    sub = cfg["subexperiments"]["part3_2b_quota_escalation"]
    budgets = [float(b) for b in cfg["budget_multipliers"][sub["budgets"]]]
    limits = list(sub["limits"])
    arms = list(sub["arms"])
    weights = tuple(map(float, cfg["objectives"][obj_name]))
    wave_size = int(cfg["runtime_defaults"]["wave_size"])

    rows: list[dict[str, Any]] = []
    for b_mult in budgets:
        budget = b_mult * meta.c08
        for l_spec in limits:
            l_label, k_lim = _resolve_limit(l_spec, meta)
            contract = QueryContract(
                budget=budget,
                limit=k_lim,
                weights=weights,
                wave_size=wave_size,
                allow_prior=False,
            )
            for arm in arms:
                pol, kw = build_arm_32b(arm, meta, priors, obj_name, cfg, seed=seed)
                out = run(contract, pol, bundle, **kw)
                audit_trace(out, bundle)
                row = extract_run_row(out, truth, meta, contract, audit_ok=True)
                row.update(
                    subexperiment="3.2b",
                    task_id=task_id,
                    task_group=meta.group,
                    budget_mult=b_mult,
                    limit_ratio=l_label,
                    limit_k=-1 if k_lim is None else int(k_lim),
                    objective=obj_name,
                    arm=arm,
                    seed=seed,
                )
                rows.append(row)
    return rows


def run_part_3_2b(
    cfg: dict[str, Any],
    priors_map: dict[str, CalLotoPriors],
    *,
    workers: int,
    task_filter: set[str] | None = None,
) -> None:
    sub = cfg["subexperiments"]["part3_2b_quota_escalation"]
    tasks = expand_task_groups(cfg, sub["tasks"])
    if task_filter is not None:
        tasks = [t for t in tasks if t in task_filter]
    objectives = list(sub["objectives"])
    seeds = [int(s) for s in cfg["seeds"]["execution_seeds"]]

    # Order largest tasks first so 24 workers finish with balanced tail latency
    size_order = {"esci_exact": 0, "biodex_reaction": 1, "fever_supports": 2, "fever_refutes": 3}
    tasks_sorted = sorted(tasks, key=lambda t: (size_order.get(t, 10), t))
    jobs_with_keys = [
        (f"{t}__{obj}__{seed}", (t, obj, seed, priors_map[t], cfg))
        for t in tasks_sorted
        for obj in objectives
        for seed in seeds
    ]
    all_rows: list[dict[str, Any]] = []
    todo_jobs = []
    for sk, j in jobs_with_keys:
        sp = _read_path("3_2b", sk)
        if sp.exists():
            all_rows.extend(_load_shard(sp, j))
        else:
            todo_jobs.append((sk, j))

    t0 = time.perf_counter()
    resumed_n = len(jobs_with_keys) - len(todo_jobs)
    if resumed_n:
        print(f"[3.2b] resumed {resumed_n}/{len(jobs_with_keys)} shards from disk", flush=True)
    done_n = resumed_n
    if todo_jobs:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut_to_sk = {ex.submit(_run_32b_chunk, j): sk for sk, j in todo_jobs}
            for fut in as_completed(fut_to_sk):
                sk = fut_to_sk[fut]
                chunk_rows = fut.result()
                _save_shard(_shard_path("3_2b", sk), chunk_rows)
                all_rows.extend(chunk_rows)
                done_n += 1
                if done_n % 20 == 0 or done_n == len(jobs_with_keys):
                    print(
                        f"[3.2b] {done_n}/{len(jobs_with_keys)} shards ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
    df = pd.DataFrame(all_rows).sort_values(
        ["task_id", "objective", "budget_mult", "limit_k", "arm", "seed"]
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_csv = OUT_DIR / "part3_2b_quota_escalation.tmp.csv"
    df.to_csv(tmp_csv, index=False)
    tmp_csv.replace(OUT_DIR / "part3_2b_quota_escalation.csv")
    print(f"[3.2b] done in {time.perf_counter() - t0:.1f}s: {len(df)} rows", flush=True)


# ---------------------------------------------------------------------------
# Sub-experiment 3.3: Multi-Structure x Multi-Tier Wave Joint Adaptation
# ---------------------------------------------------------------------------


def _run_33_chunk(args: tuple) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    task_id, obj_name, seed, priors, cfg = args
    bundle, truth, meta = _get_worker_task(task_id, cfg)
    sub = cfg["subexperiments"]["part3_3_joint_adaptation"]
    budgets = [float(b) for b in cfg["budget_multipliers"][sub["budgets"]]]
    limits = list(sub["limits"])
    ext_arms = list(sub["external_arms"])
    joint_arms = list(sub["joint_ablation_arms"])
    prior_modes = list(sub["prior_sensitivity_on_joint_full"])
    weights = tuple(map(float, cfg["objectives"][obj_name]))
    wave_size = int(cfg["runtime_defaults"]["wave_size"])

    arm_configs: list[tuple[str, str, str]] = []
    for a in ext_arms:
        arm_configs.append((a, "cal_loto", a))
    for a in joint_arms:
        arm_configs.append((a, "cal_loto", a))
    for pm in prior_modes:
        if pm != "cal_loto":
            arm_configs.append(("joint_full", pm, f"joint_full__{pm}"))

    rows: list[dict[str, Any]] = []
    funnel_rows: list[dict[str, Any]] = []

    for b_mult in budgets:
        budget = b_mult * meta.c08
        for l_spec in limits:
            l_label, k_lim = _resolve_limit(l_spec, meta)
            contract = QueryContract(
                budget=budget,
                limit=k_lim,
                weights=weights,
                wave_size=wave_size,
                allow_prior=False,
            )
            for base_arm, pm, arm_label in arm_configs:
                pol, kw = build_arm_33(
                    base_arm, meta, priors, obj_name, cfg, seed=seed, prior_mode=pm
                )
                out = run(contract, pol, bundle, **kw)
                audit_trace(out, bundle)
                row = extract_run_row(out, truth, meta, contract, audit_ok=True)
                row.update(
                    subexperiment="3.3",
                    task_id=task_id,
                    task_group=meta.group,
                    budget_mult=b_mult,
                    limit_ratio=l_label,
                    limit_k=-1 if k_lim is None else int(k_lim),
                    objective=obj_name,
                    arm=arm_label,
                    base_arm=base_arm,
                    prior_mode=pm,
                    seed=seed,
                )
                rows.append(row)

                if base_arm in joint_arms or base_arm == "probe_select_freeze":
                    f_rec = compute_group_coverage_funnel(out, bundle, cfg)
                    f_rec.update(
                        task_id=task_id,
                        budget_mult=b_mult,
                        limit_ratio=l_label,
                        limit_k=-1 if k_lim is None else int(k_lim),
                        objective=obj_name,
                        arm=arm_label,
                        prior_mode=pm,
                        seed=seed,
                    )
                    funnel_rows.append(f_rec)
    return rows, funnel_rows


def run_part_3_3(
    cfg: dict[str, Any],
    priors_map: dict[str, CalLotoPriors],
    *,
    workers: int,
    task_filter: set[str] | None = None,
) -> None:
    sub = cfg["subexperiments"]["part3_3_joint_adaptation"]
    tasks = expand_task_groups(cfg, sub["tasks"])
    if task_filter is not None:
        tasks = [t for t in tasks if t in task_filter]
    objectives = list(sub["objectives"])
    seeds = [int(s) for s in cfg["seeds"]["execution_seeds"]]

    size_order = {"esci_exact": 0, "biodex_reaction": 1, "fever_supports": 2, "movie_negative": 3}
    tasks_sorted = sorted(tasks, key=lambda t: (size_order.get(t, 10), t))
    jobs_with_keys = [
        (f"{t}__{obj}__{seed}", (t, obj, seed, priors_map[t], cfg))
        for t in tasks_sorted
        for obj in objectives
        for seed in seeds
    ]
    all_rows: list[dict[str, Any]] = []
    all_funnel: list[dict[str, Any]] = []
    todo_jobs = []
    for sk, j in jobs_with_keys:
        sp_r = _read_path("3_3_runs", sk)
        sp_f = _read_path("3_3_funnel", sk)
        same_version = sp_r.parent.name.split("__")[-1] == sp_f.parent.name.split("__")[-1]
        if same_version and sp_r.exists() and sp_f.exists():
            all_rows.extend(_load_shard(sp_r, j))
            all_funnel.extend(_load_shard(sp_f, j))
        else:
            todo_jobs.append((sk, j))

    t0 = time.perf_counter()
    resumed_n = len(jobs_with_keys) - len(todo_jobs)
    if resumed_n:
        print(f"[3.3] resumed {resumed_n}/{len(jobs_with_keys)} shards from disk", flush=True)
    done_n = resumed_n
    if todo_jobs:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut_to_sk = {ex.submit(_run_33_chunk, j): sk for sk, j in todo_jobs}
            for fut in as_completed(fut_to_sk):
                sk = fut_to_sk[fut]
                r_l, f_l = fut.result()
                _save_shard(_shard_path("3_3_runs", sk), r_l)
                _save_shard(_shard_path("3_3_funnel", sk), f_l)
                all_rows.extend(r_l)
                all_funnel.extend(f_l)
                done_n += 1
                if done_n % 10 == 0 or done_n == len(jobs_with_keys):
                    print(
                        f"[3.3] {done_n}/{len(jobs_with_keys)} shards ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
    df = pd.DataFrame(all_rows).sort_values(
        ["task_id", "objective", "budget_mult", "limit_k", "arm", "seed"]
    )
    df_f = pd.DataFrame(all_funnel).sort_values(
        ["task_id", "objective", "budget_mult", "limit_k", "arm", "seed"]
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_r = OUT_DIR / "part3_3_joint_adaptation.tmp.csv"
    tmp_f = OUT_DIR / "part3_3_group_funnel.tmp.csv"
    df.to_csv(tmp_r, index=False)
    df_f.to_csv(tmp_f, index=False)
    tmp_r.replace(OUT_DIR / "part3_3_joint_adaptation.csv")
    tmp_f.replace(OUT_DIR / "part3_3_group_funnel.csv")
    print(
        f"[3.3] done in {time.perf_counter() - t0:.1f}s: {len(df)} runs + {len(df_f)} funnel rows",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Sub-experiment 3.4a: Paid Online Calibration
# ---------------------------------------------------------------------------


def _run_34a_chunk(args: tuple) -> list[dict[str, Any]]:
    task_id, target_tier, seed, cfg = args
    bundle, truth, meta = _get_worker_task(task_id, cfg)
    sub = cfg["subexperiments"]["part3_4a_paid_calibration"]
    budgets = [float(b) for b in cfg["budget_multipliers"][sub["budgets"]]]
    limits = list(sub["limits"])
    objectives = list(sub["objectives"])
    arms = list(sub["arms"])
    wave_size = int(cfg["runtime_defaults"]["wave_size"])

    rows: list[dict[str, Any]] = []
    for obj_name in objectives:
        weights = tuple(map(float, cfg["objectives"][obj_name]))
        for b_mult in budgets:
            budget = b_mult * meta.c08
            for l_spec in limits:
                l_label, k_lim = _resolve_limit(l_spec, meta)
                contract = QueryContract(
                    budget=budget,
                    limit=k_lim,
                    weights=weights,
                    wave_size=wave_size,
                    allow_prior=False,
                )
                for arm in arms:
                    pol, kw = build_arm_34a(arm, target_tier, meta, cfg, seed=seed)
                    out = run(contract, pol, bundle, **kw)
                    audit_trace(out, bundle)
                    row = extract_run_row(out, truth, meta, contract, audit_ok=True)
                    cal_recs = parse_calibration_records(out)
                    cal_rec = cal_recs[0] if cal_recs else None
                    req_sz = int(cfg["arms"][arm]["sample_size"]) if arm.startswith("paid_") else 0
                    ev_keys = cal_rec.get("evidence_keys", ()) if cal_rec else ()
                    paid_pairs = len(ev_keys) // 2
                    row.update(
                        subexperiment="3.4a",
                        task_id=task_id,
                        task_group=meta.group,
                        target_tier=target_tier,
                        budget_mult=b_mult,
                        limit_ratio=l_label,
                        limit_k=-1 if k_lim is None else int(k_lim),
                        objective=obj_name,
                        arm=arm,
                        seed=seed,
                        cal_requested_size=req_sz,
                        cal_planned_size=len(cal_rec.get("planned_ids", ())) if cal_rec else 0,
                        cal_paid_pair_count=paid_pairs,
                        cal_valid_pair_count=len(cal_rec.get("sample_ids", ())) if cal_rec else 0,
                        cal_status=str(cal_rec.get("status", "none")) if cal_rec else "none",
                        cal_probe_cost=float(cal_rec.get("probe_cost", 0.0)) if cal_rec else 0.0,
                    )
                    rows.append(row)
    return rows


def run_part_3_4a(
    cfg: dict[str, Any], *, workers: int, task_filter: set[str] | None = None
) -> None:
    sub = cfg["subexperiments"]["part3_4a_paid_calibration"]
    tasks = expand_task_groups(cfg, sub["task_splits"])
    if task_filter is not None:
        tasks = [t for t in tasks if t in task_filter]
    target_tiers = list(cfg["online_calibration"]["target_tiers"])
    seeds = [int(s) for s in cfg["seeds"]["execution_seeds"]]

    size_order = {"esci_exact": 0, "biodex_reaction": 1, "fever_supports": 2, "fever_refutes": 3}
    tasks_sorted = sorted(tasks, key=lambda t: (size_order.get(t, 10), t))
    jobs_with_keys = [
        (f"{t}__{tt}__{s}", (t, tt, s, cfg))
        for t in tasks_sorted
        for tt in target_tiers
        for s in seeds
    ]
    all_rows: list[dict[str, Any]] = []
    todo_jobs = []
    for sk, j in jobs_with_keys:
        sp = _read_path("3_4a", sk)
        if sp.exists():
            all_rows.extend(_load_shard(sp, j))
        else:
            todo_jobs.append((sk, j))

    t0 = time.perf_counter()
    resumed_n = len(jobs_with_keys) - len(todo_jobs)
    if resumed_n:
        print(f"[3.4a] resumed {resumed_n}/{len(jobs_with_keys)} shards from disk", flush=True)
    done_n = resumed_n
    if todo_jobs:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut_to_sk = {ex.submit(_run_34a_chunk, j): sk for sk, j in todo_jobs}
            for fut in as_completed(fut_to_sk):
                sk = fut_to_sk[fut]
                chunk_rows = fut.result()
                _save_shard(_shard_path("3_4a", sk), chunk_rows)
                all_rows.extend(chunk_rows)
                done_n += 1
                if done_n % 25 == 0 or done_n == len(jobs_with_keys):
                    print(
                        f"[3.4a] {done_n}/{len(jobs_with_keys)} shards ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
    df = pd.DataFrame(all_rows).sort_values(
        ["task_id", "target_tier", "objective", "budget_mult", "limit_k", "arm", "seed"]
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_csv = OUT_DIR / "part3_4a_paid_calibration.tmp.csv"
    df.to_csv(tmp_csv, index=False)
    tmp_csv.replace(OUT_DIR / "part3_4a_paid_calibration.csv")
    print(f"[3.4a] done in {time.perf_counter() - t0:.1f}s: {len(df)} rows", flush=True)


# ---------------------------------------------------------------------------
# Sub-experiment 3.4b: Independent Selective Quality Certification
# ---------------------------------------------------------------------------


def _audit_total_cap(exec_cost: float, b_total: float, audit_share: float) -> float:
    """Total-cost cap handed to `audit_frozen` under the frozen execution/audit split.

    The audit owns an independent `audit_share * b_total` allowance on top of the realized
    execution cost. Execution budget left unspent is NOT transferable to the audit.
    """
    return min(float(b_total), float(exec_cost) + float(audit_share) * float(b_total))


def _run_34b_task(args: tuple) -> list[dict[str, Any]]:
    task_id, priors, cfg = args
    bundle, _truth, meta = _get_worker_task(task_id, cfg)
    cc = cfg["certificate"]
    budgets = [float(b) for b in cfg["budget_multipliers"][cc["budgets"]]]
    delta = float(cc["delta"])
    ref_tier = str(cc["reference_tier"])
    exec_share = float(cc["execution_budget_share"])
    audit_share = float(cc["audit_budget_share"])
    if exec_share < 0 or audit_share < 0 or exec_share + audit_share > 1 + 1e-12:
        raise ValueError("execution and audit budget shares must partition the query budget")
    audit_seeds = [int(s) for s in cfg["seeds"]["audit_seeds"]]
    exec_seed = int(cfg["seeds"]["bootstrap_seed"])
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    wave_size = int(cfg["runtime_defaults"]["wave_size"])
    eps_rules = cc["epsilon_rules"]

    # Build exact full-9B reference once per limit
    full_9b_ref_by_k: dict[int | None, tuple[Any, Any]] = {}
    all_ks: list[int | None] = [
        *[int(k) for k in cc["legal_matrix"]["finite_quota"]["ks"]],
        None,
    ]
    for k_lim in all_ks:
        q_inf = QueryContract(
            budget=float("inf"), limit=k_lim, weights=weights, wave_size=wave_size
        )
        ref_out = run(q_inf, StaticS0(ref_tier), bundle)
        proxy_truth = frozen_proxy(ref_out, tier=ref_tier)
        full_9b_ref_by_k[k_lim] = (ref_out, proxy_truth)

    rows: list[dict[str, Any]] = []
    for b_mult in budgets:
        b_total = b_mult * meta.c08
        b_exec = exec_share * b_total
        for mode_key, mat_block in (
            ("finite_quota", cc["legal_matrix"]["finite_quota"]),
            ("exhaustive", cc["legal_matrix"]["exhaustive"]),
        ):
            for raw_k in mat_block["ks"]:
                k_lim = None if raw_k is None else int(raw_k)
                q_exec = QueryContract(
                    budget=b_exec,
                    limit=k_lim,
                    weights=weights,
                    wave_size=wave_size,
                    allow_prior=False,
                )
                pol, kw = build_arm_33(
                    str(cc["frozen_execution_arm"]), meta, priors, "U_bal", cfg, seed=exec_seed
                )
                out = run(q_exec, pol, bundle, **kw)
                audit_trace(out, bundle)

                ref_out, proxy_truth = full_9b_ref_by_k[k_lim]
                # Each certificate target is judged against its own offline reference:
                # hard = binary 9B proxy labels, soft = calibrated 9B probabilities.
                hard_delta = float(
                    paired_difference(out.returned, ref_out.returned, proxy_truth.labels, weights)
                )
                soft_delta = float(soft_proxy_delta(out, ref_out))
                hard_metrics = SimpleNamespace(proxy_delta=hard_delta)
                true_proxy_delta = hard_delta
                true_regret = max(0.0, -true_proxy_delta)
                b_audit = audit_share * b_total
                audit_cap = _audit_total_cap(out.cost, b_total, audit_share)
                m_target = meta.m_star if k_lim is None else min(k_lim, meta.m_star)

                eps_specs: list[tuple[str, float]] = [
                    (
                        "online_m_star_free",
                        (
                            float(eps_rules["finite_quota_k_fraction"]) * k_lim
                            if k_lim is not None
                            else float(eps_rules["exhaustive_per_candidate"]) * meta.n_total
                        ),
                    ),
                ]
                for mult in eps_rules["offline_m_target_sensitivity"]:
                    eps_specs.append((f"m_target_{float(mult):.2f}", float(mult) * m_target))

                for cell in mat_block["cells"]:
                    cell_id = str(cell["id"])
                    if cell.get("offline_reference"):
                        for eps_reg, eps_val in eps_specs:
                            rows.append(
                                {
                                    "subexperiment": "3.4b",
                                    "task_id": task_id,
                                    "budget_mult": b_mult,
                                    "total_budget": b_total,
                                    "exec_budget": b_exec,
                                    "exec_cost": float(out.cost),
                                    "returned_count": len(out.returned),
                                    "query_type": mode_key,
                                    "limit_k": -1 if k_lim is None else k_lim,
                                    "cell_id": cell_id,
                                    "full_domain": True,
                                    "target_mode": "offline_exact",
                                    "eval_target": "hard",
                                    "audit_budget": float("nan"),
                                    "true_hard_proxy_delta": hard_delta,
                                    "true_soft_proxy_delta": soft_delta,
                                    "covered": 1,
                                    "epsilon_regime": eps_reg,
                                    "epsilon": eps_val,
                                    "audit_seed": -1,
                                    "status": (
                                        "true_within_eps"
                                        if true_regret <= eps_val + 1e-12
                                        else "true_violates_eps"
                                    ),
                                    "reason": "offline_full_9b",
                                    "true_proxy_delta": true_proxy_delta,
                                    "true_proxy_regret": true_regret,
                                    "cert_lower": true_proxy_delta,
                                    "cert_upper": true_proxy_delta,
                                    "false_certification": 0,
                                    "audit_draws": meta.n_total,
                                    "reused_draws": 0,
                                    "audit_cost": float(ref_out.cost),
                                    "total_cost": float(out.cost + ref_out.cost),
                                }
                            )
                        continue

                    full_dom = bool(cell["full_domain"])
                    tgt_mode = str(cell["target_mode"])
                    for eps_reg, eps_val in eps_specs:
                        for aseed in audit_seeds:
                            spec = AuditSpec(
                                tier=ref_tier,
                                epsilon=eps_val,
                                delta=delta,
                                seed=aseed,
                                target=tgt_mode,
                                full_domain=full_dom,
                            )
                            cert = audit_frozen(out, bundle, spec, budget=audit_cap)
                            check = certificate_check(cert, out, ref_out, hard_metrics)
                            cell_delta = float(check["delta"])
                            reused = sum(1 for dr in cert.draws if dr.reused)
                            rows.append(
                                {
                                    "subexperiment": "3.4b",
                                    "task_id": task_id,
                                    "budget_mult": b_mult,
                                    "total_budget": b_total,
                                    "exec_budget": b_exec,
                                    "exec_cost": float(out.cost),
                                    "returned_count": len(out.returned),
                                    "query_type": mode_key,
                                    "limit_k": -1 if k_lim is None else k_lim,
                                    "cell_id": cell_id,
                                    "full_domain": full_dom,
                                    "target_mode": tgt_mode,
                                    "eval_target": tgt_mode,
                                    "audit_budget": b_audit,
                                    "true_hard_proxy_delta": hard_delta,
                                    "true_soft_proxy_delta": soft_delta,
                                    "covered": int(check["covered"]),
                                    "epsilon_regime": eps_reg,
                                    "epsilon": eps_val,
                                    "audit_seed": aseed,
                                    "status": cert.status,
                                    "reason": cert.reason,
                                    "true_proxy_delta": cell_delta,
                                    "true_proxy_regret": max(0.0, -cell_delta),
                                    "cert_lower": float(cert.lower),
                                    "cert_upper": float(cert.upper),
                                    "false_certification": int(check["false_certificate"]),
                                    "audit_draws": len(cert.draws),
                                    "reused_draws": reused,
                                    "audit_cost": float(cert.cost),
                                    "total_cost": float(cert.total_cost),
                                }
                            )
    return rows


def run_part_3_4b(
    cfg: dict[str, Any],
    priors_map: dict[str, CalLotoPriors],
    *,
    workers: int,
    task_filter: set[str] | None = None,
) -> None:
    tasks = list(cfg["certificate"]["tasks"])
    if task_filter is not None:
        tasks = [t for t in tasks if t in task_filter]
    jobs_with_keys = [(t, (t, priors_map[t], cfg)) for t in tasks]
    all_rows: list[dict[str, Any]] = []
    todo_jobs = []
    for sk, j in jobs_with_keys:
        sp = _read_path("3_4b", sk)
        if sp.exists():
            all_rows.extend(_load_shard(sp, j))
        else:
            todo_jobs.append((sk, j))
    t0 = time.perf_counter()
    if todo_jobs:
        with ProcessPoolExecutor(max_workers=min(workers, max(1, len(todo_jobs)))) as ex:
            fut_to_sk = {ex.submit(_run_34b_task, j): sk for sk, j in todo_jobs}
            for fut in as_completed(fut_to_sk):
                sk = fut_to_sk[fut]
                chunk_rows = fut.result()
                validate_shard(pd.DataFrame(chunk_rows), "3_4b", (sk, cfg))
                _save_shard(_shard_path("3_4b", sk), chunk_rows)
                all_rows.extend(chunk_rows)
                print(f"[3.4b] finished shard {sk} ({time.perf_counter() - t0:.1f}s)", flush=True)
    df = pd.DataFrame(all_rows).sort_values(
        ["task_id", "budget_mult", "limit_k", "cell_id", "epsilon_regime", "audit_seed"]
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_csv = OUT_DIR / "part3_4b_certification.tmp.csv"
    df.to_csv(tmp_csv, index=False)
    tmp_csv.replace(OUT_DIR / "part3_4b_certification.csv")
    print(f"[3.4b] done in {time.perf_counter() - t0:.1f}s: {len(df)} rows", flush=True)


# ---------------------------------------------------------------------------
# Main Entrypoint & Manifest Provenance
# ---------------------------------------------------------------------------


def _write_manifest(
    cfg: dict[str, Any],
    parts_run: list[str],
    elapsed_sec: float,
    task_filter: set[str] | None = None,
) -> None:
    prefixes = tuple("part" + part.replace(".", "_") + "_" for part in parts_run)
    artifacts = {}
    for name in (
        "part3_1_online_partition.csv",
        "part3_1_posthoc_oracle.csv",
        "part3_2a_same_history_voi.csv",
        "part3_2b_quota_escalation.csv",
        "part3_3_joint_adaptation.csv",
        "part3_3_group_funnel.csv",
        "part3_4a_paid_calibration.csv",
        "part3_4b_certification.csv",
    ):
        p = OUT_DIR / name
        if name.startswith(prefixes) and p.exists():
            artifacts[name] = {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "rows": len(pd.read_csv(p)),
            }
    manifest = {
        "schema_version": cfg["schema_version"],
        "git_commit": git_commit(),
        **_INPUTS,
        "parts_run": parts_run,
        "task_filter": sorted(task_filter) if task_filter else None,
        "reused_shard_stamps": dict(_STAMP_OVERRIDES),
        "elapsed_sec": round(elapsed_sec, 2),
        "artifacts": artifacts,
    }
    tmp_manifest = OUT_DIR / f"manifest.{os.getpid()}.tmp.json"
    tmp_manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp_manifest.replace(OUT_DIR / "manifest.json")


def main() -> None:
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Run Main 3 CPU replay sub-experiments.")
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["all"],
        choices=["all", "priors", "3.1", "3.2a", "3.2b", "3.3", "3.4a", "3.4b"],
    )
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 8))
    parser.add_argument("--tasks", nargs="*", default=None, help="Optional task_id subset.")
    parser.add_argument(
        "--reuse-shards",
        nargs="*",
        default=[],
        metavar="PART=STAMP",
        help=(
            "Read missing shards from an existing directory (e.g. 3_4a=0123abcd4567) for a part whose rows "
            "are unaffected by later source edits. Never allowed for 3_4b. Recorded in the manifest."
        ),
    )
    args = parser.parse_args()
    try:
        _configure_reuse(args.reuse_shards)
    except ValueError as exc:
        parser.error(str(exc))

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cfg = load_config()
    _INPUTS.clear()
    _INPUTS.update(fingerprint(cfg, "assembly", "run_cpu", "validation"))
    task_filter = set(args.tasks) if args.tasks else None
    all_19 = list(
        cfg["feature_access"]["explicit_feature_costs_injection"][
            "paid_bge_m3_cos_test_slice_card_sec"
        ]
    )

    parts = (
        ["priors", "3.1", "3.2a", "3.2b", "3.3", "3.4a", "3.4b"]
        if "all" in args.parts
        else list(args.parts)
    )
    t_start = time.perf_counter()

    priors_cache = SHARDS_DIR.parent / "cal_loto_priors.pkl"
    OUT_DIR = SHARDS_DIR.parent
    if task_filter:
        OUT_DIR = OUT_DIR / "subsets" / digest(sorted(task_filter))[:12]
        print(f"[main3-cpu] subset outputs: {OUT_DIR}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    priors_map = {}
    if set(parts) - {"3.1", "3.4a"}:
        priors_map = build_all_cal_loto_priors(cfg, all_19, cache_path=priors_cache)
        print(
            f"[priors] ready for {len(priors_map)} tasks ({time.perf_counter() - t_start:.1f}s)",
            flush=True,
        )

    if "3.1" in parts:
        run_part_3_1(cfg, workers=args.workers, task_filter=task_filter)
    if "3.2a" in parts:
        run_part_3_2a(cfg, priors_map, workers=args.workers, task_filter=task_filter)
    if "3.2b" in parts:
        run_part_3_2b(cfg, priors_map, workers=args.workers, task_filter=task_filter)
    if "3.3" in parts:
        run_part_3_3(cfg, priors_map, workers=args.workers, task_filter=task_filter)
    if "3.4a" in parts:
        run_part_3_4a(cfg, workers=args.workers, task_filter=task_filter)
    if "3.4b" in parts:
        run_part_3_4b(cfg, priors_map, workers=args.workers, task_filter=task_filter)

    _write_manifest(cfg, parts, time.perf_counter() - t_start, task_filter)
    print(f"[main3-cpu] completed {parts} in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
