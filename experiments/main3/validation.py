"""Validate resumed Main 3 work units and the independent certificate protocol."""

from typing import Any

import numpy as np
import pandas as pd


def validate_certification(
    df: pd.DataFrame, cfg: dict[str, Any], *, tasks: list[str] | None = None
) -> None:
    cc = cfg["certificate"]
    keys = [
        "task_id",
        "budget_mult",
        "query_type",
        "limit_k",
        "cell_id",
        "epsilon_regime",
        "audit_seed",
    ]
    costs = ["exec_cost", "exec_budget", "total_budget", "total_cost", "audit_cost"]
    required = [
        *keys,
        *costs,
        "eval_target",
        "target_mode",
        "covered",
        "false_certification",
        "true_hard_proxy_delta",
        "true_soft_proxy_delta",
        "true_proxy_delta",
        "true_proxy_regret",
        "status",
        "epsilon",
        "cert_lower",
        "cert_upper",
    ]
    if not {*required, "audit_budget"} <= set(df) or df[required].isna().any().any():
        raise ValueError("Missing or legacy certificate fields. Rerun 3.4b without old shards")
    online = df[df.audit_seed >= 0]
    if not np.isfinite(online.audit_budget).all():
        raise ValueError("Missing online audit budget. Rerun 3.4b without old shards")
    if not np.isfinite(df[costs]).all().all() or (df[costs] < 0).any().any():
        raise ValueError("Invalid 3.4b costs")

    def matches(a, b):
        return np.allclose(a, b, atol=1e-9, rtol=1e-12)

    if not (
        matches(df.exec_budget, df.total_budget * cc["execution_budget_share"])
        and matches(online.audit_budget, online.total_budget * cc["audit_budget_share"])
        and matches(df.total_cost, df.exec_cost + df.audit_cost)
        and (df.exec_cost <= df.exec_budget + 1e-9).all()
        and (online.audit_cost <= online.audit_budget + 1e-9).all()
        and (online.total_cost <= online.total_budget + 1e-9).all()
    ):
        raise ValueError("3.4b execution/audit budget protocol violated")

    regimes = [
        "online_m_star_free",
        *[f"m_target_{m:.2f}" for m in cc["epsilon_rules"]["offline_m_target_sensitivity"]],
    ]
    expected = set()
    targets = {}
    for mode, block in cc["legal_matrix"].items():
        for cell in block["cells"]:
            offline = cell.get("offline_reference", False)
            targets[cell["id"]] = "offline_exact" if offline else cell["target_mode"]
            seeds = [-1] if offline else cfg["seeds"]["audit_seeds"]
            expected.update(
                (task, budget, mode, -1 if k is None else k, cell["id"], regime, seed)
                for task in (cc["tasks"] if tasks is None else tasks)
                for budget in cfg["budget_multipliers"][cc["budgets"]]
                for k in block["ks"]
                for regime in regimes
                for seed in seeds
            )
    if len(df) != len(expected) or set(df[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("3.4b missing, duplicate or unexpected certificate cells")
    mode = df.cell_id.map(targets)
    delta = df.true_hard_proxy_delta.where(mode != "soft", df.true_soft_proxy_delta)
    within = delta >= -df.epsilon - 1e-12
    if not (
        (df.target_mode == mode).all()
        and (df.eval_target == mode.replace("offline_exact", "hard")).all()
        and matches(df.true_proxy_delta, delta)
        and matches(df.true_proxy_regret, (-delta).clip(lower=0))
        and online.status.isin(["certified", "uncertified", "violated"]).all()
        and (
            df.status[df.audit_seed == -1]
            == np.where(within[df.audit_seed == -1], "true_within_eps", "true_violates_eps")
        ).all()
        and (
            df.covered == ((df.cert_lower - 1e-10 <= delta) & (delta <= df.cert_upper + 1e-10))
        ).all()
        and (
            df.false_certification == ((df.status == "certified") & (delta < -df.epsilon - 1e-10))
        ).all()
    ):
        raise ValueError("3.4b certificate target or reference mismatch")


def validate_shard(df: pd.DataFrame, part: str, job: tuple) -> None:
    """Match the actual frozen work unit, including ratios that collapse to the same K."""
    from itertools import product

    cfg = job[-1]
    task = job[0]
    if part == "3_4b":
        validate_certification(df, cfg, tasks=[task])
        return
    subs = cfg["subexperiments"]
    grid = {"task_id": [task]}
    required = set()

    def labels(specs):
        return ["exhaustive" if x == "exhaustive" else f"{float(x):.2f}" for x in specs]

    if part == "3_2a":
        sub = subs["part3_2a_same_history_voi"]
        grid.update(
            action_scope=[job[1]],
            objective=job[2],
            limit_ratio=labels(job[3]),
            checkpoint_frac=sub["checkpoint_budget_fractions"],
            eval_unit=sub["replay_evaluation_units"],
            valuer=sub["valuers"],
        )
        required.update(["checkpoint_status", "checkpoint_wave", "limit_k"])
    else:
        if part == "3_4a":
            sub = subs["part3_4a_paid_calibration"]
            grid.update(target_tier=[job[1]], objective=sub["objectives"], arm=sub["arms"])
            required.update(["cal_status", "cal_valid_pair_count", "cal_paid_pair_count"])
        elif part == "3_2b":
            sub = subs["part3_2b_quota_escalation"]
            grid.update(objective=[job[1]], arm=sub["arms"])
        else:
            sub = subs["part3_3_joint_adaptation"]
            arms = list(sub["joint_ablation_arms"])
            arms.extend(
                f"joint_full__{m}"
                for m in sub["prior_sensitivity_on_joint_full"]
                if m != "cal_loto"
            )
            arms.extend(sub["external_arms"] if part == "3_3_runs" else ["probe_select_freeze"])
            grid.update(objective=[job[1]], arm=arms)
        grid.update(
            seed=[job[2]],
            limit_ratio=labels(sub["limits"]),
            budget_mult=cfg["budget_multipliers"][sub["budgets"]],
        )
        if part == "3_3_funnel":
            required.update(
                ["total_frozen_groups", "dispatched_groups", "post_sample_viable_groups"]
            )
        else:
            required.update(
                ["utility_per_target_positive", "utility", "cost", "limit_k", "audit_ok"]
            )
    if not (required | set(grid)) <= set(df):
        raise ValueError(f"{part} {task}: incompatible shard schema")
    expected = set(product(*grid.values()))
    if (
        len(df) != len(expected)
        or set(df[list(grid)].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError(f"{part} {task}: missing, duplicate or unexpected shard rows")
