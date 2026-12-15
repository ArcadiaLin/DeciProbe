"""Evaluate §2.3 controlled sparse R1–R4b workloads on `runs/acquisition/controlled-sparse-v1`.

Pure CPU replay using the frozen Main 2 evaluation contract:
  - S0: E16 `cal`-fitted Platt probabilities with `U_bal` (2, 1, 1) admission (`p >= 1/3`).
  - S1: `ExistenceGate(0.5)` on native `p_group_positive` (plus threshold sensitivity grid).
  - S2: `SelectiveVerifyGate(theta0=0.90, theta1=0.95)` on native softmax distribution
        (plus sensitivity grid).
  - Paired cluster bootstrap (1,000 resamples, seed=20261213), `epsilon = 0.01`.
  - Controlled synthetic workloads are strictly isolated from natural task means.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.loaders.e16_e17 import read_rates

ALL_TIERS: tuple[str, ...] = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
TIER_LABELS: dict[str, str] = {
    "tdec_0p8b": "0.8B",
    "tdec_2b": "2B",
    "tdec_4b": "4B",
    "tdec_9b": "9B",
}
TASK_LABELS: dict[str, str] = {
    "biodex_reaction": "BioDEX (长文本Join)",
    "esci_exact": "ESCI (短Query Join)",
    "movie_negative": "Movie− (短Filter)",
    "fever_supports": "FEVER+ (事实Filter)",
}
REGIME_SPEC: dict[int, dict[str, dict[str, int]]] = {
    4: {
        "R1_empty_dom": {"pos0": 80, "pos1": 15, "pos2": 4, "pos3plus": 1},
        "R2_single_heavy": {"pos0": 50, "pos1": 45, "pos2": 4, "pos3plus": 1},
        "R3_multi_heavy": {"pos0": 20, "pos1": 20, "pos2": 40, "pos3plus": 20},
        "R4a_dispersed": {"pos0": 80, "pos1": 20, "pos2": 0, "pos3plus": 0},
        "R4b_clustered": {"pos0": 90, "pos1": 0, "pos2": 10, "pos3plus": 0},
    },
    8: {
        "R1_empty_dom": {"pos0": 40, "pos1": 8, "pos2": 1, "pos3plus": 1},
        "R2_single_heavy": {"pos0": 25, "pos1": 22, "pos2": 2, "pos3plus": 1},
        "R3_multi_heavy": {"pos0": 10, "pos1": 10, "pos2": 20, "pos3plus": 10},
        "R4a_dispersed": {"pos0": 40, "pos1": 10, "pos2": 0, "pos3plus": 0},
        "R4b_clustered": {"pos0": 45, "pos1": 0, "pos2": 5, "pos3plus": 0},
    },
}
REGIME_LABELS: dict[str, str] = {
    "R1_empty_dom": "R1 空组占优",
    "R2_single_heavy": "R2 单正例多",
    "R3_multi_heavy": "R3 多正例多",
    "R4a_dispersed": "R4a 同率分散",
    "R4b_clustered": "R4b 同率集中",
}

DEFAULT_SNAPSHOT = Path("runs/acquisition/controlled-sparse-v1")
DEFAULT_MANIFEST = Path("runs/main2/external-gold/s23_controlled_groups_manifest.csv")
DEFAULT_OUT = Path("runs/main2/controlled-sparse-eval")
DEFAULT_FIG_DEST = Path("docs/experiments/main2/external-gold/figures")
E16_DIR = Path("runs/e16-bucket-criteria/active_e02_semceb")
E17_DIR = Path("runs/e17-operator-structure")


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["WenQuanYi Micro Hei", "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _platt(p: np.ndarray, a: float, b: float) -> np.ndarray:
    clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    return expit(a * logit(clipped) + b)


def _admit_u_bal(probs: np.ndarray) -> np.ndarray:
    r, f, n = OBJECTIVES["U_bal"]
    return (r + n) * probs - f * (1.0 - probs) >= -1e-15


def evaluate_group_structure(
    *,
    kind: str,
    groups_df: pd.DataFrame,
    s0_map: dict[str, dict[str, Any]],
    grp_obs_map: dict[tuple[str, ...], dict[str, Any]],
    y_map: dict[str, int],
    cluster_map: dict[str, str],
    op: str,
    tier_rate_steady: float,
    s0_platt: tuple[float, float],
    s1_threshold: float = 0.5,
    s2_theta0: float = 0.90,
    s2_theta1: float = 0.95,
    n_boot: int = 1000,
    boot_seed: int = 20261213,
    epsilon: float = 0.01,
) -> dict[str, Any]:
    """Evaluate S1 or S2 against exact same-domain S0 on a list of disjoint groups."""
    member_lists = [tuple(str(s).split("|")) for s in groups_df["member_ids"]]
    all_ids = [m for mems in member_lists for m in mems]
    n_items = len(all_ids)
    n_groups = len(member_lists)
    assert len(set(all_ids)) == n_items, "duplicate member inside regime workload"

    y = np.array([y_map[cid] for cid in all_ids], dtype=int)
    s0_raw = np.array([float(s0_map[cid]["prob_true"]) for cid in all_ids], dtype=float)
    s0_cal = _platt(s0_raw, *s0_platt)
    base_pred = _admit_u_bal(s0_cal)

    s0_toks = np.array([int(s0_map[cid]["prompt_tokens"]) for cid in all_ids], dtype=float)
    s0_cost_steady = s0_toks * tier_rate_steady / 1e6
    s0_cost_raw = np.array(
        [int(s0_map[cid]["prompt_tokens"]) * float(s0_map[cid]["rate"]) / 1e6 for cid in all_ids],
        dtype=float,
    )
    base_cost_steady = float(s0_cost_steady.sum())
    base_cost_raw = float(s0_cost_raw.sum())

    # Group-level arrays
    follow_item = np.zeros(n_items, dtype=bool)
    grp_tok_sum = 0.0
    grp_cost_steady = 0.0
    grp_cost_raw = 0.0

    n_empty_g = 0
    n_nonempty_g = 0
    n_pos1_g = 0
    n_closed_g = 0
    n_empty_open = 0
    n_false_close_g = 0
    n_false_close_pos = 0
    n_single_verify_g = 0
    n_single_verify_nonempty = 0
    n_witness_hit_nonempty = 0
    n_single_verify_pos1 = 0
    n_witness_hit_pos1 = 0
    n_witness_missed_pos = 0

    pos_idx = 0
    for mems in member_lists:
        m = len(mems)
        idx_slice = slice(pos_idx, pos_idx + m)
        g_y = y[idx_slice]
        g_pos = int(g_y.sum())
        if g_pos == 0:
            n_empty_g += 1
        else:
            n_nonempty_g += 1
        if g_pos == 1:
            n_pos1_g += 1

        obs = grp_obs_map[mems]
        gtok = float(obs["prompt_tokens"])
        grp_tok_sum += gtok
        grp_cost_steady += gtok * tier_rate_steady / 1e6
        grp_cost_raw += gtok * float(obs["rate"]) / 1e6

        if kind == "S1":
            p_pos = float(obs["p_group_positive"])
            if p_pos >= s1_threshold:
                follow_item[idx_slice] = True
                if g_pos == 0:
                    n_empty_open += 1
            else:
                n_closed_g += 1
                if g_pos > 0:
                    n_false_close_g += 1
                    n_false_close_pos += g_pos
        elif kind == "S2":
            probs = [float(x) for x in obs["choice_probs"]]
            s_0 = probs[0]
            best_i = int(np.argmax(probs))
            if best_i == 0 and s_0 > s2_theta0:
                n_closed_g += 1
                if g_pos > 0:
                    n_false_close_g += 1
                    n_false_close_pos += g_pos
            elif 1 <= best_i <= m and (s_0 + probs[best_i]) >= s2_theta1:
                chosen = best_i - 1
                follow_item[pos_idx + chosen] = True
                n_single_verify_g += 1
                if g_pos == 0:
                    n_empty_open += 1
                else:
                    n_single_verify_nonempty += 1
                    hit = int(g_y[chosen] == 1)
                    n_witness_hit_nonempty += hit
                    n_witness_missed_pos += g_pos - hit
                    if g_pos == 1:
                        n_single_verify_pos1 += 1
                        n_witness_hit_pos1 += hit
            else:
                follow_item[idx_slice] = True
                if g_pos == 0:
                    n_empty_open += 1
        else:
            raise ValueError(f"Unsupported kind {kind}")
        pos_idx += m

    pred = follow_item & base_pred
    total_cost_steady = grp_cost_steady + float(s0_cost_steady[follow_item].sum())
    total_cost_raw = grp_cost_raw + float(s0_cost_raw[follow_item].sum())
    cr_steady = total_cost_steady / base_cost_steady
    cr_raw = total_cost_raw / base_cost_raw

    r_w, f_w, n_w = OBJECTIVES["U_bal"]
    s0_tp = int((base_pred & (y == 1)).sum())
    s0_fp = int((base_pred & (y == 0)).sum())
    s0_fn = int((~base_pred & (y == 1)).sum())
    s0_u = (r_w * s0_tp - f_w * s0_fp - n_w * s0_fn) / n_items

    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    u_bal = (r_w * tp - f_w * fp - n_w * fn) / n_items

    delta_item = (pred.astype(int) - base_pred.astype(int)) * (3 * y - 1)
    if op == "join":
        clusters = [cluster_map[cid] for cid in all_ids]
    else:
        clusters = [g_idx for g_idx, mems in enumerate(member_lists) for _ in mems]
    ci = paired_cluster_bootstrap(
        clusters, delta_item.astype(float), np.zeros(n_items, dtype=float), n_boot=n_boot, seed=boot_seed
    )

    n_pos = int(y.sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    recall = tp / n_pos if n_pos > 0 else np.nan
    s0_precision = s0_tp / (s0_tp + s0_fp) if (s0_tp + s0_fp) > 0 else np.nan
    s0_recall = s0_tp / n_pos if n_pos > 0 else np.nan
    passed = bool(ci.low >= -epsilon and cr_steady < 1.0 - 1e-9)

    return {
        "n_groups": n_groups,
        "n_items": n_items,
        "n_pos": n_pos,
        "realized_prevalence": n_pos / n_items,
        "tok_ratio_vs_member_s0": grp_tok_sum / float(s0_toks.sum()),
        "base_cost_steady": base_cost_steady,
        "total_cost_steady": total_cost_steady,
        "cr_steady": cr_steady,
        "cr_raw_measured": cr_raw,
        "s0_u_bal": s0_u,
        "u_bal": u_bal,
        "du": float(ci.difference),
        "ci_lo": float(ci.low),
        "ci_hi": float(ci.high),
        "passed": passed,
        "s0_tp": s0_tp,
        "s0_fp": s0_fp,
        "s0_fn": s0_fn,
        "s0_precision": s0_precision,
        "s0_recall": s0_recall,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "open_group_rate": (n_groups - n_closed_g) / n_groups,
        "closed_group_rate": n_closed_g / n_groups,
        "empty_open_rate": n_empty_open / n_empty_g if n_empty_g else np.nan,
        "false_close_group_rate": n_false_close_g / n_nonempty_g if n_nonempty_g else np.nan,
        "false_close_item_rate": n_false_close_pos / n_pos if n_pos else np.nan,
        "s2_single_verify_rate": n_single_verify_g / n_groups if kind == "S2" else 0.0,
        "s2_witness_hit_rate": (
            n_witness_hit_nonempty / n_single_verify_nonempty if n_single_verify_nonempty else np.nan
        ),
        "s2_single_pos_hit_rate": (
            n_witness_hit_pos1 / n_single_verify_pos1 if n_single_verify_pos1 else np.nan
        ),
        "s2_witness_missed_pos": n_witness_missed_pos,
        "fallback_item_rate": float(follow_item.mean()),
    }


def _select_regime_groups(pool_df: pd.DataFrame, k: int, regime: str) -> pd.DataFrame:
    spec = REGIME_SPEC[k][regime]
    parts = []
    for stratum, cnt in spec.items():
        if cnt <= 0:
            continue
        sub = pool_df[pool_df["stratum"] == stratum]
        if len(sub) < cnt:
            raise ValueError(f"Insufficient supply for k={k} {regime} {stratum}: {len(sub)} < {cnt}")
        parts.append(sub.iloc[:cnt])
    return pd.concat(parts, ignore_index=True)


def run_evaluation(
    snapshot_dir: Path = DEFAULT_SNAPSHOT,
    manifest_path: Path = DEFAULT_MANIFEST,
    out_dir: Path = DEFAULT_OUT,
    fig_dest: Path = DEFAULT_FIG_DEST,
) -> dict[str, Any]:
    snap = Snapshot(snapshot_dir)
    snap.verify()
    cman = pd.read_csv(manifest_path)
    e16_rates = read_rates(E16_DIR / "cost_ledger.jsonl", "task_segment")

    tasks = sorted(cman["task"].unique())
    rows_primary: list[dict[str, Any]] = []
    rows_sens: list[dict[str, Any]] = []

    for task in tasks:
        t_man = cman[cman["task"] == task].copy()
        op = str(t_man["op"].iloc[0])
        test_meta = load_manifest(E16_DIR, E17_DIR, task, "test")
        y_map = {str(r["candidate_id"]): int(r["label"]) for r in test_meta}
        cluster_map = {str(r["candidate_id"]): str(r["group_id"]) for r in test_meta}

        # Index snapshot rows for this task
        s0_by_tier: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in ALL_TIERS}
        grp_by_key: dict[tuple[str, str, int], dict[tuple[str, ...], dict[str, Any]]] = {}
        for row in snap.rows(task):
            if row["split"] != "test":
                continue
            tier = row["tier"]
            st = row["structure"]
            if st == "S0":
                s0_by_tier[tier][row["candidate_id"]] = row
            elif st in ("S1", "S2"):
                grp_by_key.setdefault((tier, st, int(row["requested_k"])), {})[
                    tuple(row["member_item_ids"])
                ] = row

        # Precompute cal-fitted S0 Platt params per tier
        s0_platt_by_tier = {
            tier: frozen_s0(E16_DIR, E17_DIR, task, tier)[3:] for tier in ALL_TIERS
        }

        for k in (4, 8):
            pool_k = t_man[t_man["k"] == k].reset_index(drop=True)
            for regime in REGIME_SPEC[k]:
                reg_df = _select_regime_groups(pool_k, k, regime)
                for tier in ALL_TIERS:
                    for kind in ("S1", "S2"):
                        res = evaluate_group_structure(
                            kind=kind,
                            groups_df=reg_df,
                            s0_map=s0_by_tier[tier],
                            grp_obs_map=grp_by_key[(tier, kind, k)],
                            y_map=y_map,
                            cluster_map=cluster_map,
                            op=op,
                            tier_rate_steady=float(e16_rates[tier]),
                            s0_platt=s0_platt_by_tier[tier],
                        )
                        rows_primary.append(
                            {
                                "task": task,
                                "op": op,
                                "tier": tier,
                                "k": k,
                                "regime": regime,
                                "structure": kind,
                            }
                            | res
                        )

                    # Compact sensitivity check on 4B (and 9B) for S1 thresholds & S2 thresholds
                    if tier in ("tdec_4b", "tdec_9b"):
                        for thr in (0.1, 0.2, 0.35, 0.5, 0.7, 0.9):
                            r_s1 = evaluate_group_structure(
                                kind="S1",
                                groups_df=reg_df,
                                s0_map=s0_by_tier[tier],
                                grp_obs_map=grp_by_key[(tier, "S1", k)],
                                y_map=y_map,
                                cluster_map=cluster_map,
                                op=op,
                                tier_rate_steady=float(e16_rates[tier]),
                                s0_platt=s0_platt_by_tier[tier],
                                s1_threshold=thr,
                                n_boot=300,
                            )
                            rows_sens.append(
                                {
                                    "task": task,
                                    "tier": tier,
                                    "k": k,
                                    "regime": regime,
                                    "structure": "S1",
                                    "param": f"thr={thr}",
                                    "cr_steady": r_s1["cr_steady"],
                                    "du": r_s1["du"],
                                    "ci_lo": r_s1["ci_lo"],
                                    "passed": r_s1["passed"],
                                    "recall": r_s1["recall"],
                                    "false_close_item_rate": r_s1["false_close_item_rate"],
                                }
                            )
                        for t0, t1 in ((0.7, 0.85), (0.8, 0.90), (0.9, 0.95), (0.95, 0.99)):
                            r_s2 = evaluate_group_structure(
                                kind="S2",
                                groups_df=reg_df,
                                s0_map=s0_by_tier[tier],
                                grp_obs_map=grp_by_key[(tier, "S2", k)],
                                y_map=y_map,
                                cluster_map=cluster_map,
                                op=op,
                                tier_rate_steady=float(e16_rates[tier]),
                                s0_platt=s0_platt_by_tier[tier],
                                s2_theta0=t0,
                                s2_theta1=t1,
                                n_boot=300,
                            )
                            rows_sens.append(
                                {
                                    "task": task,
                                    "tier": tier,
                                    "k": k,
                                    "regime": regime,
                                    "structure": "S2",
                                    "param": f"t0={t0},t1={t1}",
                                    "cr_steady": r_s2["cr_steady"],
                                    "du": r_s2["du"],
                                    "ci_lo": r_s2["ci_lo"],
                                    "passed": r_s2["passed"],
                                    "recall": r_s2["recall"],
                                    "false_close_item_rate": r_s2["false_close_item_rate"],
                                }
                            )

    df_prim = pd.DataFrame(rows_primary)
    df_sens = pd.DataFrame(rows_sens)

    # Compute per-cell winner (among S0, S1, S2 under frozen pass criterion: passed & min cr_steady)
    piv_rows: list[dict[str, Any]] = []
    for (task, op, tier, k, regime), g in df_prim.groupby(["task", "op", "tier", "k", "regime"], sort=True):
        s1 = g[g["structure"] == "S1"].iloc[0]
        s2 = g[g["structure"] == "S2"].iloc[0]
        cands = [(1.0, "S0")]
        if bool(s1["passed"]):
            cands.append((float(s1["cr_steady"]), "S1"))
        if bool(s2["passed"]):
            cands.append((float(s2["cr_steady"]), "S2"))
        best_cr, winner = min(cands)
        piv_rows.append(
            {
                "task": task,
                "op": op,
                "tier": tier,
                "k": k,
                "regime": regime,
                "realized_prevalence": float(s1["realized_prevalence"]),
                "s1_tok_ratio": float(s1["tok_ratio_vs_member_s0"]),
                "s2_tok_ratio": float(s2["tok_ratio_vs_member_s0"]),
                "s1_cr": float(s1["cr_steady"]),
                "s2_cr": float(s2["cr_steady"]),
                "s1_du": float(s1["du"]),
                "s2_du": float(s2["du"]),
                "s1_ci_lo": float(s1["ci_lo"]),
                "s2_ci_lo": float(s2["ci_lo"]),
                "s1_passed": bool(s1["passed"]),
                "s2_passed": bool(s2["passed"]),
                "s0_recall": float(s1["s0_recall"]),
                "s1_recall": float(s1["recall"]),
                "s2_recall": float(s2["recall"]),
                "s1_false_close_item_rate": float(s1["false_close_item_rate"]),
                "s2_false_close_item_rate": float(s2["false_close_item_rate"]),
                "s2_single_verify_rate": float(s2["s2_single_verify_rate"]),
                "s2_witness_hit_rate": float(s2["s2_witness_hit_rate"]),
                "winner": winner,
                "best_cr": best_cr,
            }
        )
    df_cells = pd.DataFrame(piv_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dest.mkdir(parents=True, exist_ok=True)
    df_prim.to_csv(out_dir / "s23_r1_r4_outcomes.csv", index=False)
    df_cells.to_csv(out_dir / "s23_r1_r4_cells.csv", index=False)
    df_sens.to_csv(out_dir / "s23_r1_r4_sensitivity.csv", index=False)

    # Render editorial figure
    _plot_r1_r4(df_cells, fig_dest / "s23-r1-r4-regimes.png")

    win_counts = df_cells["winner"].value_counts().to_dict()
    by_regime = (
        df_cells.groupby("regime")
        .agg(
            cells=("winner", "size"),
            s0_wins=("winner", lambda s: int((s == "S0").sum())),
            s1_wins=("winner", lambda s: int((s == "S1").sum())),
            s2_wins=("winner", lambda s: int((s == "S2").sum())),
            s1_passed=("s1_passed", "sum"),
            s2_passed=("s2_passed", "sum"),
            mean_s1_cr=("s1_cr", "mean"),
            mean_s2_cr=("s2_cr", "mean"),
        )
        .reset_index()
    )
    by_regime.to_csv(out_dir / "s23_r1_r4_summary_by_regime.csv", index=False)

    manifest_out = {
        "experiment": "main2_s23_controlled_sparse_r1_r4",
        "snapshot": str(snapshot_dir),
        "snapshot_version": snap.version,
        "manifest_sha256": _sha256(manifest_path),
        "total_cells": len(df_cells),
        "winner_counts": {k: int(win_counts.get(k, 0)) for k in ("S0", "S1", "S2")},
        "s1_passed_total": int(df_cells["s1_passed"].sum()),
        "s2_passed_total": int(df_cells["s2_passed"].sum()),
        "digests": {
            str(out_dir / fn): _sha256(out_dir / fn)
            for fn in (
                "s23_r1_r4_outcomes.csv",
                "s23_r1_r4_cells.csv",
                "s23_r1_r4_sensitivity.csv",
                "s23_r1_r4_summary_by_regime.csv",
            )
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest_out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest_out, indent=2, ensure_ascii=False))
    return manifest_out


def _plot_r1_r4(df_cells: pd.DataFrame, dest: Path) -> None:
    _configure_matplotlib()
    tasks = ["biodex_reaction", "esci_exact", "movie_negative", "fever_supports"]
    regimes = ["R1_empty_dom", "R2_single_heavy", "R3_multi_heavy", "R4a_dispersed", "R4b_clustered"]
    short_reg = ["R1\n空组占优", "R2\n单正例多", "R3\n多正例多", "R4a\n同率分散", "R4b\n同率集中"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=180, sharex=True, sharey=False)
    fig.subplots_adjust(hspace=0.32, wspace=0.20, top=0.88, bottom=0.14)

    for ax, task in zip(axes.flat, tasks, strict=True):
        sub = df_cells[(df_cells["task"] == task) & (df_cells["tier"] == "tdec_4b")]
        x = np.arange(len(regimes))
        w = 0.19
        for offset, (k_val, struct, col, lbl, hatch) in enumerate(
            [
                (4, "S1", "#0f766e", "S1 (k=4)", ""),
                (8, "S1", "#14b8a6", "S1 (k=8)", "//"),
                (4, "S2", "#b45309", "S2 (k=4)", ""),
                (8, "S2", "#f59e0b", "S2 (k=8)", "//"),
            ]
        ):
            vals = []
            passed = []
            for reg in regimes:
                row = sub[(sub["k"] == k_val) & (sub["regime"] == reg)].iloc[0]
                vals.append(float(row[f"{struct.lower()}_cr"]))
                passed.append(bool(row[f"{struct.lower()}_passed"]))
            xpos = x + (offset - 1.5) * w
            bars = ax.bar(xpos, vals, width=w * 0.92, color=col, hatch=hatch, edgecolor="white", label=lbl)
            for b, v, ok in zip(bars, vals, passed, strict=True):
                if ok:
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        v + 0.025,
                        "★",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        color="#0f172a",
                    )
        ax.axhline(1.0, color="#64748b", linestyle="--", linewidth=1.1, zorder=0)
        ax.set_title(TASK_LABELS[task], fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(short_reg, fontsize=9)
        ax.set_ylabel("稳态成本比 (相对同档 S0)", fontsize=9.5)
        ax.set_ylim(0, max(1.9, sub[["s1_cr", "s2_cr"]].max().max() + 0.2))
        ax.grid(axis="y", alpha=0.55)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.02),
    )
    fig.suptitle(
        "§2.3 受控稀疏主组池 R1–R4b 结构成本比对比（4B 代表档；★ 表示通过 ΔU 下界 ≥ −0.01 且成本 < S0）",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate §2.3 controlled sparse R1–R4b workloads.")
    ap.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fig-dest", type=Path, default=DEFAULT_FIG_DEST)
    args = ap.parse_args()
    run_evaluation(args.snapshot, args.manifest, args.out, args.fig_dest)


if __name__ == "__main__":
    main()
