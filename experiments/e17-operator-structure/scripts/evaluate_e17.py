#!/usr/bin/env python3
"""E17 evaluation: structure usability (Q1), tier reordering (Q2), negative controls (Q3).

CPU only. Reads E16 pointwise predictions (the S0 baseline and the fallback cost
source) plus E17 structure outputs, and writes:

  metrics_cal.csv / metrics_test.csv   per (task, bucket, k, tier, structure, policy)
  contrasts_q1.csv                     structure vs S0, same tier, paired CI
  contrasts_q2.csv                     tier-pair interaction contrasts
  prefill_curve.json                   measured cost growth vs input length
  cost_recheck.json                    E16 rate-based recheck (README §7)
  REPORT.md                            narrative with the frozen decision rule applied

Thresholds are selected on `cal` and frozen before `test` is touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from src import costs as C  # noqa: E402
from src import slices as SL  # noqa: E402
from src import structures as ST  # noqa: E402

DEFAULT_CONFIG = EXP_DIR / "config" / "default.yaml"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_s0(cfg: dict[str, Any], tiers: list[str]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """E16 pointwise rows keyed by (tier, task_id, candidate_id)."""
    pred_dir = SL.resolve_path(cfg, "e16_predictions_dir")
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for tier in tiers:
        for f in sorted((pred_dir / tier).glob("*.jsonl")):
            for r in load_jsonl(f):
                if r.get("invalid"):
                    continue
                out[(tier, str(r["task_id"]), str(r["candidate_id"]))] = {"prob_true": r["prob_true"], "prompt_tokens": r["prompt_tokens"]}
    return out


def lambda_star(
    u_cheap: np.ndarray, c_cheap: np.ndarray, u_strong: np.ndarray, c_strong: np.ndarray,
) -> float | None:
    """Price at which the cheapest-to-strongest pointwise upgrade is exactly break-even.

    Evaluating every structure at this price puts quality and cost on one scale
    without inventing a currency: it is the slice's own measured exchange rate.
    """
    du = float(u_strong.mean() - u_cheap.mean())
    dc = float(c_strong.mean() - c_cheap.mean())
    if dc <= 0 or du <= 0:
        return None
    return du / dc


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def replay_arrays(rows, tier, task_models, s0, rate0, rate_s, obj, structure, group_model):
    """One aligned vector for every candidate, including unknowns and mandatory fallbacks."""
    data = defaultdict(list)
    tau = C.bayes_threshold(obj)
    for r in rows:
        grouped = "group_key" in r
        members = r["member_item_ids"] if grouped else [r["candidate_id"]]
        labels = r["member_labels"] if grouped else [r["label"]]
        task = r["task_id"]
        size = len(members)
        missing = r["invalid"] or r["overflow"] or (grouped and size == 1)
        structure_cost = 0. if r["overflow"] and structure != "S4_score_1d" else C.item_card_ms(r["prompt_tokens"], rate_s)
        key = "direct"
        confidence = 0.
        p_any_pos = 0.
        pred = [0] * size
        if not missing:
            if structure == "S1_group_existence":
                confidence = float(C.apply_platt(C._logit([r["p_group_positive"]]), group_model)[0])
            elif structure == "S2_count_witness":
                decoded = r["decoded"]
                key = decoded["argmax_key"]
                p_any_pos = float(decoded["p_any_positive"])
                if key.startswith("only_"):
                    pos = decoded["witness_index"]
                    confidence = decoded["p_only"][pos]
                    pred[pos] = 1
                missing = key == "multi"
            else:
                prob = r["prob_true"] if structure == "S3_field_truncation" else r["score_level"]
                prob = float(C.apply_platt(C._logit([prob]), group_model)[0])
                pred = [int(prob >= tau)]
                confidence = abs(prob - tau)
                missing = bool(r.get("residual", False))
        ek = r.get("entity_keys") if not grouped else None
        has_dyadic = isinstance(ek, list) and len(ek) == 2
        for i, cid in enumerate(members):
            base = s0[tier, task, str(cid)]
            p0 = float(C.apply_platt(C._logit([base["prob_true"]]), task_models[tier, task])[0])
            y = labels[i]
            base_dec = int(p0 >= tau)
            data["u0"].append(C.item_utility(y, base_dec, obj) if y is not None else 0.)
            data["u_direct"].append(C.item_utility(y, pred[i], obj) if y is not None else 0.)
            data["known"].append(y is not None)
            data["c0"].append(C.item_card_ms(base["prompt_tokens"], rate0))
            data["cost"].append(structure_cost / size)
            data["clusters"].append(r["shared_group_id"] if grouped else str(r["group_id"]))
            data["entity_left"].append(str(ek[0]) if has_dyadic else "")
            data["entity_right"].append(str(ek[1]) if has_dyadic else "")
            data["id"].append((task, str(cid)))
            data["forced"].append(missing)
            data["only"].append(key.startswith("only_"))
            data["is_none"].append(key == "none")
            data["p_any_pos"].append(p_any_pos)
            data["confidence"].append(confidence)
    return {k: np.asarray(v) for k, v in data.items()}


def _run_paired_bootstrap(
    item_meta: dict[str, np.ndarray],
    val_a: np.ndarray,
    val_b: np.ndarray,
    n_boot: int,
    alpha: float,
    seed: int,
) -> tuple[dict[str, float], str]:
    """Use dyadic entity-level bootstrap on self-join pair slices, else one-way cluster."""
    el = item_meta.get("entity_left")
    er = item_meta.get("entity_right")
    if el is not None and er is not None and len(el) and bool(el[0]) and bool(set(el) & set(er)):
        return C.paired_dyadic_bootstrap(el, er, val_a, val_b, n_boot, alpha, seed), "dyadic_entity"
    return C.paired_cluster_bootstrap(item_meta["clusters"], val_a, val_b, n_boot, alpha, seed), "one_way_cluster"


def execute(data, structure, param):
    fb = data["forced"].copy()
    if structure == "S1_group_existence":
        fb |= data["confidence"] >= param
    elif structure == "S2_count_witness":
        only_thr, none_thr = param
        fb |= data["only"] & (data["confidence"] < only_thr)
        if none_thr < 1.0:
            fb |= data["is_none"] & (data["p_any_pos"] >= none_thr)
    elif structure == "S3_field_truncation":
        fb |= data["confidence"] < param
    return np.where(fb, data["u0"], data["u_direct"]), data["cost"] + fb * data["c0"], fb


def _format_param(structure: str, param: Any) -> Any:
    if structure == "S2_count_witness" and isinstance(param, tuple):
        return f"only={param[0]:.2f}|none={param[1]:.2f}"
    return param


def calibrator(rows, structure):
    scores, labels = [], []
    for r in rows:
        if r["invalid"] or r["overflow"]:
            continue
        if structure == "S1_group_existence":
            prob, y = r["p_group_positive"], r["group_label"]
        elif structure == "S3_field_truncation":
            prob, y = r["prob_true"], r["label"]
        elif structure == "S4_score_1d":
            prob, y = r["score_level"], r["label"]
        else:
            break
        if prob is not None and y is not None:
            scores.append(prob)
            labels.append(y)
    return C.fit_platt(C._logit(scores), labels)


def expected_cells(run_dir, structure):
    grouped = structure in ("S1_group_existence", "S2_count_witness")
    subdir = "groups" if grouped else "items"
    pattern = "*.parquet" if grouped else f"*__{structure}.parquet"
    key = "group_key" if grouped else "candidate_id"
    paths = sorted((run_dir / "sample_manifest" / subdir).glob(pattern))
    expected = set()
    for path in paths:
        df = pd.read_parquet(path, columns=["task_id", key])
        expected.update(zip(df["task_id"], df[key]))
    if not expected:
        raise ValueError(f"Manifest has no candidates for {structure}")
    return expected, key


def evaluate(cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    tiers = list(cfg["active_tiers"])
    for tier, settings in cfg["models"].items():
        if (settings.get("conditional") and tier not in tiers
                and (run_dir / "predictions" / tier).exists()):
            tiers.insert(-1, tier)
    rates0 = C.tier_rates_card_sec_per_1m(SL.resolve_path(cfg, "e16_cost_ledger"))
    rates = C.tier_rates_card_sec_per_1m(run_dir / "cost_ledger.jsonl", "structure_segment")
    seg_rates = C.segment_rates_card_sec_per_1m(run_dir / "cost_ledger.jsonl", "structure_segment")
    s0 = load_s0(cfg, tiers)
    manifest_tasks = json.loads((run_dir / "sample_manifest" / "tasks.json").read_text(encoding="utf-8"))
    meta_by_st_task: dict[tuple[str, str], dict[str, Any]] = {}
    for mt in manifest_tasks:
        st_name = mt.get("structure")
        if st_name:
            meta_by_st_task[(st_name, mt["task_id"])] = mt

    labels = {}
    for task in SL.load_e16_tasks(cfg):
        path = SL.resolve_path(cfg, "e16_manifest_dir") / task["parquet_relpath"]
        df = pd.read_parquet(path, columns=["candidate_id", "split", "label"])
        labels[task["id"]] = list(df.loc[df.split.eq("cal") & df.label.notna(), ["candidate_id", "label"]].itertuples(index=False, name=None))
    # Prevent S0 calibration leakage on tasks using an E17 internal entity-disjoint split.
    for ipath in sorted((run_dir / "sample_manifest" / "items").glob("*.parquet")):
        idf = pd.read_parquet(ipath)
        if "split_scheme" in idf.columns and (idf["split_scheme"] == "internal_entity_disjoint").any():
            tid = str(idf["task_id"].iloc[0])
            cal_sub = idf[idf["split"].eq("cal") & idf["label"].notna()]
            labels[tid] = [(str(r.candidate_id), int(r.label)) for r in cal_sub.itertuples(index=False)]
    models = {}
    for tier in tiers:
        for task, local in labels.items():
            sources = [task] if local else [q for q in labels if q.startswith("semceb_")]
            probs, ys = [], []
            for q in sources:
                for cid, y in labels[q]:
                    base = s0.get((tier, q, cid))
                    if base is not None:
                        probs.append(base["prob_true"])
                        ys.append(y)
            models[tier, task] = C.fit_platt(C._logit(probs), ys)

    def task_cal_lambda(task_id: str, cheap_tier: str, strong_tier: str, obj: dict[str, float]) -> float | None:
        """Task-level S0 cal exchange rate; fallback when a single sparse bucket has ~0 positives."""
        tau = C.bayes_threshold(obj)
        sources = [task_id] if labels.get(task_id) else [q for q in labels if q.startswith("semceb_")]
        u_ch, c_ch, u_st, c_st = [], [], [], []
        for q in sources:
            for cid, y in labels[q]:
                b_ch = s0.get((cheap_tier, q, cid))
                b_st = s0.get((strong_tier, q, cid))
                if b_ch is None or b_st is None:
                    continue
                p_ch = float(C.apply_platt(C._logit([b_ch["prob_true"]]), models[cheap_tier, q])[0])
                p_st = float(C.apply_platt(C._logit([b_st["prob_true"]]), models[strong_tier, q])[0])
                u_ch.append(C.item_utility(int(y), int(p_ch >= tau), obj))
                u_st.append(C.item_utility(int(y), int(p_st >= tau), obj))
                c_ch.append(C.item_card_ms(b_ch["prompt_tokens"], rates0[cheap_tier]))
                c_st.append(C.item_card_ms(b_st["prompt_tokens"], rates0[strong_tier]))
        if not u_ch:
            return None
        return lambda_star(np.asarray(u_ch), np.asarray(c_ch), np.asarray(u_st), np.asarray(c_st))

    results = {
        "cal": [], "test": [], "q1": [], "q2": [],
        "e16_rates": rates0, "e17_rates": rates,
        "e17_segment_rates": {f"{t}|{s}|{q}|k{k}": v for (t, s, q, k), v in sorted(seg_rates.items())},
    }
    samples = defaultdict(list)
    probe_file = run_dir / "probe_verdicts.json"
    unavailable = {(v["tier"], v["structure"]) for v in
                   (json.loads(probe_file.read_text())["verdicts"] if probe_file.exists() else [])
                   if not v["usable"]}
    for structure in ST.STRUCTURE_IDS[1:]:
        expected, key = expected_cells(run_dir, structure)
        active = [t for t in tiers if (t, structure) not in unavailable and
                  (t in cfg["active_tiers"] or (run_dir / "predictions" / t / structure).exists())]
        if not active:
            continue
        cells = defaultdict(lambda: defaultdict(list))
        for tier in active:
            directory = run_dir / "predictions" / tier / structure
            seen = set()
            for path in sorted(directory.glob("*.jsonl")):
                for r in load_jsonl(path):
                    uid = (r["task_id"], r[key])
                    if uid in seen:
                        raise ValueError(f"Duplicate {tier}/{structure}/{uid}")
                    seen.add(uid)
                    cell = (r["task_id"], r.get("bucket_id", ""), r.get("requested_k", 0), r["split"])
                    cells[cell][tier].append(r)
                    if r.get("elapsed_s", 0) > 0 and not r["overflow"]:
                        samples[tier].append((r["prompt_tokens"], 1000 * r["elapsed_s"]))
            needed = expected
            if tier not in cfg["active_tiers"]:
                collected_tasks = {task for task, _ in seen}
                needed = {uid for uid in expected if uid[0] in collected_tasks}
            if seen != needed:
                raise ValueError(f"{tier}/{structure}: {len(needed-seen)} missing, {len(seen-needed)} unexpected")
            for cell in cells.values():
                if tier in cell:
                    cell[tier].sort(key=lambda r: r[key])

        s2_only_grid = cfg["fallback_policy"]["s2_only_i_trust_threshold"]
        s2_none_grid = cfg["fallback_policy"].get("s2_none_fallback_threshold", [1.0])
        params = {
            "S1_group_existence": cfg["fallback_policy"]["s1_group_positive_threshold"],
            "S2_count_witness": [(float(o), float(n)) for o in s2_only_grid for n in s2_none_grid],
            "S3_field_truncation": cfg["fallback_policy"]["s3_uncertainty_band"],
            "S4_score_1d": [0.],
        }[structure]
        for (task, bucket, k, split), target in sorted(cells.items()):
            active = [t for t in tiers if t in target]
            train = cells.get((task, bucket, k, "cal"))
            if train is None:
                # Query-held-out SemCEB; use only development queries for this action.
                train = {t: [r for (q, _, size, sp), by_t in cells.items()
                             if sp == "cal" and (q == task or (task.startswith("semceb_") and q.startswith("semceb_")))
                             and size == k and t in by_t
                             for r in by_t[t]] for t in active}
            if any(not train[t] for t in active if t not in cfg["active_tiers"]):
                raise ValueError(f"Conditional tier for {task} also requires SemCEB cal tasks for {structure}")
            if not train[active[0]]:
                raise ValueError(f"No cal observations for {task}/{structure}/{k}")
            mt_info = meta_by_st_task.get((structure, task), {})
            score_regime = mt_info.get("score_regime") or ""
            split_scheme = mt_info.get("split_scheme") or "e16_frozen"
            for name, obj in cfg["objectives"].items():
                dev, ev = {}, {}
                rate_used: dict[str, tuple[float, str]] = {}
                for t in active:
                    model = calibrator(train[t], structure)
                    seg_key = (t, structure, task, int(k or 0))
                    if seg_key in seg_rates:
                        r_s, r_src = seg_rates[seg_key], "segment"
                    else:
                        r_s, r_src = rates[t], "tier_fallback"
                    rate_used[t] = (r_s, r_src)
                    args = (t, models, s0, rates0[t], r_s, obj, structure, model)
                    dev[t] = replay_arrays(train[t], *args)
                    ev[t] = dev[t] if target[t] is train[t] else replay_arrays(target[t], *args)
                cheap, strong = dev[active[0]], dev[active[-1]]
                lam = lambda_star(cheap["u0"], cheap["c0"], strong["u0"], strong["c0"])
                if lam is not None:
                    source = "cal_ladder"
                else:
                    lam = task_cal_lambda(task, active[0], active[-1], obj)
                    source = "task_cal_ladder" if lam is not None else "degenerate_cal_ladder_quality_only"
                lam = lam or 0.
                nets, items = {}, {}
                for t in active:
                    d = dev[t]
                    def value(param):
                        u, c, _ = execute(d, structure, param)
                        return u.sum() - lam * c.sum()
                    best = max(params, key=value)
                    a = ev[t]
                    if not np.array_equal(a["id"], ev[active[0]]["id"]):
                        raise ValueError("Tier member order mismatch")
                    u, c, fb = execute(a, structure, best)
                    n, known = len(u), int(a["known"].sum())
                    # Normalize additive utility and all costs per labeled candidate.
                    denom = max(1, known)
                    n0 = (a["u0"] - lam*a["c0"]) * n/denom
                    ns = (u - lam*c) * n/denom
                    nets[t] = {"n0": n0, "nS": ns}
                    items[t] = {
                        "clusters": a["clusters"],
                        "entity_left": a["entity_left"],
                        "entity_right": a["entity_right"],
                    }
                    info = {"structure": structure, "task_id": task, "family": task.split("_")[0],
                            "bucket_id": bucket, "k": k, "tier": t, "objective": name,
                            "score_regime": score_regime, "split_scheme": split_scheme}
                    r_s_val, r_s_src = rate_used[t]
                    metrics = {**info, "n_items": n, "n_labeled": known,
                               "selected_param": _format_param(structure, best),
                               "n_fallback_items": int(fb.sum()), "fallback_ms": float(a["c0"][fb].sum()),
                               "u_s0": a["u0"].sum()/denom, "u_struct": u.sum()/denom,
                               "c_s0_ms": a["c0"].mean(), "c_struct_ms": c.mean(),
                               "rate_s_card_sec_per_1m": r_s_val, "rate_s_source": r_s_src,
                               "lambda": lam, "lambda_source": source,
                               "cost_ratio": c.sum()/max(1e-12, a["c0"].sum())}
                    results[split].append(metrics)
                    if split == "test" and known:
                        bs, bs_scheme = _run_paired_bootstrap(
                            items[t], ns, n0, cfg["statistics"]["n_boot"],
                            cfg["statistics"]["alpha"], cfg["seed"],
                        )
                        results["q1"].append({**info, "delta_net": bs["diff"], **bs,
                                              "bootstrap_scheme": bs_scheme,
                                              "delta_u": (u-a["u0"]).sum()/denom,
                                              "delta_cost_ms": (c-a["c0"]).mean(),
                                              "lambda": lam, "lambda_source": source,
                                              "usable": bs["ci_lo"] > 0})
                if split == "test" and known:
                    results["q2"].extend(_interaction_contrasts(
                        structure, task, bucket, k, name, active, items, nets, cfg["statistics"]["n_boot"],
                        cfg["statistics"]["alpha"], cfg["seed"]))
    for key in ("q1", "q2"):
        frame = pd.DataFrame(results[key])
        if not frame.empty:
            for _, sub in frame.groupby(["structure", "family"]):
                frame.loc[sub.index, "bh_significant"] = C.benjamini_hochberg(sub["p_two_sided"], cfg["statistics"]["alpha"])
            results[key] = frame.to_dict("records")
    results["prefill_curve"] = {t: C.fit_prefill_curve(v) for t, v in samples.items()}
    return results


def _interaction_contrasts(
    structure, task, bucket, k, obj_name, tiers, tier_items, nets, n_boot, alpha, seed
) -> list[dict[str, Any]]:
    """Q2: does the tier ordering change when the structure changes?

    Tests the interaction  [net_S(A) - net_S(B)] - [net_0(A) - net_0(B)],
    not the argmax, because an argmax flip on its own carries no uncertainty.
    """
    out: list[dict[str, Any]] = []
    item_meta = tier_items[tiers[0]]
    for i, A in enumerate(tiers):
        for B in tiers[i + 1 :]:
            a = nets[A]["nS"] - nets[B]["nS"]
            b = nets[A]["n0"] - nets[B]["n0"]
            bs, bs_scheme = _run_paired_bootstrap(item_meta, a, b, n_boot, alpha, seed)
            best_s0 = max(tiers, key=lambda t: float(nets[t]["n0"].mean()))
            best_st = max(tiers, key=lambda t: float(nets[t]["nS"].mean()))
            out.append({
                "structure": structure, "task_id": task, "family": task.split("_")[0],
                "bucket_id": bucket, "k": k, "objective": obj_name,
                "tier_a": A, "tier_b": B,
                "interaction": bs["diff"], "ci_lo": bs["ci_lo"], "ci_hi": bs["ci_hi"],
                "p_two_sided": bs["p_two_sided"],
                "bootstrap_scheme": bs_scheme,
                "significant": bool(bs["ci_lo"] > 0 or bs["ci_hi"] < 0),
                "best_tier_s0": best_s0, "best_tier_struct": best_st,
                "argmax_flipped": bool(best_s0 != best_st),
            })
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def write_report(cfg: dict[str, Any], run_dir: Path, res: dict[str, Any]) -> None:
    dr = cfg["decision_rule"]
    q1 = pd.DataFrame(res["q1"]) if res["q1"] else pd.DataFrame()
    q2 = pd.DataFrame(res["q2"]) if res["q2"] else pd.DataFrame()
    lines: list[str] = [
        "# E17 评价结果（自动生成，需人工复核后方可写入 docs/）",
        "",
        f"> 生成时间：{datetime.now(timezone.utc).isoformat()}",
        f"> 档位：{', '.join(cfg['active_tiers'])}；27B 未纳入；阈值在 cal 侧选定后冻结，test 仅评价一次。",
        "",
        "## 一、测得速率（card-s / 1M tok）",
        "",
        "| 来源 | " + " | ".join(cfg["active_tiers"]) + " |",
        "|---|" + "---|" * len(cfg["active_tiers"]),
    ]
    for label, rates in (("E16 逐项", res["e16_rates"]), ("E17 结构汇总", res["e17_rates"])):
        lines.append(f"| {label} | " + " | ".join(
            f"{rates.get(t, float('nan')):.2f}" if t in rates else "—" for t in cfg["active_tiers"]) + " |")
    if res.get("e17_segment_rates"):
        lines += [
            "",
            "### 分段实测速率（card-s / 1M tok，按结构×任务×k 独立计费）",
            "",
            "| 档位 | 结构 | 任务 | k | 速率 (card-s/1M tok) |",
            "|---|---|---|---:|---:|",
        ]
        for seg_key, rate_val in sorted(res["e17_segment_rates"].items()):
            t, s, q, k_s = seg_key.split("|")
            lines.append(f"| {t} | {s} | {q} | {k_s[1:]} | {rate_val:.2f} |")

    lines += ["", "## 二、Q1 结构可用性（净效用相对同档 S0）", ""]
    lines += [
        "> `S4_score_1d` 区分三种形态：`entity_reuse_pairwise`（`Q064`，`O(N²)→O(N)` 实体复用，查询内零实体泄漏切分）、`single_entity_ordinal`（`rotowire`，1:1 单实体序数对照）、`non_1d_role_complement`（`Q063`，非一维负对照）。",
        "",
    ]
    if q1.empty:
        lines.append("无结果：缺少结构输出。")
    else:
        main = q1[q1["objective"] == "U_bal"]
        lines += [
            "| 结构 | 任务 | 机制/桶 | k | 档位 | ΔU | Δ成本(ms) | Δ净效用 | 95% CI | λ来源 | 可用 |",
            "|---|---|---|---|---|---:|---:|---:|---|---|---|",
        ]
        for r in main.sort_values("delta_net", ascending=False).itertuples(index=False):
            tag = r.bucket_id or getattr(r, "score_regime", "") or "-"
            lam_src = getattr(r, "lambda_source", "")
            lines.append(
                f"| {r.structure} | {r.task_id} | {tag} | {r.k} | {r.tier} | "
                f"{r.delta_u:+.4f} | {r.delta_cost_ms:+.2f} | {r.delta_net:+.4f} | "
                f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] | {lam_src} | {'是' if r.usable else '否'} |"
            )

    lines += ["", "## 三、Q2 档位换位（交互项）", ""]
    if q2.empty:
        lines.append("无结果。")
    else:
        req_ci = bool(dr["tier_reordering"].get("require_bootstrap_ci_excludes_zero", True))
        min_src = int(dr["tier_reordering"]["min_sources"])
        neg_dense = {
            (str(sl["task_id"]), f"b{b}")
            for sl in cfg["slices"].get("dense_negative_control", [])
            for b in (sl.get("bucket_ids") or [])
        }
        neg_s3 = {str(sl["task_id"]) for sl in cfg["slices"].get("truncation_negative_control", [])}
        neg_s4 = {str(sl["task_id"]) for sl in cfg["slices"].get("score_negative_control", [])}

        def _is_neg_control(r: pd.Series) -> bool:
            if r["structure"] in ("S1_group_existence", "S2_count_witness"):
                b = str(r["bucket_id"]).split("::")[-1] if pd.notna(r["bucket_id"]) else ""
                return (str(r["task_id"]), b) in neg_dense
            if r["structure"] == "S3_field_truncation":
                return str(r["task_id"]) in neg_s3
            if r["structure"] == "S4_score_1d":
                return str(r["task_id"]) in neg_s4
            return False

        def _q2_sig_mask(df_obj: pd.DataFrame) -> pd.Series:
            m = (
                df_obj["argmax_flipped"].astype(bool)
                & df_obj["bh_significant"].astype(bool)
                & df_obj.apply(lambda r: {r.tier_a, r.tier_b} == {r.best_tier_s0, r.best_tier_struct}, axis=1)
            )
            if req_ci:
                m = m & df_obj["significant"].astype(bool)
            return m

        main2 = q2[q2["objective"] == "U_bal"]
        sig = main2[_q2_sig_mask(main2)]
        fams = sorted(set(sig["family"])) if not sig.empty else []
        holds = len(fams) >= min_src
        lines += [
            f"- `U_bal` 显著交互的来源族（BH + CI 不含零）：{fams or '无'}（门槛 {min_src}）",
            f"- **判定：{'换位成立' if holds else '换位不成立'}**",
        ]
        if not holds:
            lines.append(f"- 据冻结判据，结论为：{dr['tier_reordering']['on_fail_conclusion']}")
        lines += [
            "",
            "| 效用目标 | 全切片显著族（BH+CI） | 剔除负对照主测显著族（BH+CI） | 主测满足门槛 |",
            "|---|---|---|---|",
        ]
        for obj_name in cfg["objectives"]:
            sub_o = q2[q2["objective"] == obj_name]
            s_all = sub_o[_q2_sig_mask(sub_o)]
            s_prim = s_all[~s_all.apply(_is_neg_control, axis=1)] if not s_all.empty else s_all
            f_all = sorted(set(s_all["family"])) if not s_all.empty else []
            f_prim = sorted(set(s_prim["family"])) if not s_prim.empty else []
            lines.append(
                f"| `{obj_name}` | {', '.join(f_all) or '无'} ({len(f_all)}) | "
                f"{', '.join(f_prim) or '无'} ({len(f_prim)}) | "
                f"{'是' if len(f_prim) >= min_src else '否'} |"
            )
        lines += [
            "",
            "| 结构 | 任务 | 桶 | 档位对 | 交互 | 95% CI | 显著 | S0 最优档 | 结构最优档 |",
            "|---|---|---|---|---:|---|---|---|---|",
        ]
        for r in main2.sort_values("interaction", key=abs, ascending=False).head(40).itertuples(index=False):
            lines.append(
                f"| {r.structure} | {r.task_id} | {r.bucket_id} | {r.tier_a}/{r.tier_b} | "
                f"{r.interaction:+.4f} | [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] | "
                f"{'是' if r.significant else '否'} | {r.best_tier_s0} | {r.best_tier_struct} |"
            )

    lines += ["", "## 四、并发请求延迟曲线（elapsed_ms ~ c0 + c1·tok + c2·tok²）", "",
              "| 档位 | n | c1 | c2 | R² | 超线性 |", "|---|---:|---:|---:|---:|---|"]
    for t, c in res["prefill_curve"].items():
        lines.append(
            f"| {t} | {int(c['n'])} | {c['c1']:.3e} | {c['c2']:.3e} | {c['r2']:.3f} | "
            f"{'是' if c.get('superlinear') else '否'} |"
        )
    lines += [
        "",
        "> 请求延迟含并发排队。卡秒按结构调用账本的吞吐摊销。",
        "",
        "## 五、4B 条件补跑判定", "",
    ]
    if not q1.empty:
        trig = []
        for (structure, task, bucket, k), sub in q1[q1["objective"] == "U_bal"].groupby(
                ["structure", "task_id", "bucket_id", "k"], dropna=False):
            r2 = sub[sub["tier"] == "tdec_2b"]
            r9 = sub[sub["tier"] == "tdec_9b"]
            if not r2.empty and not r9.empty and float(r2.iloc[0]["ci_hi"]) < 0 < float(r9.iloc[0]["ci_lo"]):
                trig.append(f"{structure} / {task} / {bucket} / k={k}")
        lines.append(f"- 触发门槛档补跑的切片：{trig or '无'}")
        if trig:
            lines.append(f"- 动作：{dr['tier_threshold']['action']}（本协议唯一允许的事后扩跑）")
    lines.append("")
    (run_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="E17 evaluation (CPU only).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args()

    cfg = SL.load_config(args.config)
    run_dir = SL.resolve_path(cfg, "run_dir")
    SL.check_protocol(cfg)
    res = evaluate(cfg, run_dir)

    pd.DataFrame(res["cal"]).to_csv(run_dir / "metrics_cal.csv", index=False)
    pd.DataFrame(res["test"]).to_csv(run_dir / "metrics_test.csv", index=False)
    pd.DataFrame(res["q1"]).to_csv(run_dir / "contrasts_q1.csv", index=False)
    pd.DataFrame(res["q2"]).to_csv(run_dir / "contrasts_q2.csv", index=False)
    (run_dir / "prefill_curve.json").write_text(
        json.dumps(res["prefill_curve"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(cfg, run_dir, res)
    print(f"[eval] wrote metrics and REPORT.md under {run_dir}", flush=True)


if __name__ == "__main__":
    main()
