#!/usr/bin/env python3
"""Phase 3b: Extended scaled-D re-test of OP-17, OP-06, OP-03, OP-02a, OP-10, and OP-01 (Scheme A: 3 local models + Cloud DM).
Strictly D-only (dev_queries & D entities), entity-disjoint D-explore -> D-confirm, using Phase 1 frozen B0 protocols,
with exact Phase 3 verdict rules, paired SGLang cold/warm wall-clock benchmarks, and pool exports for Phase 4c optimizer."""
from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from common import (
    CONFIG,
    RUN_DIR,
    DurableGeminiDMClient,
    DurableSGLangClient,
    apply_platt,
    compute_binary_metrics,
    derive_seed,
    extract_label_probs,
    fit_platt,
    get_d_subsplits,
    load_cloud_ledger,
    load_d_query_items,
    optimal_tau,
    parse_dm_noul,
    per_item_utility,
)
from phase3_retest_operators import verdict_vs_b0cal
from prompts_b0 import (
    build_gemini_dm_payload,
    build_llm_prompt,
    build_tacit_item,
    render_qwen_chat,
)

TORCH_PY = "/home/lzx/projs/textual-view/experiments/semstats-semceb-sf1000/.venv/bin/python"
LOCAL_RUNNER = str(EXP_DIR / "local_gpu_runner.py")
POOL_DIR = RUN_DIR / "phase4" / "scaled_pool"
P3B_DIR = RUN_DIR / "phase3b"

KAPPA = {"qwen35_9b": 1.0, "tacit_9b": 1.0, "qwen38_27b": 3.0, "gemini_dm": 1.5}


def parse_dm_choice(rec: dict[str, Any], qname: str) -> tuple[dict[str, float], int]:
    body = rec["body"]
    ans = body["answers"][qname]
    raw_probs = ans.get("probabilities") or (
        ans["choice"]["probabilities"] if isinstance(ans.get("choice"), dict) else {}
    )
    probs = {str(k): float(v) for k, v in (raw_probs or {}).items()}
    usage = body.get("usage", {})
    toks = int(
        usage.get("total_input_tokens", usage.get("totalInputTokens", usage.get("total_tokens", 0)))
    )
    return probs, toks


def run_tacit_subprocess(items: list[dict[str, Any]], tag: str, batch_size: int = 20) -> list[dict[str, Any]]:
    P3B_DIR.mkdir(parents=True, exist_ok=True)
    inp = P3B_DIR / f"tacit_{tag}_in.json"
    outp = P3B_DIR / f"tacit_{tag}_out.json"
    inp.write_text(json.dumps(items), encoding="utf-8")
    subprocess.run(
        [TORCH_PY, LOCAL_RUNNER, "--task", "tacit", "--input", str(inp), "--output", str(outp), "--batch-size", str(batch_size)],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="2"),
        check=True,
    )
    return json.loads(outp.read_text(encoding="utf-8"))["results"]


# ---------------------------------------------------------------------------
# 1. OP-17: Probabilistic Transitive Closure (Zero Extra Model Calls!)
# ---------------------------------------------------------------------------

def _simulate_active_eq_tc(
    nodes: list[str],
    prob_mat: dict[tuple[str, str], float],
    cost_mat: dict[tuple[str, str], float],
    tau_pos: float,
    tau_neg: float,
    gamma: float = 0.90,
) -> tuple[dict[tuple[str, str], float], set[tuple[str, str]], float]:
    """Active-EQ-TC: cluster-representative equivalence closure with ambiguous bridge guard."""
    clusters: list[list[str]] = []
    pred_p: dict[tuple[str, str], float] = {}
    called: set[tuple[str, str]] = set()
    tot_cost = 0.0

    def query_edge(u: str, v: str) -> float:
        nonlocal tot_cost
        if (u, v) not in called:
            called.add((u, v))
            tot_cost += cost_mat[(u, v)]
        return prob_mat[(u, v)]

    for x in nodes:
        matched_cluster = -1
        for ci, members in enumerate(clusters):
            rep = members[0]
            p = query_edge(x, rep)
            pred_p[(x, rep)] = p
            pred_p[(rep, x)] = p
            if p >= tau_pos:
                # Positive transitivity to all members of this cluster
                for m in members[1:]:
                    ip = min(0.99, gamma * p)
                    pred_p[(x, m)] = ip
                    pred_p[(m, x)] = ip
                members.append(x)
                matched_cluster = ci
                # Negative exclusion to all remaining clusters
                for cj in range(ci + 1, len(clusters)):
                    for m in clusters[cj]:
                        pred_p[(x, m)] = 0.02
                        pred_p[(m, x)] = 0.02
                break
            elif p <= tau_neg:
                for m in members[1:]:
                    pred_p[(x, m)] = max(0.01, p)
                    pred_p[(m, x)] = max(0.01, p)
            else:
                # Ambiguous bridge guard: directly test all members of this cluster!
                for m in members[1:]:
                    pm = query_edge(x, m)
                    pred_p[(x, m)] = pm
                    pred_p[(m, x)] = pm
        if matched_cluster < 0:
            clusters.append([x])

    # Ensure every directed pair has a value
    for u in nodes:
        for v in nodes:
            if u != v and (u, v) not in pred_p:
                pred_p[(u, v)] = query_edge(u, v)
    return pred_p, called, tot_cost


def _simulate_active_ord_tc(
    nodes: list[str],
    prob_mat: dict[tuple[str, str], float],
    cost_mat: dict[tuple[str, str], float],
    tau_pos: float,
    tau_neg: float,
    gamma: float = 0.90,
) -> tuple[dict[tuple[str, str], float], set[tuple[str, str]], float]:
    """Active-Ord-TC: O(n log n) binary insertion strict-order closure with local ambiguity guard."""
    chain: list[str] = []  # ordered descending: chain[0] > chain[1] > ...
    pred_p: dict[tuple[str, str], float] = {}
    called: set[tuple[str, str]] = set()
    tot_cost = 0.0

    def query_gt(u: str, v: str) -> float:
        nonlocal tot_cost
        if (u, v) not in called:
            called.add((u, v))
            tot_cost += cost_mat[(u, v)]
        return prob_mat[(u, v)]

    for x in nodes:
        lo, hi = 0, len(chain)
        while lo < hi:
            mid = (lo + hi) // 2
            p_x_gt_m = query_gt(x, chain[mid])
            pred_p[(x, chain[mid])] = p_x_gt_m
            pred_p[(chain[mid], x)] = 1.0 - p_x_gt_m
            if p_x_gt_m >= 0.5:
                hi = mid
            else:
                lo = mid + 1
        pos = lo
        # Local neighbor guard if boundary comparisons were uncertain
        for nb in (pos - 1, pos):
            if 0 <= nb < len(chain):
                v = chain[nb]
                if (x, v) not in pred_p or (tau_neg < pred_p[(x, v)] < tau_pos):
                    p = query_gt(x, v)
                    pred_p[(x, v)] = p
                    pred_p[(v, x)] = 1.0 - p
        # Transitive fill: everyone before pos > x, everyone at/after pos < x
        for idx, v in enumerate(chain):
            if (x, v) not in pred_p:
                if idx < pos:
                    pred_p[(x, v)] = 1.0 - gamma
                    pred_p[(v, x)] = gamma
                else:
                    pred_p[(x, v)] = gamma
                    pred_p[(v, x)] = 1.0 - gamma
        chain.insert(pos, x)

    return pred_p, called, tot_cost


def run_op17_scaled(pool_additions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Re-test OP-17 across Q068 (EQ), Q064 (Ord), Q083 (non-trans control) on 3 local models (0 extra model calls!)."""
    obj = CONFIG["objectives"]["balanced"]
    tau = optimal_tau(obj)
    subsplits = get_d_subsplits("products_sf100")
    exp_set = set(subsplits["D-explore"])
    conf_set = set(subsplits["D-confirm"])

    out: dict[str, Any] = {}
    for qid, mode in (("Q068", "eq"), ("Q064", "ord"), ("Q083", "eq_neg_control")):
        raw = json.loads((POOL_DIR / f"{qid}.json").read_text(encoding="utf-8"))
        _, d_items = load_d_query_items(qid, "D-all")
        assert len(d_items) == raw["n"]
        y_all = np.asarray(raw["labels"], dtype=int)
        l_ids = [it["left_id"] for it in d_items]
        r_ids = [it["right_id"] for it in d_items]
        clusters_all = [it["cluster"] for it in d_items]

        exp_idx = [i for i in range(len(d_items)) if l_ids[i] in exp_set and r_ids[i] in exp_set]
        conf_idx = [i for i in range(len(d_items)) if l_ids[i] in conf_set and r_ids[i] in conf_set]

        out[qid] = {"mode": mode, "n_explore": len(exp_idx), "n_confirm": len(conf_idx), "n_all": len(d_items), "models": {}}

        for m in ("qwen35_9b", "tacit_9b", "qwen38_27b"):
            p_raw = np.asarray([r["prob"] for r in raw[m]], dtype=float)
            c_raw = np.asarray([KAPPA[m] * float(r["prompt_tokens"]) for r in raw[m]], dtype=float)

            # Calibrate B0 strictly on D-explore!
            cal = fit_platt(p_raw[exp_idx], y_all[exp_idx])
            p_cal = apply_platt(p_raw, cal)

            # Build full lookup maps
            p_map = {(l_ids[i], r_ids[i]): float(p_cal[i]) for i in range(len(d_items))}
            c_map = {(l_ids[i], r_ids[i]): float(c_raw[i]) for i in range(len(d_items))}

            # Tune (tau_pos, tau_neg) on D-explore (30 entities)
            exp_nodes = sorted(exp_set)
            best_pair, best_sc = (0.75, 0.25), -1e18
            for tp, tn in ((0.70, 0.30), (0.80, 0.20), (0.85, 0.15), (0.90, 0.10)):
                if mode == "ord":
                    pm_e, _, tc_e = _simulate_active_ord_tc(exp_nodes, p_map, c_map, tp, tn)
                else:
                    pm_e, _, tc_e = _simulate_active_eq_tc(exp_nodes, p_map, c_map, tp, tn)
                pe_arr = np.asarray([pm_e[(l_ids[i], r_ids[i])] for i in exp_idx], dtype=float)
                ue = float(per_item_utility(y_all[exp_idx], (pe_arr >= tau).astype(int), obj).mean())
                b0_ce = float(c_raw[exp_idx].sum())
                sc = ue - 0.02 * (tc_e / max(1.0, b0_ce))
                if sc > best_sc:
                    best_sc, best_pair = sc, (tp, tn)

            tp_star, tn_star = best_pair
            # Evaluate ONCE on D-confirm (30 entities = 870 edges) AND full 60 entities (3,540 edges)!
            conf_nodes = sorted(conf_set)
            all_nodes = sorted(exp_set | conf_set)
            if mode == "ord":
                pm_c, called_c, cost_c = _simulate_active_ord_tc(conf_nodes, p_map, c_map, tp_star, tn_star)
                pm_a, called_a, cost_a = _simulate_active_ord_tc(all_nodes, p_map, c_map, tp_star, tn_star)
            else:
                pm_c, called_c, cost_c = _simulate_active_eq_tc(conf_nodes, p_map, c_map, tp_star, tn_star)
                pm_a, called_a, cost_a = _simulate_active_eq_tc(all_nodes, p_map, c_map, tp_star, tn_star)

            # Fair Control: Sym-Half (query only a < b, infer b > a by symmetry/antisymmetry)
            sym_p_c = []
            sym_cost_c = 0.0
            sym_seen = set()
            for i in conf_idx:
                u, v = l_ids[i], r_ids[i]
                lo_id, hi_id = (u, v) if u < v else (v, u)
                if (lo_id, hi_id) not in sym_seen:
                    sym_seen.add((lo_id, hi_id))
                    sym_cost_c += c_map[(lo_id, hi_id)]
                p_lo = p_map[(lo_id, hi_id)]
                if mode == "ord":
                    sym_p_c.append(p_lo if u < v else 1.0 - p_lo)
                else:
                    sym_p_c.append(p_lo)
            sym_p_c = np.asarray(sym_p_c, dtype=float)

            op_p_c = np.asarray([pm_c[(l_ids[i], r_ids[i])] for i in conf_idx], dtype=float)
            op_p_a = np.asarray([pm_a[(l_ids[i], r_ids[i])] for i in range(len(d_items))], dtype=float)
            y_c = y_all[conf_idx]
            cl_c = [clusters_all[i] for i in conf_idx]
            b0_pred_c = (p_cal[conf_idx] >= tau).astype(int)
            b0_cost_c = float(c_raw[conf_idx].sum())
            b0_cost_a = float(c_raw.sum())

            v_op_c = verdict_vs_b0cal(y_c, (op_p_c >= tau).astype(int), b0_pred_c, cl_c, cost_c, b0_cost_c, obj, derive_seed("op17", qid, m))
            v_sym_c = verdict_vs_b0cal(y_c, (sym_p_c >= tau).astype(int), b0_pred_c, cl_c, sym_cost_c, b0_cost_c, obj, derive_seed("op17s", qid, m))
            v_op_a = verdict_vs_b0cal(y_all, (op_p_a >= tau).astype(int), (p_cal >= tau).astype(int), clusters_all, cost_a, b0_cost_a, obj, derive_seed("op17a", qid, m))

            out[qid]["models"][m] = {
                "tuned_thresholds": [tp_star, tn_star],
                "b0_auc_confirm": compute_binary_metrics(y_c, p_cal[conf_idx])["auc"],
                "op17_auc_confirm": compute_binary_metrics(y_c, op_p_c)["auc"],
                "called_edges_confirm": len(called_c),
                "vs_b0cal_confirm_870": v_op_c,
                "sym_half_confirm_870": v_sym_c,
                "called_edges_all_3540": len(called_a),
                "vs_b0cal_all_3540": v_op_a,
            }

            # Export 27B & Tacit OP-17 plans to Phase 4c expanded optimizer pool!
            if m in ("qwen38_27b", "tacit_9b"):
                # Per-item cost = actual called cost amortized uniformly (or exact called indicator)
                per_item_c = np.asarray(
                    [c_raw[i] if (l_ids[i], r_ids[i]) in called_a else 0.0 for i in range(len(d_items))], dtype=float
                )
                # Note: OP-17's graph cost is structural across all N items, so store amortized per-item cost for probe cost predictor
                avg_c = float(per_item_c.sum()) / max(1, len(d_items))
                pool_additions.setdefault(qid, {})[f"OP17_TC_{m}"] = {
                    "probs": op_p_a.tolist(),
                    "actual_cost": [avg_c] * len(d_items),
                    "operator_family": "OP17_TC",
                    "model_family": m,
                }
    return out


# ---------------------------------------------------------------------------
# 2. OP-06: Short-View Progressive Binary Cascade (BinCascade)
# ---------------------------------------------------------------------------

async def run_op06_scaled(
    frozen_proto: dict[str, Any],
    pool_additions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Re-test OP-06 BinCascade on Q044 (N=600, short=product_title), Q071 & Q072 (N=3,300, short=review_text ONLY!)."""
    obj = CONFIG["objectives"]["balanced"]
    tau = optimal_tau(obj)
    qwen = DurableSGLangClient(concurrency=24, use_cache=True)
    dm = DurableGeminiDMClient(concurrency=8)
    out: dict[str, Any] = {}

    # A. Q044 Filter (N=600 = 300 explore + 300 confirm; short view = product_title)
    q44_raw = json.loads((POOL_DIR / "Q044.json").read_text(encoding="utf-8"))
    _, q44_items = load_d_query_items("Q044", "D-all")
    sub_p = get_d_subsplits("products_sf1000")
    exp_ids = set(sub_p["D-explore"])
    conf_ids = set(sub_p["D-confirm"])
    exp_idx = [i for i, it in enumerate(q44_items) if it["item_id"] in exp_ids]
    conf_idx = [i for i, it in enumerate(q44_items) if it["item_id"] in conf_ids]
    y44 = np.asarray(q44_raw["labels"], dtype=int)
    cl44 = list(q44_raw["clusters"])

    short_q44_cond = (
        "Based ONLY on the product title, does the title assert a specific quantity (e.g., a number of pieces, count, pack size, or set count)?"
    )
    q44_short_items = []
    for it in q44_items:
        title_txt = str(it["raw_row"].get("product_title") or "(empty)")
        q44_short_items.append({
            "is_join": False,
            "cond": short_q44_cond,
            "cols": ["product_title"],
            "rec_text": f"### Title (product_title)\n{title_txt}",
            "raw_row": {"product_title": title_txt},
        })

    # Score short view on Qwen3.5-9B, Tacit-9B, Gemini DM
    q9_var = frozen_proto["models"]["qwen35_9b"]["frozen_variant"]
    tac_var = frozen_proto["models"]["tacit_9b"]["frozen_variant"]
    dm_var = frozen_proto["models"]["gemini_dm"]["frozen_variant"]

    built_q9 = [build_llm_prompt(q9_var, sit) for sit in q44_short_items]
    recs_q9, _ = await qwen.run_batch([b["full_prompt"] for b in built_q9], max_tokens=1, logprobs=20, cache_tag="p3b_op06_q44_9b")
    p_s_9b = np.asarray([extract_label_probs(r["top_logprobs"], b["pos_labels"], b["neg_labels"])[0] for b, r in zip(built_q9, recs_q9)])
    c_s_9b = np.asarray([float(r["prompt_tokens"]) for r in recs_q9])

    tac_s_res = run_tacit_subprocess([build_tacit_item(tac_var, sit) for sit in q44_short_items], "op06_q44")
    p_s_tac = np.asarray([float(r["probs"]["Yes"]) for r in tac_s_res])
    c_s_tac = np.asarray([float(r["prompt_tokens"]) for r in tac_s_res])

    # Cloud DM: short view + full B0 on Q044 (600 items, reusing Phase 1 500 cached B0!)
    dm_s_payloads = [build_gemini_dm_payload(dm_var, sit) for sit in q44_short_items]
    dm_s_recs, _ = await dm.run_batch(dm_s_payloads, tag="p3b_op06_q44_short_dm", allow_live=True)
    p_s_dm = np.asarray([parse_dm_noul(r)[0] for r in dm_s_recs])
    c_s_dm = np.asarray([KAPPA["gemini_dm"] * parse_dm_noul(r)[1] for r in dm_s_recs])

    # Full B0 for Gemini DM on Q044 (500/600 already cached!)
    _, q44_meta_items = load_d_query_items("Q044", "D-all")
    from src.data import load_queries
    raw_q44_filter = load_queries()["Q044"]["filter"]
    dm_f_payloads = [build_gemini_dm_payload(dm_var, it, raw_cond_for_g5=raw_q44_filter) for it in q44_meta_items]
    dm_f_recs, _ = await dm.run_batch(dm_f_payloads, tag="p3b_op06_q44_full_dm", allow_live=True)
    p_f_dm = np.asarray([parse_dm_noul(r)[0] for r in dm_f_recs])
    c_f_dm = np.asarray([KAPPA["gemini_dm"] * parse_dm_noul(r)[1] for r in dm_f_recs])

    out["Q044"] = {}
    q44_full_map = {
        "qwen35_9b": (np.asarray([r["prob"] for r in q44_raw["qwen35_9b"]]), np.asarray([float(r["prompt_tokens"]) for r in q44_raw["qwen35_9b"]]), p_s_9b, c_s_9b),
        "tacit_9b": (np.asarray([r["prob"] for r in q44_raw["tacit_9b"]]), np.asarray([float(r["prompt_tokens"]) for r in q44_raw["tacit_9b"]]), p_s_tac, c_s_tac),
        "qwen38_27b": (np.asarray([r["prob"] for r in q44_raw["qwen38_27b"]]), np.asarray([3.0 * float(r["prompt_tokens"]) for r in q44_raw["qwen38_27b"]]), p_s_tac, c_s_tac),
        "gemini_dm": (p_f_dm, c_f_dm, p_s_dm, c_s_dm),
    }
    for m, (pf, cf, ps, cs) in q44_full_map.items():
        cal_f = fit_platt(pf[exp_idx], y44[exp_idx])
        pf_cal = apply_platt(pf, cal_f)
        # Tune short-view reject threshold t_rej on D-explore maximizing balanced net utility (cost weight 0.05)
        best_t, best_sc = 0.0, -1e18
        for t in np.linspace(0.05, 0.85, 17):
            exp_mask = ps[exp_idx] >= t
            pred_e = np.where(exp_mask, (pf_cal[exp_idx] >= tau).astype(int), 0)
            ue = float(per_item_utility(y44[exp_idx], pred_e, obj).mean())
            ce = float(cs[exp_idx].sum() + cf[exp_idx][exp_mask].sum()) / max(1.0, float(cf[exp_idx].sum()))
            sc = ue - 0.05 * ce
            if sc > best_sc:
                best_sc, best_t = sc, float(t)
        keep_c = ps[conf_idx] >= best_t
        pred_op_c = np.where(keep_c, (pf_cal[conf_idx] >= tau).astype(int), 0)
        pred_b0_c = (pf_cal[conf_idx] >= tau).astype(int)
        cost_op_c = float(cs[conf_idx].sum() + cf[conf_idx][keep_c].sum())
        cost_b0_c = float(cf[conf_idx].sum())
        out["Q044"][m] = {
            "short_auc_confirm": compute_binary_metrics(y44[conf_idx], ps[conf_idx])["auc"],
            "expand_rate_confirm": float(keep_c.mean()),
            "t_rej": best_t,
            "vs_b0cal": verdict_vs_b0cal(y44[conf_idx], pred_op_c, pred_b0_c, [cl44[i] for i in conf_idx], cost_op_c, cost_b0_c, obj, derive_seed("op06_44", m)),
        }
        if m == "qwen38_27b":
            keep_all = ps >= best_t
            pool_additions.setdefault("Q044", {})["OP06_BinCascade_27B"] = {
                "probs": np.where(keep_all, pf, 0.005).tolist(),
                "actual_cost": (cs + np.where(keep_all, cf, 0.0)).tolist(),
                "operator_family": "OP06_BinCascade",
                "model_family": "hybrid",
            }

    # B. Q071 & Q072 Cross-Table Join (N=3,300; short view = ONLY review_text -> O(n_R)=55 calls!!)
    sub_p100 = get_d_subsplits("products_sf100")
    sub_r100 = get_d_subsplits("reviews_sf100_strat100")
    p_exp, p_conf = set(sub_p100["D-explore"]), set(sub_p100["D-confirm"])
    r_exp, r_conf = set(sub_r100["D-explore"]), set(sub_r100["D-confirm"])

    short_rev_conds = {
        "Q071": "Does this review complain about a missing component, broken part, or weak/poor quality?",
        "Q072": "Does this review give an overall negative verdict or express dissatisfaction with the product?",
    }
    for qid, scond in short_rev_conds.items():
        qraw = json.loads((POOL_DIR / f"{qid}.json").read_text(encoding="utf-8"))
        _, qitems = load_d_query_items(qid, "D-all")
        y = np.asarray(qraw["labels"], dtype=int)
        cl = list(qraw["clusters"])
        e_idx = [i for i, it in enumerate(qitems) if it["left_id"] in p_exp and it["right_id"] in r_exp]
        c_idx = [i for i, it in enumerate(qitems) if it["left_id"] in p_conf and it["right_id"] in r_conf]

        # Unique reviews (only 55!)
        rev_map = {it["right_id"]: it["r_text"] for it in qitems}
        rids = sorted(rev_map.keys())
        s_items = [
            {
                "is_join": False,
                "cond": scond,
                "cols": ["review_text"],
                "rec_text": rev_map[rid],
                "raw_row": {"review_text": rev_map[rid]},
            }
            for rid in rids
        ]
        # Score 55 reviews on Tacit-9B and Qwen3.5-9B
        t_res = run_tacit_subprocess([build_tacit_item(tac_var, si) for si in s_items], f"op06_{qid}")
        r_prob_tac = {rid: float(r["probs"]["Yes"]) for rid, r in zip(rids, t_res)}
        r_tok_tac = {rid: float(r["prompt_tokens"]) for rid, r in zip(rids, t_res)}

        b9 = [build_llm_prompt(q9_var, si) for si in s_items]
        r9, _ = await qwen.run_batch([b["full_prompt"] for b in b9], max_tokens=1, logprobs=20, cache_tag=f"p3b_op06_{qid}_9b")
        r_prob_9b = {rid: extract_label_probs(r["top_logprobs"], b["pos_labels"], b["neg_labels"])[0] for rid, b, r in zip(rids, b9, r9)}
        r_tok_9b = {rid: float(r["prompt_tokens"]) for rid, r in zip(rids, r9)}

        out[qid] = {}
        for m, (rmap_p, rmap_t) in (
            ("qwen35_9b", (r_prob_9b, r_tok_9b)),
            ("tacit_9b", (r_prob_tac, r_tok_tac)),
            ("qwen38_27b", (r_prob_tac, r_tok_tac)),
        ):
            pf = np.asarray([r["prob"] for r in qraw[m]], dtype=float)
            cf = np.asarray([KAPPA[m] * float(r["prompt_tokens"]) for r in qraw[m]], dtype=float)
            ps = np.asarray([rmap_p[it["right_id"]] for it in qitems], dtype=float)
            # Amortize each review's 1-time short-view cost across its paired rows
            rev_deg = {rid: sum(1 for it in qitems if it["right_id"] == rid) for rid in rids}
            cs = np.asarray([rmap_t[it["right_id"]] / max(1, rev_deg[it["right_id"]]) for it in qitems], dtype=float)

            cal_f = fit_platt(pf[e_idx], y[e_idx])
            pf_cal = apply_platt(pf, cal_f)
            best_t, best_sc = 0.0, -1e18
            for t in np.linspace(0.05, 0.80, 16):
                km = ps[e_idx] >= t
                pe = np.where(km, (pf_cal[e_idx] >= tau).astype(int), 0)
                ue = float(per_item_utility(y[e_idx], pe, obj).mean())
                ce = float(cs[e_idx].sum() + cf[e_idx][km].sum()) / max(1.0, float(cf[e_idx].sum()))
                sc = ue - 0.05 * ce
                if sc > best_sc:
                    best_sc, best_t = sc, float(t)
            kc = ps[c_idx] >= best_t
            pred_op = np.where(kc, (pf_cal[c_idx] >= tau).astype(int), 0)
            pred_b0 = (pf_cal[c_idx] >= tau).astype(int)
            # Actual short-view cost on confirm = sum over unique confirm reviews!
            short_c_conf = float(sum(rmap_t[rid] for rid in r_conf if rid in rmap_t))
            cost_op = short_c_conf + float(cf[c_idx][kc].sum())
            cost_b0 = float(cf[c_idx].sum())
            out[qid][m] = {
                "n_confirm": len(c_idx),
                "short_auc_confirm": compute_binary_metrics(y[c_idx], ps[c_idx])["auc"],
                "expand_rate_confirm": float(kc.mean()),
                "t_rej": best_t,
                "vs_b0cal": verdict_vs_b0cal(y[c_idx], pred_op, pred_b0, [cl[i] for i in c_idx], cost_op, cost_b0, obj, derive_seed("op06", qid, m)),
            }
            if m in ("qwen38_27b", "tacit_9b"):
                k_all = ps >= best_t
                pool_additions.setdefault(qid, {})[f"OP06_BinCascade_{m}"] = {
                    "probs": np.where(k_all, pf, 0.005).tolist(),
                    "actual_cost": (cs + np.where(k_all, cf, 0.0)).tolist(),
                    "operator_family": "OP06_BinCascade",
                    "model_family": m,
                }
    return out


# ---------------------------------------------------------------------------
# 3. OP-03: Group Testing (CW-8 & BinSplit-8) on Q023 & Q047 (N=3,000 Sparse Filter!)
# ---------------------------------------------------------------------------

async def run_op03_scaled(
    frozen_proto: dict[str, Any],
    pool_additions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Re-test OP-03 Group Testing (g=8) on Q023 (0.5%, N=3000) & Q047 (3.3%, N=3000) across Qwen3.5-9B & Tacit-9B."""
    obj = CONFIG["objectives"]["balanced"]
    tau = optimal_tau(obj)
    qwen = DurableSGLangClient(concurrency=24, use_cache=True)
    out: dict[str, Any] = {}

    for qid in ("Q023", "Q047"):
        qraw = json.loads((POOL_DIR / f"{qid}.json").read_text(encoding="utf-8"))
        _, items = load_d_query_items(qid, "D-all", max_filter=3000, use_full_reviews=True)
        n = len(items)
        y = np.asarray(qraw["labels"], dtype=int)
        cl = list(qraw["clusters"])
        cond = items[0]["cond"]

        # Deterministic 50/50 split into D-explore (1500) and D-confirm (1500)
        mid = n // 2
        g_size = 8
        groups = [list(range(s, min(s + g_size, n))) for s in range(0, n, g_size)]

        # Build group prompts (any record in group satisfies cond?)
        q9_prompts = []
        tac_items = []
        for grp in groups:
            blk = "\n\n".join(f"[Item {j+1}]\n{items[idx]['rec_text']}" for j, idx in enumerate(grp))
            q9_prompts.append(
                render_qwen_chat(
                    "You are a precise group-testing judge. Answer Y if AT LEAST ONE item in the batch satisfies the condition, or N if NONE of them satisfy it. Output ONLY Y or N.",
                    f"[Condition]\n{cond}\n\n{blk}\n\nDoes AT LEAST ONE item satisfy [Condition]? Answer (Y or N):",
                    "<think>\n\n</think>\n\n",
                )
            )
            tac_items.append({
                "state": blk,
                "question": f"Does AT LEAST ONE item in this batch satisfy the condition strictly from the given fields? Condition: {cond}",
                "kind": "yes_no",
            })

        r9, _ = await qwen.run_batch(q9_prompts, max_tokens=1, logprobs=20, cache_tag=f"p3b_op03_{qid}_9b")
        gp_9b = np.asarray([extract_label_probs(r["top_logprobs"], ["Y"], ["N"])[0] for r in r9])
        gc_9b = np.asarray([float(r["prompt_tokens"]) for r in r9])

        rtac = run_tacit_subprocess(tac_items, f"op03_{qid}")
        gp_tac = np.asarray([float(r["probs"]["Yes"]) for r in rtac])
        gc_tac = np.asarray([float(r["prompt_tokens"]) for r in rtac])

        out[qid] = {"n": n, "pos": int(y.sum()), "group_size": g_size, "models": {}}
        for m, (gp, gc) in (
            ("qwen35_9b", (gp_9b, gc_9b)),
            ("tacit_9b", (gp_tac, gc_tac)),
            ("qwen38_27b", (gp_tac, gc_tac)),  # Tacit group screen -> 27B fallback!
        ):
            pf = np.asarray([r["prob"] for r in qraw[m]], dtype=float)
            cf = np.asarray([KAPPA[m] * float(r["prompt_tokens"]) for r in qraw[m]], dtype=float)
            cal_f = fit_platt(pf[:mid], y[:mid])
            pf_cal = apply_platt(pf, cal_f)

            # Group-level true label on explore groups
            exp_grps = [gi for gi, grp in enumerate(groups) if grp[-1] < mid]
            conf_grps = [gi for gi, grp in enumerate(groups) if grp[0] >= mid]
            conf_items = [idx for gi in conf_grps for idx in groups[gi]]
            exp_items = [idx for gi in exp_grps for idx in groups[gi]]

            gy_conf = np.asarray([1 if any(y[idx] == 1 for idx in groups[gi]) else 0 for gi in conf_grps], dtype=int)
            g_auc = compute_binary_metrics(gy_conf, gp[conf_grps])["auc"] if len(np.unique(gy_conf)) == 2 else float("nan")

            # Tune group open threshold t_grp on explore groups maximizing utility - 0.03*cost_ratio
            best_tg, best_sc = 0.20, -1e18
            b0_ce = float(cf[exp_items].sum())
            for tg in (0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.65):
                pred_e = np.zeros(len(exp_items), dtype=int)
                c_e = 0.0
                pos_cursor = 0
                for gi in exp_grps:
                    grp = groups[gi]
                    c_e += float(gc[gi])
                    if gp[gi] >= tg:
                        for idx in grp:
                            pred_e[pos_cursor] = 1 if pf_cal[idx] >= tau else 0
                            c_e += float(cf[idx])
                            pos_cursor += 1
                    else:
                        pos_cursor += len(grp)
                ue = float(per_item_utility(y[exp_items], pred_e, obj).mean())
                sc = ue - 0.03 * (c_e / max(1.0, b0_ce))
                if sc > best_sc:
                    best_sc, best_tg = sc, tg

            # Evaluate ONCE on D-confirm groups!
            pred_c = np.zeros(len(conf_items), dtype=int)
            c_op_c = 0.0
            opened_grps = 0
            cur = 0
            for gi in conf_grps:
                grp = groups[gi]
                c_op_c += float(gc[gi])
                if gp[gi] >= best_tg:
                    opened_grps += 1
                    for idx in grp:
                        pred_c[cur] = 1 if pf_cal[idx] >= tau else 0
                        c_op_c += float(cf[idx])
                        cur += 1
                else:
                    cur += len(grp)

            b0_pred_c = (pf_cal[conf_items] >= tau).astype(int)
            b0_cost_c = float(cf[conf_items].sum())
            out[qid]["models"][m] = {
                "group_auc_confirm": g_auc,
                "t_grp": best_tg,
                "group_open_rate_confirm": opened_grps / max(1, len(conf_grps)),
                "vs_b0cal": verdict_vs_b0cal(
                    y[conf_items], pred_c, b0_pred_c, [cl[i] for i in conf_items], c_op_c, b0_cost_c, obj, derive_seed("op03", qid, m)
                ),
            }

            if m in ("qwen38_27b", "tacit_9b"):
                p_all = np.full(n, 0.005, dtype=float)
                c_all = np.zeros(n, dtype=float)
                for gi, grp in enumerate(groups):
                    share = float(gc[gi]) / len(grp)
                    for idx in grp:
                        c_all[idx] = share
                        if gp[gi] >= best_tg:
                            p_all[idx] = pf[idx]
                            c_all[idx] += float(cf[idx])
                pool_additions.setdefault(qid, {})[f"OP03_CW8_{m}"] = {
                    "probs": p_all.tolist(),
                    "actual_cost": c_all.tolist(),
                    "operator_family": "OP03_CW8",
                    "model_family": m,
                }
    return out


# ---------------------------------------------------------------------------
# 4. OP-02a: Algebraic Constraint Compression (J3_antisym & T7_absorb)
# ---------------------------------------------------------------------------

async def run_op02a_scaled(
    frozen_proto: dict[str, Any],
    pool_additions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Re-test OP-02a J3_antisym (2-way 3-state) on Q064 (antisym) & Q070 (sym control), plus T7_absorb on Q064."""
    obj = CONFIG["objectives"]["balanced"]
    tau = optimal_tau(obj)
    qwen = DurableSGLangClient(concurrency=24, use_cache=True)
    dm = DurableGeminiDMClient(concurrency=8)
    sub = get_d_subsplits("products_sf100")
    exp_set, conf_set = set(sub["D-explore"]), set(sub["D-confirm"])
    out: dict[str, Any] = {}

    for qid in ("Q064", "Q070"):
        qraw = json.loads((POOL_DIR / f"{qid}.json").read_text(encoding="utf-8"))
        _, d_items = load_d_query_items(qid, "D-all")
        y_all = np.asarray(qraw["labels"], dtype=int)
        cl_all = list(qraw["clusters"])
        cond = d_items[0]["cond"]
        ent_txt = {it["left_id"]: it["l_text"] for it in d_items}
        nodes = sorted(ent_txt.keys())

        # All unordered pairs (u < v) — 1,770 pairs total (435 in explore, 435 in confirm!)
        upairs = [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i + 1, len(nodes))]
        pair_to_idx = {(it["left_id"], it["right_id"]): i for i, it in enumerate(d_items)}

        # J3_antisym options: A=00 (neither), B=10 (u>v), C=01 (v>u)
        opts_j3 = [
            "Neither (p1, p2) nor (p2, p1) satisfies the condition (or they are equal/tied).",
            "Record p1 satisfies the condition over Record p2 (p1 -> p2 holds, p2 -> p1 does not).",
            "Record p2 satisfies the condition over Record p1 (p2 -> p1 holds, p1 -> p2 does not).",
        ]

        # 1. Local Tacit-9B native 3-way choice on all 1,770 unordered pairs!
        tac_j3_in = [
            {
                "state": f"[Record p1]\n{ent_txt[u]}\n\n[Record p2]\n{ent_txt[v]}",
                "question": f"Under the strict antisymmetric condition ({cond}), which of the three mutually exclusive outcomes holds?",
                "kind": "choice",
                "options": opts_j3,
            }
            for u, v in upairs
        ]
        tac_j3_res = run_tacit_subprocess(tac_j3_in, f"op02a_j3_{qid}")

        # 2. Local Qwen3.5-9B 3-way single-char A/B/C
        q9_j3_prompts = [
            render_qwen_chat(
                "You are a precise antisymmetric comparison judge. Choose exactly ONE option: A, B, or C. Output ONLY A, B, or C.",
                f"[Condition]\n{cond}\n\n[Record p1]\n{ent_txt[u]}\n\n[Record p2]\n{ent_txt[v]}\n\n"
                f"Options:\nA. {opts_j3[0]}\nB. {opts_j3[1]}\nC. {opts_j3[2]}\nAnswer (A, B, or C):",
                "<think>\n\n</think>\n\n",
            )
            for u, v in upairs
        ]
        q9_j3_res, _ = await qwen.run_batch(q9_j3_prompts, max_tokens=1, logprobs=20, cache_tag=f"p3b_op02a_j3_{qid}_9b")

        # Unpack J3_antisym directed probabilities for local models
        def unpack_j3_local(recs: list[dict[str, Any]], is_tacit: bool) -> tuple[np.ndarray, np.ndarray]:
            p_dir = np.full(len(d_items), 0.5, dtype=float)
            c_dir = np.zeros(len(d_items), dtype=float)
            for (u, v), r in zip(upairs, recs):
                if is_tacit:
                    pb = float(r["probs"]["B"])
                    pc = float(r["probs"]["C"])
                else:
                    lp = r["top_logprobs"] or {}
                    raw_abc = {k: 0.0 for k in ("A", "B", "C")}
                    for tok, vlp in lp.items():
                        c = tok.strip().upper()
                        if c in raw_abc:
                            raw_abc[c] += math.exp(float(vlp))
                    s = sum(raw_abc.values())
                    pb = raw_abc["B"] / s if s > 0 else 1 / 3
                    pc = raw_abc["C"] / s if s > 0 else 1 / 3
                tok_half = 0.5 * float(r["prompt_tokens"])
                i_uv, i_vu = pair_to_idx[(u, v)], pair_to_idx[(v, u)]
                p_dir[i_uv], p_dir[i_vu] = pb, pc
                c_dir[i_uv], c_dir[i_vu] = tok_half, tok_half
            return p_dir, c_dir

        p_j3_tac, c_j3_tac = unpack_j3_local(tac_j3_res, True)
        p_j3_9b, c_j3_9b = unpack_j3_local(q9_j3_res, False)

        exp_idx = [i for i, it in enumerate(d_items) if it["left_id"] in exp_set and it["right_id"] in exp_set]
        conf_idx = [i for i, it in enumerate(d_items) if it["left_id"] in conf_set and it["right_id"] in conf_set]

        out[qid] = {"models": {}}
        for m, (p_j3, c_j3) in (("qwen35_9b", (p_j3_9b, c_j3_9b)), ("tacit_9b", (p_j3_tac, c_j3_tac))):
            p_b0 = np.asarray([r["prob"] for r in qraw[m]], dtype=float)
            c_b0 = np.asarray([float(r["prompt_tokens"]) for r in qraw[m]], dtype=float)
            cal_b0 = fit_platt(p_b0[exp_idx], y_all[exp_idx])
            cal_j3 = fit_platt(p_j3[exp_idx], y_all[exp_idx])
            pred_b0 = (apply_platt(p_b0[conf_idx], cal_b0) >= tau).astype(int)
            pred_j3 = (apply_platt(p_j3[conf_idx], cal_j3) >= tau).astype(int)
            out[qid]["models"][m] = {
                "b0_auc_confirm": compute_binary_metrics(y_all[conf_idx], p_b0[conf_idx])["auc"],
                "j3_auc_confirm": compute_binary_metrics(y_all[conf_idx], p_j3[conf_idx])["auc"],
                "vs_b0cal_confirm_870": verdict_vs_b0cal(
                    y_all[conf_idx], pred_j3, pred_b0, [cl_all[i] for i in conf_idx],
                    float(c_j3[conf_idx].sum()), float(c_b0[conf_idx].sum()), obj, derive_seed("op02a", qid, m)
                ),
            }
            if qid == "Q064" and m == "tacit_9b":
                pool_additions.setdefault("Q064", {})["OP02a_J3_Tacit9B"] = {
                    "probs": p_j3.tolist(),
                    "actual_cost": c_j3.tolist(),
                    "operator_family": "OP02a_J3",
                    "model_family": "tacit_9b",
                }

        # 3. Cloud DM OP-02a J3_antisym on Q064 (30+30 entities = 870 pairs = 1,740 edges!)
        if qid == "Q064":
            dm_var = frozen_proto["models"]["gemini_dm"]["frozen_variant"]
            exp_up = [(u, v) for u, v in upairs if u in exp_set and v in exp_set]
            conf_up = [(u, v) for u, v in upairs if u in conf_set and v in conf_set]
            sub_up = exp_up + conf_up
            j3_payloads = [
                {
                    "model": "gemini-decision-1",
                    "input": f"[P] {cond}\n[D]\n[Record p1]\n{ent_txt[u]}\n\n[Record p2]\n{ent_txt[v]}",
                    "questions": {
                        "j3": {
                            "type": "choice",
                            "instructions": "[R] Select the single mutually exclusive antisymmetric comparison outcome.\n[E] Use only supplied fields.",
                            "criteria": {
                                "opt_00": opts_j3[0],
                                "opt_10": opts_j3[1],
                                "opt_01": opts_j3[2],
                            },
                        }
                    },
                }
                for u, v in sub_up
            ]
            j3_dm_recs, _ = await dm.run_batch(j3_payloads, tag="p3b_op02a_j3_dm_Q064", allow_live=True)
            # Also collect Gemini DM B0 on Q064 exp_idx + conf_idx (reusing 760 cached from Phase 1!)
            from src.data import load_queries
            raw_q64_f = load_queries()["Q064"]["filter"]
            sub_dir_idx = exp_idx + conf_idx
            b0_dm_payloads = [build_gemini_dm_payload(dm_var, d_items[i], raw_cond_for_g5=raw_q64_f) for i in sub_dir_idx]
            b0_dm_recs, _ = await dm.run_batch(b0_dm_payloads, tag="p3b_b0_dm_Q064_30x30", allow_live=True)
            p_b0_dm = {sub_dir_idx[k]: parse_dm_noul(r)[0] for k, r in enumerate(b0_dm_recs)}
            c_b0_dm = {sub_dir_idx[k]: float(parse_dm_noul(r)[1]) for k, r in enumerate(b0_dm_recs)}

            p_j3_dm, c_j3_dm = {}, {}
            for (u, v), r in zip(sub_up, j3_dm_recs):
                pr, tok = parse_dm_choice(r, "j3")
                p10 = pr.get("opt_10", pr.get("1", 0.0))
                p01 = pr.get("opt_01", pr.get("2", 0.0))
                i_uv, i_vu = pair_to_idx[(u, v)], pair_to_idx[(v, u)]
                p_j3_dm[i_uv], p_j3_dm[i_vu] = p10, p01
                c_j3_dm[i_uv], c_j3_dm[i_vu] = 0.5 * tok, 0.5 * tok

            cal_b0_d = fit_platt(np.asarray([p_b0_dm[i] for i in exp_idx]), y_all[exp_idx])
            cal_j3_d = fit_platt(np.asarray([p_j3_dm[i] for i in exp_idx]), y_all[exp_idx])
            pb0_c = np.asarray([p_b0_dm[i] for i in conf_idx])
            pj3_c = np.asarray([p_j3_dm[i] for i in conf_idx])
            out["Q064"]["models"]["gemini_dm_j3"] = {
                "b0_auc_confirm": compute_binary_metrics(y_all[conf_idx], pb0_c)["auc"],
                "j3_auc_confirm": compute_binary_metrics(y_all[conf_idx], pj3_c)["auc"],
                "vs_b0cal_confirm_870": verdict_vs_b0cal(
                    y_all[conf_idx],
                    (apply_platt(pj3_c, cal_j3_d) >= tau).astype(int),
                    (apply_platt(pb0_c, cal_b0_d) >= tau).astype(int),
                    [cl_all[i] for i in conf_idx],
                    float(sum(c_j3_dm[i] for i in conf_idx)),
                    float(sum(c_b0_dm[i] for i in conf_idx)),
                    obj,
                    derive_seed("op02a_dm", "Q064"),
                ),
            }
    return out


# ---------------------------------------------------------------------------
# 5. OP-10: Doc-First KV Fork Probe (SGLang Real Cold vs Warm Wall-Clock + Cloud DM-MultiQ)
# ---------------------------------------------------------------------------

async def run_op10_scaled(frozen_proto: dict[str, Any]) -> dict[str, Any]:
    """Re-test OP-10 on 4 shared-description Filter queries (Q000, Q007, Q014, Q039; 600 D products = 2,400 items)."""
    obj = CONFIG["objectives"]["balanced"]
    tau = optimal_tau(obj)
    qids = ["Q000", "Q007", "Q014", "Q039"]
    sub = get_d_subsplits("products_sf1000")
    exp_ids, conf_ids = set(sub["D-explore"]), set(sub["D-confirm"])

    # Load all 4 queries on 600 D products
    q_data = {}
    for qid in qids:
        meta, items = load_d_query_items(qid, "D-all")
        q_data[qid] = {"meta": meta, "items": items}
    doc_ids = [it["item_id"] for it in q_data["Q000"]["items"]]
    exp_idx = [i for i, d in enumerate(doc_ids) if d in exp_ids]
    conf_idx = [i for i, d in enumerate(doc_ids) if d in conf_ids]
    rec_texts = [it["rec_text"] for it in q_data["Q000"]["items"]]
    conds = {qid: q_data[qid]["items"][0]["cond"] for qid in qids}

    # A. Local SGLang Qwen3.5-9B: Paired REAL Wall-Clock (--no-cache) Cold Query-Major vs Doc-First WarmFork!
    # Use D-confirm (300 docs x 4 predicates = 1,200 live requests) for clean paired timing!
    q9_var = frozen_proto["models"]["qwen35_9b"]["frozen_variant"]
    sys_df = (
        "You are a precise semantic query judge. Judge strictly from the provided fields. "
        "Answer with a single character: Y for TRUE, N for FALSE. Output ONLY Y or N."
    )

    def make_docfirst_prompt(rec_txt: str, cond: str) -> str:
        return render_qwen_chat(
            sys_df,
            f"[Record Fields]\n{rec_txt}\n\n[Condition]\n{cond}\n\nAnswer (Y or N):",
            "<think>\n\n</think>\n\n",
        )

    # Flush SGLang RadixCache if endpoint available
    async def try_flush() -> bool:
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=10.0) as cl:
                r = await cl.post("http://127.0.0.1:30001/flush_cache")
                return r.status_code == 200
        except Exception:
            return False

    qwen_live = DurableSGLangClient(concurrency=24, use_cache=False)

    # 1) Fair Control: Standard Query-Major B0 (L3_YN: Condition first -> Doc second) on D-confirm (1,200 calls)
    flushed_cold = await try_flush()
    b0_prompts = []
    b0_meta = []
    for qid in qids:
        for i in conf_idx:
            b0_prompts.append(build_llm_prompt(q9_var, q_data[qid]["items"][i])["full_prompt"])
            b0_meta.append((qid, i))
    recs_cold, dt_cold = await qwen_live.run_batch(b0_prompts, max_tokens=1, logprobs=20, cache_tag="op10_cold")
    tok_cold = sum(r["prompt_tokens"] for r in recs_cold)
    cache_cold = sum(r["cached_tokens"] for r in recs_cold)

    # 2) OP-10 Doc-First WarmFork: Prefill doc once with Q000, then immediately fork Q007/Q014/Q039 in doc-grouped batches!
    flushed_warm = await try_flush()
    t_warm0 = time.perf_counter()
    warm_recs_map: dict[tuple[str, int], dict[str, Any]] = {}
    async with httpx.AsyncClient(trust_env=False, timeout=120.0) as cl:
        # Process docs in chunks of 24: wave 0 = Q000 (warms RadixCache), wave 1 = Q007/Q014/Q039 concurrently!
        for start in range(0, len(conf_idx), 24):
            chunk = conf_idx[start : start + 24]
            w0 = await asyncio.gather(*[
                qwen_live.complete_one(cl, make_docfirst_prompt(rec_texts[i], conds["Q000"]), 1, 20, 0.0, "op10_w")
                for i in chunk
            ])
            for i, r in zip(chunk, w0):
                warm_recs_map[("Q000", i)] = r
            w_rest_tasks = []
            w_rest_keys = []
            for qid in qids[1:]:
                for i in chunk:
                    w_rest_tasks.append(
                        qwen_live.complete_one(cl, make_docfirst_prompt(rec_texts[i], conds[qid]), 1, 20, 0.0, "op10_w")
                    )
                    w_rest_keys.append((qid, i))
            w_rest = await asyncio.gather(*w_rest_tasks)
            for k, r in zip(w_rest_keys, w_rest):
                warm_recs_map[k] = r
    dt_warm = time.perf_counter() - t_warm0
    tok_warm = sum(r["prompt_tokens"] for r in warm_recs_map.values())
    cache_warm = sum(r["cached_tokens"] for r in warm_recs_map.values())

    # Also compute D-explore doc-first cached scores for calibration so we verify quality on D-confirm!
    qwen_cached = DurableSGLangClient(concurrency=24, use_cache=True)
    exp_df_probs: dict[str, np.ndarray] = {}
    exp_b0_probs: dict[str, np.ndarray] = {}
    for qid in qids:
        r_df_e, _ = await qwen_cached.run_batch(
            [make_docfirst_prompt(rec_texts[i], conds[qid]) for i in exp_idx], 1, 20, f"op10_df_e_{qid}"
        )
        r_b0_e, _ = await qwen_cached.run_batch(
            [build_llm_prompt(q9_var, q_data[qid]["items"][i])["full_prompt"] for i in exp_idx], 1, 20, f"op10_b0_e_{qid}"
        )
        exp_df_probs[qid] = np.asarray([extract_label_probs(r["top_logprobs"], ["Y"], ["N"])[0] for r in r_df_e])
        exp_b0_probs[qid] = np.asarray([extract_label_probs(r["top_logprobs"], ["Y"], ["N"])[0] for r in r_b0_e])

    cold_by_q: dict[str, list[float]] = {q: [] for q in qids}
    for (qid, _), r in zip(b0_meta, recs_cold):
        cold_by_q[qid].append(extract_label_probs(r["top_logprobs"], ["Y"], ["N"])[0])

    q9_per_q = {}
    for qid in qids:
        y_e = np.asarray([q_data[qid]["items"][i]["label"] for i in exp_idx], dtype=int)
        y_c = np.asarray([q_data[qid]["items"][i]["label"] for i in conf_idx], dtype=int)
        cl_c = [q_data[qid]["items"][i]["cluster"] for i in conf_idx]
        p_c_b0 = np.asarray(cold_by_q[qid], dtype=float)
        p_c_df = np.asarray([extract_label_probs(warm_recs_map[(qid, i)]["top_logprobs"], ["Y"], ["N"])[0] for i in conf_idx], dtype=float)
        pred_b0 = (apply_platt(p_c_b0, fit_platt(exp_b0_probs[qid], y_e)) >= tau).astype(int)
        pred_df = (apply_platt(p_c_df, fit_platt(exp_df_probs[qid], y_e)) >= tau).astype(int)
        # Effective prefill tokens (0.2x cached weight)
        eff_cold = (tok_cold - cache_cold) + 0.2 * cache_cold
        eff_warm = (tok_warm - cache_warm) + 0.2 * cache_warm
        q9_per_q[qid] = {
            "b0_auc": compute_binary_metrics(y_c, p_c_b0)["auc"],
            "docfirst_auc": compute_binary_metrics(y_c, p_c_df)["auc"],
            "vs_b0cal_wallclock_ratio": verdict_vs_b0cal(
                y_c, pred_df, pred_b0, cl_c, dt_warm / 4.0, dt_cold / 4.0, obj, derive_seed("op10_q9", qid)
            ),
            "eff_token_ratio": eff_warm / max(1.0, eff_cold),
        }

    # B. Cloud DM Native DM-MultiQ (1 input=[D] + 4 parallel noul heads on all 600 D products!)
    dm = DurableGeminiDMClient(concurrency=10)
    dm_var = frozen_proto["models"]["gemini_dm"]["frozen_variant"]
    multiq_payloads = [
        {
            "model": "gemini-decision-1",
            "input": f"[D]\n{rec_texts[i]}",
            "questions": {
                qid: {
                    "type": "noul",
                    "instructions": (
                        f"[P] {conds[qid]}\n"
                        "[R] Judge strictly from [D] whether the record satisfies [P].\n"
                        "[U] Missing evidence does not satisfy positive requirements."
                    ),
                    "criteria": {
                        "true_description": "The predicate [P] is clearly established from [D].",
                        "false_description": "The predicate [P] is false or not established from [D].",
                    },
                }
                for qid in qids
            },
        }
        for i in range(len(doc_ids))
    ]
    mq_recs, _ = await dm.run_batch(multiq_payloads, tag="p3b_op10_dm_multiq_600x4", allow_live=True)

    # Independent B0 on Gemini DM (reuses 500/600 cached from Phase 1 for Q000/Q007/Q014!)
    dm_b0_by_q: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for qid in qids:
        raw_f = q_data[qid]["meta"]["filter"]
        pls = [build_gemini_dm_payload(dm_var, it, raw_cond_for_g5=raw_f) for it in q_data[qid]["items"]]
        recs, _ = await dm.run_batch(pls, tag=f"p3b_op10_dm_b0_{qid}", allow_live=True)
        dm_b0_by_q[qid] = (
            np.asarray([parse_dm_noul(r)[0] for r in recs], dtype=float),
            np.asarray([float(parse_dm_noul(r)[1]) for r in recs], dtype=float),
        )

    dm_per_q = {}
    mq_tot_tok_conf = float(sum(parse_dm_noul(mq_recs[i], "Q000")[1] for i in conf_idx))
    b0_tot_tok_conf = float(sum(dm_b0_by_q[qid][1][conf_idx].sum() for qid in qids))
    for qid in qids:
        y_e = np.asarray([q_data[qid]["items"][i]["label"] for i in exp_idx], dtype=int)
        y_c = np.asarray([q_data[qid]["items"][i]["label"] for i in conf_idx], dtype=int)
        cl_c = [q_data[qid]["items"][i]["cluster"] for i in conf_idx]
        p_mq = np.asarray([parse_dm_noul(r, qid)[0] for r in mq_recs], dtype=float)
        p_b0, c_b0 = dm_b0_by_q[qid]
        pred_b0 = (apply_platt(p_b0[conf_idx], fit_platt(p_b0[exp_idx], y_e)) >= tau).astype(int)
        pred_mq = (apply_platt(p_mq[conf_idx], fit_platt(p_mq[exp_idx], y_e)) >= tau).astype(int)
        dm_per_q[qid] = {
            "b0_auc": compute_binary_metrics(y_c, p_b0[conf_idx])["auc"],
            "multiq_auc": compute_binary_metrics(y_c, p_mq[conf_idx])["auc"],
            "vs_b0cal": verdict_vs_b0cal(
                y_c, pred_mq, pred_b0, cl_c, mq_tot_tok_conf / 4.0, float(c_b0[conf_idx].sum()), obj, derive_seed("op10_dm", qid)
            ),
        }

    return {
        "qids": qids,
        "qwen35_9b_real_wallclock": {
            "n_calls": len(b0_prompts),
            "flushed_cold": flushed_cold,
            "flushed_warm": flushed_warm,
            "cold_wall_s": round(dt_cold, 3),
            "warm_wall_s": round(dt_warm, 3),
            "wall_speedup": round(dt_cold / max(1e-6, dt_warm), 3),
            "cold_prompt_tokens": int(tok_cold),
            "cold_cached_tokens": int(cache_cold),
            "cold_cache_hit_pct": round(100.0 * cache_cold / max(1, tok_cold), 1),
            "warm_prompt_tokens": int(tok_warm),
            "warm_cached_tokens": int(cache_warm),
            "warm_cache_hit_pct": round(100.0 * cache_warm / max(1, tok_warm), 1),
            "per_query": q9_per_q,
        },
        "gemini_dm_multiq": {
            "total_b0_tokens_confirm": b0_tot_tok_conf,
            "total_multiq_tokens_confirm": mq_tot_tok_conf,
            "token_ratio": mq_tot_tok_conf / max(1.0, b0_tot_tok_conf),
            "per_query": dm_per_q,
        },
    }


# ---------------------------------------------------------------------------
# 6. OP-01 Scaled Re-Test (30+30 Entities = 870+870 Edges: Cloud DM Shared-4B + Local Tacit J4_strict)
# ---------------------------------------------------------------------------

async def run_op01_scaled(
    frozen_proto: dict[str, Any],
    pool_additions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Re-test OP-01 Shared-4B (Cloud DM) and J4_strict (Local Tacit-9B) at 30+30 entities (870 explore / 870 confirm)."""
    obj = CONFIG["objectives"]["balanced"]
    tau = optimal_tau(obj)
    dm = DurableGeminiDMClient(concurrency=10)
    dm_var = frozen_proto["models"]["gemini_dm"]["frozen_variant"]
    sub = get_d_subsplits("products_sf100")
    exp_set, conf_set = set(sub["D-explore"]), set(sub["D-confirm"])
    out: dict[str, Any] = {}

    for qid in ("Q063", "Q064", "Q068"):
        qraw = json.loads((POOL_DIR / f"{qid}.json").read_text(encoding="utf-8"))
        meta, d_items = load_d_query_items(qid, "D-all")
        y_all = np.asarray(qraw["labels"], dtype=int)
        cl_all = list(qraw["clusters"])
        cond = d_items[0]["cond"]
        ent_txt = {it["left_id"]: it["l_text"] for it in d_items}
        pair_to_idx = {(it["left_id"], it["right_id"]): i for i, it in enumerate(d_items)}

        exp_idx = [i for i, it in enumerate(d_items) if it["left_id"] in exp_set and it["right_id"] in exp_set]
        conf_idx = [i for i, it in enumerate(d_items) if it["left_id"] in conf_set and it["right_id"] in conf_set]

        # A. Cloud DM Shared-4B on 870 explore + 870 confirm edges (30 independent entity clusters in confirm!)
        dm_s4b_p, dm_s4b_c = {}, {}
        for sp_name, idxs in (("exp", exp_idx), ("conf", conf_idx)):
            by_left: dict[str, list[int]] = {}
            for i in idxs:
                by_left.setdefault(d_items[i]["left_id"], []).append(i)
            pls, meta_p = [], []
            for lid in sorted(by_left.keys()):
                grp = by_left[lid]
                l_al, r_al = d_items[grp[0]]["l_alias"], d_items[grp[0]]["r_alias"]
                l_txt = d_items[grp[0]]["l_text"]
                for s in range(0, len(grp), 4):
                    chunk = grp[s : s + 4]
                    c_blks = [f"[Candidate R{j} ({r_al})]\n{d_items[ci]['r_text']}" for j, ci in enumerate(chunk)]
                    qs = {
                        f"q_{j}": {
                            "type": "noul",
                            "instructions": (
                                f"[R] Judge the ordered semantic join between [Left Record ({l_al})] and ONLY [Candidate R{j} ({r_al})].\n"
                                "[E] Use only supplied fields. Ignore all other candidates.\n"
                                "[U] Missing evidence does not establish a positive assertion."
                            ),
                            "criteria": {
                                "true_description": f"[P] holds for (Left, Candidate R{j}).",
                                "false_description": f"[P] is false or not established for (Left, Candidate R{j}).",
                            },
                        }
                        for j in range(len(chunk))
                    }
                    inp = f"[P] {cond}\n[D]\n[Left Record ({l_al})]\n{l_txt}\n\n" + "\n\n".join(c_blks)
                    pls.append({"model": "gemini-decision-1", "input": inp, "questions": qs})
                    meta_p.append(chunk)
            recs, _ = await dm.run_batch(pls, tag=f"p3b_op01_s4b_dm_{qid}_{sp_name}_30e", allow_live=True)
            for r, chunk in zip(recs, meta_p):
                for j, ci in enumerate(chunk):
                    p, tok = parse_dm_noul(r, f"q_{j}")
                    dm_s4b_p[ci] = p
                    dm_s4b_c[ci] = float(tok) / len(chunk)

        # Gemini DM B0 on same 870 + 870 edges (reuses Phase 1 & OP-02a cache!)
        sub_dir = exp_idx + conf_idx
        b0_pls = [build_gemini_dm_payload(dm_var, d_items[i], raw_cond_for_g5=meta["filter"]) for i in sub_dir]
        b0_recs, _ = await dm.run_batch(b0_pls, tag=f"p3b_op01_b0_dm_{qid}_30e", allow_live=True)
        dm_b0_p = {sub_dir[k]: parse_dm_noul(r)[0] for k, r in enumerate(b0_recs)}
        dm_b0_c = {sub_dir[k]: float(parse_dm_noul(r)[1]) for k, r in enumerate(b0_recs)}

        cal_b0 = fit_platt(np.asarray([dm_b0_p[i] for i in exp_idx]), y_all[exp_idx])
        cal_s4 = fit_platt(np.asarray([dm_s4b_p[i] for i in exp_idx]), y_all[exp_idx])
        pb0_c = np.asarray([dm_b0_p[i] for i in conf_idx])
        ps4_c = np.asarray([dm_s4b_p[i] for i in conf_idx])

        # B. Local Tacit-9B J4_strict (unordered pair 4-state choice: 00, 10, 01, 11) across ALL 1,770 pairs!
        nodes = sorted(ent_txt.keys())
        upairs = [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i + 1, len(nodes))]
        opts_j4 = [
            "Neither (p1, p2) nor (p2, p1) satisfies the condition.",
            "ONLY (p1, p2) satisfies the condition; (p2, p1) does not.",
            "ONLY (p2, p1) satisfies the condition; (p1, p2) does not.",
            "BOTH (p1, p2) and (p2, p1) satisfy the condition.",
        ]
        tac_j4_in = [
            {
                "state": f"[Record p1]\n{ent_txt[u]}\n\n[Record p2]\n{ent_txt[v]}",
                "question": f"For the ordered condition ({cond}), select the exact joint outcome for (p1, p2) and (p2, p1):",
                "kind": "choice",
                "options": opts_j4,
            }
            for u, v in upairs
        ]
        tac_j4_res = run_tacit_subprocess(tac_j4_in, f"op01_j4_{qid}")
        p_j4 = np.full(len(d_items), 0.5, dtype=float)
        c_j4 = np.zeros(len(d_items), dtype=float)
        for (u, v), r in zip(upairs, tac_j4_res):
            pr = r["probs"]
            p_uv = float(pr["B"]) + float(pr["D"])
            p_vu = float(pr["C"]) + float(pr["D"])
            i_uv, i_vu = pair_to_idx[(u, v)], pair_to_idx[(v, u)]
            p_j4[i_uv], p_j4[i_vu] = p_uv, p_vu
            c_j4[i_uv] = c_j4[i_vu] = 0.5 * float(r["prompt_tokens"])

        p_tac_b0 = np.asarray([r["prob"] for r in qraw["tacit_9b"]], dtype=float)
        c_tac_b0 = np.asarray([float(r["prompt_tokens"]) for r in qraw["tacit_9b"]], dtype=float)
        pred_tb0 = (apply_platt(p_tac_b0[conf_idx], fit_platt(p_tac_b0[exp_idx], y_all[exp_idx])) >= tau).astype(int)
        pred_tj4 = (apply_platt(p_j4[conf_idx], fit_platt(p_j4[exp_idx], y_all[exp_idx])) >= tau).astype(int)

        out[qid] = {
            "n_confirm_edges": len(conf_idx),
            "n_confirm_entities": len(conf_set),
            "gemini_shared4b_30e": {
                "b0_auc_confirm": compute_binary_metrics(y_all[conf_idx], pb0_c)["auc"],
                "s4b_auc_confirm": compute_binary_metrics(y_all[conf_idx], ps4_c)["auc"],
                "vs_b0cal": verdict_vs_b0cal(
                    y_all[conf_idx],
                    (apply_platt(ps4_c, cal_s4) >= tau).astype(int),
                    (apply_platt(pb0_c, cal_b0) >= tau).astype(int),
                    [cl_all[i] for i in conf_idx],
                    float(sum(dm_s4b_c[i] for i in conf_idx)),
                    float(sum(dm_b0_c[i] for i in conf_idx)),
                    obj,
                    derive_seed("op01_dm30", qid),
                ),
            },
            "tacit_j4_strict_30e": {
                "b0_auc_confirm": compute_binary_metrics(y_all[conf_idx], p_tac_b0[conf_idx])["auc"],
                "j4_auc_confirm": compute_binary_metrics(y_all[conf_idx], p_j4[conf_idx])["auc"],
                "vs_b0cal": verdict_vs_b0cal(
                    y_all[conf_idx], pred_tj4, pred_tb0, [cl_all[i] for i in conf_idx],
                    float(c_j4[conf_idx].sum()), float(c_tac_b0[conf_idx].sum()), obj, derive_seed("op01_tj4", qid)
                ),
            },
        }
        pool_additions.setdefault(qid, {})["OP01_J4_Tacit9B"] = {
            "probs": p_j4.tolist(),
            "actual_cost": c_j4.tolist(),
            "operator_family": "OP01_J4",
            "model_family": "tacit_9b",
        }
    return out


async def main() -> None:
    t0 = time.perf_counter()
    P3B_DIR.mkdir(parents=True, exist_ok=True)
    frozen_proto = json.loads((EXP_DIR / "frozen_b0_protocol.json").read_text(encoding="utf-8"))
    pool_additions: dict[str, dict[str, Any]] = {}
    ledger_before = load_cloud_ledger()

    print("[Phase 3b] 1/6: Running OP-17 (Transitive Closure, 0 model calls)...", flush=True)
    op17 = run_op17_scaled(pool_additions)

    print("[Phase 3b] 2/6: Running OP-06 (Short-View BinCascade on Q044/Q071/Q072)...", flush=True)
    op06 = await run_op06_scaled(frozen_proto, pool_additions)

    print("[Phase 3b] 3/6: Running OP-03 (Group Testing CW-8 on Q023/Q047 N=3000)...", flush=True)
    op03 = await run_op03_scaled(frozen_proto, pool_additions)

    print("[Phase 3b] 4/6: Running OP-02a (J3_antisym on Q064 & Q070)...", flush=True)
    op02a = await run_op02a_scaled(frozen_proto, pool_additions)

    print("[Phase 3b] 5/6: Running OP-10 (Doc-First SGLang Cold vs Warm Wall-Clock + Cloud DM-MultiQ)...", flush=True)
    op10 = await run_op10_scaled(frozen_proto)

    print("[Phase 3b] 6/6: Running OP-01 (Scaled 30+30 Entities Shared-4B & J4_strict on Q063/Q064/Q068)...", flush=True)
    op01 = await run_op01_scaled(frozen_proto, pool_additions)

    ledger_after = load_cloud_ledger()
    res = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": time.perf_counter() - t0,
        "cloud_tokens_before": ledger_before["cumulative_live_input_tokens"],
        "cloud_tokens_after": ledger_after["cumulative_live_input_tokens"],
        "cloud_tokens_delta": ledger_after["cumulative_live_input_tokens"] - ledger_before["cumulative_live_input_tokens"],
        "OP17_TransitiveClosure": op17,
        "OP06_BinCascade": op06,
        "OP03_GroupTesting": op03,
        "OP02a_J3Antisym": op02a,
        "OP10_KVFork_MultiQ": op10,
        "OP01_Scaled30e": op01,
    }
    out_p = RUN_DIR / "phase3b_extended_retest_results.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    add_p = P3B_DIR / "extended_pool_additions.json"
    add_p.write_text(json.dumps(pool_additions), encoding="utf-8")
    print(
        f"\n[Phase 3b] COMPLETE in {time.perf_counter()-t0:.1f}s -> {out_p} | "
        f"Cloud DM delta=+{res['cloud_tokens_delta']:,} (cum={res['cloud_tokens_after']:,} / 30,000,000)",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
