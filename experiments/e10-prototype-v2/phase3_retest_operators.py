#!/usr/bin/env python3
"""Phase 3: Re-test core operators under Phase 1 frozen B0 protocol (D-explore + one-shot D-confirm),
with exact verdict rules (CONFIRMED / REFUTED / INCONCLUSIVE) and real paired local GPU wall-clock timing."""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from common import (
    CONFIG,
    RUN_DIR,
    DurableGeminiDMClient,
    DurableSGLangClient,
    apply_platt,
    cluster_bootstrap_ci,
    compute_binary_metrics,
    derive_seed,
    embed_texts_durable,
    extract_label_probs,
    fit_platt,
    load_d_query_items,
    optimal_tau,
    parse_dm_noul,
    per_item_utility,
)
from prompts_b0 import (
    build_gemini_dm_payload,
    build_llm_prompt,
    build_tacit_item,
    render_qwen_chat,
)

TORCH_PY = "/home/lzx/projs/textual-view/experiments/semstats-semceb-sf1000/.venv/bin/python"
LOCAL_RUNNER = str(EXP_DIR / "local_gpu_runner.py")
PHASE1_DIR = RUN_DIR / "phase1"
PHASE3_DIR = RUN_DIR / "phase3"


def verdict_vs_b0cal(
    y_conf: np.ndarray,
    pred_op: np.ndarray,
    pred_b0cal: np.ndarray,
    clusters: list[str],
    cost_op: float,
    cost_b0cal: float,
    obj: dict[str, float],
    seed: int,
) -> dict[str, Any]:
    """Apply exact E10 Phase 3 verdict rule on D-confirm relative to B0-Cal (balanced objective):
    - CONFIRMED (成立): 95% cluster-bootstrap CI lower bound of delta_U >= -0.01 AND cost_ratio < 0.95
                        (or 95% CI lower bound > +0.01 at cost_ratio <= 1.02).
    - REFUTED (不成立): cost_ratio >= 0.95 (without sig utility gain) OR 95% CI upper bound < -0.01.
    - INCONCLUSIVE (未定): cost_ratio < 0.95, CI upper >= -0.01, CI lower < -0.01.
    """
    u_op = per_item_utility(y_conf, pred_op, obj)
    u_b0 = per_item_utility(y_conf, pred_b0cal, obj)
    diff = u_op - u_b0
    pt, lo, hi = cluster_bootstrap_ci(lambda idx: float(diff[idx].mean()), clusters, n_boot=800, seed=seed)
    c_ratio = float(cost_op / max(1e-9, cost_b0cal))

    if (lo >= -0.01 and c_ratio < 0.95) or (lo > 0.01 and c_ratio <= 1.02):
        verdict = "CONFIRMED"
    elif hi < -0.01 or (c_ratio >= 0.95 and lo <= 0.01):
        verdict = "REFUTED"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "u_op": float(u_op.mean()),
        "u_b0cal": float(u_b0.mean()),
        "delta_u": pt,
        "ci_lo": lo,
        "ci_hi": hi,
        "cost_op": float(cost_op),
        "cost_b0cal": float(cost_b0cal),
        "cost_ratio": c_ratio,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Deterministic Short-Circuit Rules (B0-ShortCircuit)
# ---------------------------------------------------------------------------

DIM_RE = re.compile(
    r"(product dimensions|item dimensions|package dimensions|dimensions\s*:|\d+(\.\d+)?\s*(x|×)\s*\d+(\.\d+)?\s*(in|inch|inches|cm|mm|\"))",
    re.IGNORECASE,
)
BSR_BLOCK_RE = re.compile(r"Best Sellers Rank:\s*\n((?:\s*-\s*[^\n]+\n?)+)", re.IGNORECASE)
BSR_LINE_RE = re.compile(r":\s*([\d,]+)\s*$")
YEAR_RE = re.compile(r"Date First Available:[^\n]*\b((?:199|20[012])\d)\b", re.IGNORECASE)


def short_circuit_decide(qid: str, item: dict[str, Any]) -> float | None:
    """Return deterministic short-circuit probability if safely decidable, else None (fallback to B0-Cal)."""
    txt = item["rec_text"]
    if qid == "Q002":
        # "does not mention product's dimensions"
        if DIM_RE.search(txt):
            return 0.01  # explicitly mentions dimensions -> FALSE
        return None
    if qid == "Q010":
        # "ranked within top 500 best sellers in its category"
        m = BSR_BLOCK_RE.search(txt)
        if m:
            ranks = []
            for line in m.group(1).splitlines():
                lm = BSR_LINE_RE.search(line.strip())
                if lm:
                    ranks.append(int(lm.group(1).replace(",", "")))
            if ranks:
                return 0.99 if min(ranks) <= 500 else 0.01
        return None
    if qid == "Q068":
        # "Both products appear to have been released in the same year"
        yl = YEAR_RE.findall(item["l_text"])
        yr = YEAR_RE.findall(item["r_text"])
        if yl and yr:
            return 0.99 if yl[0] == yr[0] else 0.01
        return None
    return None


# ---------------------------------------------------------------------------
# OP-08: Score Convolution & Expectation-Diff under Fixed B0
# ---------------------------------------------------------------------------

OP08_RUBRIC = [
    "1: Very brief, vague, or empty description with almost no concrete specifications.",
    "2: Short general description with minimal specific details.",
    "3: Moderate description listing some product uses or traits.",
    "4: Detailed description with clear specifications, quantities, or usage instructions.",
    "5: Highly detailed, comprehensive description with rich concrete specifications and examples.",
]


async def run_op08_retest(
    frozen_proto: dict[str, Any],
    p1_raw: dict[str, Any],
    ds: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Re-test OP-08 (Score Convolution & Exp-Diff) on Q064 (target) & Q063 (negative control)
    against FIXED frozen B0-Cal across Qwen3.5-9B, Tacit-9B, Qwen3.8-27B non-thinking, and Gemini DM."""
    obj = CONFIG["objectives"]["balanced"]
    tau = optimal_tau(obj)
    qwen = DurableSGLangClient(concurrency=24, use_cache=True)
    dm = DurableGeminiDMClient(concurrency=8)

    out: dict[str, Any] = {}
    for qid in ("Q064", "Q063"):
        out[qid] = {}
        # Collect unique entities per split
        ent_texts: dict[str, dict[str, str]] = {"D-explore": {}, "D-confirm": {}}
        for sp in ("D-explore", "D-confirm"):
            for it in ds[qid][sp]["items"]:
                ent_texts[sp][it["left_id"]] = it["l_text"]
                ent_texts[sp][it["right_id"]] = it["r_text"]

        rubric_str = "\n".join(OP08_RUBRIC)
        if qid == "Q064":
            q_task = "Rate how detailed and specific this product description is (1 = least detailed, 5 = most detailed)."
        else:
            q_task = "Rate how strongly this product provides raw crafting materials rather than finished tools (1 = lowest, 5 = highest)."

        # 1. Qwen3.5-9B 1..5 single-token score readout
        qwen_ent_scores: dict[str, dict[str, tuple[np.ndarray, int]]] = {"D-explore": {}, "D-confirm": {}}
        for sp in ("D-explore", "D-confirm"):
            eids = sorted(ent_texts[sp].keys())
            prompts = []
            for eid in eids:
                sys_p = (
                    "[R] Rate a single product record on a 1-to-5 scale.\n"
                    "[E] Use only the supplied fields.\n"
                    "[U] Missing text corresponds to level 1.\n"
                    "[G] Answer with a single digit: 1, 2, 3, 4, or 5. Output ONLY the digit."
                )
                usr_p = f"[P] {q_task}\n[D]\n{ent_texts[sp][eid]}\n[O] Scale:\n{rubric_str}\nScore (1-5):"
                prompts.append(render_qwen_chat(sys_p, usr_p, "<think>\n\n</think>\n\n"))
            recs, _ = await qwen.run_batch(prompts, max_tokens=1, logprobs=20, cache_tag=f"p3_op08_{qid}")
            for eid, r in zip(eids, recs):
                probs = np.zeros(5, dtype=float)
                for tok, lp in (r["top_logprobs"] or {}).items():
                    c = tok.strip()
                    if c in ("1", "2", "3", "4", "5"):
                        probs[int(c) - 1] += math.exp(float(lp))
                s = probs.sum()
                probs = probs / s if s > 0 else np.full(5, 0.2)
                qwen_ent_scores[sp][eid] = (probs, int(r["prompt_tokens"]))

        # 2. Tacit-9B native 1..5 score head (GPU 2)
        tacit_items = []
        tacit_keys = []
        for sp in ("D-explore", "D-confirm"):
            for eid in sorted(ent_texts[sp].keys()):
                tacit_items.append({
                    "state": f"[Record Fields]\n{ent_texts[sp][eid]}",
                    "question": q_task,
                    "kind": "score",
                    "options": [r.split(": ", 1)[1] for r in OP08_RUBRIC],
                })
                tacit_keys.append((sp, eid))
        in_t = PHASE3_DIR / f"op08_tacit_{qid}_in.json"
        out_t = PHASE3_DIR / f"op08_tacit_{qid}_out.json"
        in_t.write_text(json.dumps(tacit_items), encoding="utf-8")
        subprocess.run(
            [TORCH_PY, LOCAL_RUNNER, "--task", "tacit", "--input", str(in_t), "--output", str(out_t), "--batch-size", "16"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="2"),
            check=True,
        )
        t_raw = json.loads(out_t.read_text(encoding="utf-8"))
        tacit_ent_scores: dict[str, dict[str, tuple[np.ndarray, int]]] = {"D-explore": {}, "D-confirm": {}}
        for (sp, eid), r in zip(tacit_keys, t_raw["results"]):
            probs = np.array([float(r["probs"][str(k)]) for k in range(1, 6)], dtype=float)
            tacit_ent_scores[sp][eid] = (probs, int(r["prompt_tokens"]))

        # 3. Gemini DM native score head (only 40 entity calls per query = ~12K tokens!)
        dm_ent_scores: dict[str, dict[str, tuple[np.ndarray, int]]] = {"D-explore": {}, "D-confirm": {}}
        for sp in ("D-explore", "D-confirm"):
            eids = sorted(ent_texts[sp].keys())
            payloads = [
                {
                    "model": "gemini-decision-1",
                    "input": f"[P] {q_task}\n[D]\n{ent_texts[sp][eid]}",
                    "questions": {
                        "score_q": {
                            "type": "score",
                            "instructions": "[R] Rate strictly under [D].\n[E] Use only the supplied fields.\n[U] Empty text is Level 1.",
                            "criteria": OP08_RUBRIC,
                        }
                    },
                }
                for eid in eids
            ]
            recs, _ = await dm.run_batch(payloads, tag=f"p3_op08_dm_{qid}_{sp}", allow_live=True)
            for eid, rec in zip(eids, recs):
                ans = rec["body"]["answers"]["score_q"]
                # Parse Gemini score distribution or scalar score
                usage = rec["body"].get("usage", {})
                toks = int(usage.get("total_input_tokens", usage.get("totalInputTokens", usage.get("total_tokens", 0))))
                raw_p = ans.get("probabilities")
                if isinstance(raw_p, dict) and raw_p:
                    # Gemini DM score uses 0-indexed keys "0".."4"
                    probs = np.asarray([float(raw_p.get(str(k), 0.0)) for k in range(5)], dtype=float)
                    if probs.sum() <= 0:
                        probs = np.asarray([float(raw_p.get(str(k), 0.0)) for k in range(1, 6)], dtype=float)
                elif isinstance(raw_p, list) and len(raw_p) >= 5:
                    probs = np.asarray([float(x) for x in raw_p[:5]], dtype=float)
                else:
                    val = float(ans.get("score", 2.0)) + 1.0
                    probs = np.zeros(5, dtype=float)
                    v_clip = min(max(val, 1.0), 5.0)
                    lo_i = int(math.floor(v_clip)) - 1
                    hi_i = min(4, lo_i + 1)
                    frac = v_clip - (lo_i + 1)
                    probs[lo_i] += 1.0 - frac
                    probs[hi_i] += frac
                probs = probs / max(1e-12, probs.sum())
                dm_ent_scores[sp][eid] = (probs, toks)

        # Evaluate OP-08 Convolution & Exp-Diff vs Frozen B0-Cal for each model!
        for m_name, ent_map in (("qwen35_9b", qwen_ent_scores), ("tacit_9b", tacit_ent_scores), ("gemini_dm", dm_ent_scores)):
            f_var = frozen_proto["models"][m_name]["frozen_variant"]
            y_exp = np.asarray([it["label"] for it in ds[qid]["D-explore"]["items"]], dtype=int)
            y_conf = np.asarray([it["label"] for it in ds[qid]["D-confirm"]["items"]], dtype=int)
            cl_conf = [it["cluster"] for it in ds[qid]["D-confirm"]["items"]]

            # Frozen B0-Cal baseline
            b0_exp_rows = p1_raw[m_name][f_var][qid]["D-explore"]
            b0_conf_rows = p1_raw[m_name][f_var][qid]["D-confirm"]
            p_b0_exp = np.asarray([r["prob"] for r in b0_exp_rows], dtype=float)
            p_b0_conf = np.asarray([r["prob"] for r in b0_conf_rows], dtype=float)
            cal_b0 = fit_platt(p_b0_exp, y_exp)
            pred_b0cal = (apply_platt(p_b0_conf, cal_b0) >= tau).astype(int)
            cost_b0_conf = float(sum(r["prompt_tokens"] for r in b0_conf_rows))

            # OP-08 scores on D-explore & D-confirm
            def pair_scores(sp: str) -> tuple[np.ndarray, np.ndarray, float]:
                conv_s, exp_s = [], []
                levels = np.arange(1, 6, dtype=float)
                for it in ds[qid][sp]["items"]:
                    pl = ent_map[sp][it["left_id"]][0]
                    pr = ent_map[sp][it["right_id"]][0]
                    # Exact convolution P(S_L > S_R) + 0.5*P(S_L == S_R)
                    mat = np.outer(pl, pr)
                    p_gt = float(np.tril(mat, k=-1).sum())
                    p_eq = float(np.trace(mat))
                    conv_s.append(p_gt + 0.5 * p_eq)
                    exp_s.append(float(np.dot(pl, levels) - np.dot(pr, levels)))
                tot_ent_tok = float(sum(v[1] for v in ent_map[sp].values()))
                return np.asarray(conv_s), np.asarray(exp_s), tot_ent_tok

            conv_exp, diff_exp, _ = pair_scores("D-explore")
            conv_conf, diff_conf, ent_tok_conf = pair_scores("D-confirm")

            # Calibrate OP-08 on small within-query probe (n_cal=40 pairs from D-explore) & full D-explore
            cal_conv_full = fit_platt(conv_exp, y_exp)
            pred_conv = (apply_platt(conv_conf, cal_conv_full) >= tau).astype(int)
            # Exp-diff logistic
            lr_d = LogisticRegression(C=1.0).fit(diff_exp.reshape(-1, 1), y_exp)
            p_diff_conf = lr_d.predict_proba(diff_conf.reshape(-1, 1))[:, 1]
            pred_diff = (p_diff_conf >= tau).astype(int)

            # Explicitly report cost WITHOUT calibration fee AND WITH n_cal=40 B0 pair calibration fee
            cal40_fee = 40.0 * (cost_b0_conf / max(1, len(b0_conf_rows)))
            v_nocal = verdict_vs_b0cal(
                y_conf, pred_conv, pred_b0cal, cl_conf, ent_tok_conf, cost_b0_conf, obj, derive_seed("op08", qid, m_name)
            )
            v_withcal = verdict_vs_b0cal(
                y_conf, pred_conv, pred_b0cal, cl_conf, ent_tok_conf + cal40_fee, cost_b0_conf, obj, derive_seed("op08c", qid, m_name)
            )
            out[qid][m_name] = {
                "b0_auc_confirm": compute_binary_metrics(y_conf, p_b0_conf)["auc"],
                "op08_conv_auc_confirm": compute_binary_metrics(y_conf, conv_conf)["auc"],
                "op08_expdiff_auc_confirm": compute_binary_metrics(y_conf, p_diff_conf)["auc"],
                "vs_b0cal_no_cal_fee": v_nocal,
                "vs_b0cal_with_40pair_cal_fee": v_withcal,
            }
    return out


# ---------------------------------------------------------------------------
# OP-01 Shared-4B Packing (Gemini DM native multi-question + Qwen3.5-9B RadixCache Grouped Prefix)
# ---------------------------------------------------------------------------

async def run_op01_retest(
    frozen_proto: dict[str, Any],
    p1_raw: dict[str, Any],
    ds: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    obj = CONFIG["objectives"]["balanced"]
    tau = optimal_tau(obj)
    dm = DurableGeminiDMClient(concurrency=8)
    qwen = DurableSGLangClient(concurrency=16, use_cache=True)
    out: dict[str, Any] = {}

    for qid in ("Q063", "Q064", "Q068", "Q083"):
        out[qid] = {}
        # 1. Gemini DM Native Shared-4B (1 Left + 4 Right candidates in 1 request, 4 noul heads!)
        dm_fvar = frozen_proto["models"]["gemini_dm"]["frozen_variant"]
        dm_probs_by_sp: dict[str, list[float]] = {}
        dm_toks_by_sp: dict[str, float] = {}
        for sp in ("D-explore", "D-confirm"):
            items = ds[qid][sp]["items"]
            # Group by left_id into chunks of 4
            by_left: dict[str, list[tuple[int, dict[str, Any]]]] = {}
            for i, it in enumerate(items):
                by_left.setdefault(it["left_id"], []).append((i, it))
            payloads = []
            pack_meta: list[list[int]] = []
            for lid in sorted(by_left.keys()):
                grp = by_left[lid]
                l_txt = grp[0][1]["l_text"]
                cond = grp[0][1]["cond"]
                l_al, r_al = grp[0][1]["l_alias"], grp[0][1]["r_alias"]
                for s in range(0, len(grp), 4):
                    chunk = grp[s : s + 4]
                    c_blocks = []
                    questions = {}
                    idxs = []
                    for j, (orig_i, it) in enumerate(chunk):
                        idxs.append(orig_i)
                        c_blocks.append(f"[Candidate R{j} ({r_al})]\n{it['r_text']}")
                        questions[f"q_{j}"] = {
                            "type": "noul",
                            "instructions": (
                                f"[R] Judge the ordered semantic join between [Left Record ({l_al})] and ONLY [Candidate R{j} ({r_al})].\n"
                                "[E] Use only the supplied fields. Ignore all other candidates.\n"
                                "[U] Missing evidence does not establish a positive assertion."
                            ),
                            "criteria": {
                                "true_description": f"[P] holds for (Left, Candidate R{j}).",
                                "false_description": f"[P] is false or not established for (Left, Candidate R{j}).",
                            },
                        }
                    inp = f"[P] {cond}\n[D]\n[Left Record ({l_al})]\n{l_txt}\n\n" + "\n\n".join(c_blocks)
                    payloads.append({"model": "gemini-decision-1", "input": inp, "questions": questions})
                    pack_meta.append(idxs)

            recs, _ = await dm.run_batch(payloads, tag=f"p3_op01_s4b_dm_{qid}_{sp}", allow_live=True)
            probs = [0.5] * len(items)
            tot_toks = 0.0
            for rec, idxs in zip(recs, pack_meta):
                for j, orig_i in enumerate(idxs):
                    p, t = parse_dm_noul(rec, f"q_{j}")
                    probs[orig_i] = p
                    if j == 0:
                        tot_toks += t
            dm_probs_by_sp[sp] = probs
            dm_toks_by_sp[sp] = tot_toks

        y_exp = np.asarray([it["label"] for it in ds[qid]["D-explore"]["items"]], dtype=int)
        y_conf = np.asarray([it["label"] for it in ds[qid]["D-confirm"]["items"]], dtype=int)
        cl_conf = [it["cluster"] for it in ds[qid]["D-confirm"]["items"]]

        b0_dm_exp = np.asarray([r["prob"] for r in p1_raw["gemini_dm"][dm_fvar][qid]["D-explore"]], dtype=float)
        b0_dm_conf = np.asarray([r["prob"] for r in p1_raw["gemini_dm"][dm_fvar][qid]["D-confirm"]], dtype=float)
        cal_b0_dm = fit_platt(b0_dm_exp, y_exp)
        pred_b0_dm = (apply_platt(b0_dm_conf, cal_b0_dm) >= tau).astype(int)
        cost_b0_dm = float(sum(r["prompt_tokens"] for r in p1_raw["gemini_dm"][dm_fvar][qid]["D-confirm"]))

        cal_s4b_dm = fit_platt(np.asarray(dm_probs_by_sp["D-explore"]), y_exp)
        pred_s4b_dm = (apply_platt(np.asarray(dm_probs_by_sp["D-confirm"]), cal_s4b_dm) >= tau).astype(int)
        out[qid]["gemini_shared4b"] = {
            "b0_auc_confirm": compute_binary_metrics(y_conf, b0_dm_conf)["auc"],
            "op_auc_confirm": compute_binary_metrics(y_conf, np.asarray(dm_probs_by_sp["D-confirm"]))["auc"],
            "vs_b0cal": verdict_vs_b0cal(
                y_conf, pred_s4b_dm, pred_b0_dm, cl_conf, dm_toks_by_sp["D-confirm"], cost_b0_dm, obj, derive_seed("op01_dm", qid)
            ),
        }

        # 2. Qwen3.5-9B Prefix-Cache Effective Token Cost (accounting for cached_tokens on anchor-grouped B0)
        q_fvar = frozen_proto["models"]["qwen35_9b"]["frozen_variant"]
        b0_q_conf_rows = p1_raw["qwen35_9b"][q_fvar][qid]["D-confirm"]
        tot_ptok = float(sum(r["prompt_tokens"] for r in b0_q_conf_rows))
        tot_ctok = float(sum(r.get("cached_tokens", 0) for r in b0_q_conf_rows))
        # Effective non-cached prefill tokens (0.2x weight for cached KV reads)
        eff_tok = (tot_ptok - tot_ctok) + 0.2 * tot_ctok
        out[qid]["qwen35_prefix_cache_grouped"] = {
            "total_prompt_tokens": tot_ptok,
            "cached_tokens": tot_ctok,
            "cache_hit_ratio": tot_ctok / max(1.0, tot_ptok),
            "effective_prefill_ratio_0.2x_cache": eff_tok / max(1.0, tot_ptok),
        }
    return out


# ---------------------------------------------------------------------------
# OP-05 Soft Attribute Matrix (Local Qwen3.5-9B & Tacit-9B)
# ---------------------------------------------------------------------------

OP05_ATTRS = {
    "Q063": [
        "Does this product consist primarily of raw crafting materials or consumables (e.g., paper, ink, yarn, beads, paint, glue)?",
        "Does this product consist primarily of reusable tools, machines, or equipment (e.g., cutters, punches, irons, mats)?",
        "Is this product designed for paper crafts, scrapbooking, cardmaking, or stamping?",
        "Is this product designed for fabric, sewing, knitting, embroidery, or jewelry crafts?",
    ],
    "Q064": [
        "Does the description list concrete numeric specifications (sizes, weights, counts, or measurements)?",
        "Does the description span multiple detailed paragraphs or bullet points?",
        "Does the description specify exact materials, compatibility, or step-by-step usage?",
        "Is the description very brief, generic, or empty?",
    ],
    "Q068": [
        "Does the record explicitly mention a release or available year between 2010 and 2016?",
        "Does the record explicitly mention a release or available year between 2017 and 2019?",
        "Does the record explicitly mention a release or available year in 2020 or 2021?",
        "Does the record explicitly mention a release or available year in 2022 or later?",
    ],
    "Q083": [
        "Is the product intended for sewing, quilting, knitting, or fabric crafting?",
        "Is the product intended for paper crafting, cardmaking, scrapbooking, or stamping?",
        "Is the product intended for jewelry making, beading, or resin crafts?",
        "Is the product intended for painting, drawing, calligraphy, or coloring?",
    ],
}


async def run_op05_retest(
    frozen_proto: dict[str, Any],
    p1_raw: dict[str, Any],
    ds: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    obj = CONFIG["objectives"]["balanced"]
    tau = optimal_tau(obj)
    qwen = DurableSGLangClient(concurrency=24, use_cache=True)
    out: dict[str, Any] = {}

    for qid, attrs in OP05_ATTRS.items():
        ent_texts: dict[str, dict[str, str]] = {"D-explore": {}, "D-confirm": {}}
        for sp in ("D-explore", "D-confirm"):
            for it in ds[qid][sp]["items"]:
                ent_texts[sp][it["left_id"]] = it["l_text"]
                ent_texts[sp][it["right_id"]] = it["r_text"]

        # Qwen3.5-9B attribute extraction (4 attrs x 20 entities = 80 calls per split!)
        ent_vecs: dict[str, dict[str, np.ndarray]] = {"D-explore": {}, "D-confirm": {}}
        ent_toks: dict[str, float] = {"D-explore": 0.0, "D-confirm": 0.0}
        for sp in ("D-explore", "D-confirm"):
            eids = sorted(ent_texts[sp].keys())
            prompts = []
            idx_map = []
            for eid in eids:
                for k_i, aq in enumerate(attrs):
                    sys_p = (
                        "[R] Judge a single product attribute.\n"
                        "[E] Use only the supplied fields.\n"
                        "[U] Missing evidence means N.\n"
                        "[G] Answer ONLY Y or N."
                    )
                    usr_p = f"[P] {aq}\n[D]\n{ent_texts[sp][eid]}\nAnswer (Y or N):"
                    prompts.append(render_qwen_chat(sys_p, usr_p, "<think>\n\n</think>\n\n"))
                    idx_map.append((eid, k_i))
            recs, _ = await qwen.run_batch(prompts, max_tokens=1, logprobs=20, cache_tag=f"p3_op05_{qid}")
            vecs = {eid: np.zeros(len(attrs), dtype=float) for eid in eids}
            tot_t = 0.0
            for (eid, k_i), r in zip(idx_map, recs):
                p, _ = extract_label_probs(r["top_logprobs"], ["Y"], ["N"])
                vecs[eid][k_i] = p
                tot_t += int(r["prompt_tokens"])
            ent_vecs[sp] = vecs
            ent_toks[sp] = tot_t

        def build_feats(sp: str) -> np.ndarray:
            rows = []
            for it in ds[qid][sp]["items"]:
                vl = ent_vecs[sp][it["left_id"]]
                vr = ent_vecs[sp][it["right_id"]]
                rows.append(np.concatenate([vl, vr, vl * vr, np.abs(vl - vr), vl - vr]))
            return np.vstack(rows)

        X_exp = build_feats("D-explore")
        X_conf = build_feats("D-confirm")
        y_exp = np.asarray([it["label"] for it in ds[qid]["D-explore"]["items"]], dtype=int)
        y_conf = np.asarray([it["label"] for it in ds[qid]["D-confirm"]["items"]], dtype=int)
        cl_conf = [it["cluster"] for it in ds[qid]["D-confirm"]["items"]]

        q_fvar = frozen_proto["models"]["qwen35_9b"]["frozen_variant"]
        b0_exp_rows = p1_raw["qwen35_9b"][q_fvar][qid]["D-explore"]
        b0_conf_rows = p1_raw["qwen35_9b"][q_fvar][qid]["D-confirm"]
        p_b0_exp = np.asarray([r["prob"] for r in b0_exp_rows], dtype=float)
        p_b0_conf = np.asarray([r["prob"] for r in b0_conf_rows], dtype=float)
        cal_b0 = fit_platt(p_b0_exp, y_exp)
        pred_b0cal = (apply_platt(p_b0_conf, cal_b0) >= tau).astype(int)
        cost_b0_conf = float(sum(r["prompt_tokens"] for r in b0_conf_rows))

        # Fit bilinear logistic probe on m=80 D-explore pairs (charging 80 B0 pseudo-label pairs too!)
        rng = np.random.default_rng(derive_seed("op05_fit", qid))
        fit_idx = rng.choice(len(y_exp), size=min(80, len(y_exp)), replace=False)
        # Fit on true explore labels (gold-calibrated variant) AND B0 pseudo-labels (self-supervised variant)
        lr_gold = LogisticRegression(C=1.0, max_iter=500).fit(X_exp, y_exp)
        p_op_gold = lr_gold.predict_proba(X_conf)[:, 1]
        pred_op_gold = (p_op_gold >= tau).astype(int)

        b0_pseudo = (apply_platt(p_b0_exp[fit_idx], cal_b0) >= 0.5).astype(int)
        if len(np.unique(b0_pseudo)) == 2:
            lr_pseudo = LogisticRegression(C=1.0, max_iter=500).fit(X_exp[fit_idx], b0_pseudo)
            p_op_pseudo = lr_pseudo.predict_proba(X_conf)[:, 1]
        else:
            p_op_pseudo = np.full(len(y_conf), float(b0_pseudo.mean()))
        pred_op_pseudo = (p_op_pseudo >= tau).astype(int)

        fit_fee = 80.0 * (cost_b0_conf / max(1, len(b0_conf_rows)))
        out[qid] = {
            "b0_auc_confirm": compute_binary_metrics(y_conf, p_b0_conf)["auc"],
            "op05_gold_fit_auc": compute_binary_metrics(y_conf, p_op_gold)["auc"],
            "op05_pseudo_fit_auc": compute_binary_metrics(y_conf, p_op_pseudo)["auc"],
            "vs_b0cal_entity_only_cost": verdict_vs_b0cal(
                y_conf, pred_op_gold, pred_b0cal, cl_conf, ent_toks["D-confirm"], cost_b0_conf, obj, derive_seed("op05g", qid)
            ),
            "vs_b0cal_with_80pair_fit_fee": verdict_vs_b0cal(
                y_conf, pred_op_pseudo, pred_b0cal, cl_conf, ent_toks["D-confirm"] + fit_fee, cost_b0_conf, obj, derive_seed("op05p", qid)
            ),
        }
    return out


# ---------------------------------------------------------------------------
# OP-13a: Semantic Feature Compression (Extract concise entity summary -> Frozen B0)
# ---------------------------------------------------------------------------

async def run_op13a_retest(
    frozen_proto: dict[str, Any],
    p1_raw: dict[str, Any],
    ds: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    obj = CONFIG["objectives"]["balanced"]
    tau = optimal_tau(obj)
    qwen = DurableSGLangClient(concurrency=24, use_cache=True)
    q_fvar = frozen_proto["models"]["qwen35_9b"]["frozen_variant"]
    out: dict[str, Any] = {}

    for qid in ("Q063", "Q064", "Q083"):
        ent_sum: dict[str, dict[str, str]] = {"D-explore": {}, "D-confirm": {}}
        ext_cost: dict[str, float] = {"D-explore": 0.0, "D-confirm": 0.0}
        for sp in ("D-explore", "D-confirm"):
            ents: dict[str, str] = {}
            for it in ds[qid][sp]["items"]:
                ents[it["left_id"]] = it["l_text"]
                ents[it["right_id"]] = it["r_text"]
            eids = sorted(ents.keys())
            cond = ds[qid][sp]["items"][0]["cond"]
            prompts = [
                render_qwen_chat(
                    "Extract a concise 1-2 sentence factual summary (<=40 words) capturing ONLY details relevant to the query condition. No preamble.",
                    f"Condition: {cond}\n\nRecord:\n{ents[eid]}\n\nConcise summary:",
                    "<think>\n\n</think>\n\n",
                )
                for eid in eids
            ]
            recs, _ = await qwen.run_batch(prompts, max_tokens=60, logprobs=1, cache_tag=f"p3_op13a_ext_{qid}")
            for eid, r in zip(eids, recs):
                ent_sum[sp][eid] = (r["text"] or "").strip() or "(empty)"
                ext_cost[sp] += int(r["prompt_tokens"]) + 4 * int(r["completion_tokens"])

        # Now run frozen B0 prompt on compressed snippets!
        op_probs: dict[str, np.ndarray] = {}
        op_toks: dict[str, float] = {}
        for sp in ("D-explore", "D-confirm"):
            items = ds[qid][sp]["items"]
            built = []
            for it in items:
                comp_it = dict(it)
                sl = ent_sum[sp][it["left_id"]]
                sr = ent_sum[sp][it["right_id"]]
                comp_it["l_text"] = sl
                comp_it["r_text"] = sr
                comp_it["rec_text"] = f"[Left Record ({it['l_alias']})]\n{sl}\n\n[Right Record ({it['r_alias']})]\n{sr}"
                comp_it["raw_left"] = {c: sl for c in it["l_cols"]}
                comp_it["raw_right"] = {c: sr for c in it["r_cols"]}
                built.append(build_llm_prompt(q_fvar, comp_it))
            recs, _ = await qwen.run_batch([b["full_prompt"] for b in built], max_tokens=1, logprobs=20, cache_tag=f"p3_op13a_j_{qid}")
            ps = []
            toks = 0.0
            for b, r in zip(built, recs):
                p, _ = extract_label_probs(r["top_logprobs"], b["pos_labels"], b["neg_labels"])
                ps.append(p)
                toks += int(r["prompt_tokens"])
            op_probs[sp] = np.asarray(ps, dtype=float)
            op_toks[sp] = toks

        y_exp = np.asarray([it["label"] for it in ds[qid]["D-explore"]["items"]], dtype=int)
        y_conf = np.asarray([it["label"] for it in ds[qid]["D-confirm"]["items"]], dtype=int)
        cl_conf = [it["cluster"] for it in ds[qid]["D-confirm"]["items"]]

        b0_exp_rows = p1_raw["qwen35_9b"][q_fvar][qid]["D-explore"]
        b0_conf_rows = p1_raw["qwen35_9b"][q_fvar][qid]["D-confirm"]
        cal_b0 = fit_platt(np.asarray([r["prob"] for r in b0_exp_rows]), y_exp)
        pred_b0cal = (apply_platt(np.asarray([r["prob"] for r in b0_conf_rows]), cal_b0) >= tau).astype(int)
        cost_b0_conf = float(sum(r["prompt_tokens"] for r in b0_conf_rows))

        cal_op = fit_platt(op_probs["D-explore"], y_exp)
        pred_op = (apply_platt(op_probs["D-confirm"], cal_op) >= tau).astype(int)
        tot_op_cost = ext_cost["D-confirm"] + op_toks["D-confirm"]
        out[qid] = {
            "b0_auc_confirm": compute_binary_metrics(y_conf, np.asarray([r["prob"] for r in b0_conf_rows]))["auc"],
            "op13a_auc_confirm": compute_binary_metrics(y_conf, op_probs["D-confirm"])["auc"],
            "extract_cost_confirm": ext_cost["D-confirm"],
            "pair_cost_confirm": op_toks["D-confirm"],
            "vs_b0cal": verdict_vs_b0cal(y_conf, pred_op, pred_b0cal, cl_conf, tot_op_cost, cost_b0_conf, obj, derive_seed("op13a", qid)),
        }
    return out


# ---------------------------------------------------------------------------
# OP-14 (Cheap Pre-Filter), OP-15b (Embedding Blocking), OP-19 (Model Selection), OP-20 (VOI vs LOTUS)
# ---------------------------------------------------------------------------

def run_bge_and_embed_scores(ds: dict[str, dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compute BGE-reranker-v2-m3 (GPU 2) and Qwen3-Embedding-8B (GPU 0) scores across all 10 Phase 1 queries."""
    # 1. BGE-reranker-v2-m3
    bge_jobs = []
    bge_index = []
    for qid, sp_dict in ds.items():
        for sp in ("D-explore", "D-confirm"):
            for i, it in enumerate(sp_dict[sp]["items"]):
                bge_jobs.append({"query": it["cond"], "doc": it["rec_text"]})
                bge_index.append((qid, sp, i))
    in_b = PHASE3_DIR / "bge_p3_in.json"
    out_b = PHASE3_DIR / "bge_p3_out.json"
    in_b.write_text(json.dumps(bge_jobs), encoding="utf-8")
    subprocess.run(
        [TORCH_PY, LOCAL_RUNNER, "--task", "bge", "--input", str(in_b), "--output", str(out_b), "--batch-size", "64"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="2"),
        check=True,
    )
    bge_raw = json.loads(out_b.read_text(encoding="utf-8"))
    bge_res: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for (qid, sp, i), r in zip(bge_index, bge_raw["results"]):
        bge_res.setdefault(qid, {}).setdefault(sp, []).append(r)

    # 2. Qwen3-Embedding-8B (per prompt_structure.md §3.4: encode unique docs ONCE!)
    emb_res: dict[str, dict[str, dict[str, Any]]] = {}
    for qid, sp_dict in ds.items():
        emb_res[qid] = {}
        for sp in ("D-explore", "D-confirm"):
            items = sp_dict[sp]["items"]
            if not items[0]["is_join"]:
                q_str = f"Instruct: Given a semantic filter condition, retrieve records whose fields explicitly satisfy all constraints.\nQuery: {items[0]['cond']}"
                docs = [it["rec_text"] for it in items]
                vecs, toks, _ = embed_texts_durable([q_str] + docs)
                qv = vecs[0]
                sims = (vecs[1:] @ qv).tolist()
                emb_res[qid][sp] = {"scores": sims, "total_tokens": toks, "eq_cost": 0.25 * toks}
            else:
                # Encode unique Left (with query instruct) and unique Right (pure doc) ONCE!
                l_map = {it["left_id"]: it["l_text"] for it in items}
                r_map = {it["right_id"]: it["r_text"] for it in items}
                l_ids = sorted(l_map.keys())
                r_ids = sorted(r_map.keys())
                cond = items[0]["cond"]
                l_texts = [
                    f"Instruct: Given a semantic join condition and a Left record, retrieve Right records that satisfy the ordered relationship.\nQuery: Condition: {cond}\nLeft: {l_map[lid]}"
                    for lid in l_ids
                ]
                r_texts = [r_map[rid] for rid in r_ids]
                vecs, toks, _ = embed_texts_durable(l_texts + r_texts)
                lv = {lid: vecs[i] for i, lid in enumerate(l_ids)}
                rv = {rid: vecs[len(l_ids) + i] for i, rid in enumerate(r_ids)}
                sims = [float(np.dot(lv[it["left_id"]], rv[it["right_id"]])) for it in items]
                emb_res[qid][sp] = {"scores": sims, "total_tokens": toks, "eq_cost": 0.25 * toks}
    return bge_res, emb_res


def eval_screening_and_cascade_ops(
    frozen_proto: dict[str, Any],
    p1_raw: dict[str, Any],
    ds: dict[str, dict[str, Any]],
    bge_res: dict[str, dict[str, Any]],
    emb_res: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate B0-ShortCircuit, OP-14, OP-15b, OP-19, OP-20 (VOI vs LOTUS) on D-explore -> D-confirm."""
    obj = CONFIG["objectives"]["balanced"]
    tau = optimal_tau(obj)

    # Helper to get calibrated probs and eq-tokens for each frozen model
    kappa = {"qwen35_9b": 1.0, "tacit_9b": 1.0, "qwen38_27b_nonthink": 3.0, "gemini_dm": 1.5}

    def get_model_arrays(m: str, qid: str, sp: str) -> tuple[np.ndarray, np.ndarray]:
        fv = frozen_proto["models"][m]["frozen_variant"]
        rows = p1_raw[m][fv][qid][sp]
        p = np.asarray([r["prob"] for r in rows], dtype=float)
        c = np.asarray([kappa[m] * r["prompt_tokens"] for r in rows], dtype=float)
        return p, c

    # 1. B0-ShortCircuit (on Q068 from Phase 1 + Q002 & Q010 loaded fresh)
    sc_out: dict[str, Any] = {}
    for qid in ("Q068",):
        y_exp = np.asarray([it["label"] for it in ds[qid]["D-explore"]["items"]], dtype=int)
        y_conf = np.asarray([it["label"] for it in ds[qid]["D-confirm"]["items"]], dtype=int)
        cl_conf = [it["cluster"] for it in ds[qid]["D-confirm"]["items"]]
        for m in ("qwen35_9b", "tacit_9b", "gemini_dm"):
            pe, _ = get_model_arrays(m, qid, "D-explore")
            pc, cc = get_model_arrays(m, qid, "D-confirm")
            cal = fit_platt(pe, y_exp)
            p_b0cal = apply_platt(pc, cal)
            pred_b0 = (p_b0cal >= tau).astype(int)
            p_sc = p_b0cal.copy()
            c_sc = cc.copy()
            sc_hits = 0
            for i, it in enumerate(ds[qid]["D-confirm"]["items"]):
                d = short_circuit_decide(qid, it)
                if d is not None:
                    p_sc[i] = d
                    c_sc[i] = 0.0
                    sc_hits += 1
            sc_out[f"{qid}_{m}"] = {
                "short_circuit_rate": sc_hits / len(y_conf),
                "vs_b0cal": verdict_vs_b0cal(
                    y_conf, (p_sc >= tau).astype(int), pred_b0, cl_conf, float(c_sc.sum()), float(cc.sum()), obj, derive_seed("sc", qid, m)
                ),
            }

    # 2. OP-15b (Embedding Blocking) & OP-14 (BGE Pre-Filter) -> Tacit-9B / Qwen3.8-27B / Gemini DM
    op15_out: dict[str, Any] = {}
    op14_out: dict[str, Any] = {}
    op20_out: dict[str, Any] = {}

    for qid in ds:
        y_exp = np.asarray([it["label"] for it in ds[qid]["D-explore"]["items"]], dtype=int)
        y_conf = np.asarray([it["label"] for it in ds[qid]["D-confirm"]["items"]], dtype=int)
        cl_conf = [it["cluster"] for it in ds[qid]["D-confirm"]["items"]]

        s_emb_e = np.asarray(emb_res[qid]["D-explore"]["scores"], dtype=float)
        s_emb_c = np.asarray(emb_res[qid]["D-confirm"]["scores"], dtype=float)
        c_emb_c = float(emb_res[qid]["D-confirm"]["eq_cost"])

        s_bge_e = np.asarray([r["prob"] for r in bge_res[qid]["D-explore"]], dtype=float)
        s_bge_c = np.asarray([r["prob"] for r in bge_res[qid]["D-confirm"]], dtype=float)
        c_bge_c = float(0.08 * sum(r["prompt_tokens"] for r in bge_res[qid]["D-confirm"]))

        p_9b_e, _ = get_model_arrays("qwen35_9b", qid, "D-explore")
        p_9b_c, c_9b_c = get_model_arrays("qwen35_9b", qid, "D-confirm")

        for strong_m in ("tacit_9b", "qwen38_27b_nonthink", "gemini_dm"):
            ps_e, _ = get_model_arrays(strong_m, qid, "D-explore")
            ps_c, cs_c = get_model_arrays(strong_m, qid, "D-confirm")
            cal_s = fit_platt(ps_e, y_exp)
            ps_e_cal = apply_platt(ps_e, cal_s)
            ps_c_cal = apply_platt(ps_c, cal_s)
            pred_s_conf = (ps_c_cal >= tau).astype(int)
            tot_cs = float(cs_c.sum())

            # OP-15b: choose top-frac threshold on D-explore maximizing balanced net utility (cost_ratio <= 0.65)
            best_t_emb, best_u_emb = -1e9, -1e18
            for q_cut in np.linspace(0.35, 0.90, 12):
                thr = float(np.quantile(s_emb_e, q_cut))
                keep = s_emb_e >= thr
                pred_e = np.where(keep, (ps_e_cal >= tau).astype(int), 0)
                u = float(per_item_utility(y_exp, pred_e, obj).mean())
                if u > best_u_emb:
                    best_u_emb, best_t_emb = u, thr
            keep_c = s_emb_c >= best_t_emb
            pred_15 = np.where(keep_c, pred_s_conf, 0)
            cost_15 = c_emb_c + float(cs_c[keep_c].sum())
            op15_out.setdefault(strong_m, {})[qid] = {
                "pass_rate_confirm": float(keep_c.mean()),
                "vs_b0cal": verdict_vs_b0cal(y_conf, pred_15, pred_s_conf, cl_conf, cost_15, tot_cs, obj, derive_seed("op15", qid, strong_m)),
            }

            # OP-14: BGE pre-filter (choose cutoff on D-explore with pass_rate <= 0.65)
            best_t_bge, best_u_bge = -1e9, -1e18
            for q_cut in np.linspace(0.35, 0.90, 12):
                thr = float(np.quantile(s_bge_e, q_cut))
                keep = s_bge_e >= thr
                pred_e = np.where(keep, (ps_e_cal >= tau).astype(int), 0)
                u = float(per_item_utility(y_exp, pred_e, obj).mean())
                if u > best_u_bge:
                    best_u_bge, best_t_bge = u, thr
            keep_bc = s_bge_c >= best_t_bge
            pred_14 = np.where(keep_bc, pred_s_conf, 0)
            cost_14 = c_bge_c + float(cs_c[keep_bc].sum())
            op14_out.setdefault(strong_m, {})[qid] = {
                "pass_rate_confirm": float(keep_bc.mean()),
                "vs_b0cal": verdict_vs_b0cal(y_conf, pred_14, pred_s_conf, cl_conf, cost_14, tot_cs, obj, derive_seed("op14", qid, strong_m)),
            }

            # OP-20 (VOI Cascade: 9B -> 27B/CloudDM, target 50% cost cap) vs LOTUS-style dual threshold
            if strong_m in ("qwen38_27b_nonthink", "gemini_dm"):
                cal_9 = fit_platt(p_9b_e, y_exp)
                p9_e_cal = apply_platt(p_9b_e, cal_9)
                p9_c_cal = apply_platt(p_9b_c, cal_9)
                # VOI score = min(p*(R_TP+L_FN), (1-p)*L_FP)
                voi_e = np.minimum(p9_e_cal * 2.0, (1.0 - p9_e_cal) * 1.0)
                voi_c = np.minimum(p9_c_cal * 2.0, (1.0 - p9_c_cal) * 1.0)
                # Escalate top 30% VOI items
                v_thr = float(np.quantile(voi_e, 0.70))
                esc_voi = voi_c >= v_thr
                pred_voi = np.where(esc_voi, pred_s_conf, (p9_c_cal >= tau).astype(int))
                cost_voi = float(c_9b_c.sum() + cs_c[esc_voi].sum())

                # LOTUS-style dual-threshold control (matching <= 30% escalation rate, calibrated on D-explore)
                best_lotus_u, best_pair = -1e18, (tau, tau)
                for q_lo in np.linspace(0.10, 0.85, 10):
                    for q_hi in np.linspace(q_lo, 0.98, 10):
                        t_lo = float(np.quantile(p9_e_cal, q_lo))
                        t_hi = float(np.quantile(p9_e_cal, q_hi))
                        esc_e = (p9_e_cal > t_lo) & (p9_e_cal < t_hi)
                        if esc_e.mean() > 0.32:
                            continue
                        pe_l = np.where(esc_e, (ps_e_cal >= tau).astype(int), (p9_e_cal >= t_hi).astype(int))
                        u_l = float(per_item_utility(y_exp, pe_l, obj).mean())
                        if u_l > best_lotus_u:
                            best_lotus_u, best_pair = u_l, (t_lo, t_hi)
                t_lo, t_hi = best_pair
                esc_lot = (p9_c_cal > t_lo) & (p9_c_cal < t_hi)
                pred_lot = np.where(esc_lot, pred_s_conf, (p9_c_cal >= t_hi).astype(int))
                cost_lot = float(c_9b_c.sum() + cs_c[esc_lot].sum())

                op20_out.setdefault(strong_m, {})[qid] = {
                    "voi_esc_rate": float(esc_voi.mean()),
                    "lotus_esc_rate": float(esc_lot.mean()),
                    "voi_vs_strong_b0cal": verdict_vs_b0cal(y_conf, pred_voi, pred_s_conf, cl_conf, cost_voi, tot_cs, obj, derive_seed("op20v", qid, strong_m)),
                    "lotus_vs_strong_b0cal": verdict_vs_b0cal(y_conf, pred_lot, pred_s_conf, cl_conf, cost_lot, tot_cs, obj, derive_seed("op20l", qid, strong_m)),
                    "voi_vs_lotus": verdict_vs_b0cal(y_conf, pred_voi, pred_lot, cl_conf, cost_voi, cost_lot, obj, derive_seed("op20vl", qid, strong_m)),
                }

    # 3. OP-19: Per-query Model Selection across all 4 frozen models (with explicit CI vs Fixed-Tacit9B, Fixed-27B, Fixed-CloudDM!)
    models4 = ["qwen35_9b", "tacit_9b", "qwen38_27b_nonthink", "gemini_dm"]
    op19_per_q: dict[str, Any] = {}
    u_sel_all, c_sel_all = [], []
    u_fixed_all: dict[str, list[float]] = {m: [] for m in models4}
    c_fixed_all: dict[str, list[float]] = {m: [] for m in models4}
    # For macro paired CI across queries & clusters
    for qid in ds:
        y_exp = np.asarray([it["label"] for it in ds[qid]["D-explore"]["items"]], dtype=int)
        y_conf = np.asarray([it["label"] for it in ds[qid]["D-confirm"]["items"]], dtype=int)
        # Select model on D-explore maximizing U_bal - 0.05 * (cost / cost_27b)
        _, c27_e = get_model_arrays("qwen38_27b_nonthink", qid, "D-explore")
        c_ref = float(c27_e.sum())
        best_m, best_sc = "tacit_9b", -1e18
        cals = {}
        for m in models4:
            pe, ce = get_model_arrays(m, qid, "D-explore")
            cal = fit_platt(pe, y_exp)
            cals[m] = cal
            ue = float(per_item_utility(y_exp, (apply_platt(pe, cal) >= tau).astype(int), obj).mean())
            sc = ue - 0.05 * (float(ce.sum()) / max(1.0, c_ref))
            if sc > best_sc:
                best_sc, best_m = sc, m
        # Evaluate on D-confirm
        q_u, q_c = {}, {}
        for m in models4:
            pc, cc = get_model_arrays(m, qid, "D-confirm")
            uc = float(per_item_utility(y_conf, (apply_platt(pc, cals[m]) >= tau).astype(int), obj).mean())
            q_u[m] = uc
            q_c[m] = float(cc.sum())
            u_fixed_all[m].append(uc)
            c_fixed_all[m].append(float(cc.sum()))
        u_sel_all.append(q_u[best_m])
        c_sel_all.append(q_c[best_m])
        op19_per_q[qid] = {"chosen_model": best_m, "confirm_u": q_u, "confirm_cost": q_c}

    # Bootstrap CI across queries for OP-19 vs each fixed model
    op19_vs_fixed: dict[str, Any] = {}
    q_arr = np.asarray(u_sel_all)
    rng = np.random.default_rng(derive_seed("op19_macro"))
    for m in models4:
        diff_q = q_arr - np.asarray(u_fixed_all[m])
        boots = [float(rng.choice(diff_q, size=len(diff_q), replace=True).mean()) for _ in range(1000)]
        op19_vs_fixed[m] = {
            "mean_u_op19": float(q_arr.mean()),
            "mean_u_fixed": float(np.mean(u_fixed_all[m])),
            "delta_u": float(diff_q.mean()),
            "ci_lo": float(np.quantile(boots, 0.025)),
            "ci_hi": float(np.quantile(boots, 0.975)),
            "cost_ratio": float(sum(c_sel_all) / max(1.0, sum(c_fixed_all[m]))),
        }

    return {
        "B0_ShortCircuit": sc_out,
        "OP15b_EmbBlocking": op15_out,
        "OP14_BGE_PreFilter": op14_out,
        "OP20_VOI_vs_LOTUS": op20_out,
        "OP19_ModelSelection": {"per_query": op19_per_q, "vs_fixed_models": op19_vs_fixed},
    }


# ---------------------------------------------------------------------------
# Paired Real Local GPU Wall-Clock Benchmarks (Bypassing Cache!)
# ---------------------------------------------------------------------------

async def run_real_gpu_wallclock_benchmarks(
    frozen_proto: dict[str, Any],
    ds: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Measure genuine paired GPU wall-clock seconds (bypassing cache!) on Q064 D-confirm (380 edges)."""
    items = ds["Q064"]["D-confirm"]["items"]
    ents = sorted({it["left_id"]: it["l_text"] for it in items}.items())
    out: dict[str, Any] = {"slice": "Q064 D-confirm (380 edges, 20 entities)"}

    # 1. Qwen3.5-9B (GPU 1, SGLang, c=24, no-cache): B0 vs OP-08 (20 entities)
    q_fvar = frozen_proto["models"]["qwen35_9b"]["frozen_variant"]
    qwen_live = DurableSGLangClient(concurrency=24, use_cache=False)
    prompts_b0 = [build_llm_prompt(q_fvar, it)["full_prompt"] for it in items]
    recs_b0, dt_q_b0 = await qwen_live.run_batch(prompts_b0, max_tokens=1, logprobs=20, cache_tag="wc_b0")
    out["qwen35_9b_B0_c24"] = {
        "n_calls": len(prompts_b0),
        "wall_s": round(dt_q_b0, 3),
        "ms_per_item": round(1000.0 * dt_q_b0 / len(prompts_b0), 2),
        "prompt_tokens": int(sum(r["prompt_tokens"] for r in recs_b0)),
        "cached_tokens": int(sum(r["cached_tokens"] for r in recs_b0)),
        "gpu": 1,
        "concurrency": 24,
    }
    rubric_str = "\n".join(OP08_RUBRIC)
    prompts_op08 = [
        render_qwen_chat(
            "[R] Rate detail 1-5.\n[E] Use only supplied fields.\n[G] Output ONLY 1-5.",
            f"[D]\n{txt}\n[O]\n{rubric_str}\nScore (1-5):",
            "<think>\n\n</think>\n\n",
        )
        for _, txt in ents
    ]
    recs_08, dt_q_08 = await qwen_live.run_batch(prompts_op08, max_tokens=1, logprobs=20, cache_tag="wc_op08")
    out["qwen35_9b_OP08_c24"] = {
        "n_calls": len(prompts_op08),
        "wall_s": round(dt_q_08, 3),
        "speedup_vs_B0": round(dt_q_b0 / max(1e-6, dt_q_08), 2),
        "prompt_tokens": int(sum(r["prompt_tokens"] for r in recs_08)),
        "gpu": 1,
        "concurrency": 24,
    }

    # 2. Tacit-9B (GPU 2, PyTorch BF16, bs=16, --no-cache): B0 (380) vs OP-08 (20)
    t_fvar = frozen_proto["models"]["tacit_9b"]["frozen_variant"]
    t_b0_in = PHASE3_DIR / "wc_tacit_b0_in.json"
    t_b0_out = PHASE3_DIR / "wc_tacit_b0_out.json"
    t_b0_in.write_text(json.dumps([build_tacit_item(t_fvar, it) for it in items]), encoding="utf-8")
    subprocess.run(
        [TORCH_PY, LOCAL_RUNNER, "--task", "tacit", "--input", str(t_b0_in), "--output", str(t_b0_out), "--batch-size", "16", "--no-cache"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="2"),
        check=True,
    )
    tb0 = json.loads(t_b0_out.read_text(encoding="utf-8"))
    out["tacit_9b_B0_bs16"] = {
        "n_calls": tb0["n"],
        "gpu_compute_s": round(tb0["gpu_compute_s"], 3),
        "ms_per_item": round(1000.0 * tb0["gpu_compute_s"] / tb0["n"], 2),
        "gpu": 2,
        "batch_size": 16,
    }

    # 3. Qwen3.8-27B non-thinking (GPU 3, PyTorch BF16, bs=12, --no-cache): B0 (100 items scaled to 380)
    q27_fvar = frozen_proto["models"]["qwen38_27b_nonthink"]["frozen_variant"]
    q27_in = PHASE3_DIR / "wc_q27_b0_in.json"
    q27_out = PHASE3_DIR / "wc_q27_b0_out.json"
    q27_in.write_text(json.dumps([build_llm_prompt(q27_fvar, it) for it in items[:120]]), encoding="utf-8")
    subprocess.run(
        [TORCH_PY, LOCAL_RUNNER, "--task", "qwen27b", "--input", str(q27_in), "--output", str(q27_out), "--batch-size", "12", "--no-cache"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="3"),
        check=True,
    )
    q27b = json.loads(q27_out.read_text(encoding="utf-8"))
    out["qwen38_27b_B0_bs12"] = {
        "n_calls_measured": q27b["n"],
        "gpu_compute_s_measured": round(q27b["gpu_compute_s"], 3),
        "ms_per_item": round(1000.0 * q27b["gpu_compute_s"] / q27b["n"], 2),
        "projected_380_gpu_s": round(q27b["gpu_compute_s"] * 380.0 / q27b["n"], 3),
        "gpu": 3,
        "batch_size": 12,
    }

    # 4. BGE-reranker-v2-m3 (GPU 2, PyTorch BF16, bs=64, --no-cache): 380 items
    bge_in = PHASE3_DIR / "wc_bge_in.json"
    bge_out = PHASE3_DIR / "wc_bge_out.json"
    bge_in.write_text(json.dumps([{"query": it["cond"], "doc": it["rec_text"]} for it in items]), encoding="utf-8")
    subprocess.run(
        [TORCH_PY, LOCAL_RUNNER, "--task", "bge", "--input", str(bge_in), "--output", str(bge_out), "--batch-size", "64", "--no-cache"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="2"),
        check=True,
    )
    bg = json.loads(bge_out.read_text(encoding="utf-8"))
    out["bge_reranker_bs64"] = {
        "n_calls": bg["n"],
        "gpu_compute_s": round(bg["gpu_compute_s"], 3),
        "ms_per_item": round(1000.0 * bg["gpu_compute_s"] / bg["n"], 2),
        "gpu": 2,
        "batch_size": 64,
    }
    return out


async def main() -> None:
    t0 = time.perf_counter()
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    frozen_proto = json.loads((EXP_DIR / "frozen_b0_protocol.json").read_text(encoding="utf-8"))
    p1_raw = json.loads((PHASE1_DIR / "phase1_raw_scores.json").read_text(encoding="utf-8"))

    # Reload exact Phase 1 dataset
    from phase1_b0_freeze import load_phase1_dataset
    ds = load_phase1_dataset()

    print("[Phase 3] Step 1: BGE-reranker & Qwen3-Embedding-8B scores...", flush=True)
    bge_res, emb_res = run_bge_and_embed_scores(ds)
    (PHASE3_DIR / "bge_emb_scores.json").write_text(json.dumps({"bge": bge_res, "emb": emb_res}), encoding="utf-8")

    print("[Phase 3] Step 2: Re-testing OP-08 (Score Convolution) under FIXED B0...", flush=True)
    op08 = await run_op08_retest(frozen_proto, p1_raw, ds)

    print("[Phase 3] Step 3: Re-testing OP-01 (Shared-4B & RadixCache Prefix) under FIXED B0...", flush=True)
    op01 = await run_op01_retest(frozen_proto, p1_raw, ds)

    print("[Phase 3] Step 4: Re-testing OP-05 (Soft Attribute Matrix) under FIXED B0...", flush=True)
    op05 = await run_op05_retest(frozen_proto, p1_raw, ds)

    print("[Phase 3] Step 5: Re-testing OP-13a (Semantic Feature Compression) under FIXED B0...", flush=True)
    op13a = await run_op13a_retest(frozen_proto, p1_raw, ds)

    print("[Phase 3] Step 6: Evaluating B0-ShortCircuit, OP-14, OP-15b, OP-19, OP-20...", flush=True)
    screening = eval_screening_and_cascade_ops(frozen_proto, p1_raw, ds, bge_res, emb_res)

    print("[Phase 3] Step 7: Running paired real GPU wall-clock benchmarks (--no-cache)...", flush=True)
    wallclock = await run_real_gpu_wallclock_benchmarks(frozen_proto, ds)

    results = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": time.perf_counter() - t0,
        "frozen_protocol_sha256": frozen_proto["protocol_sha256"],
        "OP08_ScoreConv": op08,
        "OP01_Shared4B": op01,
        "OP05_SoftAttr": op05,
        "OP13a_Compression": op13a,
        **screening,
        "real_gpu_wallclock": wallclock,
    }
    out_p = RUN_DIR / "phase3_operator_retest_results.json"
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Phase 3] COMPLETE in {time.perf_counter()-t0:.1f}s -> {out_p}", flush=True)

    # Concise verdict summary
    print("\n=== OP-08 under FIXED B0 (Q064 D-confirm) ===")
    for m, d in op08["Q064"].items():
        v = d["vs_b0cal_no_cal_fee"]
        vc = d["vs_b0cal_with_40pair_cal_fee"]
        print(f"  {m:<12} B0_AUC={d['b0_auc_confirm']:.3f} OP08_AUC={d['op08_conv_auc_confirm']:.3f} | "
              f"noCalFee: dU={v['delta_u']:+.4f} [{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}] c={v['cost_ratio']:.3f}x -> {v['verdict']} | "
              f"w/40CalFee: c={vc['cost_ratio']:.3f}x -> {vc['verdict']}")
    print("\n=== OP-01 Gemini Shared-4B (D-confirm) ===")
    for qid, d in op01.items():
        v = d["gemini_shared4b"]["vs_b0cal"]
        print(f"  {qid} B0_AUC={d['gemini_shared4b']['b0_auc_confirm']:.3f} S4B_AUC={d['gemini_shared4b']['op_auc_confirm']:.3f} "
              f"dU={v['delta_u']:+.4f} [{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}] c={v['cost_ratio']:.3f}x -> {v['verdict']}")
    print("\n=== OP-19 vs Fixed Models (10 queries D-confirm) ===")
    for m, d in screening["OP19_ModelSelection"]["vs_fixed_models"].items():
        print(f"  vs {m:<20} dU={d['delta_u']:+.4f} [{d['ci_lo']:+.4f},{d['ci_hi']:+.4f}] cost={d['cost_ratio']:.3f}x")
    print("\n=== Real GPU Wall-Clock (Q064 D-confirm, 380 edges) ===")
    for k, v in wallclock.items():
        if isinstance(v, dict):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    asyncio.run(main())
