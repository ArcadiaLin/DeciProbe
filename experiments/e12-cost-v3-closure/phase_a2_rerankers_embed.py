#!/usr/bin/env python3
"""Phase A2 & A3 Runner for Rerankers (Qwen3-Reranker-0.6B/4B/8B, bge-reranker-v2-m3)
and Embeddings (bge-m3, Qwen3-Embedding-8B).

- Native readout protocols strictly enforced (yes/no logprob for Qwen3-Reranker;
  sequence-classification logit->sigmoid for bge-reranker-v2-m3; cosine similarity for bge-m3 & Qwen3-Embedding-8B).
- Evaluates BOTH L1 Proxy role (AUC, Top-40%/20% recall, Top-10% enrichment)
  AND L2 Classifier role (raw & Platt calibrated utility across all 4 E10 objectives, F1, ECE, Brier).
- Explicitly times embedding build (unique entities), Join amortization, Filter encoding, AND CPU scoring time!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path("/home/lzx/projs/textual-view")
E10_DIR = REPO_ROOT / "experiments" / "e10-prototype-v2"
E12_DIR = REPO_ROOT / "experiments" / "e12-cost-v3-closure"
sys.path.insert(0, str(E10_DIR))
sys.path.insert(0, str(E12_DIR))

if "httpx" not in sys.modules:
    try:
        import httpx  # noqa: F401
    except ImportError:
        sys.modules["httpx"] = types.ModuleType("httpx")

from bench_engine import build_qwen3_reranker_prompt, http_post, query_gpu_vram_mib
from common import (
    CONFIG as E10_CONFIG,
    apply_platt,
    compute_binary_metrics,
    derive_seed,
    fit_platt,
    optimal_tau,
    per_item_utility,
)
from ledger import RUN_DIR, record_event, utc_now
from phase1_b0_freeze import load_phase1_dataset


def eval_l1_and_l2(
    model_tag: str,
    scores_by_q: dict[str, dict[str, list[dict[str, Any]]]],
    ds: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate a model separately for L1 Proxy role and L2 Classifier role on Phase 1 D-explore -> D-confirm."""
    l1_per_q: dict[str, Any] = {}
    l2_per_obj: dict[str, list[dict[str, Any]]] = {k: [] for k in E10_CONFIG["objectives"]}
    aucs, f1s, eces, briers, toks = [], [], [], [], []
    r40s, r20s, enrich10s = [], [], []

    for qid, sp_dict in ds.items():
        y_exp = np.asarray([it["label"] for it in sp_dict["D-explore"]["items"]], dtype=int)
        y_conf = np.asarray([it["label"] for it in sp_dict["D-confirm"]["items"]], dtype=int)
        s_exp = np.asarray([r["score"] for r in scores_by_q[qid]["D-explore"]], dtype=float)
        s_conf = np.asarray([r["score"] for r in scores_by_q[qid]["D-confirm"]], dtype=float)
        tok_conf = float(np.mean([r.get("prompt_tokens", 0) for r in scores_by_q[qid]["D-confirm"]]))
        toks.append(tok_conf)

        # Map raw score to (0,1) for Platt / raw evaluation if it's cosine [-1, 1]
        p_exp_raw = np.clip(s_exp, 1e-6, 1.0 - 1e-6) if (s_exp.min() >= 0.0 and s_exp.max() <= 1.0) else 1.0 / (1.0 + np.exp(-5.0 * s_exp))
        p_conf_raw = np.clip(s_conf, 1e-6, 1.0 - 1e-6) if (s_conf.min() >= 0.0 and s_conf.max() <= 1.0) else 1.0 / (1.0 + np.exp(-5.0 * s_conf))

        m_bal = compute_binary_metrics(y_conf, p_conf_raw, threshold=0.5, obj=E10_CONFIG["objectives"]["balanced"])
        aucs.append(m_bal["auc"])
        f1s.append(m_bal["f1"])
        eces.append(m_bal["ece"])
        briers.append(m_bal["brier"])

        # L1 Proxy metrics on D-confirm
        n_pos = int(y_conf.sum())
        thr40 = float(np.quantile(s_conf, 0.60))
        thr20 = float(np.quantile(s_conf, 0.80))
        thr10 = float(np.quantile(s_conf, 0.90))
        rec40 = float(y_conf[s_conf >= thr40].sum() / max(1, n_pos))
        rec20 = float(y_conf[s_conf >= thr20].sum() / max(1, n_pos))
        pi0 = float(y_conf.mean())
        top10_rate = float(y_conf[s_conf >= thr10].mean()) if np.any(s_conf >= thr10) else 0.0
        enrich10 = top10_rate / max(1e-6, pi0)
        r40s.append(rec40)
        r20s.append(rec20)
        enrich10s.append(enrich10)

        l1_per_q[qid] = {
            "auc": m_bal["auc"],
            "recall_top40": rec40,
            "recall_top20": rec20,
            "top10_enrichment": enrich10,
            "pass_l1_gate_065": bool(m_bal["auc"] >= 0.65),
            "mean_tokens": tok_conf,
        }

        # L2 Classifier metrics: raw, full D-explore Platt, and n=40 subset Platt (20-seed avg)
        cal_full = fit_platt(p_exp_raw, y_exp)
        p_conf_platt = apply_platt(p_conf_raw, cal_full)

        rng = np.random.default_rng(derive_seed("a2_p40", model_tag, qid))
        p40_preds_by_obj: dict[str, list[float]] = {k: [] for k in E10_CONFIG["objectives"]}
        for _ in range(20):
            idx40 = rng.choice(len(y_exp), size=min(40, len(y_exp)), replace=False)
            c40 = fit_platt(p_exp_raw[idx40], y_exp[idx40])
            pc40 = apply_platt(p_conf_raw, c40)
            for ok, obj in E10_CONFIG["objectives"].items():
                tau = optimal_tau(obj)
                p40_preds_by_obj[ok].append(float(per_item_utility(y_conf, (pc40 >= tau).astype(int), obj).mean()))

        for ok, obj in E10_CONFIG["objectives"].items():
            tau = optimal_tau(obj)
            u_raw = float(per_item_utility(y_conf, (p_conf_raw >= tau).astype(int), obj).mean())
            u_platt = float(per_item_utility(y_conf, (p_conf_platt >= tau).astype(int), obj).mean())
            u_null = float(per_item_utility(y_conf, np.zeros_like(y_conf), obj).mean())
            l2_per_obj[ok].append({
                "qid": qid,
                "u_raw": u_raw,
                "u_platt": u_platt,
                "u_platt_40": float(np.mean(p40_preds_by_obj[ok])),
                "u_null_reject": u_null,
            })

    l2_summary = {}
    for ok, rows in l2_per_obj.items():
        l2_summary[ok] = {
            "mean_u_raw": float(np.mean([r["u_raw"] for r in rows])),
            "mean_u_platt": float(np.mean([r["u_platt"] for r in rows])),
            "mean_u_platt_40": float(np.mean([r["u_platt_40"] for r in rows])),
            "mean_u_null_reject": float(np.mean([r["u_null_reject"] for r in rows])),
        }

    return {
        "model_tag": model_tag,
        "l1_proxy_summary": {
            "mean_auc": float(np.mean(aucs)),
            "mean_recall_top40": float(np.mean(r40s)),
            "mean_recall_top20": float(np.mean(r20s)),
            "mean_top10_enrichment": float(np.mean(enrich10s)),
            "n_queries_ge_065": int(sum(1 for q in l1_per_q.values() if q["pass_l1_gate_065"])),
            "per_query": l1_per_q,
        },
        "l2_classifier_summary": {
            "mean_auc": float(np.mean(aucs)),
            "mean_f1_raw05": float(np.mean(f1s)),
            "mean_ece_raw": float(np.mean(eces)),
            "mean_brier_raw": float(np.mean(briers)),
            "mean_tokens": float(np.mean(toks)),
            "objectives": l2_summary,
        },
    }


def run_sglang_qwen3_reranker_phase1_and_parity(
    model_tag: str,
    model_dir: Path,
    base_url: str,
    concurrency: int = 32,
    parity_gpu: int | None = None,
) -> dict[str, Any]:
    """Run Qwen3-Reranker on Phase 1 (6,440 items) via SGLang v0.5.22 + optional 10-item PyTorch parity."""
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    id_yes = int(tok.convert_tokens_to_ids("yes"))
    id_no = int(tok.convert_tokens_to_ids("no"))
    label_ids = [id_no, id_yes]

    ds = load_phase1_dataset()
    prompts: list[str] = []
    idx_map: list[tuple[str, str]] = []
    for qid, sp_dict in ds.items():
        for sp, pack in sp_dict.items():
            for it in pack["items"]:
                prompts.append(build_qwen3_reranker_prompt(tok, it))
                idx_map.append((qid, sp))

    all_ids = [tok.encode(p, add_special_tokens=False) for p in prompts]

    def call_one(ids: list[int]) -> dict[str, Any]:
        payload = {
            "input_ids": ids,
            "token_ids_logprob": label_ids,
            "return_logprob": True,
            "logprob_start_len": -1,
            "stream": False,
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
        }
        row = http_post(f"{base_url.rstrip('/')}/generate", payload)
        meta = row["meta_info"]
        [entries] = meta["output_token_ids_logprobs"]
        scores = {int(tid): float(val) for val, tid, *_ in entries}
        ln, ly = scores[id_no], scores[id_yes]
        peak = max(ln, ly)
        wn, wy = math.exp(ln - peak), math.exp(ly - peak)
        p_yes = wy / (wn + wy)
        return {
            "score": float(p_yes),
            "mass": float(math.exp(peak) * (wn + wy)),
            "prompt_tokens": int(meta["prompt_tokens"]),
            "cached_tokens": int(meta.get("cached_tokens", 0)),
        }

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        raw_res = list(ex.map(call_one, all_ids))
    wall_s = time.perf_counter() - t0

    scores_by_q: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for (qid, sp), r in zip(idx_map, raw_res):
        scores_by_q.setdefault(qid, {}).setdefault(sp, []).append(r)

    parity = None
    if parity_gpu is not None:
        # 10-item smoke parity (1 per query, D-explore idx 0) against PyTorch BF16
        smoke_idx = []
        seen = set()
        for i, (qid, sp) in enumerate(idx_map):
            if sp == "D-explore" and qid not in seen:
                smoke_idx.append(i)
                seen.add(qid)
        dev = torch.device(f"cuda:{parity_gpu}")
        t_pt0 = time.perf_counter()
        m = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16).to(dev).eval()
        pt_probs = []
        with torch.inference_mode():
            for si in smoke_idx:
                inp = torch.tensor([all_ids[si]], dtype=torch.long, device=dev)
                logits = m(input_ids=inp).logits[0, -1, :].float()
                lp = torch.log_softmax(logits, dim=-1)
                ln, ly = float(lp[id_no].item()), float(lp[id_yes].item())
                peak = max(ln, ly)
                wy, wn = math.exp(ly - peak), math.exp(ln - peak)
                pt_probs.append(wy / (wy + wn))
        del m
        torch.cuda.empty_cache()
        pt_s = time.perf_counter() - t_pt0
        sg_probs = [raw_res[si]["score"] for si in smoke_idx]
        diffs = [abs(a - b) for a, b in zip(pt_probs, sg_probs)]
        parity = {
            "n": len(smoke_idx),
            "max_abs_diff": float(max(diffs)),
            "mean_abs_diff": float(np.mean(diffs)),
            "flips_05": int(sum(int((a >= 0.5) != (b >= 0.5)) for a, b in zip(pt_probs, sg_probs))),
            "pt_wall_s": pt_s,
        }
        record_event("phase_a1", f"parity_{model_tag}", num_gpus=1, wall_sec=pt_s)

    record_event("phase_a2", f"phase1_{model_tag}", num_gpus=1, wall_sec=wall_s, meta={"n_items": len(all_ids)})
    ev = eval_l1_and_l2(model_tag, scores_by_q, ds)
    return {
        "created_utc": utc_now(),
        "model_tag": model_tag,
        "wall_s": wall_s,
        "parity_10": parity,
        "eval": ev,
        "scores_by_q": scores_by_q,
    }


@torch.inference_mode()
def run_bge_reranker_phase1_and_bench(gpu_id: int = 1) -> dict[str, Any]:
    """Run native XLMRobertaForSequenceClassification bge-reranker-v2-m3 on Phase 1 + Phase A3 cost bench."""
    model_dir = Path("/srv/models/reranker/BAAI/bge-reranker-v2-m3")
    dev = torch.device(f"cuda:{gpu_id}")
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), dtype=torch.bfloat16).to(dev).eval()
    torch.cuda.synchronize(dev)
    load_s = time.perf_counter() - t_load0

    ds = load_phase1_dataset()

    def score_pairs(pairs: list[tuple[str, str]], bs: int = 64) -> tuple[list[float], list[int], float, float]:
        out_p = [0.0] * len(pairs)
        out_t = [0] * len(pairs)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        torch.cuda.synchronize(dev)
        cpu0 = time.process_time()
        t0 = time.perf_counter()
        for s in range(0, len(order), bs):
            ch = order[s : s + bs]
            qs = [pairs[i][0] for i in ch]
            ds_txt = [pairs[i][1] for i in ch]
            enc = tok(qs, ds_txt, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(dev)
            lens = enc["attention_mask"].sum(dim=1).tolist()
            logits = model(**enc).logits.squeeze(-1).float()
            probs = torch.sigmoid(logits).cpu().tolist()
            if isinstance(probs, float):
                probs = [probs]
            for bi, oi in enumerate(ch):
                out_p[oi] = float(probs[bi])
                out_t[oi] = int(lens[bi])
        torch.cuda.synchronize(dev)
        return out_p, out_t, time.perf_counter() - t0, time.process_time() - cpu0

    # Phase 1 (6,440 items)
    p1_pairs, p1_idx = [], []
    for qid, sp_dict in ds.items():
        for sp, pack in sp_dict.items():
            for it in pack["items"]:
                p1_pairs.append((it.get("cond") or it.get("predicate") or "", it["rec_text"]))
                p1_idx.append((qid, sp))
    p1_probs, p1_toks, p1_wall, _ = score_pairs(p1_pairs, bs=64)
    scores_by_q: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for (qid, sp), pr, tk in zip(p1_idx, p1_probs, p1_toks):
        scores_by_q.setdefault(qid, {}).setdefault(sp, []).append({"score": pr, "prompt_tokens": tk})
    ev = eval_l1_and_l2("bge_reranker_v2_m3", scores_by_q, ds)

    # Phase A3 cost bench: Q064 Join (380) & Q047 Filter (300), alternating 3 repeats + c=1 latency
    join_pairs = [(it.get("cond") or it.get("predicate") or "", it["rec_text"]) for it in ds["Q064"]["D-confirm"]["items"]]
    filt_pairs = [(it.get("cond") or it.get("predicate") or "", it["rec_text"]) for it in ds["Q047"]["D-confirm"]["items"]]
    _ = score_pairs(join_pairs[:16], bs=16)

    rng = np.random.default_rng(20261203)
    lat_j = [score_pairs([join_pairs[i]], bs=1)[2] * 1000.0 for i in rng.choice(len(join_pairs), 15, replace=False)]
    lat_f = [score_pairs([filt_pairs[i]], bs=1)[2] * 1000.0 for i in rng.choice(len(filt_pairs), 15, replace=False)]

    runs: dict[str, list[dict[str, Any]]] = {"join": [], "filter": []}
    for kind, plist in [("join", join_pairs), ("filter", filt_pairs), ("filter", filt_pairs), ("join", join_pairs), ("join", join_pairs), ("filter", filt_pairs)]:
        _, tks, ws, cs = score_pairs(plist, bs=64)
        runs[kind].append({
            "n": len(plist),
            "wall_s": ws,
            "cpu_s": cs,
            "gpu_ms_per_op": ws / len(plist) * 1000.0,
            "mean_prompt_tokens": float(np.mean(tks)),
        })

    vram = query_gpu_vram_mib([gpu_id])
    del model
    torch.cuda.empty_cache()

    tot_s = load_s + p1_wall + sum(r["wall_s"] for lst in runs.values() for r in lst)
    record_event("phase_a2_a3", "bge_reranker_v2_m3", num_gpus=1, wall_sec=tot_s)
    return {
        "created_utc": utc_now(),
        "model_tag": "bge_reranker_v2_m3",
        "backend": "pytorch_bf16_bs64_seq_cls",
        "load_cold_s": load_s,
        "vram_mib": vram,
        "prefix_cache_supported": False,
        "warm_prefix_cache_status": "N/A (bidirectional XLM-RoBERTa Cross-Encoder)",
        "single_req_latency_ms": {
            "join_p50": float(np.median(lat_j)),
            "join_p95": float(np.quantile(lat_j, 0.95)),
            "filter_p50": float(np.median(lat_f)),
            "filter_p95": float(np.quantile(lat_f, 0.95)),
        },
        "cache_cold_join_q064": {
            "n": len(join_pairs),
            "median_gpu_ms_per_op": float(np.median([r["gpu_ms_per_op"] for r in runs["join"]])),
            "mean_gpu_ms_per_op": float(np.mean([r["gpu_ms_per_op"] for r in runs["join"]])),
            "std_gpu_ms_per_op": float(np.std([r["gpu_ms_per_op"] for r in runs["join"]])),
            "median_wall_s": float(np.median([r["wall_s"] for r in runs["join"]])),
            "median_cpu_s": float(np.median([r["cpu_s"] for r in runs["join"]])),
            "mean_prompt_tokens": float(runs["join"][0]["mean_prompt_tokens"]),
        },
        "cache_cold_filter_q047": {
            "n": len(filt_pairs),
            "median_gpu_ms_per_op": float(np.median([r["gpu_ms_per_op"] for r in runs["filter"]])),
            "mean_gpu_ms_per_op": float(np.mean([r["gpu_ms_per_op"] for r in runs["filter"]])),
            "std_gpu_ms_per_op": float(np.std([r["gpu_ms_per_op"] for r in runs["filter"]])),
            "median_wall_s": float(np.median([r["wall_s"] for r in runs["filter"]])),
            "median_cpu_s": float(np.median([r["cpu_s"] for r in runs["filter"]])),
            "mean_prompt_tokens": float(runs["filter"][0]["mean_prompt_tokens"]),
        },
        "eval": ev,
        "scores_by_q": scores_by_q,
    }


@torch.inference_mode()
def run_embedding_phase1_and_bench(model_tag: str, model_dir: Path, gpu_id: int = 1, bs: int = 64) -> dict[str, Any]:
    """Run Embedding model (bge-m3 or Qwen3-Embedding-8B) on Phase 1 + Phase A3 cost bench.
    Explicitly separates:
      1. Unique-entity build (Join Q064: 20 left + 20 right entities)
      2. Join amortized cost + explicit CPU cosine matmul
      3. Filter ad-hoc encoding (Q047: 1 query + 300 docs) + explicit CPU cosine scoring
      4. Pre-indexed Filter (static corpus already embedded: 1 query encode + CPU cosine over 300 docs!)
    """
    dev = torch.device(f"cuda:{gpu_id}")
    is_qwen = "Qwen3-Embedding" in str(model_dir)
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(model_dir), padding_side="left" if is_qwen else "right")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.bfloat16).to(dev).eval()
    torch.cuda.synchronize(dev)
    load_s = time.perf_counter() - t_load0

    def encode_texts(texts: list[str], batch_size: int = bs) -> tuple[np.ndarray, list[int], float, float]:
        vecs = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
        toks = [0] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        torch.cuda.synchronize(dev)
        cpu0 = time.process_time()
        t0 = time.perf_counter()
        for s in range(0, len(order), batch_size):
            ch = order[s : s + batch_size]
            bt = [texts[i] for i in ch]
            enc = tok(bt, padding=True, truncation=True, max_length=2048 if is_qwen else 1024, return_tensors="pt").to(dev)
            lens = enc["attention_mask"].sum(dim=1).tolist()
            out = model(**enc).last_hidden_state
            if is_qwen:
                # Official Qwen3-Embedding last-token pooling (left padded -> index -1)
                emb = out[:, -1, :].float()
            else:
                # Official BGE-M3 CLS token pooling
                emb = out[:, 0, :].float()
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1).cpu().numpy()
            for bi, oi in enumerate(ch):
                vecs[oi] = emb[bi]
                toks[oi] = int(lens[bi])
        torch.cuda.synchronize(dev)
        return vecs, toks, time.perf_counter() - t0, time.process_time() - cpu0

    ds = load_phase1_dataset()

    # Phase 1 capability evaluation (native cosine similarity per prompt_structure.md §3.4)
    scores_by_q: dict[str, dict[str, list[dict[str, Any]]]] = {}
    t_p1 = time.perf_counter()
    for qid, sp_dict in ds.items():
        for sp, pack in sp_dict.items():
            items = pack["items"]
            pred = items[0].get("cond") or items[0].get("predicate") or ""
            if not items[0].get("is_join", False):
                q_txt = (
                    f"Instruct: Given a semantic filter condition, retrieve records whose fields explicitly satisfy all constraints.\nQuery: {pred}"
                    if is_qwen
                    else pred
                )
                docs = [it["rec_text"] for it in items]
                vecs, tks, _, _ = encode_texts([q_txt] + docs)
                sims = (vecs[1:] @ vecs[0]).tolist()
                scores_by_q.setdefault(qid, {})[sp] = [
                    {"score": float(s), "prompt_tokens": int(tk)} for s, tk in zip(sims, tks[1:])
                ]
            else:
                l_map, r_map = {}, {}
                for it in items:
                    lid = it.get("left_id") or it["item_id"].split("__")[0]
                    rid = it.get("right_id") or it["item_id"].split("__")[-1]
                    if "l_text" in it and "r_text" in it:
                        l_map[lid] = it["l_text"]
                        r_map[rid] = it["r_text"]
                    elif "[Right Record]" in it["rec_text"]:
                        lt, rt = it["rec_text"].split("[Right Record]", 1)
                        l_map[lid] = lt.strip()
                        r_map[rid] = f"[Right Record]{rt}".strip()
                    else:
                        l_map[lid] = it["rec_text"]
                        r_map[rid] = it["rec_text"]
                lids, rids = sorted(l_map.keys()), sorted(r_map.keys())
                l_texts = [
                    (
                        f"Instruct: Given a semantic join condition and a Left record, retrieve Right records that satisfy the ordered relationship.\nQuery: Condition: {pred}\nLeft: {l_map[lid]}"
                        if is_qwen
                        else f"{pred}\n{l_map[lid]}"
                    )
                    for lid in lids
                ]
                r_texts = [r_map[rid] for rid in rids]
                vecs, tks, _, _ = encode_texts(l_texts + r_texts)
                lv = {lid: vecs[i] for i, lid in enumerate(lids)}
                rv = {rid: vecs[len(lids) + i] for i, rid in enumerate(rids)}
                tot_tok = sum(tks)
                amort_tok = tot_tok / max(1, len(items))
                rows = []
                for it in items:
                    lid = it.get("left_id") or it["item_id"].split("__")[0]
                    rid = it.get("right_id") or it["item_id"].split("__")[-1]
                    rows.append({"score": float(np.dot(lv[lid], rv[rid])), "prompt_tokens": int(round(amort_tok))})
                scores_by_q.setdefault(qid, {})[sp] = rows
    p1_wall = time.perf_counter() - t_p1
    ev = eval_l1_and_l2(model_tag, scores_by_q, ds)

    # Phase A3 cost benchmark: explicitly separate entity build, Join amortization, ad-hoc Filter, static Filter, AND CPU scoring!
    q64 = ds["Q064"]["D-confirm"]["items"]
    pred64 = q64[0].get("cond") or q64[0].get("predicate") or ""
    l_map64, r_map64 = {}, {}
    for it in q64:
        lid = it.get("left_id") or it["item_id"].split("__")[0]
        rid = it.get("right_id") or it["item_id"].split("__")[-1]
        if "l_text" in it and "r_text" in it:
            l_map64[lid] = it["l_text"]
            r_map64[rid] = it["r_text"]
        else:
            lt, rt = it["rec_text"].split("[Right Record]", 1)
            l_map64[lid] = lt.strip()
            r_map64[rid] = f"[Right Record]{rt}".strip()
    lids64, rids64 = sorted(l_map64.keys()), sorted(r_map64.keys())
    l_texts64 = [
        (
            f"Instruct: Given a semantic join condition and a Left record, retrieve Right records that satisfy the ordered relationship.\nQuery: Condition: {pred64}\nLeft: {l_map64[lid]}"
            if is_qwen
            else f"{pred64}\n{l_map64[lid]}"
        )
        for lid in lids64
    ]
    r_texts64 = [r_map64[rid] for rid in rids64]

    q47 = ds["Q047"]["D-confirm"]["items"]
    pred47 = q47[0].get("cond") or q47[0].get("predicate") or ""
    q47_qtxt = (
        f"Instruct: Given a semantic filter condition, retrieve records whose fields explicitly satisfy all constraints.\nQuery: {pred47}"
        if is_qwen
        else pred47
    )
    q47_docs = [it["rec_text"] for it in q47]

    # Warmup
    _ = encode_texts(r_texts64[:8])

    join_runs, filt_adhoc_runs, filt_static_runs = [], [], []
    for _ in range(3):
        # Join: encode 20 left + 20 right entities + CPU matmul for 380 pairs
        v_all, t_all, gpu_s, enc_cpu_s = encode_texts(l_texts64 + r_texts64)
        t_cpu0 = time.perf_counter()
        vl, vr = v_all[: len(lids64)], v_all[len(lids64) :]
        _sim_mat = vl @ vr.T
        cpu_score_s = time.perf_counter() - t_cpu0
        join_runs.append({
            "n_entities_encoded": len(l_texts64) + len(r_texts64),
            "n_pairs": len(q64),
            "gpu_build_s": gpu_s,
            "gpu_ms_per_entity": gpu_s / (len(l_texts64) + len(r_texts64)) * 1000.0,
            "gpu_ms_per_pair_amortized": gpu_s / len(q64) * 1000.0,
            "cpu_scoring_ms_total": cpu_score_s * 1000.0,
            "cpu_scoring_ms_per_pair": cpu_score_s / len(q64) * 1000.0,
            "total_tokens_encoded": int(sum(t_all)),
            "amortized_tokens_per_pair": sum(t_all) / len(q64),
        })

        # Ad-hoc Filter: encode 1 query + 300 docs + CPU dot product
        vf_all, tf_all, f_gpu_s, _ = encode_texts([q47_qtxt] + q47_docs)
        t_c0 = time.perf_counter()
        _f_sims = vf_all[1:] @ vf_all[0]
        f_cpu_s = time.perf_counter() - t_c0
        filt_adhoc_runs.append({
            "n_rows": len(q47_docs),
            "gpu_s": f_gpu_s,
            "gpu_ms_per_row": f_gpu_s / len(q47_docs) * 1000.0,
            "cpu_scoring_ms_total": f_cpu_s * 1000.0,
            "mean_tokens_per_row": sum(tf_all[1:]) / len(q47_docs),
        })

        # Pre-indexed (Static) Filter: encode 1 query ONLY + CPU dot product over 300 pre-indexed vectors
        vq, tq, q_gpu_s, _ = encode_texts([q47_qtxt], batch_size=1)
        t_c1 = time.perf_counter()
        _fs_sims = vf_all[1:] @ vq[0]
        fs_cpu_s = time.perf_counter() - t_c1
        filt_static_runs.append({
            "n_rows": len(q47_docs),
            "query_gpu_ms_total": q_gpu_s * 1000.0,
            "query_gpu_ms_amortized_per_row": q_gpu_s / len(q47_docs) * 1000.0,
            "cpu_scoring_ms_total": fs_cpu_s * 1000.0,
            "query_tokens": int(tq[0]),
        })

    vram = query_gpu_vram_mib([gpu_id])
    del model
    torch.cuda.empty_cache()

    tot_s = load_s + p1_wall + sum(r["gpu_build_s"] for r in join_runs) + sum(r["gpu_s"] for r in filt_adhoc_runs)
    record_event("phase_a2_a3", model_tag, num_gpus=1, wall_sec=tot_s)
    return {
        "created_utc": utc_now(),
        "model_tag": model_tag,
        "backend": f"pytorch_bf16_bs{bs}_biencoder",
        "load_cold_s": load_s,
        "vram_mib": vram,
        "prefix_cache_supported": False,
        "warm_prefix_cache_status": "N/A (Bi-Encoder entity/doc vector reuse replaces prefix KV cache)",
        "join_q064_amortized": {
            "median_gpu_ms_per_entity": float(np.median([r["gpu_ms_per_entity"] for r in join_runs])),
            "median_gpu_ms_per_pair_amortized": float(np.median([r["gpu_ms_per_pair_amortized"] for r in join_runs])),
            "median_cpu_scoring_ms_total": float(np.median([r["cpu_scoring_ms_total"] for r in join_runs])),
            "total_tokens_encoded": join_runs[0]["total_tokens_encoded"],
            "amortized_tokens_per_pair": join_runs[0]["amortized_tokens_per_pair"],
        },
        "filter_q047_adhoc_build": {
            "median_gpu_ms_per_row": float(np.median([r["gpu_ms_per_row"] for r in filt_adhoc_runs])),
            "median_cpu_scoring_ms_total": float(np.median([r["cpu_scoring_ms_total"] for r in filt_adhoc_runs])),
            "mean_tokens_per_row": filt_adhoc_runs[0]["mean_tokens_per_row"],
        },
        "filter_q047_preindexed_static": {
            "median_query_gpu_ms_total": float(np.median([r["query_gpu_ms_total"] for r in filt_static_runs])),
            "median_query_gpu_ms_amortized_per_row": float(np.median([r["query_gpu_ms_amortized_per_row"] for r in filt_static_runs])),
            "median_cpu_scoring_ms_total": float(np.median([r["cpu_scoring_ms_total"] for r in filt_static_runs])),
            "note": "Excludes offline corpus indexing build cost (see filter_q047_adhoc_build for build cost).",
        },
        "eval": ev,
        "scores_by_q": scores_by_q,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["qwen3_reranker", "bge_reranker", "bge_m3", "qwen3_embed_8b"], required=True)
    ap.add_argument("--model-tag", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--url", default=None)
    ap.add_argument("--gpu-id", type=int, default=1)
    ap.add_argument("--parity-gpu", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    if args.task == "qwen3_reranker":
        res = run_sglang_qwen3_reranker_phase1_and_parity(
            args.model_tag,
            Path(args.model_dir),
            args.url,
            concurrency=args.concurrency,
            parity_gpu=args.parity_gpu,
        )
    elif args.task == "bge_reranker":
        res = run_bge_reranker_phase1_and_bench(gpu_id=args.gpu_id)
    elif args.task == "bge_m3":
        res = run_embedding_phase1_and_bench("bge_m3", Path("/srv/models/embedding/BAAI/bge-m3"), gpu_id=args.gpu_id, bs=64)
    elif args.task == "qwen3_embed_8b":
        res = run_embedding_phase1_and_bench(
            "qwen3_embed_8b", Path("/srv/models/embedding/Qwen/Qwen3-Embedding-8B"), gpu_id=args.gpu_id, bs=32
        )
    else:
        raise ValueError(args.task)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res), encoding="utf-8")
    compact = {k: v for k, v in res.items() if k != "scores_by_q"}
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
