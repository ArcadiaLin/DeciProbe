#!/usr/bin/env python3
"""Phase 4a: Collect frozen-B0 + operator candidate scores across ALL 12 scaled D-only queries (N=600..3,540).
Stage 1 (parallel): GPU 0 Embeddings + GPU 1 Qwen3.5-9B & structural ops + GPU 2 Tacit-9B & BGE-reranker.
Stage 2: Spin up temporary SGLang TP=2 server for Qwen3.8-27B on idle GPU 2+3 (RadixCache + Triton kernel,
         ~10x faster than reference PyTorch), score all 32,100 items, then tear down cleanly!
"""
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
from sklearn.linear_model import LogisticRegression

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from common import (
    CACHE_ROOT,
    CONFIG,
    REPO_ROOT,
    RUN_DIR,
    DurableSGLangClient,
    embed_texts_durable,
    extract_label_probs,
    load_d_query_items,
    sha256_json,
)
from phase3_retest_operators import OP05_ATTRS, OP08_RUBRIC, short_circuit_decide
from prompts_b0 import build_llm_prompt, build_tacit_item, render_qwen_chat

TORCH_PY = "/home/lzx/projs/textual-view/experiments/semstats-semceb-sf1000/.venv/bin/python"
LOCAL_RUNNER = str(EXP_DIR / "local_gpu_runner.py")
PHASE4_DIR = RUN_DIR / "phase4"
SGLANG_27B_COMPOSE = REPO_ROOT / "infra/sglang-qwen38-27b/docker-compose.yml"


def load_all_scaled_queries() -> dict[str, dict[str, Any]]:
    all_qids = (
        CONFIG["phase2_scaled_queries"]["d_explore_queries"]
        + CONFIG["phase2_scaled_queries"]["d_confirm_queries"]
    )
    ds: dict[str, dict[str, Any]] = {}
    for qid in all_qids:
        if qid in ("Q047", "Q023", "Q022"):
            meta, items = load_d_query_items(qid, "D-all", max_filter=3000, use_full_reviews=True)
        else:
            meta, items = load_d_query_items(qid, "D-all")
        ds[qid] = {"meta": meta, "items": items}
        print(
            f"[Phase4 data] {qid} op={meta['op']:<6} n={len(items):4d} pos={sum(it['label'] for it in items):4d}",
            flush=True,
        )
    return ds


async def run_sglang_model_scaled(
    ds: dict[str, dict[str, Any]],
    frozen_var: str,
    endpoint: str,
    served_model: str,
    cache_subdir: str,
    concurrency: int = 24,
) -> dict[str, list[dict[str, Any]]]:
    """Run any local SGLang completions model across all 12 scaled queries with durable disk cache."""
    rw_dir = CACHE_ROOT / cache_subdir
    rw_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    live_calls = 0
    cache_hits = 0

    async def one(client: httpx.AsyncClient, prompt: str, tag: str) -> dict[str, Any]:
        nonlocal live_calls, cache_hits
        payload = {
            "model": served_model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": 20,
        }
        k = sha256_json({"ep": endpoint, "tag": tag, "payload": payload})
        cp = rw_dir / f"{k}.json"
        if cp.exists():
            cache_hits += 1
            return json.loads(cp.read_text(encoding="utf-8"))
        async with sem:
            if cp.exists():
                cache_hits += 1
                return json.loads(cp.read_text(encoding="utf-8"))
            live_calls += 1
            r = await client.post(endpoint, json=payload)
            r.raise_for_status()
            body = r.json()
            ch = body["choices"][0]
            lp_list = (ch.get("logprobs") or {}).get("top_logprobs") or [{}]
            usage = body.get("usage", {})
            cached_toks = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
            rec = {
                "text": ch.get("text", ""),
                "top_logprobs": lp_list[0] if lp_list else {},
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "cached_tokens": int(cached_toks),
            }
            tmp = cp.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            tmp.replace(cp)
            return rec

    out: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    async with httpx.AsyncClient(trust_env=False, timeout=180.0) as client:
        for qid, pack in ds.items():
            tq = time.perf_counter()
            built = [build_llm_prompt(frozen_var, it) for it in pack["items"]]
            tag = f"p4_{served_model}_{frozen_var}"
            recs = await asyncio.gather(*[one(client, b["full_prompt"], tag) for b in built])
            rows = []
            for b, r in zip(built, recs):
                p, _ = extract_label_probs(r["top_logprobs"], b["pos_labels"], b["neg_labels"])
                rows.append({
                    "prob": float(p),
                    "prompt_tokens": int(r["prompt_tokens"]),
                    "cached_tokens": int(r["cached_tokens"]),
                })
            out[qid] = rows
            print(
                f"[Phase4 {served_model}] {qid} n={len(rows):4d} dt={time.perf_counter()-tq:5.1f}s "
                f"(live={live_calls} cache={cache_hits} tot={time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
    return out


async def run_scaled_structural_ops(ds: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Run O(n) structural entity operators (OP-08 ScoreConv & OP-05 SoftAttr) on Join scaled D queries (60 entities!)."""
    qwen = DurableSGLangClient(concurrency=24, use_cache=True)
    out: dict[str, dict[str, Any]] = {}

    rubric_str = "\n".join(OP08_RUBRIC)
    for qid in ("Q064", "Q063", "Q070"):
        items = ds[qid]["items"]
        ents = {}
        for it in items:
            ents[it["left_id"]] = it["l_text"]
            ents[it["right_id"]] = it["r_text"]
        eids = sorted(ents.keys())
        q_task = (
            "Rate how detailed and specific this product description is (1 = least detailed, 5 = most detailed)."
            if qid == "Q064"
            else "Rate how rich and focused this product description is on specific craft materials (1 = lowest, 5 = highest)."
        )
        prompts = [
            render_qwen_chat(
                "[R] Rate a single product record on a 1-to-5 scale.\n[E] Use only supplied fields.\n[G] Output ONLY 1-5.",
                f"[P] {q_task}\n[D]\n{ents[eid]}\n[O]\n{rubric_str}\nScore (1-5):",
                "<think>\n\n</think>\n\n",
            )
            for eid in eids
        ]
        recs, _ = await qwen.run_batch(prompts, max_tokens=1, logprobs=20, cache_tag=f"p4_op08_{qid}")
        ent_p: dict[str, np.ndarray] = {}
        tot_tok = 0.0
        for eid, r in zip(eids, recs):
            probs = np.zeros(5, dtype=float)
            for tok, lp in (r["top_logprobs"] or {}).items():
                c = tok.strip()
                if c in ("1", "2", "3", "4", "5"):
                    probs[int(c) - 1] += math.exp(float(lp))
            s = probs.sum()
            ent_p[eid] = probs / s if s > 0 else np.full(5, 0.2)
            tot_tok += int(r["prompt_tokens"])
        conv_scores = []
        for it in items:
            mat = np.outer(ent_p[it["left_id"]], ent_p[it["right_id"]])
            conv_scores.append(float(np.tril(mat, k=-1).sum() + 0.5 * np.trace(mat)))
        out.setdefault(qid, {})["OP08_ScoreConv_9B"] = {
            "probs": conv_scores,
            "total_tokens": tot_tok,
            "per_item_cost": tot_tok / max(1, len(items)),
        }

    for qid, attrs in OP05_ATTRS.items():
        if qid not in ds:
            continue
        items = ds[qid]["items"]
        ents = {}
        for it in items:
            ents[it["left_id"]] = it["l_text"]
            ents[it["right_id"]] = it["r_text"]
        eids = sorted(ents.keys())
        prompts, idx_map = [], []
        for eid in eids:
            for k_i, aq in enumerate(attrs):
                prompts.append(
                    render_qwen_chat(
                        "[R] Judge a single product attribute.\n[E] Use only supplied fields.\n[U] Missing means N.\n[G] Output ONLY Y or N.",
                        f"[P] {aq}\n[D]\n{ents[eid]}\nAnswer (Y or N):",
                        "<think>\n\n</think>\n\n",
                    )
                )
                idx_map.append((eid, k_i))
        recs, _ = await qwen.run_batch(prompts, max_tokens=1, logprobs=20, cache_tag=f"p4_op05_{qid}")
        vecs = {eid: np.zeros(len(attrs), dtype=float) for eid in eids}
        tot_tok = 0.0
        for (eid, k_i), r in zip(idx_map, recs):
            p, _ = extract_label_probs(r["top_logprobs"], ["Y"], ["N"])
            vecs[eid][k_i] = p
            tot_tok += int(r["prompt_tokens"])
        X = np.vstack([
            np.concatenate([
                vecs[it["left_id"]],
                vecs[it["right_id"]],
                vecs[it["left_id"]] * vecs[it["right_id"]],
                np.abs(vecs[it["left_id"]] - vecs[it["right_id"]]),
                vecs[it["left_id"]] - vecs[it["right_id"]],
            ])
            for it in items
        ])
        y = np.asarray([it["label"] for it in items], dtype=int)
        uniq_cl = sorted(set(it["cluster"] for it in items))
        cl_fold = {c: i % 5 for i, c in enumerate(uniq_cl)}
        folds = np.array([cl_fold[it["cluster"]] for it in items], dtype=int)
        oof_p = np.full(len(items), float(y.mean()), dtype=float)
        for f in range(5):
            tr = folds != f
            va = folds == f
            if len(np.unique(y[tr])) == 2:
                lr = LogisticRegression(C=1.0, max_iter=500).fit(X[tr], y[tr])
                oof_p[va] = lr.predict_proba(X[va])[:, 1]
        out.setdefault(qid, {})["OP05_SoftAttr_9B"] = {
            "probs": oof_p.tolist(),
            "total_tokens": tot_tok,
            "per_item_cost": tot_tok / max(1, len(items)),
        }
    return out


def compute_embeddings_scaled(ds: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for qid, pack in ds.items():
        items = pack["items"]
        if not items[0]["is_join"]:
            q_str = f"Instruct: Given a semantic filter condition, retrieve records whose fields explicitly satisfy all constraints.\nQuery: {items[0]['cond']}"
            docs = [it["rec_text"] for it in items]
            vecs, toks, _ = embed_texts_durable([q_str] + docs)
            sims = (vecs[1:] @ vecs[0]).tolist()
            out[qid] = {"scores": sims, "total_tokens": toks, "eq_cost": 0.25 * toks}
        else:
            l_map = {it["left_id"]: it["l_text"] for it in items}
            r_map = {it["right_id"]: it["r_text"] for it in items}
            l_ids, r_ids = sorted(l_map.keys()), sorted(r_map.keys())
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
            out[qid] = {"scores": sims, "total_tokens": toks, "eq_cost": 0.25 * toks}
        print(f"[Phase4 Embed] {qid} n={len(items):4d} tok={out[qid]['total_tokens']:,}", flush=True)
    return out


def wait_for_health(url: str, timeout_s: int = 360) -> bool:
    t0 = time.perf_counter()
    with httpx.Client(trust_env=False, timeout=5.0) as client:
        while time.perf_counter() - t0 < timeout_s:
            try:
                r = client.get(url)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(5.0)
    return False


async def main() -> None:
    t0 = time.perf_counter()
    PHASE4_DIR.mkdir(parents=True, exist_ok=True)
    frozen_proto = json.loads((EXP_DIR / "frozen_b0_protocol.json").read_text(encoding="utf-8"))
    ds = load_all_scaled_queries()

    q9_var = frozen_proto["models"]["qwen35_9b"]["frozen_variant"]
    tac_var = frozen_proto["models"]["tacit_9b"]["frozen_variant"]
    q27_var = frozen_proto["models"]["qwen38_27b_nonthink"]["frozen_variant"]

    # Stage 1: Launch Tacit-9B on GPU 2 while running GPU 0 Embed + GPU 1 Qwen3.5-9B + Structural Ops in parallel!
    tacit_jobs, tacit_idx = [], []
    bge_jobs, bge_idx = [], []
    for qid, pack in ds.items():
        for i, it in enumerate(pack["items"]):
            tacit_jobs.append(build_tacit_item(tac_var, it))
            tacit_idx.append((qid, i))
            bge_jobs.append({"query": it["cond"], "doc": it["rec_text"]})
            bge_idx.append((qid, i))

    t_in, t_out = PHASE4_DIR / "p4_tacit_in.json", PHASE4_DIR / "p4_tacit_out.json"
    b_in, b_out = PHASE4_DIR / "p4_bge_in.json", PHASE4_DIR / "p4_bge_out.json"
    t_in.write_text(json.dumps(tacit_jobs), encoding="utf-8")
    b_in.write_text(json.dumps(bge_jobs), encoding="utf-8")

    p_tac = subprocess.Popen(
        [TORCH_PY, LOCAL_RUNNER, "--task", "tacit", "--input", str(t_in), "--output", str(t_out), "--batch-size", "20"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="2"),
    )
    print(f"[Phase4 Stage 1] Launched GPU 2 Tacit-9B (n={len(tacit_jobs)}) + GPU 0 Embed + GPU 1 Qwen3.5-9B...", flush=True)

    emb_res = compute_embeddings_scaled(ds)
    q9_res = await run_sglang_model_scaled(
        ds, q9_var, "http://127.0.0.1:30001/v1/completions", "qwen3.5-9b", "qwen35_9b_p4", concurrency=24
    )
    struct_res = await run_scaled_structural_ops(ds)

    rc_t = p_tac.wait()
    if rc_t != 0:
        raise RuntimeError(f"Phase4 Tacit failed rc={rc_t}")

    # Run BGE-reranker on GPU 2 (~35s)
    subprocess.run(
        [TORCH_PY, LOCAL_RUNNER, "--task", "bge", "--input", str(b_in), "--output", str(b_out), "--batch-size", "64"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="2"),
        check=True,
    )

    # Stage 2: GPU 2 & GPU 3 are now BOTH free! Start temporary SGLang TP=2 Qwen3.8-27B container (~60s boot, ~6 min for 32k items!)
    print("[Phase4 Stage 2] Starting temporary sglang-qwen38-27b on idle GPU 2+3...", flush=True)
    started_docker = False
    try:
        subprocess.run(["docker", "compose", "-f", str(SGLANG_27B_COMPOSE), "up", "-d"], check=True)
        started_docker = True
        ok = wait_for_health("http://127.0.0.1:30000/health", timeout_s=420)
        if not ok:
            raise RuntimeError("sglang-qwen38-27b failed healthcheck in 420s")
        print("[Phase4 Stage 2] sglang-qwen38-27b healthy! Scoring all 32,100 items...", flush=True)
        q27_by_q = await run_sglang_model_scaled(
            ds, q27_var, "http://127.0.0.1:30000/v1/completions", "qwen3.8-27b", "qwen38_27b_sglang_p4", concurrency=32
        )
    finally:
        if started_docker:
            print("[Phase4 Stage 2] Shutting down temporary sglang-qwen38-27b container cleanly...", flush=True)
            subprocess.run(["docker", "compose", "-f", str(SGLANG_27B_COMPOSE), "down"], check=False)

    # Unpack GPU outputs & assemble per-query pool files
    t_raw = json.loads(t_out.read_text(encoding="utf-8"))
    b_raw = json.loads(b_out.read_text(encoding="utf-8"))

    tac_by_q: dict[str, list[dict[str, Any]]] = {}
    for (qid, i), r in zip(tacit_idx, t_raw["results"]):
        tac_by_q.setdefault(qid, []).append({"prob": float(r["probs"]["Yes"]), "prompt_tokens": int(r["prompt_tokens"])})

    bge_by_q: dict[str, list[dict[str, Any]]] = {}
    for (qid, i), r in zip(bge_idx, b_raw["results"]):
        bge_by_q.setdefault(qid, []).append({"prob": float(r["prob"]), "prompt_tokens": int(r["prompt_tokens"])})

    pool_dir = PHASE4_DIR / "scaled_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    for qid, pack in ds.items():
        items = pack["items"]
        sc_flags = [short_circuit_decide(qid, it) for it in items]
        q_obj = {
            "qid": qid,
            "op": pack["meta"]["op"],
            "n": len(items),
            "labels": [int(it["label"]) for it in items],
            "clusters": [it["cluster"] for it in items],
            "char_lens": [int(it["char_len"]) for it in items],
            "left_char_lens": [int(it.get("left_char_len", it["char_len"])) for it in items],
            "left_ids": [it["left_id"] for it in items],
            "qwen35_9b": q9_res[qid],
            "tacit_9b": tac_by_q[qid],
            "qwen38_27b": q27_by_q[qid],
            "bge_reranker": bge_by_q[qid],
            "qwen3_embed_8b": emb_res[qid],
            "short_circuit": sc_flags,
            "structural_ops": struct_res.get(qid, {}),
        }
        (pool_dir / f"{qid}.json").write_text(json.dumps(q_obj), encoding="utf-8")

    print(f"[Phase4a] ALL 12 scaled D query pools saved in {pool_dir} (wall={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
