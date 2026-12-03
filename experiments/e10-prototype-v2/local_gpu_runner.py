#!/usr/bin/env python3
"""Standalone torch-venv local GPU runner for Tacit-9B, Qwen3.8-27B (non-thinking & small thinking probe), and BGE-reranker.
Runs under experiments/semstats-semceb-sf1000/.venv/bin/python (no httpx dependency).
Always reads archived cache READ-ONLY first, writes new entries under runs/e10-prototype-v2/cache/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path("/home/lzx/projs/textual-view")
ARCHIVE_SCRATCH = REPO_ROOT / "runs/archive/scratch-2026-12-02"
CACHE_ROOT = REPO_ROOT / "runs/e10-prototype-v2/cache"


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# Tacit-9B
# ---------------------------------------------------------------------------

def _tacit_key(it: dict[str, Any]) -> str:
    return sha256_json({
        "model": "tacit-9b-one-forward",
        "state": it["state"],
        "question": it["question"],
        "kind": it["kind"],
        "options": it.get("options") or [],
    })


@torch.inference_mode()
def run_tacit(items: list[dict[str, Any]], batch_size: int = 16, use_cache: bool = True) -> dict[str, Any]:
    sys.path.insert(0, "/srv/models/decision")
    import tacit_decision as td

    ro_dir = ARCHIVE_SCRATCH / "zoo_common/cache/tacit_9b"
    rw_dir = CACHE_ROOT / "tacit_9b"
    rw_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results: list[dict[str, Any] | None] = [None] * len(items)
    missing_idx: list[int] = []
    cache_hits = 0

    if use_cache:
        for i, it in enumerate(items):
            k = _tacit_key(it)
            hit = None
            for d in (rw_dir, ro_dir):
                p = d / f"{k}.json"
                if p.exists():
                    hit = json.loads(p.read_text(encoding="utf-8"))
                    break
            if hit is not None:
                results[i] = hit
                cache_hits += 1
            else:
                missing_idx.append(i)
    else:
        missing_idx = list(range(len(items)))

    gpu_compute_s = 0.0
    if missing_idx:
        t_load = time.perf_counter()
        tok = AutoTokenizer.from_pretrained("/srv/models/decision")
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            "/srv/models/decision", dtype=torch.bfloat16
        ).to("cuda").eval()
        print(
            f"[tacit-9b] loaded in {time.perf_counter()-t_load:.2f}s on {torch.cuda.get_device_name(0)}; missing={len(missing_idx)} cache_hits={cache_hits}",
            flush=True,
        )

        prompts: list[str] = []
        label_sets: list[list[str]] = []
        for idx in missing_idx:
            it = items[idx]
            opts = it.get("options") or []
            lbls = td._labels(it["kind"], len(opts))
            user_msg = td._one_forward_user(it["state"], it["question"], it["kind"], opts, lbls)
            msgs = [
                {"role": "system", "content": td.ONE_FORWARD_SYSTEM},
                {"role": "user", "content": user_msg},
            ]
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            prompts.append(p)
            label_sets.append(lbls)

        tok_id_cache: dict[str, int] = {}
        for lbls in label_sets:
            for l in lbls:
                if l not in tok_id_cache:
                    ids = tok.encode(l, add_special_tokens=False)
                    assert len(ids) == 1, f"Label {l} -> {ids}"
                    tok_id_cache[l] = ids[0]

        # Sort by prompt length to minimize padding waste
        order = sorted(range(len(missing_idx)), key=lambda j: len(prompts[j]))
        torch.cuda.synchronize()
        t_comp = time.perf_counter()
        for start in range(0, len(order), batch_size):
            chunk = order[start : start + batch_size]
            batch_p = [prompts[j] for j in chunk]
            enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=6144).to("cuda")
            seq_lens = enc["attention_mask"].sum(dim=1).tolist()
            try:
                logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            except TypeError:
                logits = model(**enc).logits[:, -1, :].float()
            log_probs_full = torch.log_softmax(logits, dim=-1)
            for bi, j in enumerate(chunk):
                orig_idx = missing_idx[j]
                lbls = label_sets[j]
                ids = [tok_id_cache[l] for l in lbls]
                raw_p = torch.exp(log_probs_full[bi, ids]).cpu().tolist()
                mass = float(sum(raw_p))
                norm_p = [x / mass if mass > 0 else 1.0 / len(lbls) for x in raw_p]
                rec = {
                    "probs": dict(zip(lbls, norm_p)),
                    "mass": mass,
                    "prompt_tokens": int(seq_lens[bi]),
                }
                results[orig_idx] = rec
                if use_cache:
                    k = _tacit_key(items[orig_idx])
                    cp = rw_dir / f"{k}.json"
                    tmp = cp.with_suffix(".tmp")
                    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(cp)
            if (start // batch_size) % 40 == 0 and start > 0:
                print(f"[tacit-9b] progress {start}/{len(order)} ({time.perf_counter()-t_comp:.1f}s)", flush=True)
        torch.cuda.synchronize()
        gpu_compute_s = time.perf_counter() - t_comp

    return {
        "model": "tacit_9b",
        "n": len(items),
        "cache_hits": cache_hits,
        "live_calls": len(missing_idx),
        "batch_size": batch_size,
        "gpu_compute_s": gpu_compute_s,
        "wall_s": time.perf_counter() - t0,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Qwen3.8-27B (Non-Thinking B0 & Operators)
# ---------------------------------------------------------------------------

def _q27_legacy_key(sys_p: str, user_p: str) -> str:
    raw = json.dumps({"m": "qwen3.8-27b-fast-yn-v1", "s": sys_p, "u": user_p}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _q27_key(it: dict[str, Any]) -> str:
    return sha256_json({
        "model": "qwen3.8-27b-nonthink-v2",
        "full_prompt": it["full_prompt"],
        "pos_labels": it["pos_labels"],
        "neg_labels": it["neg_labels"],
    })


@torch.inference_mode()
def run_qwen27b_nonthink(items: list[dict[str, Any]], batch_size: int = 12, use_cache: bool = True) -> dict[str, Any]:
    ro_dir = ARCHIVE_SCRATCH / "zoo_common/cache/qwen27b"
    rw_dir = CACHE_ROOT / "qwen38_27b"
    rw_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results: list[dict[str, Any] | None] = [None] * len(items)
    missing_idx: list[int] = []
    cache_hits = 0

    if use_cache:
        for i, it in enumerate(items):
            k = _q27_key(it)
            cp = rw_dir / f"{k}.json"
            hit = None
            if cp.exists():
                hit = json.loads(cp.read_text(encoding="utf-8"))
            elif (
                it.get("pos_labels") == ["Y"]
                and it.get("neg_labels") == ["N"]
                and it.get("assistant_prefix") == "<think>\n\n</think>\n\n"
                and "system" in it
                and "user" in it
            ):
                lk = _q27_legacy_key(it["system"], it["user"])
                lp = ro_dir / f"{lk}.json"
                if lp.exists():
                    hit = json.loads(lp.read_text(encoding="utf-8"))
            if hit is not None:
                results[i] = hit
                cache_hits += 1
            else:
                missing_idx.append(i)
    else:
        missing_idx = list(range(len(items)))

    gpu_compute_s = 0.0
    if missing_idx:
        t_load = time.perf_counter()
        tok = AutoTokenizer.from_pretrained("/srv/models/Qwen3.8-27B")
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            "/srv/models/Qwen3.8-27B", dtype=torch.bfloat16
        ).to("cuda").eval()
        print(
            f"[qwen38-27b] loaded in {time.perf_counter()-t_load:.2f}s on {torch.cuda.get_device_name(0)} "
            f"(mem={torch.cuda.memory_allocated()/1e9:.1f}GB); missing={len(missing_idx)} cache_hits={cache_hits}",
            flush=True,
        )

        # Precompute label token IDs (include uppercase/title variants if single token)
        label_id_map: dict[str, list[int]] = {}

        def get_token_ids(labels: list[str]) -> list[int]:
            key = "|".join(labels)
            if key not in label_id_map:
                ids: list[int] = []
                for lbl in labels:
                    for form in {lbl, lbl.upper(), lbl.lower(), lbl.capitalize(), " " + lbl}:
                        enc_ids = tok.encode(form, add_special_tokens=False)
                        if len(enc_ids) == 1 and enc_ids[0] not in ids:
                            ids.append(enc_ids[0])
                assert ids, f"No single-token IDs for {labels}"
                label_id_map[key] = ids
            return label_id_map[key]

        order = sorted(range(len(missing_idx)), key=lambda j: len(items[missing_idx[j]]["full_prompt"]))
        torch.cuda.synchronize()
        t_comp = time.perf_counter()
        for start in range(0, len(order), batch_size):
            chunk = order[start : start + batch_size]
            texts = [items[missing_idx[j]]["full_prompt"] for j in chunk]
            enc = tok(
                texts, return_tensors="pt", padding=True, truncation=True, max_length=6144, add_special_tokens=False
            ).to("cuda")
            seq_lens = enc["attention_mask"].sum(dim=1).tolist()
            try:
                logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            except TypeError:
                logits = model(**enc).logits[:, -1, :].float()
            full_probs = torch.softmax(logits, dim=-1)
            for bi, j in enumerate(chunk):
                orig_idx = missing_idx[j]
                it = items[orig_idx]
                pos_ids = get_token_ids(it["pos_labels"])
                neg_ids = get_token_ids(it["neg_labels"])
                p_pos = float(full_probs[bi, pos_ids].sum().item())
                p_neg = float(full_probs[bi, neg_ids].sum().item())
                mass = p_pos + p_neg
                prob = p_pos / mass if mass > 1e-12 else 0.5
                ptok = int(seq_lens[bi])
                rec = {
                    "prob": float(prob),
                    "mass": float(mass),
                    "prompt_tokens": ptok,
                    "completion_tokens": 1,
                    "raw_tokens": ptok + 4,
                    "eq_tokens": float(3.0 * (ptok + 4)),
                }
                results[orig_idx] = rec
                if use_cache:
                    k = _q27_key(it)
                    cp = rw_dir / f"{k}.json"
                    tmp = cp.with_suffix(".tmp")
                    tmp.write_text(json.dumps(rec), encoding="utf-8")
                    tmp.replace(cp)
            if (start // batch_size) % 30 == 0 and start > 0:
                print(f"[qwen38-27b] progress {start}/{len(order)} ({time.perf_counter()-t_comp:.1f}s)", flush=True)
        torch.cuda.synchronize()
        gpu_compute_s = time.perf_counter() - t_comp

    return {
        "model": "qwen38_27b_nonthink",
        "n": len(items),
        "cache_hits": cache_hits,
        "live_calls": len(missing_idx),
        "batch_size": batch_size,
        "gpu_compute_s": gpu_compute_s,
        "wall_s": time.perf_counter() - t0,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Qwen3.8-27B Thinking-mode Small Probe (ONLY cost + agreement vs non-thinking; NEVER gold eval!)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_qwen27b_think_probe(items: list[dict[str, Any]], batch_size: int = 4, max_new_tokens: int = 512) -> dict[str, Any]:
    """Small-scale generative thinking-mode probe: returns verdict + token counts + GPU seconds ONLY."""
    rw_dir = CACHE_ROOT / "qwen38_27b_think_probe"
    rw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any] | None] = [None] * len(items)
    missing_idx: list[int] = []
    cache_hits = 0

    for i, it in enumerate(items):
        k = sha256_json({"m": "q27b-think-probe-v1", "s": it["system"], "u": it["user"], "mnt": max_new_tokens})
        cp = rw_dir / f"{k}.json"
        if cp.exists():
            results[i] = json.loads(cp.read_text(encoding="utf-8"))
            cache_hits += 1
        else:
            missing_idx.append(i)

    gpu_compute_s = 0.0
    if missing_idx:
        tok = AutoTokenizer.from_pretrained("/srv/models/Qwen3.8-27B")
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            "/srv/models/Qwen3.8-27B", dtype=torch.bfloat16
        ).to("cuda").eval()
        torch.cuda.synchronize()
        t_comp = time.perf_counter()
        for start in range(0, len(missing_idx), batch_size):
            chunk = missing_idx[start : start + batch_size]
            texts = []
            for idx in chunk:
                msgs = [
                    {"role": "system", "content": items[idx]["system"]},
                    {"role": "user", "content": items[idx]["user"]},
                ]
                texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True))
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to("cuda")
            in_len = enc["input_ids"].shape[1]
            in_attn = enc["attention_mask"].sum(dim=1).tolist()
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            for bi, idx in enumerate(chunk):
                out_ids = gen[bi, in_len:]
                # strip trailing pad/eos
                gen_toks = int((out_ids != tok.pad_token_id).sum().item())
                txt = tok.decode(out_ids, skip_special_tokens=True)
                after = txt.split("</think>")[-1].strip()
                m = re.search(r"\b(Y|N|YES|NO|TRUE|FALSE)\b", after, re.IGNORECASE)
                verdict = None
                if m:
                    tok_u = m.group(1).upper()
                    verdict = 1 if tok_u in ("Y", "YES", "TRUE") else 0
                rec = {
                    "verdict": verdict,
                    "prompt_tokens": int(in_attn[bi]),
                    "completion_tokens": gen_toks,
                    "raw_tail": after[:80],
                }
                results[idx] = rec
                k = sha256_json({
                    "m": "q27b-think-probe-v1",
                    "s": items[idx]["system"],
                    "u": items[idx]["user"],
                    "mnt": max_new_tokens,
                })
                (rw_dir / f"{k}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        torch.cuda.synchronize()
        gpu_compute_s = time.perf_counter() - t_comp

    return {
        "model": "qwen38_27b_think_probe",
        "n": len(items),
        "cache_hits": cache_hits,
        "live_calls": len(missing_idx),
        "batch_size": batch_size,
        "gpu_compute_s": gpu_compute_s,
        "wall_s": time.perf_counter() - t0,
        "results": results,
    }


# ---------------------------------------------------------------------------
# BGE-Reranker-v2-m3
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_bge_reranker(items: list[dict[str, Any]], batch_size: int = 64, use_cache: bool = True) -> dict[str, Any]:
    rw_dir = CACHE_ROOT / "bge_reranker"
    rw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any] | None] = [None] * len(items)
    missing_idx: list[int] = []
    cache_hits = 0

    if use_cache:
        for i, it in enumerate(items):
            k = sha256_json({"m": "bge-reranker-v2-m3", "q": it["query"], "d": it["doc"]})
            cp = rw_dir / f"{k}.json"
            if cp.exists():
                results[i] = json.loads(cp.read_text(encoding="utf-8"))
                cache_hits += 1
            else:
                missing_idx.append(i)
    else:
        missing_idx = list(range(len(items)))

    gpu_compute_s = 0.0
    if missing_idx:
        model_path = "/srv/models/reranker/BAAI/bge-reranker-v2-m3"
        tok = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path, dtype=torch.bfloat16
        ).to("cuda").eval()
        torch.cuda.synchronize()
        t_comp = time.perf_counter()
        for start in range(0, len(missing_idx), batch_size):
            chunk = missing_idx[start : start + batch_size]
            pairs = [(items[idx]["query"], items[idx]["doc"]) for idx in chunk]
            enc = tok(pairs, padding=True, truncation=True, max_length=1024, return_tensors="pt").to("cuda")
            seq_lens = enc["attention_mask"].sum(dim=1).tolist()
            logits = model(**enc).logits.view(-1).float().cpu().tolist()
            for bi, idx in enumerate(chunk):
                lg = float(logits[bi])
                prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lg))))
                rec = {"logit": lg, "prob": prob, "prompt_tokens": int(seq_lens[bi])}
                results[idx] = rec
                if use_cache:
                    k = sha256_json({"m": "bge-reranker-v2-m3", "q": items[idx]["query"], "d": items[idx]["doc"]})
                    (rw_dir / f"{k}.json").write_text(json.dumps(rec), encoding="utf-8")
        torch.cuda.synchronize()
        gpu_compute_s = time.perf_counter() - t_comp

    return {
        "model": "bge_reranker_v2_m3",
        "n": len(items),
        "cache_hits": cache_hits,
        "live_calls": len(missing_idx),
        "batch_size": batch_size,
        "gpu_compute_s": gpu_compute_s,
        "wall_s": time.perf_counter() - t0,
        "results": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["tacit", "qwen27b", "qwen27b_think", "bge"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    items = json.loads(Path(args.input).read_text(encoding="utf-8"))
    use_cache = not args.no_cache
    if args.task == "tacit":
        out = run_tacit(items, batch_size=args.batch_size, use_cache=use_cache)
    elif args.task == "qwen27b":
        out = run_qwen27b_nonthink(items, batch_size=args.batch_size, use_cache=use_cache)
    elif args.task == "qwen27b_think":
        out = run_qwen27b_think_probe(items, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
    elif args.task == "bge":
        out = run_bge_reranker(items, batch_size=args.batch_size, use_cache=use_cache)
    else:
        raise ValueError(args.task)

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    tmp.replace(out_p)
    print(
        f"[local_gpu_runner] task={args.task} n={out['n']} live={out['live_calls']} "
        f"cache={out['cache_hits']} gpu_s={out['gpu_compute_s']:.2f}s wall_s={out['wall_s']:.2f}s -> {out_p}",
        flush=True,
    )


if __name__ == "__main__":
    main()
