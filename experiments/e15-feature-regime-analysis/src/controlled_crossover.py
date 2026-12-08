"""Historical v1 implementation; not used by the utility-v2 entrypoints.

Controlled-variable GPU crossover experiments (Suite C1 Filter Length + Suite C2 Join Prefix Reuse).

Directly tests §4 of the E15 Goal:
  - Suite C1: Exact same 160 gold FEVER claims evaluated at L in {native ~280, 1024, 2048, 4096}
    tokens via realistic Wikipedia distractor padding (gold label 100% invariant) -> isolates pure
    length effect on BOTH accuracy/error AND cost (GPU-ms/op, USD/1k, c=1 & batch p95 latency).
  - Suite C2: Controlled Join prefix-cache sweep at Left-anchor length L in {512, 1024, 2048, 4096}
    and fan-out F in {1, 8, 24} -> directly measures physical cost convergence and true crossover
    between bidirectional DM (0% RadixCache) and causal MoE Qwen4 (RadixCache + MTP).
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
E14_DIR = REPO_ROOT / "experiments" / "e14-gold-loss-ladder"
E14_RUN = REPO_ROOT / "runs" / "e14-gold-loss-ladder"

if str(E14_DIR) not in sys.path:
    sys.path.insert(0, str(E14_DIR))

import importlib.util as _ilu  # noqa: E402

def _load_e14_mods():
    saved_subs = {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}
    for k in list(saved_subs.keys()):
        sys.modules.pop(k, None)
    try:
        import src.prompts as e14_prompts  # type: ignore
        import src.runners as e14_runners  # type: ignore
        return e14_prompts, e14_runners
    finally:
        for k in list(sys.modules.keys()):
            if k == "src" or k.startswith("src."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_subs)

_E14_PROMPTS, _E14_RUNNERS = _load_e14_mods()
build_qwen4_messages = _E14_PROMPTS.build_qwen4_messages
build_qwen4_off_prompt = _E14_PROMPTS.build_qwen4_off_prompt
build_tdecision_item = _E14_PROMPTS.build_tdecision_item
parse_verdict = _E14_PROMPTS.parse_verdict
TDecisionSGLangRunner = _E14_RUNNERS.TDecisionSGLangRunner
http_post_json = _E14_RUNNERS.http_post_json

_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def flush_sglang_cache(base_url: str) -> bool:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/flush_cache", data=b"", method="POST")
        with _NO_PROXY.open(req, timeout=15.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def build_controlled_suites(out_dir: Path, seed: int = 42) -> Path:
    """Build deterministic, label-invariant C1 (Filter Length) and C2 (Join Prefix) suites."""
    suite_path = out_dir / "controlled_suites.json"
    if suite_path.exists():
        return suite_path

    tok = AutoTokenizer.from_pretrained("/srv/models/Qwen/Qwen4-35B-A3B", subfolder="tokenizer-compat")
    tasks = {t["id"]: t for t in json.loads((E14_RUN / "dataset/tasks.json").read_text(encoding="utf-8"))}

    # --- Suite C1: 160 balanced gold FEVER items x 4 controlled lengths {280, 1024, 2048, 4096} ---
    fever_df = pd.read_parquet(E14_RUN / "dataset/items/fever_supports.parquet")
    fever_test = fever_df[fever_df["split"] == "test"].copy()
    pos_sample = fever_test[fever_test["label"] == 1].sample(n=80, random_state=seed)
    neg_sample = fever_test[fever_test["label"] == 0].sample(n=80, random_state=seed)
    c1_base = pd.concat([pos_sample, neg_sample], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Distractor pool strictly from cal split (zero overlap with test claims!)
    fever_cal = fever_df[fever_df["split"] == "cal"].sample(frac=1.0, random_state=seed + 7).reset_index(drop=True)
    distractor_pool: list[str] = []
    for r in fever_cal.head(1200).itertuples(index=False):
        ev = json.loads(r.inputs_json)["a"]["evidence_text"]
        if len(ev) >= 60:
            distractor_pool.append(ev)

    fever_meta = tasks["fever_supports"]
    rng = np.random.default_rng(seed)

    c1_conditions: dict[str, list[dict[str, Any]]] = {}
    for target_len in [280, 1024, 2048, 4096]:
        items_L: list[dict[str, Any]] = []
        for idx, r in enumerate(c1_base.itertuples(index=False)):
            inp = json.loads(r.inputs_json)
            claim = inp["a"]["claim_text"]
            gold_ev = inp["a"]["evidence_text"]
            if target_len == 280:
                ev_final = gold_ev
            else:
                # Pad symmetrically before & after gold_ev using unrelated Wikipedia snippets
                # so the gold evidence stays in the middle and exact prompt tokens hit target_len
                base_sys, base_usr = build_qwen4_messages(fever_meta, {"a": {"claim_text": claim, "evidence_text": gold_ev}})
                base_tok = len(tok.encode(base_sys + "\n" + base_usr, add_special_tokens=False))
                need = max(0, target_len - base_tok)
                before_parts: list[str] = []
                after_parts: list[str] = []
                added_toks = 0
                ptr = (idx * 37) % len(distractor_pool)
                toggle = True
                while added_toks < need - 25:
                    snippet = distractor_pool[ptr % len(distractor_pool)]
                    ptr += 1
                    stoks = len(tok.encode(snippet, add_special_tokens=False)) + 1
                    if added_toks + stoks > need + 40:
                        # Trim last snippet cleanly by words to land near exact target_len
                        words = snippet.split()
                        rem_toks = max(10, need - added_toks)
                        snippet = " ".join(words[: max(8, int(rem_toks * 0.72))])
                        stoks = len(tok.encode(snippet, add_special_tokens=False)) + 1
                    if toggle:
                        before_parts.append(snippet)
                    else:
                        after_parts.append(snippet)
                    toggle = not toggle
                    added_toks += stoks
                ev_final = "\n".join(before_parts + [gold_ev] + after_parts)

            item_inputs = {"a": {"claim_text": claim, "evidence_text": ev_final}}
            s_p, u_p = build_qwen4_messages(fever_meta, item_inputs)
            actual_tok = len(tok.encode(s_p + "\n" + u_p, add_special_tokens=False))
            items_L.append({
                "candidate_id": f"c1_L{target_len}_{idx:04d}",
                "orig_candidate_id": r.candidate_id,
                "label": int(r.label),
                "target_len": target_len,
                "actual_tok": actual_tok,
                "inputs": item_inputs,
            })
        c1_conditions[str(target_len)] = items_L

    # --- Suite C2: Controlled Join Prefix-Cache Sweep (L in {512, 1024, 2048, 4096} x F in {1, 8, 24}) ---
    roto_df = pd.read_parquet(E14_RUN / "dataset/items/rotowire_points20.parquet")
    roto_meta = tasks["rotowire_points20"]
    # Collect distinct game reports and distinct player names
    uniq_reports: list[tuple[str, str]] = []
    seen_l: set[str] = set()
    uniq_players: list[str] = []
    seen_p: set[str] = set()
    for r in roto_df.itertuples(index=False):
        inp = json.loads(r.inputs_json)
        if r.left_doc_id not in seen_l:
            seen_l.add(r.left_doc_id)
            uniq_reports.append((r.left_doc_id, inp["a"]["report"]))
        pname = inp["b"]["name"]
        if pname not in seen_p:
            seen_p.add(pname)
            uniq_players.append(pname)

    # Take 8 anchor reports + pool of extra reports for padding up to 4096 tokens
    anchors = uniq_reports[:16]
    pad_reports = [rep for _, rep in uniq_reports[16:120]]
    players_24 = uniq_players[:24]

    c2_conditions: dict[str, list[dict[str, Any]]] = {}
    for target_len in [512, 1024, 2048, 4096]:
        # Construct 16 length-matched left anchor documents at target_len
        anchor_texts: list[tuple[str, str, int]] = []
        for a_idx, (doc_id, base_rep) in enumerate(anchors):
            # Build exact target_len report
            s0, u0 = build_qwen4_messages(roto_meta, {"a": {"report": base_rep}, "b": {"name": players_24[0]}})
            t0 = len(tok.encode(s0 + "\n" + u0, add_special_tokens=False))
            if t0 > target_len + 30:
                words = base_rep.split()
                keep = max(40, int(len(words) * (target_len - 180) / max(t0 - 180, 1)))
                rep_txt = " ".join(words[:keep])
            else:
                parts = [base_rep]
                cur = t0
                ptr = (a_idx * 13) % len(pad_reports)
                while cur < target_len - 30:
                    extra = pad_reports[ptr % len(pad_reports)]
                    ptr += 1
                    etok = len(tok.encode(extra, add_special_tokens=False))
                    if cur + etok > target_len + 40:
                        words = extra.split()
                        rem = max(20, target_len - cur)
                        extra = " ".join(words[: max(15, int(rem * 0.72))])
                    parts.append(extra)
                    s_cur, u_cur = build_qwen4_messages(roto_meta, {"a": {"report": "\n\n".join(parts)}, "b": {"name": players_24[0]}})
                    cur = len(tok.encode(s_cur + "\n" + u_cur, add_special_tokens=False))
                rep_txt = "\n\n".join(parts)
            s_f, u_f = build_qwen4_messages(roto_meta, {"a": {"report": rep_txt}, "b": {"name": players_24[0]}})
            actual_t = len(tok.encode(s_f + "\n" + u_f, add_special_tokens=False))
            anchor_texts.append((doc_id, rep_txt, actual_t))

        for fanout in [1, 8, 24]:
            n_anc = 16 if fanout == 1 else 8
            pairs_list: list[dict[str, Any]] = []
            for a_idx in range(n_anc):
                doc_id, rep_txt, actual_t = anchor_texts[a_idx]
                for p_idx in range(fanout):
                    pairs_list.append({
                        "candidate_id": f"c2_L{target_len}_F{fanout}_a{a_idx:02d}_p{p_idx:02d}",
                        "anchor_id": f"a{a_idx:02d}",
                        "target_len": target_len,
                        "fanout": fanout,
                        "actual_tok": actual_t,
                        "inputs": {"a": {"report": rep_txt}, "b": {"name": players_24[p_idx]}},
                    })
            c2_conditions[f"L{target_len}_F{fanout}"] = pairs_list

    payload = {
        "seed": seed,
        "fever_meta": fever_meta,
        "roto_meta": roto_meta,
        "c1_conditions": c1_conditions,
        "c2_conditions": c2_conditions,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    suite_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return suite_path


def run_controlled_for_dm(
    suite_path: Path,
    out_dir: Path,
    tier_name: str,
    model_dir: str,
    variant: str,
    port: int,
) -> None:
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    base_url = f"http://127.0.0.1:{port}"
    runner = TDecisionSGLangRunner(base_url, Path(model_dir))
    fever_meta = suite["fever_meta"]
    roto_meta = suite["roto_meta"]

    c1_rows = []
    c1_preds = []
    for l_key, items in suite["c1_conditions"].items():
        target_len = int(l_key)
        conc = 8 if target_len >= 4096 else 16
        encoded = []
        for it in items:
            st, q, opts = build_tdecision_item(variant, fever_meta, it["inputs"])
            ids, lbl_ids = runner.encode_item(st, q, opts)
            encoded.append((it, ids, lbl_ids, opts))

        # Warmup 4 items
        for _, ids, lbl_ids, opts in encoded[:4]:
            runner.score_one(ids, lbl_ids, opts)

        # True c=1 single-request latency sample (15 items)
        c1_lats = []
        for _, ids, lbl_ids, opts in encoded[:15]:
            res = runner.score_one(ids, lbl_ids, opts)
            c1_lats.append(res["elapsed_s"] * 1000.0)

        # Full batch run (timed)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            results = list(ex.map(lambda j: runner.score_one(j[1], j[2], j[3]), encoded))
        wall = time.perf_counter() - t0
        n = len(items)
        y = np.array([it["label"] for it in items], dtype=int)
        pred = np.array([r["verdict"] for r in results], dtype=int)
        tp = int(((y == 1) & (pred == 1)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        tn = int(((y == 0) & (pred == 0)).sum())
        gpu_ms = wall * 1000.0 / n  # TP=1
        usd_1k = (gpu_ms / 1000.0 / 3600.0) * 1.50 * 1000.0
        batch_lats = [r["elapsed_s"] * 1000.0 for r in results]
        c1_rows.append({
            "suite": "C1_filter_length",
            "tier": tier_name,
            "target_len": target_len,
            "n": n,
            "tp": 1,
            "concurrency": conc,
            "accuracy": float((y == pred).mean()),
            "error_rate": float((y != pred).mean()),
            "fpr": float(fp / max(fp + tn, 1)),
            "fnr": float(fn / max(fn + tp, 1)),
            "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
            "avg_in_tok": float(np.mean([r["prompt_tokens"] for r in results])),
            "avg_out_tok": 0.0,
            "cache_hit_rate": float(sum(r["cached_tokens"] for r in results) / max(sum(r["prompt_tokens"] for r in results), 1)),
            "wall_sec": wall,
            "gpu_ms_per_op": gpu_ms,
            "usd_per_1k_ops": usd_1k,
            "c1_mean_ms": float(np.mean(c1_lats)),
            "c1_p95_ms": float(np.percentile(c1_lats, 95)),
            "batch_mean_ms": float(np.mean(batch_lats)),
            "batch_p95_ms": float(np.percentile(batch_lats, 95)),
        })
        for it, r in zip(items, results):
            c1_preds.append({
                "tier": tier_name, "target_len": target_len, "candidate_id": it["candidate_id"],
                "orig_candidate_id": it["orig_candidate_id"], "label": it["label"],
                "verdict": r["verdict"], "prob_true": r["prob_true"], "prompt_tokens": r["prompt_tokens"],
            })
        print(f"[C1 {tier_name} L={target_len}] acc={(y==pred).mean()*100:.2f}%, gpu_ms={gpu_ms:.2f}, c1_p95={np.percentile(c1_lats,95):.1f}ms", flush=True)

    c2_rows = []
    for cond_key, items in suite["c2_conditions"].items():
        target_len = int(items[0]["target_len"])
        fanout = int(items[0]["fanout"])
        conc = 8 if target_len >= 4096 else 16
        encoded = []
        for it in items:
            st, q, opts = build_tdecision_item(variant, roto_meta, it["inputs"])
            ids, lbl_ids = runner.encode_item(st, q, opts)
            encoded.append((it, ids, lbl_ids, opts))

        # Run anchor-grouped (identical execution pattern to Qwen4!)
        t0 = time.perf_counter()
        results = []
        by_anc: dict[str, list[Any]] = {}
        for job in encoded:
            by_anc.setdefault(job[0]["anchor_id"], []).append(job)
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            for anc_id, jobs in by_anc.items():
                results.append(runner.score_one(jobs[0][1], jobs[0][2], jobs[0][3]))
                if len(jobs) > 1:
                    results.extend(list(ex.map(lambda j: runner.score_one(j[1], j[2], j[3]), jobs[1:])))
        wall = time.perf_counter() - t0
        n = len(items)
        gpu_ms = wall * 1000.0 / n  # TP=1
        usd_1k = (gpu_ms / 1000.0 / 3600.0) * 1.50 * 1000.0
        lats = [r["elapsed_s"] * 1000.0 for r in results]
        c2_rows.append({
            "suite": "C2_join_prefix",
            "tier": tier_name,
            "target_len": target_len,
            "fanout": fanout,
            "n": n,
            "tp": 1,
            "avg_in_tok": float(np.mean([r["prompt_tokens"] for r in results])),
            "avg_out_tok": 0.0,
            "cache_hit_rate": float(sum(r["cached_tokens"] for r in results) / max(sum(r["prompt_tokens"] for r in results), 1)),
            "wall_sec": wall,
            "gpu_ms_per_op": gpu_ms,
            "usd_per_1k_ops": usd_1k,
            "batch_mean_ms": float(np.mean(lats)),
            "batch_p95_ms": float(np.percentile(lats, 95)),
        })
        print(f"[C2 {tier_name} {cond_key}] n={n}, gpu_ms={gpu_ms:.2f}, hit=0.0%", flush=True)

    (out_dir / f"c1_{tier_name}.json").write_text(json.dumps({"summary": c1_rows, "preds": c1_preds}, indent=2), encoding="utf-8")
    (out_dir / f"c2_{tier_name}.json").write_text(json.dumps({"summary": c2_rows}, indent=2), encoding="utf-8")


def run_controlled_for_qwen4(
    suite_path: Path,
    out_dir: Path,
    port: int = 30000,
) -> None:
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    base_url = f"http://127.0.0.1:{port}"
    chat_url = f"{base_url}/v1/chat/completions"
    tok = AutoTokenizer.from_pretrained("/srv/models/Qwen/Qwen4-35B-A3B", subfolder="tokenizer-compat")
    id_t = int(tok.encode("TRUE", add_special_tokens=False)[0])
    id_f = int(tok.encode("FALSE", add_special_tokens=False)[0])
    fever_meta = suite["fever_meta"]
    roto_meta = suite["roto_meta"]

    def _call_off(meta: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
        s, u = build_qwen4_messages(meta, inputs)
        _, ids = build_qwen4_off_prompt(tok, s, u, answer_prefix="<answer>")
        ts = time.perf_counter()
        row = http_post_json(f"{base_url}/generate", {
            "input_ids": ids, "token_ids_logprob": [id_f, id_t], "return_logprob": True,
            "logprob_start_len": -1, "stream": False,
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
        })
        dt = time.perf_counter() - ts
        m = row["meta_info"]
        lp = {int(t): float(v) for v, t, *_ in m["output_token_ids_logprobs"][0]}
        mx = max(lp[id_t], lp[id_f])
        p_t = math.exp(lp[id_t] - mx) / (math.exp(lp[id_t] - mx) + math.exp(lp[id_f] - mx))
        return {
            "verdict": 1 if p_t >= 0.5 else 0, "prob_true": p_t,
            "prompt_tokens": int(m["prompt_tokens"]), "cached_tokens": int(m.get("cached_tokens", 0)),
            "completion_tokens": 1, "elapsed_s": dt,
        }

    def _call_low(meta: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
        s, u = build_qwen4_messages(meta, inputs)
        ts = time.perf_counter()
        body = http_post_json(chat_url, {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "system", "content": s}, {"role": "user", "content": u}],
            "temperature": 0.0, "max_tokens": 2048,
            "chat_template_kwargs": {"reasoning_effort": "low"},
        })
        dt = time.perf_counter() - ts
        msg = body["choices"][0]["message"]
        v = parse_verdict(msg.get("content"))
        usage = body.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
        o_tok = int(usage.get("completion_tokens", 0))
        repaired = False
        calls = 1
        if v is None:
            # Deterministic <answer> fallback
            _, ids = build_qwen4_off_prompt(tok, s, u, answer_prefix="<answer>")
            r2 = http_post_json(f"{base_url}/generate", {
                "input_ids": ids, "token_ids_logprob": [id_f, id_t], "return_logprob": True,
                "logprob_start_len": -1, "stream": False,
                "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            })
            lp = {int(t): float(val) for val, t, *_ in r2["meta_info"]["output_token_ids_logprobs"][0]}
            v = 1 if lp[id_t] >= lp[id_f] else 0
            p_tok += int(r2["meta_info"].get("prompt_tokens", 0))
            c_tok += int(r2["meta_info"].get("cached_tokens", 0))
            o_tok += int(r2["meta_info"].get("completion_tokens", 1))
            repaired = True
            calls += 1
        dt = time.perf_counter() - ts
        return {
            "verdict": int(v), "prob_true": None,
            "prompt_tokens": p_tok, "cached_tokens": c_tok,
            "completion_tokens": o_tok, "elapsed_s": dt,
            "repaired": repaired, "calls": calls,
        }

    for tier_name, fn in [("qwen4_off", _call_off), ("qwen4_low", _call_low)]:
        c1_rows = []
        c1_preds = []
        for l_key, items in suite["c1_conditions"].items():
            target_len = int(l_key)
            conc = 16 if target_len >= 4096 else 32
            flush_sglang_cache(base_url)
            # Warmup 4 items
            for it in items[:4]:
                fn(fever_meta, it["inputs"])
            flush_sglang_cache(base_url)

            # c=1 latency (15 items)
            c1_lats = []
            for it in items[:15]:
                res = fn(fever_meta, it["inputs"])
                c1_lats.append(res["elapsed_s"] * 1000.0)

            flush_sglang_cache(base_url)
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                results = list(ex.map(lambda it: fn(fever_meta, it["inputs"]), items))
            wall = time.perf_counter() - t0
            n = len(items)
            y = np.array([it["label"] for it in items], dtype=int)
            pred = np.array([r["verdict"] for r in results], dtype=int)
            tp = int(((y == 1) & (pred == 1)).sum())
            fp = int(((y == 0) & (pred == 1)).sum())
            fn_c = int(((y == 1) & (pred == 0)).sum())
            tn = int(((y == 0) & (pred == 0)).sum())
            gpu_ms = wall * 2.0 * 1000.0 / n  # TP=2 -> strictly x2 cards!
            usd_1k = (gpu_ms / 1000.0 / 3600.0) * 1.50 * 1000.0
            batch_lats = [r["elapsed_s"] * 1000.0 for r in results]
            tot_in = sum(r["prompt_tokens"] for r in results)
            tot_c = sum(r["cached_tokens"] for r in results)
            c1_rows.append({
                "suite": "C1_filter_length",
                "tier": tier_name,
                "target_len": target_len,
                "n": n,
                "tp": 2,
                "concurrency": conc,
                "accuracy": float((y == pred).mean()),
                "error_rate": float((y != pred).mean()),
                "fpr": float(fp / max(fp + tn, 1)),
                "fnr": float(fn_c / max(fn_c + tp, 1)),
                "f1": float(2 * tp / max(2 * tp + fp + fn_c, 1)),
                "avg_in_tok": float(tot_in / n),
                "avg_out_tok": float(np.mean([r["completion_tokens"] for r in results])),
                "cache_hit_rate": float(tot_c / max(tot_in, 1)),
                "wall_sec": wall,
                "gpu_ms_per_op": gpu_ms,
                "usd_per_1k_ops": usd_1k,
                "c1_mean_ms": float(np.mean(c1_lats)),
                "c1_p95_ms": float(np.percentile(c1_lats, 95)),
                "batch_mean_ms": float(np.mean(batch_lats)),
                "batch_p95_ms": float(np.percentile(batch_lats, 95)),
            })
            for it, r in zip(items, results):
                c1_preds.append({
                    "tier": tier_name, "target_len": target_len, "candidate_id": it["candidate_id"],
                    "orig_candidate_id": it["orig_candidate_id"], "label": it["label"],
                    "verdict": r["verdict"], "prob_true": r["prob_true"], "prompt_tokens": r["prompt_tokens"],
                    "completion_tokens": r["completion_tokens"],
                })
            print(
                f"[C1 {tier_name} L={target_len}] acc={(y==pred).mean()*100:.2f}%, gpu_ms={gpu_ms:.2f}, "
                f"hit={tot_c/max(tot_in,1)*100:.1f}%, out={np.mean([r['completion_tokens'] for r in results]):.1f}, c1_p95={np.percentile(c1_lats,95):.1f}ms",
                flush=True,
            )

        c2_rows = []
        for cond_key, items in suite["c2_conditions"].items():
            target_len = int(items[0]["target_len"])
            fanout = int(items[0]["fanout"])
            conc = 16 if target_len >= 4096 else 32
            flush_sglang_cache(base_url)

            # Anchor-grouped execution: prime 1st pair per anchor (included in wall_sec!), then fan out remaining F-1 pairs concurrently
            by_anc: dict[str, list[Any]] = {}
            for it in items:
                by_anc.setdefault(it["anchor_id"], []).append(it)

            t0 = time.perf_counter()
            results = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                for anc_id, anc_items in by_anc.items():
                    results.append(fn(roto_meta, anc_items[0]["inputs"]))
                    if len(anc_items) > 1:
                        results.extend(list(ex.map(lambda it: fn(roto_meta, it["inputs"]), anc_items[1:])))
            wall = time.perf_counter() - t0
            n = len(items)
            gpu_ms = wall * 2.0 * 1000.0 / n  # TP=2 -> x2 cards!
            usd_1k = (gpu_ms / 1000.0 / 3600.0) * 1.50 * 1000.0
            tot_in = sum(r["prompt_tokens"] for r in results)
            tot_c = sum(r["cached_tokens"] for r in results)
            lats = [r["elapsed_s"] * 1000.0 for r in results]
            c2_rows.append({
                "suite": "C2_join_prefix",
                "tier": tier_name,
                "target_len": target_len,
                "fanout": fanout,
                "n": n,
                "tp": 2,
                "avg_in_tok": float(tot_in / n),
                "avg_out_tok": float(np.mean([r["completion_tokens"] for r in results])),
                "cache_hit_rate": float(tot_c / max(tot_in, 1)),
                "wall_sec": wall,
                "gpu_ms_per_op": gpu_ms,
                "usd_per_1k_ops": usd_1k,
                "batch_mean_ms": float(np.mean(lats)),
                "batch_p95_ms": float(np.percentile(lats, 95)),
            })
            print(
                f"[C2 {tier_name} {cond_key}] n={n}, gpu_ms={gpu_ms:.2f}, hit={tot_c/max(tot_in,1)*100:.1f}%, "
                f"out={np.mean([r['completion_tokens'] for r in results]):.1f}",
                flush=True,
            )

        (out_dir / f"c1_{tier_name}.json").write_text(json.dumps({"summary": c1_rows, "preds": c1_preds}, indent=2), encoding="utf-8")
        (out_dir / f"c2_{tier_name}.json").write_text(json.dumps({"summary": c2_rows}, indent=2), encoding="utf-8")
