#!/usr/bin/env python3
"""Step 2 for E16: Selection-split (cal-only) D1..D4 protocol selection and throughput smoke benchmark for T-Decision-1.

Strictly reads ONLY `split == 'cal'` items from `sample_manifest/items/*.parquet`.
Never touches `test` split or `sealed_fresh_holdout`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from transformers import AutoTokenizer

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from scripts.launch_e16 import DEFAULT_LAUNCH_CONFIG, load_effective_config  # noqa: E402
from src.prompts import (  # noqa: E402
    DM_PROTOCOL_VARIANTS,
    build_sglang_generate_payload,
    build_tdecision_item,
    encode_new256_prompt,
    protocol_hash,
)

_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))

SELECTION_TASKS = [
    ("movie_positive", "movie"),
    ("fever_supports", "fever"),
    ("enron_entity", "enron"),
    ("rotowire_points20", "rotowire"),
    ("esci_exact", "esci"),
    ("biodex_reaction", "biodex"),
]

OBJECTIVES = {
    "U_bal": (1.0, 1.0, 1.0),
    "U_hp": (1.0, 5.0, 1.0),
    "U_hr": (1.0, 1.0, 5.0),
    "U_htp": (3.0, 1.0, 1.0),
}


def http_get_json(url: str, timeout: float = 10.0) -> Any:
    with _NO_PROXY.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 240.0, retries: int = 4) -> Any:
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _NO_PROXY.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"POST {url} failed after {retries} retries: {type(last_err).__name__}: {last_err}")


def wait_for_server(base_url: str, timeout_s: float = 300.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            info = http_get_json(f"{base_url}/model_info", timeout=5.0)
            if info:
                return info
        except Exception:
            pass
        time.sleep(3.0)
    raise TimeoutError(f"SGLang server at {base_url} not ready after {timeout_s}s")


def logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def grouped_oof_platt(probs: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> np.ndarray:
    uniq_g = np.unique(groups)
    k = min(n_splits, len(uniq_g))
    if k < 2 or len(np.unique(y)) < 2:
        return probs.copy()
    x = logit(probs).reshape(-1, 1)
    oof = np.zeros_like(probs, dtype=float)
    gkf = GroupKFold(n_splits=k)
    for tr, va in gkf.split(x, y, groups):
        if len(np.unique(y[tr])) < 2:
            oof[va] = probs[va]
            continue
        clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200)
        clf.fit(x[tr], y[tr])
        oof[va] = clf.predict_proba(x[va])[:, 1]
    return oof


def mean_utility(probs: np.ndarray, y: np.ndarray, r_tp: float, l_fp: float, l_fn: float) -> float:
    tau = l_fp / (r_tp + l_fp + l_fn)
    pred = (probs >= tau).astype(int)
    tp = np.sum((y == 1) & (pred == 1))
    fp = np.sum((y == 0) & (pred == 1))
    fn = np.sum((y == 1) & (pred == 0))
    return float((r_tp * tp - l_fp * fp - l_fn * fn) / max(1, len(y)))


def sample_cal_subset(manifest_dir: Path, n_per_task: int, seed: int) -> tuple[dict[str, dict[str, Any]], dict[str, pd.DataFrame]]:
    tasks_list = json.loads((manifest_dir / "tasks.json").read_text(encoding="utf-8"))
    tasks_map = {t["id"]: t for t in tasks_list}
    selected_dfs: dict[str, pd.DataFrame] = {}

    for tid, _ in SELECTION_TASKS:
        df = pd.read_parquet(manifest_dir / "items" / f"{tid}.parquet")
        # Strictly cal-only & labeled!
        cal = df[(df["split"] == "cal") & (df["label"].notna())].copy()
        if tid == "biodex_reaction":
            # Use nested_slice == "100" articles, stratified so positives are well-represented
            cal_100 = cal[cal["nested_slice"] == "100"]
            pos = cal_100[cal_100["label"] == 1]
            neg = cal_100[cal_100["label"] == 0]
            n_pos = min(len(pos), max(20, n_per_task // 5))
            n_neg = min(len(neg), n_per_task - n_pos)
            sub = pd.concat(
                [
                    pos.sample(n=n_pos, random_state=seed),
                    neg.sample(n=n_neg, random_state=seed),
                ],
                ignore_index=True,
            ).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        else:
            sub = cal.sample(n=min(len(cal), n_per_task), random_state=seed).reset_index(drop=True)
        assert (sub["split"] == "cal").all(), f"Leakage guard failed for {tid}"
        selected_dfs[tid] = sub

    return {tid: tasks_map[tid] for tid, _ in SELECTION_TASKS}, selected_dfs


def score_tier_protocol(
    base_url: str,
    tokenizer: Any,
    label_ids_2: list[int],
    variant: str,
    tasks_map: dict[str, dict[str, Any]],
    dfs: dict[str, pd.DataFrame],
    concurrency: int,
    tp: int,
) -> dict[str, Any]:
    # Pre-encode all items and verify New256 single-token invariant on the very first item
    jobs: list[tuple[str, int, list[int], list[int]]] = []
    verified = False
    for tid, df in dfs.items():
        tmeta = tasks_map[tid]
        for row_idx, r in enumerate(df.itertuples(index=False)):
            inp = json.loads(r.inputs_json)
            st, q, opts = build_tdecision_item(variant, tmeta, inp)
            _, input_ids, lbl_ids = encode_new256_prompt(
                tokenizer,
                st,
                q,
                opts,
                profile_token_ids=label_ids_2,
                verify_single_token=(not verified),
            )
            verified = True
            jobs.append((tid, row_idx, input_ids, lbl_ids))

    def _call(job: tuple[str, int, list[int], list[int]]) -> tuple[str, int, dict[str, Any]]:
        tid, row_idx, input_ids, lbl_ids = job
        payload = build_sglang_generate_payload(input_ids, lbl_ids)
        rows = http_post_json(f"{base_url}/generate", payload)
        row = rows[0] if isinstance(rows, list) else rows
        meta = row["meta_info"]
        [entries] = meta["output_token_ids_logprobs"]
        scores = {int(t): float(val) for val, t, *_ in entries}
        raw = [scores[t] for t in lbl_ids]
        invalid = any((not math.isfinite(p)) or p > 1e-6 for p in raw)
        peak = max(raw)
        w0, w1 = math.exp(raw[0] - peak), math.exp(raw[1] - peak)
        tot = w0 + w1
        prob_true = float(w1 / tot)
        return tid, row_idx, {
            "prob_true": prob_true,
            "label_mass": float(math.exp(peak) * tot),
            "invalid": bool(invalid),
            "prompt_tokens": int(meta["prompt_tokens"]),
            "cached_tokens": int(meta.get("cached_tokens", 0)),
        }

    t0 = time.perf_counter()
    results_by_task: dict[str, list[dict[str, Any] | None]] = {tid: [None] * len(df) for tid, df in dfs.items()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for tid, row_idx, res in ex.map(_call, jobs):
            results_by_task[tid][row_idx] = res
    wall_sec = time.perf_counter() - t0
    card_sec = wall_sec * tp

    per_task_metrics: dict[str, Any] = {}
    tot_tokens = 0
    tot_cached = 0
    tot_invalid = 0
    all_masses: list[float] = []

    for tid, df in dfs.items():
        res_list = results_by_task[tid]
        probs = np.array([r["prob_true"] for r in res_list], dtype=float)
        masses = [r["label_mass"] for r in res_list]
        invalids = sum(1 for r in res_list if r["invalid"])
        ptoks = sum(r["prompt_tokens"] for r in res_list)
        ctoks = sum(r["cached_tokens"] for r in res_list)
        tot_tokens += ptoks
        tot_cached += ctoks
        tot_invalid += invalids
        all_masses.extend(masses)

        y = df["label"].astype(int).to_numpy()
        groups = df["group_id"].astype(str).to_numpy()
        oof_p = grouped_oof_platt(probs, y, groups, n_splits=5)
        auc = float(roc_auc_score(y, probs)) if len(np.unique(y)) == 2 else float("nan")

        t_u_raw = {k: round(mean_utility(probs, y, *v), 5) for k, v in OBJECTIVES.items()}
        t_u_cal = {k: round(mean_utility(oof_p, y, *v), 5) for k, v in OBJECTIVES.items()}
        per_task_metrics[tid] = {
            "n": len(df),
            "pos": int(y.sum()),
            "invalid": invalids,
            "prompt_tokens": ptoks,
            "cached_tokens": ctoks,
            "min_label_mass": round(float(min(masses)), 6),
            "auc": round(auc, 5),
            "raw_utility": t_u_raw,
            "oof_platt_utility": t_u_cal,
        }

    # Equal-family mean across the 6 selection tasks (1 per family)
    mean_auc = float(np.mean([m["auc"] for m in per_task_metrics.values()]))
    mean_u_raw = {k: round(float(np.mean([m["raw_utility"][k] for m in per_task_metrics.values()])), 5) for k in OBJECTIVES}
    mean_u_cal = {k: round(float(np.mean([m["oof_platt_utility"][k] for m in per_task_metrics.values()])), 5) for k in OBJECTIVES}

    return {
        "protocol": variant,
        "protocol_hash": protocol_hash(variant)[:16],
        "n_items": len(jobs),
        "wall_sec": round(wall_sec, 2),
        "gpu_card_sec": round(card_sec, 2),
        "prompt_tokens": tot_tokens,
        "cached_tokens": tot_cached,
        "card_sec_per_1m_tokens": round(card_sec / (tot_tokens / 1e6), 2),
        "ms_per_item": round(card_sec / len(jobs) * 1000.0, 2),
        "invalid_count": tot_invalid,
        "min_label_mass": round(float(min(all_masses)), 6),
        "mean_label_mass": round(float(np.mean(all_masses)), 6),
        "mean_auc": round(mean_auc, 5),
        "mean_raw_utility": mean_u_raw,
        "mean_oof_platt_utility": mean_u_cal,
        "per_task": per_task_metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2: cal-only D1..D4 protocol selection for T-Decision-1.")
    ap.add_argument("--config", type=Path, default=DEFAULT_LAUNCH_CONFIG)
    ap.add_argument("--tier", required=True, choices=["tdec_0p8b", "tdec_27b"])
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--n-per-task", type=int, default=200)
    args = ap.parse_args()

    cfg = load_effective_config(args.config)
    mcfg = cfg["models"][args.tier]
    port = args.port or int(mcfg["port"])
    conc = args.concurrency or int(mcfg["concurrency"])
    tp = int(mcfg["tp"])
    base_url = f"http://127.0.0.1:{port}"

    print(f"[{args.tier}] Waiting for SGLang server at {base_url} ...", flush=True)
    info = wait_for_server(base_url, timeout_s=360.0)
    print(f"[{args.tier}] Server ready: {info.get('model_path')}", flush=True)

    model_dir = Path(mcfg["model_dir"])
    prof = json.loads((model_dir / "new256-profile.json").read_text(encoding="utf-8"))
    assert prof["contract_id"] == "oss-new256-ascii-v1" and prof["status"] == "verified"
    label_ids_2 = [int(x) for x in prof["token_ids"][:2]]
    tok = AutoTokenizer.from_pretrained(str(model_dir))

    run_dir = REPO_ROOT / cfg["paths"]["run_dir"]
    manifest_dir = run_dir / "sample_manifest"
    tasks_map, dfs = sample_cal_subset(manifest_dir, n_per_task=args.n_per_task, seed=int(cfg["seed"]))

    candidates = list(mcfg.get("protocol_candidates") or DM_PROTOCOL_VARIANTS)
    results: list[dict[str, Any]] = []
    for variant in candidates:
        print(f"[{args.tier}] Running {variant} ({sum(len(d) for d in dfs.values())} cal items, conc={conc}) ...", flush=True)
        res = score_tier_protocol(base_url, tok, label_ids_2, variant, tasks_map, dfs, concurrency=conc, tp=tp)
        print(
            f"[{args.tier}] {variant}: AUC={res['mean_auc']:.4f} | U_bal(Platt)={res['mean_oof_platt_utility']['U_bal']:+.4f} "
            f"| U_bal(raw)={res['mean_raw_utility']['U_bal']:+.4f} | invalid={res['invalid_count']} "
            f"| cached={res['cached_tokens']} | {res['card_sec_per_1m_tokens']:.1f} card-s/1M tok ({res['wall_sec']:.1f}s)",
            flush=True,
        )
        results.append(res)

    # Pick winner by highest OOF-Platt U_bal, tie-break by lower card_sec_per_1m_tokens, then AUC
    ranked = sorted(
        results,
        key=lambda r: (-r["mean_oof_platt_utility"]["U_bal"], -r["mean_auc"], r["card_sec_per_1m_tokens"]),
    )
    winner = ranked[0]

    out_dir = run_dir / "step2_protocol_selection"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.tier}_protocol_selection.json"
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tier": args.tier,
        "model_id": mcfg["model_id"],
        "model_dir": str(model_dir),
        "tp": tp,
        "concurrency": conc,
        "n_per_task_cal": args.n_per_task,
        "recommended_protocol": winner["protocol"],
        "recommended_card_sec_per_1m_tokens": winner["card_sec_per_1m_tokens"],
        "ranked_results": ranked,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.tier}] DONE -> Winner: {winner['protocol']} (saved to {out_path})", flush=True)


if __name__ == "__main__":
    main()
