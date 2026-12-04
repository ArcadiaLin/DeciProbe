#!/usr/bin/env python3
"""Collect scaled-D (12 queries, 32,100 items) B0 scores AND Phase C operator verification outputs
for T-Decision-1-{2B, 4B, 9B} using live SGLang v0.5.22 servers.

Operators verified on T-Decision-1:
  - B0 (frozen variant per model) across all 12 scaled D-all queries (32,100 items)
  - OP-03a: Binary Group Existence Filter (k=8, noul) on Q023 & Q047 (N=3,000)
  - OP-03b: Native Multi-State Count-Witness (CW-8 choice: zero / only_0..only_7 / multi) on Q023 & Q047 (N=3,000)
  - OP-06:  Cross-table single-side short review view (Q071, Q072: 55 unique reviews) + negative control single-table Q044 (600 items)
  - OP-08:  Native 5-level `score` rubric on Q064 (60 entities, 1D comparison) + negative control Q063 (60 entities, non-1D)
  - OP-01 J4_strict (4-way choice: none/a_only/b_only/both) on Q063, Q064, Q068 (30-entity D-confirm pairs)
  - OP-02a J3_antisym (3-way choice: none/left_gt_right/right_gt_left) on Q064, Q070 (30-entity D-confirm unordered pairs)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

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

from common import CONFIG as E10_CONFIG, load_d_query_items
from ledger import RUN_DIR, record_event, utc_now
from phase3_retest_operators import OP08_RUBRIC
from phase_a1_parity import SGLangTDecisionClient
from prompts_b0 import build_tacit_item

SCALED_DIR = RUN_DIR / "scaled_tdecision"


def load_all_scaled_queries() -> dict[str, dict[str, Any]]:
    all_qids = (
        E10_CONFIG["phase2_scaled_queries"]["d_explore_queries"]
        + E10_CONFIG["phase2_scaled_queries"]["d_confirm_queries"]
    )
    ds: dict[str, dict[str, Any]] = {}
    for qid in all_qids:
        if qid in ("Q047", "Q023", "Q022"):
            meta, items = load_d_query_items(qid, "D-all", max_filter=3000, use_full_reviews=True)
        else:
            meta, items = load_d_query_items(qid, "D-all")
        ds[qid] = {"meta": meta, "items": items}
    return ds


def run_for_model(
    model_tag: str,
    model_dir: Path,
    url: str,
    frozen_variant: str,
    concurrency: int = 32,
    run_ops: bool = True,
) -> None:
    SCALED_DIR.mkdir(parents=True, exist_ok=True)
    client = SGLangTDecisionClient(url, model_dir)
    ds = load_all_scaled_queries()
    noul_opts = {"false": "False", "true": "True"}

    # 1. Collect B0 across all 12 scaled queries (with per-query resume support!)
    b0_path = SCALED_DIR / f"{model_tag}_b0_scaled12.json"
    if b0_path.exists():
        b0_out = json.loads(b0_path.read_text(encoding="utf-8"))
    else:
        b0_out = {"created_utc": utc_now(), "model_tag": model_tag, "variant": frozen_variant, "queries": {}}

    t_b0_start = time.perf_counter()
    new_items = 0
    for qid, pack in ds.items():
        if qid in b0_out["queries"] and len(b0_out["queries"][qid]) == len(pack["items"]):
            continue
        tq = time.perf_counter()
        jobs = []
        for it in pack["items"]:
            ti = build_tacit_item(frozen_variant, it)
            jobs.append((ti["state"], ti["question"], noul_opts))
        res = client.score_batch(jobs, concurrency=concurrency, sglang_batch=1)
        b0_out["queries"][qid] = [
            {
                "prob": float(r["prob_true"]),
                "mass": float(r["mass"]),
                "prompt_tokens": int(r["prompt_tokens"]),
            }
            for r in res
        ]
        new_items += len(jobs)
        dt = time.perf_counter() - tq
        print(
            f"[Scaled B0 {model_tag}] {qid} n={len(jobs):4d} dt={dt:5.1f}s ({dt/len(jobs)*1000:.2f} ms/op)",
            flush=True,
        )
        # Incremental checkpoint
        b0_path.write_text(json.dumps(b0_out), encoding="utf-8")

    b0_wall = time.perf_counter() - t_b0_start
    if new_items > 0:
        record_event(
            "phase_c_d",
            f"scaled_b0_{model_tag}",
            num_gpus=1,
            wall_sec=b0_wall,
            meta={"n_items": new_items, "variant": frozen_variant},
        )

    if not run_ops:
        return

    # 2. Phase C Operator Verifications on this model
    ops_path = SCALED_DIR / f"{model_tag}_ops.json"
    ops_out: dict[str, Any] = {"created_utc": utc_now(), "model_tag": model_tag, "variant": frozen_variant}
    t_ops = time.perf_counter()

    # --- OP-03a (Binary Group Existence k=8) & OP-03b (Native Multi-State CW-8 choice) on Q023 & Q047 ---
    op03_res: dict[str, Any] = {}
    for qid in ("Q023", "Q047"):
        items = ds[qid]["items"]
        cond = items[0]["cond"]
        k = 8
        groups = [items[i : i + k] for i in range(0, len(items), k)]

        # OP-03a: Binary group existence (noul)
        bin_jobs = []
        # OP-03b: Native CW-k multi-state choice (zero / only_0..only_{m-1} / multi)
        cw_jobs = []
        for g in groups:
            state_lines = "\n".join(f"[Item {j}] {it['rec_text']}" for j, it in enumerate(g))
            state_obj = f"[P] Condition: {cond}\n[Group of {len(g)} items]\n{state_lines}"
            bin_q = (
                "[R] Group existence check.\n"
                "[E] Use only supplied fields. Require explicit support for all constraints.\n"
                "[U] Missing evidence means FALSE.\n"
                "Does AT LEAST ONE item in the group satisfy the condition?"
            )
            bin_jobs.append((state_obj, bin_q, noul_opts))

            cw_opts = {"opt_00_none": "None of the items in the group satisfy the condition."}
            for j in range(len(g)):
                cw_opts[f"opt_{j+1:02d}_only_{j}"] = f"EXACTLY ONE item satisfies the condition, and it is Item {j}."
            cw_opts[f"opt_{len(g)+1:02d}_multi"] = "TWO OR MORE items in the group satisfy the condition."
            cw_q = (
                "[R] Count-witness group classification.\n"
                "[E] Use only supplied fields. Require explicit support for all constraints.\n"
                "[U] Missing evidence means the item does not satisfy.\n"
                "Classify whether zero, exactly one specific item, or multiple items satisfy the condition."
            )
            cw_jobs.append((state_obj, cw_q, cw_opts))

        t0 = time.perf_counter()
        bin_r = client.score_batch(bin_jobs, concurrency=concurrency, sglang_batch=1)
        bin_wall = time.perf_counter() - t0

        t1 = time.perf_counter()
        cw_r = client.score_batch(cw_jobs, concurrency=concurrency, sglang_batch=1)
        cw_wall = time.perf_counter() - t1

        op03_res[qid] = {
            "group_size": k,
            "n_items": len(items),
            "n_groups": len(groups),
            "binary_wall_s": bin_wall,
            "binary_groups": [
                {"prob_any": float(r["prob_true"]), "prompt_tokens": int(r["prompt_tokens"])} for r in bin_r
            ],
            "cw_wall_s": cw_wall,
            "cw_groups": [
                {"dist": r["dist"], "prompt_tokens": int(r["prompt_tokens"])} for r in cw_r
            ],
        }
        print(
            f"[Ops {model_tag}] OP-03 {qid}: n_groups={len(groups)} bin={bin_wall:.1f}s cw={cw_wall:.1f}s",
            flush=True,
        )
    ops_out["op03"] = op03_res

    # --- OP-06: Cross-table single-side short review view (Q071, Q072) + negative control single-table Q044 ---
    op06_res: dict[str, Any] = {}
    for qid in ("Q071", "Q072"):
        items = ds[qid]["items"]
        cond = items[0]["cond"]
        # Unique right (review) records
        rev_map: dict[str, str] = {}
        for it in items:
            rev_map[it["right_id"]] = it["r_text"]
        rids = sorted(rev_map.keys())
        short_q = (
            "[R] Necessary-condition single-review screen for a cross-table join.\n"
            "[E] Use only the supplied review text.\n"
            "[U] Missing evidence means FALSE.\n"
            f"Could this review possibly satisfy the review-side requirement of: {cond}?"
        )
        jobs = [(rev_map[rid], short_q, noul_opts) for rid in rids]
        t0 = time.perf_counter()
        res = client.score_batch(jobs, concurrency=concurrency, sglang_batch=1)
        wall = time.perf_counter() - t0
        op06_res[qid] = {
            "type": "cross_table_review_side",
            "n_unique_reviews": len(rids),
            "n_pairs": len(items),
            "wall_s": wall,
            "reviews": {
                rid: {"prob": float(r["prob_true"]), "prompt_tokens": int(r["prompt_tokens"])}
                for rid, r in zip(rids, res)
            },
        }
        print(f"[Ops {model_tag}] OP-06 {qid}: unique_reviews={len(rids)} wall={wall:.2f}s", flush=True)

    # Negative control: single-table Q044 short title/header view (first 220 chars)
    q44_items = ds["Q044"]["items"]
    q44_jobs = []
    for it in q44_items:
        short_txt = it["rec_text"][:220]
        ti = build_tacit_item(frozen_variant, {**it, "rec_text": short_txt})
        q44_jobs.append((ti["state"], ti["question"], noul_opts))
    t0 = time.perf_counter()
    q44_res = client.score_batch(q44_jobs, concurrency=concurrency, sglang_batch=1)
    q44_wall = time.perf_counter() - t0
    op06_res["Q044"] = {
        "type": "single_table_short_prefix_neg_control",
        "n_items": len(q44_items),
        "wall_s": q44_wall,
        "items": [{"prob": float(r["prob_true"]), "prompt_tokens": int(r["prompt_tokens"])} for r in q44_res],
    }
    print(f"[Ops {model_tag}] OP-06 Q044 (neg ctrl): n={len(q44_items)} wall={q44_wall:.2f}s", flush=True)
    ops_out["op06"] = op06_res

    # --- OP-08: Native 5-level `score` rubric on Q064 (1D) & Q063 (negative control non-1D) ---
    op08_res: dict[str, Any] = {}
    score_opts = {str(i): desc for i, desc in enumerate(OP08_RUBRIC)}
    for qid in ("Q064", "Q063"):
        items = ds[qid]["items"]
        ents: dict[str, str] = {}
        for it in items:
            ents[it["left_id"]] = it["l_text"]
            ents[it["right_id"]] = it["r_text"]
        eids = sorted(ents.keys())
        q_task = (
            "Rate how detailed and specific this product description is (0 = least detailed, 4 = most detailed)."
            if qid == "Q064"
            else "Rate how rich and focused this product description is on specific craft materials (0 = lowest, 4 = highest)."
        )
        jobs = [
            (
                ents[eid],
                f"[R] Rate a single product record on a 5-level rubric.\n[E] Use only supplied fields.\n[P] {q_task}",
                score_opts,
            )
            for eid in eids
        ]
        t0 = time.perf_counter()
        res = client.score_batch(jobs, concurrency=concurrency, sglang_batch=1)
        wall = time.perf_counter() - t0
        op08_res[qid] = {
            "n_entities": len(eids),
            "n_pairs": len(items),
            "wall_s": wall,
            "entities": {
                eid: {
                    "probs": [float(x) for x in r["probs"]],
                    "exp_score": float(sum(i * p for i, p in enumerate(r["probs"]))),
                    "prompt_tokens": int(r["prompt_tokens"]),
                }
                for eid, r in zip(eids, res)
            },
        }
        print(f"[Ops {model_tag}] OP-08 {qid}: entities={len(eids)} wall={wall:.2f}s", flush=True)
    ops_out["op08"] = op08_res

    # --- OP-01 J4_strict (4-way choice) on Q063, Q064, Q068 (anchor-paired groups of 2 right candidates) ---
    # Use the exact second half of entities (30 entities -> 870 directed pairs = 435 J4_strict calls per query)
    j4_res: dict[str, Any] = {}
    j4_opts = {
        "opt_00_none": "Neither Right_1 nor Right_2 satisfies the condition with Left.",
        "opt_01_r1_only": "ONLY Right_1 satisfies the condition with Left (Right_2 does not).",
        "opt_02_r2_only": "ONLY Right_2 satisfies the condition with Left (Right_1 does not).",
        "opt_03_both": "BOTH Right_1 and Right_2 satisfy the condition with Left.",
    }
    for qid in ("Q063", "Q064", "Q068"):
        items = ds[qid]["items"]
        cond = items[0]["cond"]
        # Group by left_id, take consecutive pairs of right candidates (deterministic order)
        by_left: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for idx, it in enumerate(items):
            by_left.setdefault(it["left_id"], []).append((idx, it))
        # Restrict to the last 30 left entities (confirm slice, ~870 pairs -> ~435 J4 calls)
        lids = sorted(by_left.keys())[-30:]
        jobs = []
        pair_meta = []
        for lid in lids:
            lst = [x for x in by_left[lid] if x[1]["right_id"] in set(lids)]
            for j in range(0, len(lst) - 1, 2):
                (i1, it1), (i2, it2) = lst[j], lst[j + 1]
                st = (
                    f"[P] P(Left, Right): {cond}\n"
                    f"[Left]\n{it1['l_text']}\n"
                    f"[Right_1]\n{it1['r_text']}\n"
                    f"[Right_2]\n{it2['r_text']}"
                )
                q = (
                    "[R] Jointly evaluate P(Left, Right_1) and P(Left, Right_2).\n"
                    "[E] Use only supplied fields. Require explicit support for every constraint.\n"
                    "[U] Missing evidence means FALSE."
                )
                jobs.append((st, q, j4_opts))
                pair_meta.append((i1, i2))
        t0 = time.perf_counter()
        res = client.score_batch(jobs, concurrency=concurrency, sglang_batch=1)
        wall = time.perf_counter() - t0
        j4_res[qid] = {
            "n_calls": len(jobs),
            "n_pairs_covered": 2 * len(jobs),
            "wall_s": wall,
            "calls": [
                {
                    "idx1": i1,
                    "idx2": i2,
                    "p1": float(r["dist"]["opt_01_r1_only"] + r["dist"]["opt_03_both"]),
                    "p2": float(r["dist"]["opt_02_r2_only"] + r["dist"]["opt_03_both"]),
                    "dist": r["dist"],
                    "prompt_tokens": int(r["prompt_tokens"]),
                }
                for (i1, i2), r in zip(pair_meta, res)
            ],
        }
        print(f"[Ops {model_tag}] OP-01 J4 {qid}: calls={len(jobs)} wall={wall:.2f}s", flush=True)
    ops_out["op01_j4"] = j4_res

    # --- OP-02a J3_antisym (3-way choice) on Q064 & Q070 (30-entity confirm unordered pairs: 435 calls each) ---
    j3_res: dict[str, Any] = {}
    j3_opts = {
        "opt_00_neither": "Neither P(A, B) nor P(B, A) is established (equal or incomparable).",
        "opt_01_ab": "P(A, B) is established (A strictly satisfies the directional relation over B).",
        "opt_02_ba": "P(B, A) is established (B strictly satisfies the directional relation over A).",
    }
    for qid in ("Q064", "Q070"):
        items = ds[qid]["items"]
        cond = items[0]["cond"]
        lookup = {(it["left_id"], it["right_id"]): (idx, it) for idx, it in enumerate(items)}
        eids = sorted({it["left_id"] for it in items})[-30:]
        jobs = []
        pair_meta = []
        for a_i in range(len(eids)):
            for b_i in range(a_i + 1, len(eids)):
                ea, eb = eids[a_i], eids[b_i]
                if (ea, eb) not in lookup or (eb, ea) not in lookup:
                    continue
                i_ab, it_ab = lookup[(ea, eb)]
                i_ba, _ = lookup[(eb, ea)]
                st = (
                    f"[P] Directional relation P(X, Y): {cond}\n"
                    f"[Record A]\n{it_ab['l_text']}\n"
                    f"[Record B]\n{it_ab['r_text']}"
                )
                q = (
                    "[R] Evaluate both directions P(A, B) and P(B, A) for an antisymmetric relation.\n"
                    "[E] Use only supplied fields.\n[U] Missing evidence means neither."
                )
                jobs.append((st, q, j3_opts))
                pair_meta.append((i_ab, i_ba))
        t0 = time.perf_counter()
        res = client.score_batch(jobs, concurrency=concurrency, sglang_batch=1)
        wall = time.perf_counter() - t0
        j3_res[qid] = {
            "n_calls": len(jobs),
            "n_directed_pairs": 2 * len(jobs),
            "wall_s": wall,
            "calls": [
                {
                    "idx_ab": i_ab,
                    "idx_ba": i_ba,
                    "p_ab": float(r["dist"]["opt_01_ab"]),
                    "p_ba": float(r["dist"]["opt_02_ba"]),
                    "dist": r["dist"],
                    "prompt_tokens": int(r["prompt_tokens"]),
                }
                for (i_ab, i_ba), r in zip(pair_meta, res)
            ],
        }
        print(f"[Ops {model_tag}] OP-02a J3 {qid}: calls={len(jobs)} wall={wall:.2f}s", flush=True)
    ops_out["op02a_j3"] = j3_res

    ops_wall = time.perf_counter() - t_ops
    record_event("phase_c", f"ops_{model_tag}", num_gpus=1, wall_sec=ops_wall)
    ops_path.write_text(json.dumps(ops_out), encoding="utf-8")
    print(f"[Ops {model_tag}] ALL DONE in {ops_wall:.1f}s -> {ops_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--skip-ops", action="store_true")
    args = ap.parse_args()
    run_for_model(
        args.model_tag,
        Path(args.model_dir),
        args.url,
        args.variant,
        concurrency=args.concurrency,
        run_ops=not args.skip_ops,
    )


if __name__ == "__main__":
    main()
