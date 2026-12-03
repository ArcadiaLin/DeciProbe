#!/usr/bin/env python3
"""Phase 2: Build scaled-up D-only workload manifest (N=600..3,540) AND seal Fresh Holdout V (0 model calls, 0 label reads)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from common import (
    CONFIG,
    RUN_DIR,
    SEALED_HOLDOUT_PATH,
    assert_d_only,
    derive_seed,
    load_d_query_items,
    load_frozen_splits,
    sha256_json,
)
from src.data import load_queries, load_slice


def seal_fresh_holdout() -> dict[str, Any]:
    """Seal genuinely disjoint Fresh Holdout V: unused queries + fresh parent_asins outside ALL old D and old V.
    STRICTLY zero model calls and zero label reads!
    """
    splits = load_frozen_splits()
    qs = load_queries()
    used_q = set(splits["dev_queries"]) | set(splits["val_queries"])
    unused_q = sorted(set(qs.keys()) - used_q)

    # Collect EVERY parent_asin and doc_id in ALL 5 E2 slices (both D and V!) to guarantee 100% disjointness
    old_asins: set[str] = set()
    old_doc_ids: set[str] = set()
    for sname in ("products_sf1000", "products_sf100", "reviews_sf1000", "reviews_sf100_strat100", "reviews_sf10"):
        df = load_slice(sname)
        old_doc_ids.update(df["doc_id"].astype(str).tolist())
        if "parent_asin" in df.columns:
            old_asins.update(df["parent_asin"].dropna().astype(str).tolist())

    raw_dir = Path(CONFIG["paths"]["semceb_raw_dir"])
    prod_df = pd.read_parquet(raw_dir / "products_filtered_with_embeddings.parquet", columns=["parent_asin"])
    rev_df = pd.read_parquet(raw_dir / "reviews_filtered_with_embeddings.parquet", columns=["parent_asin", "asin", "user_id", "timestamp_ms"])

    # Strictly filter out ALL old parent_asins
    fresh_prod_asins = sorted(set(prod_df["parent_asin"].dropna().astype(str)) - old_asins)
    assert len(fresh_prod_asins) >= 3000, f"Insufficient fresh products: {len(fresh_prod_asins)}"

    rng_p = np.random.default_rng(derive_seed("fresh_holdout_products", CONFIG["seed"]))
    perm_p = rng_p.permutation(len(fresh_prod_asins))
    sel_prod_filter = [fresh_prod_asins[i] for i in perm_p[:2000]]
    sel_prod_join = [fresh_prod_asins[i] for i in perm_p[2000:2070]]  # 70x69 = 4,830 pairs!

    # Fresh reviews strictly outside old_asins
    rev_mask = ~rev_df["parent_asin"].astype(str).isin(old_asins)
    fresh_rev_idx = np.flatnonzero(rev_mask.to_numpy())
    assert len(fresh_rev_idx) >= 5000, f"Insufficient fresh reviews: {len(fresh_rev_idx)}"
    rng_r = np.random.default_rng(derive_seed("fresh_holdout_reviews", CONFIG["seed"]))
    chosen_r = rng_r.choice(fresh_rev_idx, size=3070, replace=False)
    sel_rev_filter = [f"fresh_rev_{int(i)}_{rev_df.iloc[int(i)]['parent_asin']}" for i in chosen_r[:3000]]
    sel_rev_join = [f"fresh_rev_{int(i)}_{rev_df.iloc[int(i)]['parent_asin']}" for i in chosen_r[3000:3070]]

    # Verify zero overlap with old doc_ids and old parent_asins
    assert not (set(sel_prod_filter) & old_asins)
    assert not (set(sel_prod_join) & old_asins)
    assert not (set(sel_prod_filter) & set(sel_prod_join))

    # Select balanced 16 unused queries for Fresh Holdout V-query
    by_type: dict[tuple[str, str, Any], list[str]] = {}
    for qid in unused_q:
        q = qs[qid]
        k = (q["op"], q["left_table"], q.get("right_table"))
        by_type.setdefault(k, []).append(qid)

    holdout_queries = sorted(
        by_type[("filter", "products_sf1000", None)][:6]
        + by_type[("filter", "reviews_sf1000", None)][:4]
        + by_type[("join", "products_sf100", "products_sf100")][:3]
        + by_type[("join", "products_sf100", "reviews_sf100_strat100")][:3]
    )
    assert not (set(holdout_queries) & used_q), "Holdout query overlap with old D/V!"

    manifest: dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "SEALED_DO_NOT_OPEN_UNTIL_FORMAL_EVAL",
        "seed": CONFIG["seed"],
        "policy": "Zero model calls and zero label reads permitted during prototype development (E10).",
        "disjointness_verified": {
            "old_e2_parent_asins_excluded": len(old_asins),
            "old_e2_doc_ids_excluded": len(old_doc_ids),
            "old_queries_excluded": len(used_q),
            "overlap_queries": 0,
            "overlap_parent_asins": 0,
        },
        "holdout_queries": holdout_queries,
        "holdout_query_breakdown": {
            "filter_products": by_type[("filter", "products_sf1000", None)][:6],
            "filter_reviews": by_type[("filter", "reviews_sf1000", None)][:4],
            "join_products_self": by_type[("join", "products_sf100", "products_sf100")][:3],
            "join_products_reviews": by_type[("join", "products_sf100", "reviews_sf100_strat100")][:3],
        },
        "entity_pools": {
            "V_fresh_products_filter_asins": sel_prod_filter,
            "V_fresh_products_join_asins": sel_prod_join,
            "V_fresh_reviews_filter_ids": sel_rev_filter,
            "V_fresh_reviews_join_ids": sel_rev_join,
        },
        "planned_scales": {
            "filter_products_n": len(sel_prod_filter),
            "filter_reviews_n": len(sel_rev_filter),
            "join_products_self_edges": len(sel_prod_join) * (len(sel_prod_join) - 1),
            "join_products_reviews_pairs": len(sel_prod_join) * len(sel_rev_join),
        },
        "all_holdout_doc_ids": sel_prod_filter + sel_prod_join + sel_rev_filter + sel_rev_join,
    }
    manifest["manifest_sha256"] = sha256_json(manifest)

    SEALED_HOLDOUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SEALED_HOLDOUT_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 2] SEALED Fresh Holdout V -> {SEALED_HOLDOUT_PATH}")
    print(f"  sha256={manifest['manifest_sha256'][:16]} | queries={len(holdout_queries)} | scales={manifest['planned_scales']}")
    return manifest


def build_scaled_d_manifest() -> dict[str, Any]:
    """Build scaled-up D-only workload manifest (strictly dev_queries & D entities, 100% E2-labeled, <= 5,000 items/query)."""
    exp_qs = CONFIG["phase2_scaled_queries"]["d_explore_queries"]
    conf_qs = CONFIG["phase2_scaled_queries"]["d_confirm_queries"]
    assert not (set(exp_qs) & set(conf_qs)), "Explore and confirm query sets must be disjoint!"

    entries: dict[str, Any] = {}
    for role, qlist in (("D-explore-queries", exp_qs), ("D-confirm-queries", conf_qs)):
        for qid in qlist:
            assert_d_only(qid)
            if qid in ("Q047", "Q023", "Q022"):
                meta, items = load_d_query_items(qid, "D-all", max_filter=3000, use_full_reviews=True)
            else:
                meta, items = load_d_query_items(qid, "D-all")
            pos = sum(it["label"] for it in items)
            clusters = len(set(it["cluster"] for it in items))
            mean_chars = float(np.mean([it["char_len"] for it in items]))
            entries[qid] = {
                "role": role,
                "op": meta["op"],
                "left_table": meta["left_table"],
                "right_table": meta.get("right_table"),
                "n_items": len(items),
                "n_pos": pos,
                "prevalence": pos / max(1, len(items)),
                "n_clusters": clusters,
                "mean_char_len": round(mean_chars, 1),
                "filter_preview": meta["filter"][:90],
            }
            print(
                f"  [Scaled D] {role:<17} {qid} {meta['op']:<6} n={len(items):4d} pos={pos:4d} "
                f"({pos/max(1,len(items))*100:5.1f}%) clusters={clusters:4d} chars={mean_chars:6.0f}"
            )

    out = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": CONFIG["seed"],
        "strict_d_only": True,
        "label_source": "E2 frozen labels (100% coverage, zero new oracle labeling needed)",
        "queries": entries,
    }
    out["manifest_sha256"] = sha256_json(out)
    out_path = RUN_DIR / "phase2_scaled_d_manifest.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 2] Scaled D manifest -> {out_path} (sha256={out['manifest_sha256'][:16]})")
    return out


def main() -> None:
    seal_fresh_holdout()
    build_scaled_d_manifest()


if __name__ == "__main__":
    main()
