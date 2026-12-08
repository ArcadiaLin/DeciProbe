"""Secondary cross-benchmark validation on existing E12 SemCEB scaled-D (12 queries, 32,100 items, D-only).

Strictly read-only reuse of `runs/e12-cost-v3-closure/scaled_tdecision/t_decision_1_{2b,4b,9b}_b0_scaled12.json`.
Never touches sealed holdout V. Kept strictly separate from E14 natural-gold primary results.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .binning_analysis import benjamini_hochberg, cohens_h, group_bootstrap_delta_ci, mcnemar_exact_pvalue
from .features import CONTRAST_RE, NEGATION_RE

REPO_ROOT = Path(__file__).resolve().parents[3]
E10_DIR = REPO_ROOT / "experiments" / "e10-prototype-v2"
SCALED_DIR = REPO_ROOT / "runs" / "e12-cost-v3-closure" / "scaled_tdecision"


def run_semceb_cross_validation(out_dir: Path, n_boot: int = 500, seed: int = 42) -> dict[str, Any]:
    saved_src = sys.modules.pop("src", None)
    e07_dir = REPO_ROOT / "experiments" / "e07-operator-zoo"
    for p in (str(e07_dir), str(E10_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    if "httpx" not in sys.modules:
        sys.modules["httpx"] = types.ModuleType("httpx")

    try:
        from common import CONFIG as E10_CONFIG, load_d_query_items  # type: ignore
    finally:
        if saved_src is not None:
            sys.modules["src"] = saved_src

    s2 = json.loads((SCALED_DIR / "t_decision_1_2b_b0_scaled12.json").read_text(encoding="utf-8"))["queries"]
    s4 = json.loads((SCALED_DIR / "t_decision_1_4b_b0_scaled12.json").read_text(encoding="utf-8"))["queries"]
    s9 = json.loads((SCALED_DIR / "t_decision_1_9b_b0_scaled12.json").read_text(encoding="utf-8"))["queries"]

    all_qids = (
        E10_CONFIG["phase2_scaled_queries"]["d_explore_queries"]
        + E10_CONFIG["phase2_scaled_queries"]["d_confirm_queries"]
    )

    rows: list[dict[str, Any]] = []
    for qid in all_qids:
        if qid in ("Q047", "Q023", "Q022"):
            meta, items = load_d_query_items(qid, "D-all", max_filter=3000, use_full_reviews=True)
        else:
            meta, items = load_d_query_items(qid, "D-all")
        r2, r4, r9 = s2[qid], s4[qid], s9[qid]
        assert len(items) == len(r2) == len(r4) == len(r9), f"Length mismatch on {qid}"
        op = "join" if items[0]["is_join"] else "filter"
        for it, x2, x4, x9 in zip(items, r2, r4, r9):
            txt = it["rec_text"]
            y = int(it["label"])
            p2, p4, p9 = float(x2["prob"]), float(x4["prob"]), float(x9["prob"])
            rows.append({
                "query_id": qid,
                "op": op,
                "group_id": f"{qid}::{it['cluster']}",
                "label": y,
                "input_tokens": int(x9["prompt_tokens"]),
                "char_len": int(it["char_len"]),
                "neg_contrast_cnt": len(NEGATION_RE.findall(txt)) + len(CONTRAST_RE.findall(txt)),
                "err_2b": int((p2 >= 0.5) != y),
                "err_4b": int((p4 >= 0.5) != y),
                "err_9b": int((p9 >= 0.5) != y),
                "prob_2b": p2,
                "prob_4b": p4,
                "prob_9b": p9,
            })

    df = pd.DataFrame(rows)
    out_rows: list[dict[str, Any]] = []

    def _summarize(scope: str, feat: str, bname: str, sub: pd.DataFrame) -> None:
        e2 = sub["err_2b"].to_numpy(int)
        e4 = sub["err_4b"].to_numpy(int)
        e9 = sub["err_9b"].to_numpy(int)
        grps = sub["group_id"].to_numpy()
        d24, lo24, hi24 = group_bootstrap_delta_ci((e2 - e4).astype(float), grps, n_boot=n_boot, seed=seed)
        d49, lo49, hi49 = group_bootstrap_delta_ci((e4 - e9).astype(float), grps, n_boot=n_boot, seed=seed + 1)
        d29, lo29, hi29 = group_bootstrap_delta_ci((e2 - e9).astype(float), grps, n_boot=n_boot, seed=seed + 2)
        p29 = mcnemar_exact_pvalue(e2, e9)
        out_rows.append({
            "scope": scope,
            "feature": feat,
            "bin": bname,
            "n": int(len(sub)),
            "selectivity": float(sub["label"].mean()),
            "low_sample_flag": bool(len(sub) < 100),
            "err_2b": float(e2.mean()),
            "err_4b": float(e4.mean()),
            "err_9b": float(e9.mean()),
            "gain_2b_to_4b": d24,
            "gain_4b_to_9b": d49,
            "gain_2b_to_9b": d29,
            "ci_2b_to_9b_lo": lo29,
            "ci_2b_to_9b_hi": hi29,
            "err_red_2b_to_9b": float((e2.mean() - e9.mean()) / max(e2.mean(), 1e-9)),
            "cohens_h_2b_9b": cohens_h(float(e2.mean()), float(e9.mean())),
            "p_2b_to_9b": p29,
        })

    # Overall & by op
    _summarize("SEMCEB_ALL", "overall", "all", df)
    for op_name in ("filter", "join"):
        sub_op = df[df["op"] == op_name].copy()
        _summarize("SEMCEB_ALL", "op", op_name, sub_op)
        cats = pd.qcut(sub_op["input_tokens"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        for b in ["Q1", "Q2", "Q3", "Q4"]:
            bsub = sub_op[cats == b]
            if not bsub.empty:
                _summarize(f"SEMCEB_{op_name.upper()}", "input_tokens", b, bsub)

    # Global length quartiles across all 32,100 items & complexity bins
    cats_all = pd.qcut(df["input_tokens"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    for b in ["Q1", "Q2", "Q3", "Q4"]:
        _summarize("SEMCEB_ALL", "input_tokens", b, df[cats_all == b])

    for b, lo, hi in [("0", 0, 0), ("1-2", 1, 2), ("3-5", 3, 5), ("6+", 6, 1e9)]:
        bsub = df[(df["neg_contrast_cnt"] >= lo) & (df["neg_contrast_cnt"] <= hi)]
        if not bsub.empty:
            _summarize("SEMCEB_ALL", "neg_contrast_cnt", b, bsub)

    res_df = pd.DataFrame(out_rows)
    res_df["fdr_q_2b_to_9b"] = benjamini_hochberg(res_df["p_2b_to_9b"].tolist())
    res_df.to_csv(out_dir / "semceb_cross_validation.csv", index=False)
    return {"n_semceb_items": int(len(df)), "n_queries": len(all_qids), "n_rows": int(len(res_df))}
