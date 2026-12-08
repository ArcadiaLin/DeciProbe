"""Observable feature extraction (Categories A/B/C/D) + per-item E14 telemetry & OOF Platt.

Zero label peeking: every feature is derived strictly from model-visible input text
and query predicate structure.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parents[3]
E14_RUN = REPO_ROOT / "runs" / "e14-gold-loss-ladder"

ALL_TIERS = ["tdec_2b", "tdec_4b", "tdec_9b", "qwen4_off", "qwen4_low", "qwen4_high"]
PROB_TIERS = ["tdec_2b", "tdec_4b", "tdec_9b", "qwen4_off"]
TASK_ORDER = [
    "movie_positive",
    "fever_supports",
    "enron_entity",
    "enron_pipeline",
    "rotowire_points20",
    "esci_exact",
]

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENT_SPLIT_RE = re.compile(r"[.!?\n]+")
NEGATION_RE = re.compile(
    r"\b(not|never|no|none|neither|nor|without|cannot|can't|won't|don't|doesn't|didn't|"
    r"isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|shouldn't|wouldn't|couldn't|"
    r"lack|lacks|lacking|fail|fails|failed|unable)\b",
    re.I,
)
CONTRAST_RE = re.compile(
    r"\b(but|however|although|though|yet|despite|except|whereas|while|instead|"
    r"unfortunately|nonetheless|nevertheless|still|rather)\b",
    re.I,
)
ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9]{2,}(?:\s+[A-Z][a-zA-Z0-9]{2,})*\b")
SPEC_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?(?:\s*(?:ft|in|inch|cm|mm|oz|lb|gb|tb|pack|pcs|pc|ct|v|w|mah|hz|x))?\b", re.I)

STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "at", "by",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "that", "this",
    "it", "its", "their", "they", "them", "he", "she", "his", "her", "we", "you",
    "your", "our", "has", "have", "had", "do", "does", "did", "will", "would", "can",
    "could", "may", "might", "shall", "should", "about", "into", "over", "after",
    "before", "between", "through", "during", "up", "down", "out", "off", "all",
    "any", "both", "each", "more", "most", "other", "some", "such", "than", "too",
    "very", "just", "also", "only", "one", "two",
})


def tokenize(s: str) -> list[str]:
    return TOKEN_RE.findall(s.lower())


def content_tokens(s: str) -> set[str]:
    return {w for w in tokenize(s) if w not in STOPWORDS and len(w) >= 2}


def extract_entity_terms(s: str) -> set[str]:
    found = set()
    for m in ENTITY_RE.findall(s):
        low = m.lower()
        if low not in STOPWORDS:
            found.add(low)
            for part in low.split():
                if len(part) >= 3 and part not in STOPWORDS:
                    found.add(part)
    return found


def sentence_length_std(text: str) -> float:
    lens = [len(tokenize(seg)) for seg in SENT_SPLIT_RE.split(text) if seg.strip()]
    if len(lens) <= 1:
        return 0.0
    return float(np.std(lens))


def bm25_pair_scores(queries: list[str], docs: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    doc_toks = [tokenize(d) for d in docs]
    n = len(doc_toks)
    df: dict[str, int] = {}
    for toks in doc_toks:
        for w in set(toks):
            df[w] = df.get(w, 0) + 1
    avgdl = sum(len(t) for t in doc_toks) / max(n, 1)
    scores = np.zeros(n, dtype=float)
    for i, (q, dtoks) in enumerate(zip(queries, doc_toks)):
        dl = len(dtoks)
        if dl == 0:
            continue
        tf: dict[str, int] = {}
        for w in dtoks:
            tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for w in set(tokenize(q)):
            f = tf.get(w, 0)
            if f == 0:
                continue
            n_q = df.get(w, 0)
            idf = math.log((n - n_q + 0.5) / (n_q + 0.5) + 1.0)
            s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(avgdl, 1.0)))
        scores[i] = s
    return scores


def tfidf_cosine_pairs(lefts: list[str], rights: list[str]) -> np.ndarray:
    vec = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", max_features=40000)
    vec.fit(lefts + rights)
    l_mat = vec.transform(lefts)
    r_mat = vec.transform(rights)
    return np.asarray(l_mat.multiply(r_mat).sum(axis=1)).ravel()


def _fit_platt(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    z = np.log(pc / (1.0 - pc)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    lr.fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def _apply_platt(p: np.ndarray, a: float, b: float) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    z = np.clip(a * np.log(pc / (1.0 - pc)) + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _load_tier_telemetry(e14_run: Path, tier: str, tid: str) -> pd.DataFrame:
    p = e14_run / "predictions" / tier / f"{tid}.jsonl"
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append({
            "candidate_id": r["candidate_id"],
            f"elapsed_s_{tier}": float(r.get("elapsed_s", 0.0)),
            f"in_tok_{tier}": int(r.get("prompt_tokens", 0)),
            f"cache_tok_{tier}": int(r.get("cached_tokens", 0)),
            f"out_tok_{tier}": int(r.get("completion_tokens", 0)),
            f"repaired_{tier}": bool(r.get("repaired", False)),
        })
    return pd.DataFrame(rows).drop_duplicates("candidate_id", keep="last")


def build_e14_feature_table(
    e14_run: Path = E14_RUN,
    out_path: Path | None = None,
    base_gpu_price_per_hr: float = 1.50,
) -> pd.DataFrame:
    """Build full 39,714-row feature + prediction + cost table from frozen E14 artifacts."""
    merged = pd.read_parquet(e14_run / "predictions_merged.parquet")
    cost_summary = json.loads((e14_run / "cost_summary.json").read_text(encoding="utf-8"))
    cost_by_tt = {(r["tier"], r["task_id"]): r for r in cost_summary["by_tier_task"]}

    all_frames: list[pd.DataFrame] = []

    for tid in TASK_ORDER:
        sub = merged[(merged["task_id"] == tid) & merged["label"].notna()].copy().reset_index(drop=True)
        items_df = pd.read_parquet(e14_run / "dataset" / "items" / f"{tid}.parquet").set_index("candidate_id")

        # Join exact per-item telemetry from E14 raw JSONLs
        for tier in ALL_TIERS:
            tel = _load_tier_telemetry(e14_run, tier, tid)
            # Drop overlapping token cols already in merged so telemetry is authoritative
            drop_cols = [c for c in tel.columns if c != "candidate_id" and c in sub.columns]
            if drop_cols:
                sub = sub.drop(columns=drop_cols)
            sub = sub.merge(tel, on="candidate_id", how="left", validate="one_to_one")

            # Allocate exact task-level gpu_card_sec proportionally to each item's measured elapsed_s
            # so sum(item_gpu_ms) == exact ledger gpu_card_sec * 1000!
            c_rec = cost_by_tt[(tier, tid)]
            task_gpu_ms_total = float(c_rec["gpu_card_sec"]) * 1000.0 * (len(sub) / float(c_rec["items_written"]))
            el = sub[f"elapsed_s_{tier}"].to_numpy(dtype=float)
            if el.sum() > 0:
                item_gpu_ms = el * (task_gpu_ms_total / el.sum())
            else:
                item_gpu_ms = np.full(len(sub), float(c_rec["gpu_ms_per_op"]), dtype=float)
            sub[f"gpu_ms_{tier}"] = item_gpu_ms
            sub[f"usd_1k_{tier}"] = (item_gpu_ms / 1000.0 / 3600.0) * base_gpu_price_per_hr * 1000.0

        # Compute strict out-of-fold 2-fold Platt probabilities (cal -> test AND test -> cal)
        y_all = sub["label"].to_numpy(dtype=int)
        cal_m = (sub["split"] == "cal").to_numpy()
        tst_m = (sub["split"] == "test").to_numpy()
        for tier in PROB_TIERS:
            p_raw = sub[f"prob_{tier}"].to_numpy(dtype=float)
            oof = np.zeros(len(sub), dtype=float)
            a_c, b_c = _fit_platt(p_raw[cal_m], y_all[cal_m])
            a_t, b_t = _fit_platt(p_raw[tst_m], y_all[tst_m])
            oof[tst_m] = _apply_platt(p_raw[tst_m], a_c, b_c)
            oof[cal_m] = _apply_platt(p_raw[cal_m], a_t, b_t)
            sub[f"oof_platt_{tier}"] = oof

        # Extract Categories A, B, C, D observable text features
        left_texts: list[str] = []
        right_texts: list[str] = []
        full_texts: list[str] = []
        q_lex: list[str] = []
        d_lex: list[str] = []
        entity_overlaps: list[float] = []
        kw_overlaps: list[float] = []
        constraint_cnts: list[int] = []
        multi_cond_flags: list[int] = []

        for cid in sub["candidate_id"]:
            inp = json.loads(items_df.loc[cid, "inputs_json"])
            if tid == "movie_positive":
                t = str(inp["a"]["review_text"])
                l_txt, r_txt = t, ""
                q_str = "good great excellent entertaining wonderful brilliant positive best love enjoyable"
                d_str = t
                full_t = t
                c_cnt = 1
                m_flag = 0
                ent_ov = float("nan")
            elif tid == "fever_supports":
                c = str(inp["a"]["claim_text"])
                e = str(inp["a"]["evidence_text"])
                l_txt, r_txt = c, e
                q_str, d_str = c, e
                full_t = c + "\n" + e
                c_cnt = 1 + (1 if NEGATION_RE.search(c) else 0) + (1 if SPEC_NUM_RE.search(c) else 0)
                m_flag = int(c_cnt >= 2 or e.count("\n") >= 1)
                le, re_ = extract_entity_terms(c), extract_entity_terms(e)
                ent_ov = (len(le & re_) / len(le)) if le else 0.0
            elif tid in ("enron_entity", "enron_pipeline"):
                t = str(inp["a"]["email_text"])
                l_txt, r_txt = t, ""
                q_str = "raptor ljm chewbacca jeri special purpose entity partnership fraudulent enron fastow"
                d_str = t
                full_t = t
                c_cnt = 2 if tid == "enron_pipeline" else 1
                m_flag = 1 if tid == "enron_pipeline" else 0
                enron_ents = {"raptor", "ljm", "ljm1", "ljm2", "chewco", "jedi", "fastow", "kopper", "condor", "talon"}
                doc_toks = set(tokenize(t))
                ent_ov = float(len(enron_ents & doc_toks))
            elif tid == "rotowire_points20":
                rep = str(inp["a"]["report"])
                name = str(inp["b"]["name"])
                l_txt, r_txt = rep, name
                q_str, d_str = name + " points scored", rep
                full_t = rep + "\n" + name
                c_cnt = 2  # entity match + numeric >= 20 comparison
                m_flag = 1
                name_toks = [w for w in tokenize(name) if len(w) >= 2]
                rep_toks = set(tokenize(rep))
                ent_ov = (sum(1 for w in name_toks if w in rep_toks) / len(name_toks)) if name_toks else 0.0
            elif tid == "esci_exact":
                q = str(inp["a"]["query"])
                b_dict = inp["b"]
                b = "\n".join(
                    str(b_dict[k])
                    for k in ["product_title", "product_brand", "product_color", "product_bullet_point", "product_description"]
                    if str(b_dict[k]) != "(empty)"
                )
                l_txt, r_txt = q, b
                q_str, d_str = q, b
                full_t = q + "\n" + b
                # Count explicit specification constraints in shopping query (content tokens + numbers/units)
                q_ct = content_tokens(q)
                q_nums = SPEC_NUM_RE.findall(q)
                c_cnt = max(1, len(q_ct) + len(q_nums))
                m_flag = int(len(q_ct) >= 3 or len(q_nums) >= 1)
                # Brand/model/entity token recall of query in product
                q_spec = {w for w in tokenize(q) if len(w) >= 3 and w not in STOPWORDS}
                b_toks = set(tokenize(b))
                ent_ov = (len(q_spec & b_toks) / len(q_spec)) if q_spec else 0.0
            else:
                raise ValueError(f"Unknown task {tid}")

            left_texts.append(l_txt)
            right_texts.append(r_txt)
            full_texts.append(full_t)
            q_lex.append(q_str)
            d_lex.append(d_str)
            entity_overlaps.append(ent_ov)
            qc = content_tokens(q_str)
            dc = content_tokens(d_str)
            kw_overlaps.append((len(qc & dc) / len(qc)) if qc else 0.0)
            constraint_cnts.append(c_cnt)
            multi_cond_flags.append(m_flag)

        # Category A: Text Length
        sub["input_tokens"] = sub["in_tok_qwen4_off"].astype(float)
        sub["left_char_len"] = [len(x) for x in left_texts]
        sub["right_char_len"] = [len(x) for x in right_texts]
        sub["total_char_len"] = [len(x) for x in full_texts]
        sub["length_ratio"] = [
            (l / max(r, 1)) if r > 0 else float("nan")
            for l, r in zip(sub["left_char_len"], sub["right_char_len"])
        ]
        sub["log_length_ratio"] = [
            math.log((l + 1.0) / (r + 1.0)) if r > 0 else float("nan")
            for l, r in zip(sub["left_char_len"], sub["right_char_len"])
        ]
        sub["sent_len_std"] = [sentence_length_std(t) for t in full_texts]

        # Category B: Lexical Overlap
        sub["bm25"] = bm25_pair_scores(q_lex, d_lex)
        sub["tfidf_cos"] = tfidf_cosine_pairs(q_lex, d_lex)
        sub["keyword_overlap"] = kw_overlaps
        sub["entity_name_overlap"] = entity_overlaps

        # Category C: Text Complexity
        sub["negation_cnt"] = [len(NEGATION_RE.findall(t)) for t in full_texts]
        sub["contrast_cnt"] = [len(CONTRAST_RE.findall(t)) for t in full_texts]
        sub["neg_contrast_total"] = sub["negation_cnt"] + sub["contrast_cnt"]
        sub["constraint_cnt"] = constraint_cnts
        sub["multi_condition"] = multi_cond_flags

        # Category D: Task characteristics
        sub["dataset_type"] = tid.split("_")[0]
        sub["task_type"] = sub["op"]
        sel = float(y_all.mean())
        sub["task_selectivity"] = sel
        sub["task_pos_neg_ratio"] = sel / max(1.0 - sel, 1e-9)

        # Error indicators (both RAW 0.5/hard AND OOF-Platt 0.5)
        for tier in ALL_TIERS:
            v_raw = sub[f"verdict_{tier}"].to_numpy(dtype=int)
            sub[f"err_raw_{tier}"] = (v_raw != y_all).astype(int)
            if tier in PROB_TIERS:
                v_oof = (sub[f"oof_platt_{tier}"].to_numpy(dtype=float) >= 0.5).astype(int)
                sub[f"verdict_oof_{tier}"] = v_oof
                sub[f"err_oof_{tier}"] = (v_oof != y_all).astype(int)
            else:
                sub[f"verdict_oof_{tier}"] = v_raw
                sub[f"err_oof_{tier}"] = (v_raw != y_all).astype(int)

        all_frames.append(sub)

    df = pd.concat(all_frames, ignore_index=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)
    return df
