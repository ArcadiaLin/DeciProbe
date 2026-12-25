"""CPU-only, label-free observable lexical features and cal-only 1-D bucket definitions.

Follows the exact E16 formulas (BM25, TF-IDF cosine, keyword overlap, character length,
constraint count, and 1-D quantile / zero-then-quantile bucket fitting on `cal`) while:
  * enforcing strict CPU thread limits so multi-core servers are never saturated,
  * deduplicating tokenization and vectorization across shared entities/queries, and
  * keeping zero dependency on external labels or model outputs.
"""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")
NEGATION_RE = re.compile(
    r"\b(not|never|no|none|neither|nor|without|cannot|can't|won't|don't|doesn't|didn't|"
    r"isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|shouldn't|wouldn't|couldn't|"
    r"lack|lacks|lacking|fail|fails|failed|unable)\b",
    re.IGNORECASE,
)
SPEC_NUM_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:\s*(?:ft|in|inch|cm|mm|oz|lb|gb|tb|pack|pcs|pc|ct|v|w|mah|hz|x))?\b",
    re.IGNORECASE,
)

STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "at",
        "by",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "that",
        "this",
        "it",
        "its",
        "their",
        "they",
        "them",
        "he",
        "she",
        "his",
        "her",
        "we",
        "you",
        "your",
        "our",
        "has",
        "have",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "can",
        "could",
        "may",
        "might",
        "shall",
        "should",
        "about",
        "into",
        "over",
        "after",
        "before",
        "between",
        "through",
        "during",
        "up",
        "down",
        "out",
        "off",
        "all",
        "any",
        "both",
        "each",
        "more",
        "most",
        "other",
        "some",
        "such",
        "than",
        "too",
        "very",
        "just",
        "also",
        "only",
        "one",
        "two",
    }
)

FILTER_LEXICAL_QUERIES: dict[str, str] = {
    "movie_positive": "good great excellent entertaining wonderful brilliant positive best love enjoyable",
    "movie_negative": "bad terrible awful boring worst dull disappointing negative poor weak",
    # Includes the 4 Stretto source entities per workload-audit.md §3.2 ("并补同四名称的免费词法对照").
    "enron_entity": "raptor deathstar chewco fat boy special purpose entity partnership fraudulent enron",
    "enron_pipeline": "raptor deathstar chewco fat boy special purpose entity partnership fraudulent enron",
    "ag_business": "business economy market company stock financial trade corporate industry profit",
    "go_gratitude": "gratitude grateful thank thanks thankful appreciate appreciated blessing",
    "go_grief": "grief grieving mourn mourning loss died death heartbreak tragic sorrow",
    "eurlex_100159": "energy electricity power nuclear oil gas coal renewable fuel grid",
    "eurlex_100148": "finance financial bank banking credit tax budget monetary fiscal investment",
    "eurlex_100147": "trade import export tariff customs market commerce goods quota duty",
    "eurlex_100156": "agriculture agricultural farming forestry fisheries fishing crop livestock milk wine",
}


def tokenize(s: str) -> list[str]:
    return TOKEN_RE.findall(s.lower())


def content_tokens(s: str) -> set[str]:
    return {w for w in tokenize(s) if w not in STOPWORDS and len(w) >= 2}


def bm25_pair_scores(
    queries: Sequence[str], docs: Sequence[str], k1: float = 1.5, b: float = 0.75
) -> np.ndarray:
    """BM25 over deduplicated documents and queries within a task's candidate domain."""
    uniq_docs: dict[str, list[str]] = {}
    for d in docs:
        if d not in uniq_docs:
            uniq_docs[d] = tokenize(d)
    n = len(docs)
    df: dict[str, int] = {}
    total_len = 0
    for d in docs:
        toks = uniq_docs[d]
        total_len += len(toks)
        for w in set(toks):
            df[w] = df.get(w, 0) + 1
    avgdl = total_len / max(n, 1)

    uniq_tf: dict[str, tuple[int, dict[str, int]]] = {}
    for d, toks in uniq_docs.items():
        tf: dict[str, int] = {}
        for w in toks:
            tf[w] = tf.get(w, 0) + 1
        uniq_tf[d] = (len(toks), tf)

    uniq_q: dict[str, set[str]] = {}
    for q in queries:
        if q not in uniq_q:
            uniq_q[q] = set(tokenize(q))

    pair_cache: dict[tuple[str, str], float] = {}
    scores = np.zeros(n, dtype=float)
    for i, (q, d) in enumerate(zip(queries, docs, strict=True)):
        key = (q, d)
        cached = pair_cache.get(key)
        if cached is not None:
            scores[i] = cached
            continue
        dl, tf = uniq_tf[d]
        if dl == 0:
            pair_cache[key] = 0.0
            continue
        s = 0.0
        denom_base = k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
        for w in uniq_q[q]:
            f = tf.get(w, 0)
            if f == 0:
                continue
            n_q = df.get(w, 0)
            idf = math.log((n - n_q + 0.5) / (n_q + 0.5) + 1.0)
            s += idf * (f * (k1 + 1.0)) / (f + denom_base)
        pair_cache[key] = s
        scores[i] = s
    return scores


def tfidf_cosine_pairs(
    lefts: Sequence[str], rights: Sequence[str], max_features: int = 40000
) -> np.ndarray:
    """Exact smooth-IDF L2-normalized TF-IDF cosine over deduplicated texts (no sklearn/OpenMP)."""
    uniq_texts = list(dict.fromkeys([*lefts, *rights]))
    n_docs = len(uniq_texts)
    if n_docs == 0:
        return np.zeros(len(lefts), dtype=float)
    tok_lists = [tokenize(t) for t in uniq_texts]
    term_counts = Counter(w for toks in tok_lists for w in toks)
    if not term_counts:
        return np.zeros(len(lefts), dtype=float)
    if len(term_counts) > max_features:
        vocab = {
            w for w, _ in sorted(term_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_features]
        }
    else:
        vocab = set(term_counts)

    df: dict[str, int] = {}
    for toks in tok_lists:
        for w in set(toks):
            if w in vocab:
                df[w] = df.get(w, 0) + 1
    idf = {w: math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for w, c in df.items()}

    vecs: dict[str, dict[str, float]] = {}
    for txt, toks in zip(uniq_texts, tok_lists, strict=True):
        tf: dict[str, int] = {}
        for w in toks:
            if w in vocab:
                tf[w] = tf.get(w, 0) + 1
        if not tf:
            vecs[txt] = {}
            continue
        weighted = {w: cnt * idf[w] for w, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in weighted.values()))
        vecs[txt] = {w: v / norm for w, v in weighted.items()} if norm > 0 else {}

    pair_cache: dict[tuple[str, str], float] = {}
    out = np.zeros(len(lefts), dtype=float)
    for i, (lt, rt) in enumerate(zip(lefts, rights, strict=True)):
        key = (lt, rt)
        cached = pair_cache.get(key)
        if cached is not None:
            out[i] = cached
            continue
        vl, vr = vecs[lt], vecs[rt]
        if not vl or not vr:
            pair_cache[key] = 0.0
            continue
        if len(vl) > len(vr):
            vl, vr = vr, vl
        s = sum(val * vr.get(w, 0.0) for w, val in vl.items())
        pair_cache[key] = s
        out[i] = s
    return out


def extract_lexical_pairs(
    task_id: str, rows: Sequence[Mapping[str, Any]]
) -> tuple[list[str], list[str], list[str], list[float]]:
    """Map projected input fields onto (query_text, doc_text, full_text, constraint_cnt)."""
    q_lex: list[str] = []
    d_lex: list[str] = []
    full_texts: list[str] = []
    c_cnt: list[float] = []

    for r in rows:
        inp = r["inputs"]
        if task_id in ("movie_positive", "movie_negative"):
            t = str(inp["a"]["review_text"])
            q_str, d_str, full_t, cc = FILTER_LEXICAL_QUERIES[task_id], t, t, 1.0
        elif task_id in ("movie_same", "movie_opposite"):
            la, rb = str(inp["a"]["review_text"]), str(inp["b"]["review_text"])
            q_str, d_str, full_t, cc = la, rb, f"{la}\n{rb}", 1.0
        elif task_id in ("fever_supports", "fever_refutes"):
            c = str(inp["a"]["claim_text"])
            e = str(inp["a"]["evidence_text"])
            cc = float(
                1 + (1 if NEGATION_RE.search(c) else 0) + (1 if SPEC_NUM_RE.search(c) else 0)
            )
            q_str, d_str, full_t = c, e, f"{c}\n{e}"
        elif task_id in ("enron_entity", "enron_pipeline"):
            t = str(inp["a"]["email_text"])
            q_str, d_str, full_t = FILTER_LEXICAL_QUERIES[task_id], t, t
            cc = 2.0 if task_id == "enron_pipeline" else 1.0
        elif task_id.startswith("esci_"):
            q = str(inp["a"]["query"])
            bd = inp["b"]
            b_txt = "\n".join(
                str(bd[k])
                for k in (
                    "product_title",
                    "product_brand",
                    "product_color",
                    "product_bullet_point",
                    "product_description",
                )
                if bd.get(k) is not None and str(bd[k]).strip() and str(bd[k]) != "(empty)"
            )
            q_str, d_str, full_t = q, b_txt, f"{q}\n{b_txt}"
            cc = float(max(1, len(content_tokens(q)) + len(SPEC_NUM_RE.findall(q))))
        elif task_id == "biodex_reaction":
            art = f"{inp['a']['title']}\n{inp['a']['fulltext_processed']}"
            rx = str(inp["b"]["name"])
            q_str, d_str, full_t, cc = rx, art, f"{art}\n{rx}", 1.0
        elif task_id == "ag_business":
            doc = f"{inp['a']['title']}\n{inp['a']['body']}"
            q_str, d_str, full_t, cc = FILTER_LEXICAL_QUERIES[task_id], doc, doc, 1.0
        elif task_id in ("go_gratitude", "go_grief"):
            c = str(inp["a"]["comment"])
            q_str, d_str, full_t, cc = FILTER_LEXICAL_QUERIES[task_id], c, c, 1.0
        elif task_id == "go_emotion":
            c, em = str(inp["a"]["comment"]), str(inp["b"]["emotion"])
            q_str, d_str, full_t, cc = em, c, f"{c}\n{em}", 1.0
        elif task_id == "bank_intent":
            req, intent = str(inp["a"]["request"]), str(inp["b"]["intent"])
            q_str, d_str, full_t, cc = intent, req, f"{req}\n{intent}", 1.0
        elif task_id == "eurlex_topic":
            law, topic = str(inp["a"]["law"]), str(inp["b"]["topic"])
            q_str, d_str, full_t, cc = topic, law, f"{law}\n{topic}", 1.0
        elif task_id.startswith("eurlex_"):
            law = str(inp["a"]["law"])
            q_str, d_str, full_t, cc = FILTER_LEXICAL_QUERIES[task_id], law, law, 1.0
        elif task_id == "dblp_scholar":
            la = "\n".join(
                str(inp["a"][k]) for k in ("title", "authors", "venue", "year") if inp["a"].get(k)
            )
            rb = "\n".join(
                str(inp["b"][k]) for k in ("title", "authors", "venue", "year") if inp["b"].get(k)
            )
            q_str, d_str, full_t, cc = la, rb, f"{la}\n{rb}", 4.0
        elif task_id == "amazon_google":
            la = "\n".join(
                str(inp["a"][k]) for k in ("title", "manufacturer", "price") if inp["a"].get(k)
            )
            rb = "\n".join(
                str(inp["b"][k]) for k in ("title", "manufacturer", "price") if inp["b"].get(k)
            )
            q_str, d_str, full_t, cc = la, rb, f"{la}\n{rb}", 3.0
        elif task_id in ("pqa_yes", "pqa_maybe"):
            q = str(inp["a"]["question"])
            ev = str(inp["a"]["evidence"])
            cue = (
                "significant effective associated increased improved positive"
                if task_id == "pqa_yes"
                else "uncertain inconclusive unclear possible potential insufficient"
            )
            q_str, d_str, full_t, cc = f"{q} {cue}", ev, f"{q}\n{ev}", 1.0
        else:
            raise ValueError(f"unsupported workload task_id: {task_id!r}")

        q_lex.append(q_str)
        d_lex.append(d_str)
        full_texts.append(full_t)
        c_cnt.append(cc)

    return q_lex, d_lex, full_texts, c_cnt


def _compute_split_free_features(
    task_id: str, rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Compute System V2's 5 label-free observable features strictly within one isolated split."""
    q_lex, d_lex, full_texts, c_cnt = extract_lexical_pairs(task_id, rows)
    bm25 = bm25_pair_scores(q_lex, d_lex)
    tfidf = tfidf_cosine_pairs(q_lex, d_lex)
    uniq_q_ct = {q: content_tokens(q) for q in set(q_lex)}
    uniq_d_ct = {d: content_tokens(d) for d in set(d_lex)}
    kw_ov = np.array(
        [
            (len(uniq_q_ct[q] & uniq_d_ct[d]) / len(uniq_q_ct[q])) if uniq_q_ct[q] else 0.0
            for q, d in zip(q_lex, d_lex, strict=True)
        ],
        dtype=float,
    )
    out: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        rec: dict[str, Any] = {
            "candidate_id": str(r["candidate_id"]),
            "split": str(r["split"]),
            "source_candidate_key": str(r["source_candidate_key"]),
            "bm25": float(bm25[i]),
            "keyword_overlap": float(kw_ov[i]),
            "total_char_len": float(len(full_texts[i])),
            "constraint_cnt": float(c_cnt[i]),
            "tfidf_cos": float(tfidf[i]),
        }
        if "bge_m3_cos" in r and r["bge_m3_cos"] is not None:
            rec["bge_m3_cos"] = float(r["bge_m3_cos"])
        out.append(rec)
    return out


def compute_free_features(task_id: str, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute System V2's 5 label-free observable features with strict per-split isolation.

    Corpus-level lexical statistics (BM25 document frequencies / avgdl and TF-IDF vocabulary / IDF)
    are computed strictly inside each split (`cal` alone, `test` alone) so the evaluation domain's
    text distribution never leaks into `cal` feature values or `cal`-fitted bucket cutpoints.
    """
    if not rows:
        return []
    by_split: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_split[str(r["split"])].append((idx, r))
    if len(by_split) == 1:
        return _compute_split_free_features(task_id, rows)
    out: list[dict[str, Any] | None] = [None] * len(rows)
    for sp_items in by_split.values():
        idxs = [i for i, _ in sp_items]
        sub_rows = [r for _, r in sp_items]
        for orig_idx, feat_rec in zip(
            idxs, _compute_split_free_features(task_id, sub_rows), strict=True
        ):
            out[orig_idx] = feat_rec
    return [r for r in out if r is not None]


def fit_1d_bucket_spec(
    vals_cal: np.ndarray,
    groups_cal: np.ndarray,
    *,
    feat_name: str,
    n_buckets: int = 4,
    variant: str = "zero_bucket_then_quantile",
) -> dict[str, Any] | None:
    """Fit 1-D bucket cutpoints strictly on `cal` following E16's zero-then-quantile rule."""
    valid_mask = np.isfinite(vals_cal)
    v_valid = vals_cal[valid_mask]
    if len(v_valid) < 20 or float(np.std(v_valid)) < 1e-12:
        return None
    n_uniq_groups = len(np.unique(groups_cal[valid_mask]))
    min_items = max(25, min(100, len(v_valid) // 8))
    min_groups = max(5, min(20, max(1, n_uniq_groups // 6)))

    if variant == "zero_bucket_then_quantile" and float((v_valid <= 0).mean()) >= 0.05:
        nz = v_valid[v_valid > 0]
        if len(nz) < min_items:
            edges = [0.0]
        else:
            qs = np.linspace(0.0, 1.0, n_buckets)[1:-1] if n_buckets > 2 else []
            q_edges = sorted(
                {float(np.quantile(nz, q)) for q in qs if float(np.quantile(nz, q)) > 0.0}
            )
            edges = [0.0, *q_edges]
    else:
        qs = np.linspace(0.0, 1.0, n_buckets + 1)[1:-1]
        edges = sorted({float(np.quantile(v_valid, q)) for q in qs})

    def _assign(arr: np.ndarray, ed: list[float], has_zero_sep: bool) -> np.ndarray:
        out = np.full(len(arr), -1, dtype=int)
        vm = np.isfinite(arr)
        if not vm.any():
            return out
        va = arr[vm]
        if has_zero_sep and ed and ed[0] == 0.0:
            b = np.zeros(len(va), dtype=int)
            pos = va > 0.0
            if pos.any():
                b[pos] = (np.searchsorted(ed[1:], va[pos], side="right") + 1) if len(ed) > 1 else 1
            out[vm] = b
        else:
            out[vm] = np.searchsorted(ed, va, side="right")
        return out

    has_zero = variant == "zero_bucket_then_quantile" and bool(edges) and edges[0] == 0.0
    while edges:
        b_cal = _assign(vals_cal, edges, has_zero)
        uniq_b = sorted(int(b) for b in np.unique(b_cal) if b >= 0)
        if len(uniq_b) < 2:
            return None
        bad = [
            b
            for b in uniq_b
            if int((b_cal == b).sum()) < min_items
            or len(np.unique(groups_cal[b_cal == b])) < min_groups
        ]
        if not bad:
            break
        drop_idx = min(bad[0], len(edges) - 1)
        edges.pop(drop_idx)
        if drop_idx == 0 and has_zero:
            has_zero = False

    b_cal = _assign(vals_cal, edges, has_zero)
    uniq_b = sorted(int(b) for b in np.unique(b_cal) if b >= 0)
    if len(uniq_b) < 2:
        return None
    return {
        "kind": "1d",
        "feat_name": feat_name,
        "variant": variant,
        "has_zero_bucket": has_zero,
        "edges": [float(e) for e in edges],
        "n_actual_buckets": len(uniq_b),
    }


def fit_task_bucket_specs(
    feat_rows: Sequence[Mapping[str, Any]],
    unit_by_cid: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """Fit System V2's standard 1-D bucket specs strictly on the task's `cal` split."""
    cal_rows = [r for r in feat_rows if r["split"] == "cal"]
    if not cal_rows:
        return {}
    groups_cal = np.array(
        [str(unit_by_cid[str(r["candidate_id"])]) for r in cal_rows], dtype=object
    )
    specs: dict[str, dict[str, Any]] = {}
    for feat in ("bm25", "keyword_overlap", "tfidf_cos", "total_char_len"):
        vals = np.array([float(r.get(feat, float("nan"))) for r in cal_rows], dtype=float)
        for variant in ("zero_bucket_then_quantile", "quantile"):
            if feat == "total_char_len" and variant != "quantile":
                continue
            sp = fit_1d_bucket_spec(vals, groups_cal, feat_name=feat, n_buckets=4, variant=variant)
            if sp is not None:
                specs[f"{feat}__{variant}__k4"] = sp
    if any("bge_m3_cos" in r for r in cal_rows):
        vals = np.array([float(r.get("bge_m3_cos", float("nan"))) for r in cal_rows], dtype=float)
        sp = fit_1d_bucket_spec(
            vals, groups_cal, feat_name="bge_m3_cos", n_buckets=4, variant="quantile"
        )
        if sp is not None:
            specs["bge_m3_cos__quantile__k4"] = sp
    return specs
