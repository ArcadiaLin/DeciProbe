#!/usr/bin/env python3
"""Step 3b for E16: Observable feature extraction (length, lexical, complexity, join degree, BGE-M3 cosine).

Zero label peeking: every feature depends strictly on observable input text, predicate text,
and candidate-domain structure. Records exact CPU wall time and BGE-M3 GPU card-sec with
within-task deduplicated encoding reuse.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from scripts.launch_e16 import DEFAULT_LAUNCH_CONFIG, load_effective_config  # noqa: E402
from src.prompts import PLACEHOLDER_RE, render_semceb_field_value  # noqa: E402

TOKEN_RE = re.compile(r"[a-z0-9]+")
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


def bm25_pair_scores(queries: list[str], docs: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    # Deduplicate doc tokenization for speed on joins (e.g. BioDEX 250 articles x 100 reactions)
    uniq_docs: dict[str, list[str]] = {}
    for d in docs:
        if d not in uniq_docs:
            uniq_docs[d] = tokenize(d)
    doc_toks = [uniq_docs[d] for d in docs]
    n = len(doc_toks)
    df: dict[str, int] = {}
    for toks in doc_toks:
        for w in set(toks):
            df[w] = df.get(w, 0) + 1
    avgdl = sum(len(t) for t in doc_toks) / max(n, 1)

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

    scores = np.zeros(n, dtype=float)
    for i, (q, d) in enumerate(zip(queries, docs)):
        dl, tf = uniq_tf[d]
        if dl == 0:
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
        scores[i] = s
    return scores


def tfidf_cosine_pairs(lefts: list[str], rights: list[str]) -> np.ndarray:
    uniq_texts = list(dict.fromkeys(lefts + rights))
    vec = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", max_features=40000)
    mat = vec.fit_transform(uniq_texts)
    idx_map = {t: i for i, t in enumerate(uniq_texts)}
    l_idx = [idx_map[t] for t in lefts]
    r_idx = [idx_map[t] for t in rights]
    l_mat = mat[l_idx]
    r_mat = mat[r_idx]
    return np.asarray(l_mat.multiply(r_mat).sum(axis=1)).ravel()


def _extract_pair_texts(tmeta: dict[str, Any], df: pd.DataFrame) -> tuple[list[str], list[str], list[str], list[float], list[int]]:
    tid = tmeta["id"]
    op = tmeta["op"]
    pred_clean = PLACEHOLDER_RE.sub(" ", str(tmeta["predicate"]))

    q_lex: list[str] = []
    d_lex: list[str] = []
    full_texts: list[str] = []
    ent_ov_list: list[float] = []
    c_cnt_list: list[int] = []

    for s in df["inputs_json"]:
        inp = json.loads(s)
        if tid == "movie_positive":
            t = str(inp["a"]["review_text"])
            q_str = "good great excellent entertaining wonderful brilliant positive best love enjoyable"
            d_str = t
            full_t = t
            ent_ov = float("nan")
            c_cnt = 1
        elif tid == "movie_negative":
            t = str(inp["a"]["review_text"])
            q_str = "bad terrible awful boring worst dull disappointing negative poor weak"
            d_str = t
            full_t = t
            ent_ov = float("nan")
            c_cnt = 1
        elif tid in ("fever_supports", "fever_refutes"):
            c = str(inp["a"]["claim_text"])
            e = str(inp["a"]["evidence_text"])
            q_str, d_str = c, e
            full_t = c + "\n" + e
            c_cnt = 1 + (1 if NEGATION_RE.search(c) else 0) + (1 if SPEC_NUM_RE.search(c) else 0)
            le, re_ = extract_entity_terms(c), extract_entity_terms(e)
            ent_ov = (len(le & re_) / len(le)) if le else 0.0
        elif tid in ("enron_entity", "enron_pipeline"):
            t = str(inp["a"]["email_text"])
            q_str = "raptor ljm chewbacca jeri special purpose entity partnership fraudulent enron fastow"
            d_str = t
            full_t = t
            c_cnt = 2 if tid == "enron_pipeline" else 1
            enron_ents = {"raptor", "ljm", "ljm1", "ljm2", "chewco", "jedi", "fastow", "kopper", "condor", "talon"}
            ent_ov = float(len(enron_ents & set(tokenize(t))))
        elif tid == "enron_nonnews":
            t = str(inp["a"]["email_text"])
            q_str = "reuters bloomberg wsj wall street journal associated press ny times article news wire copyright"
            d_str = t
            full_t = t
            c_cnt = 1
            news_ents = {"reuters", "bloomberg", "wsj", "nytimes", "chronicle", "associated", "press", "dow", "jones"}
            ent_ov = float(len(news_ents & set(tokenize(t))))
        elif tid == "rotowire_points20":
            rep = str(inp["a"]["report"])
            name = str(inp["b"]["name"])
            q_str, d_str = name + " points scored", rep
            full_t = rep + "\n" + name
            c_cnt = 2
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
            q_str, d_str = q, b
            full_t = q + "\n" + b
            q_ct = content_tokens(q)
            c_cnt = max(1, len(q_ct) + len(SPEC_NUM_RE.findall(q)))
            q_spec = {w for w in tokenize(q) if len(w) >= 3 and w not in STOPWORDS}
            b_toks = set(tokenize(b))
            ent_ov = (len(q_spec & b_toks) / len(q_spec)) if q_spec else 0.0
        elif tid == "biodex_reaction":
            art = str(inp["a"]["title"]) + "\n" + str(inp["a"]["fulltext_processed"])
            rx = str(inp["b"]["name"])
            q_str, d_str = rx, art
            full_t = art + "\n" + rx
            c_cnt = 1
            rx_low = rx.lower()
            if rx_low and rx_low in art.lower():
                ent_ov = 1.0
            else:
                rx_toks = [w for w in tokenize(rx) if len(w) >= 2]
                art_toks = set(tokenize(art))
                ent_ov = (sum(1 for w in rx_toks if w in art_toks) / len(rx_toks)) if rx_toks else 0.0
        elif tid.startswith("semceb_"):
            if op == "filter":
                a_dict = inp["a"]
                rec = "\n".join(render_semceb_field_value(k, v) for k, v in a_dict.items())
                q_str, d_str = pred_clean, rec
                full_t = rec
                c_cnt = 1 + (1 if NEGATION_RE.search(pred_clean) else 0)
                pe, de = extract_entity_terms(pred_clean), extract_entity_terms(rec)
                ent_ov = (len(pe & de) / len(pe)) if pe else float("nan")
            else:
                la = str(tmeta["left_alias"])
                ra = str(tmeta["right_alias"])
                l_txt = "\n".join(render_semceb_field_value(k, v) for k, v in inp[la].items())
                r_txt = "\n".join(render_semceb_field_value(k, v) for k, v in inp[ra].items())
                q_str, d_str = l_txt, r_txt
                full_t = l_txt + "\n" + r_txt
                c_cnt = 2
                le, re_ = extract_entity_terms(l_txt), extract_entity_terms(r_txt)
                ent_ov = (len(le & re_) / len(le)) if le else 0.0
        else:
            raise ValueError(f"Unsupported task: {tid}")

        q_lex.append(q_str)
        d_lex.append(d_str)
        full_texts.append(full_t)
        ent_ov_list.append(ent_ov)
        c_cnt_list.append(c_cnt)

    return q_lex, d_lex, full_texts, ent_ov_list, c_cnt_list


class BGEM3Encoder:
    def __init__(self, model_dir: Path, device: str = "cuda:0", max_length: int = 1024, batch_size: int = 64):
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        t0 = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModel.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16).to(device).eval()
        self.load_sec = time.perf_counter() - t0

    @torch.inference_mode()
    def encode_unique(self, texts: list[str]) -> tuple[dict[str, np.ndarray], float]:
        uniq = list(dict.fromkeys(texts))
        # Sort by length for minimal padding waste
        order = sorted(range(len(uniq)), key=lambda i: len(uniq[i]))
        sorted_texts = [uniq[i] for i in order]
        embs = np.empty((len(uniq), self.model.config.hidden_size), dtype=np.float32)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for start in range(0, len(sorted_texts), self.batch_size):
            batch = sorted_texts[start : start + self.batch_size]
            enc = self.tok(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc)
            cls = out.last_hidden_state[:, 0]
            cls = torch.nn.functional.normalize(cls, p=2, dim=-1)
            embs[start : start + len(batch)] = cls.float().cpu().numpy()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        emb_map = {sorted_texts[i]: embs[i] for i in range(len(sorted_texts))}
        return emb_map, dt


def main() -> None:
    ap = argparse.ArgumentParser(description="E16 Step 3b: Observable features + deduplicated BGE-M3 cosine.")
    ap.add_argument("--config", type=Path, default=DEFAULT_LAUNCH_CONFIG)
    ap.add_argument("--biodex-max-slice", default="250", choices=["100", "250", "1000"])
    ap.add_argument("--gpu", type=int, default=1, help="Physical GPU index for BGE-M3 encoding")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=1024)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    cfg = load_effective_config(args.config)
    run_dir = REPO_ROOT / cfg["paths"]["run_dir"]
    man_dir = run_dir / "sample_manifest"
    feat_dir = run_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = run_dir / "cost_ledger.jsonl"

    bge_dir = Path(cfg["paths"]["bge_m3_dir"])
    print(f"[BGE-M3] Loading {bge_dir} on physical GPU {args.gpu} ...", flush=True)
    encoder = BGEM3Encoder(bge_dir, device="cuda:0", max_length=args.max_length, batch_size=args.batch_size)
    print(f"[BGE-M3] Loaded in {encoder.load_sec:.2f}s", flush=True)

    tasks_list = json.loads((man_dir / "tasks.json").read_text(encoding="utf-8"))
    cost_summary: list[dict[str, Any]] = []

    for tmeta in tasks_list:
        tid = tmeta["id"]
        df = pd.read_parquet(man_dir / tmeta["parquet_relpath"])
        if tid == "biodex_reaction":
            if args.biodex_max_slice == "100":
                df = df[df["nested_slice"] == "100"].reset_index(drop=True)
            elif args.biodex_max_slice == "250":
                df = df[df["nested_slice"].isin(["100", "250"])].reset_index(drop=True)

        t_cpu0 = time.perf_counter()
        q_lex, d_lex, full_texts, ent_ov, c_cnt = _extract_pair_texts(tmeta, df)

        # Lexical features
        bm25 = bm25_pair_scores(q_lex, d_lex)
        tfidf = tfidf_cosine_pairs(q_lex, d_lex)
        # Deduplicated keyword_overlap
        uniq_q_ct = {q: content_tokens(q) for q in set(q_lex)}
        uniq_d_ct = {d: content_tokens(d) for d in set(d_lex)}
        kw_ov = np.array(
            [(len(uniq_q_ct[q] & uniq_d_ct[d]) / len(uniq_q_ct[q])) if uniq_q_ct[q] else 0.0 for q, d in zip(q_lex, d_lex)],
            dtype=float,
        )

        # Complexity & length
        total_char_len = np.array([len(t) for t in full_texts], dtype=float)
        neg_cnt = np.array([len(NEGATION_RE.findall(t)) for t in full_texts], dtype=float)
        con_cnt = np.array([len(CONTRAST_RE.findall(t)) for t in full_texts], dtype=float)

        # Join structure degrees within candidate domain
        if tmeta["op"] == "join":
            l_deg = df["left_doc_id"].map(df["left_doc_id"].value_counts()).to_numpy(dtype=float)
            r_deg = df["right_doc_id"].map(df["right_doc_id"].value_counts()).to_numpy(dtype=float)
        else:
            l_deg = np.ones(len(df), dtype=float)
            r_deg = np.full(len(df), np.nan, dtype=float)
        cpu_sec = time.perf_counter() - t_cpu0

        # BGE-M3 cosine with within-task deduplicated encoding
        all_need = list(dict.fromkeys(q_lex + d_lex))
        emb_map, gpu_sec = encoder.encode_unique(all_need)
        q_mat = np.stack([emb_map[q] for q in q_lex], axis=0)
        d_mat = np.stack([emb_map[d] for d in d_lex], axis=0)
        bge_cos = np.sum(q_mat * d_mat, axis=1).astype(np.float32)

        out_df = pd.DataFrame({
            "source_candidate_key": df["source_candidate_key"].astype(str),
            "candidate_id": df["candidate_id"].astype(str),
            "split": df["split"].astype(str),
            "total_char_len": total_char_len,
            "bm25": bm25,
            "tfidf_cos": tfidf,
            "keyword_overlap": kw_ov,
            "entity_name_overlap": np.array(ent_ov, dtype=float),
            "negation_cnt": neg_cnt,
            "contrast_cnt": con_cnt,
            "constraint_cnt": np.array(c_cnt, dtype=float),
            "bge_m3_cos": bge_cos,
            "left_candidate_degree": l_deg,
            "right_candidate_degree": r_deg,
        })
        out_path = feat_dir / f"{tid}.parquet"
        out_df.to_parquet(out_path, index=False)

        rec = {
            "task_id": tid,
            "n_items": len(df),
            "cpu_lexical_sec": round(cpu_sec, 3),
            "bge_m3_unique_texts": len(all_need),
            "bge_m3_reuse_ratio": round((2.0 * len(df)) / max(1, len(all_need)), 2),
            "bge_m3_gpu_card_sec": round(gpu_sec, 3),
            "bge_m3_ms_per_item": round(gpu_sec / max(1, len(df)) * 1000.0, 4),
        }
        cost_summary.append(rec)
        print(
            f"[FEAT] {tid:18s}: n={len(df):6,d} | cpu={cpu_sec:5.2f}s | bge_uniq={len(all_need):6,d} "
            f"(reuse {rec['bge_m3_reuse_ratio']:5.1f}x) | bge_gpu={gpu_sec:5.2f}s ({rec['bge_m3_ms_per_item']:.3f} ms/item)",
            flush=True,
        )

    tot_gpu = round(sum(r["bge_m3_gpu_card_sec"] for r in cost_summary), 3)
    tot_cpu = round(sum(r["cpu_lexical_sec"] for r in cost_summary), 3)
    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "biodex_max_slice": args.biodex_max_slice,
        "bge_m3_dir": str(bge_dir),
        "bge_m3_load_sec": round(encoder.load_sec, 3),
        "total_bge_m3_gpu_card_sec": tot_gpu,
        "total_cpu_lexical_sec": tot_cpu,
        "by_task": cost_summary,
    }
    (feat_dir / "feature_cost_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "event_type": "feature_extraction_bge_m3",
            "model": "BAAI/bge-m3",
            "gpu_ids": [args.gpu],
            "tp": 1,
            "load_sec": round(encoder.load_sec, 3),
            "gpu_card_sec": round(encoder.load_sec + tot_gpu, 3),
            "cpu_sec": tot_cpu,
            "biodex_max_slice": args.biodex_max_slice,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }) + "\n")
    print(f"[DONE] Features written to {feat_dir} | total BGE-M3 GPU={tot_gpu:.2f}s (+{encoder.load_sec:.2f}s load), CPU={tot_cpu:.2f}s", flush=True)


if __name__ == "__main__":
    main()
