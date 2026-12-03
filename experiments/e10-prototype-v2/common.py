"""Core durable utilities, strict D-only / sealed-holdout guards, clients, and metrics for E10."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

EXP_DIR = Path(__file__).resolve().parent
CONFIG = json.loads((EXP_DIR / "config.json").read_text(encoding="utf-8"))
REPO_ROOT = Path(CONFIG["paths"]["repo_root"])
ARCHIVE_SCRATCH = Path(CONFIG["paths"]["archive_scratch"])
RUN_DIR = Path(CONFIG["paths"]["run_dir"])
CACHE_ROOT = RUN_DIR / "cache"
SEALED_HOLDOUT_PATH = Path(CONFIG["paths"]["sealed_holdout_manifest"])
CLOUD_LEDGER_PATH = Path(CONFIG["paths"]["cloud_ledger"])

sys.path.insert(0, str(REPO_ROOT / "experiments" / "e07-operator-zoo"))
from src.data import (  # noqa: E402
    PLACEHOLDER_RE,
    extract_filter_columns,
    extract_join_columns,
    format_record_fields,
    get_query_filter_labels,
    get_query_join_labels,
    load_queries,
    load_slice,
)


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("X-goog-api-key")
GEMINI_ENDPOINT = os.environ.get(
    "GEMINI_DECISION_ENDPOINT",
    "https://generativelanguage.googleapis.com/v1beta/decisions",
)
GEMINI_MODEL = os.environ.get("GEMINI_DECISION_MODEL", "gemini-decision-1")
GEMINI_PROXY = os.environ.get("GEMINI_PROXY", "http://127.0.0.1:10809")


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_seed(*parts: Any) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") % (2**31 - 1)


_SPLITS_CACHE: dict[str, Any] | None = None
_SEALED_CACHE: dict[str, Any] | None = None


def load_frozen_splits() -> dict[str, Any]:
    global _SPLITS_CACHE
    if _SPLITS_CACHE is None:
        _SPLITS_CACHE = json.loads(
            Path(CONFIG["paths"]["frozen_splits"]).read_text(encoding="utf-8")
        )
    return _SPLITS_CACHE


def _load_sealed_holdout() -> dict[str, Any] | None:
    global _SEALED_CACHE
    if _SEALED_CACHE is None and SEALED_HOLDOUT_PATH.exists():
        _SEALED_CACHE = json.loads(SEALED_HOLDOUT_PATH.read_text(encoding="utf-8"))
    return _SEALED_CACHE


def assert_d_only(
    qid: str,
    doc_ids: list[str] | set[str] | None = None,
    table_key: str | None = None,
) -> None:
    """Hard guard: physically block any access to old V queries, old V doc_ids, or sealed fresh holdout."""
    splits = load_frozen_splits()
    if qid in set(splits["val_queries"]):
        raise RuntimeError(f"STRICT D-ONLY VIOLATION: {qid} is in frozen val_queries!")
    if qid not in set(splits["dev_queries"]):
        raise RuntimeError(f"STRICT D-ONLY VIOLATION: {qid} is NOT in frozen dev_queries!")

    sealed = _load_sealed_holdout()
    if sealed is not None:
        if qid in set(sealed.get("holdout_queries", [])):
            raise RuntimeError(f"SEALED HOLDOUT VIOLATION: {qid} is in sealed fresh holdout!")
        if doc_ids is not None:
            sealed_ids = set(sealed.get("all_holdout_doc_ids", []))
            hit = set(doc_ids) & sealed_ids
            if hit:
                raise RuntimeError(
                    f"SEALED HOLDOUT VIOLATION: {len(hit)} doc_ids overlap sealed fresh holdout!"
                )

    if doc_ids is not None:
        id_set = set(doc_ids)
        if table_key is not None:
            v_ids = set(splits["doc_ids"][table_key].get("V", []))
            d_ids = set(splits["doc_ids"][table_key].get("D", []))
            bad = id_set & v_ids
            if bad:
                raise RuntimeError(
                    f"STRICT D-ONLY VIOLATION: {len(bad)} doc_ids in {table_key} belong to old V!"
                )
            outside = id_set - d_ids
            if outside:
                raise RuntimeError(
                    f"STRICT D-ONLY VIOLATION: {len(outside)} doc_ids not in {table_key} D!"
                )
        else:
            for tk, d in splits["doc_ids"].items():
                bad = id_set & set(d.get("V", []))
                if bad:
                    raise RuntimeError(
                        f"STRICT D-ONLY VIOLATION: {len(bad)} doc_ids overlap old V of {tk}!"
                    )


def get_d_subsplits(table_key: str, seed: int = CONFIG["seed"]) -> dict[str, list[str]]:
    """Deterministic entity-disjoint 50/50 split of D entities into D-explore and D-confirm.
    Groups by deterministic hash so no entity ever crosses between D-explore and D-confirm.
    """
    splits = load_frozen_splits()
    d_ids = list(splits["doc_ids"][table_key]["D"])
    # Guard: ensure zero overlap with V
    v_ids = set(splits["doc_ids"][table_key].get("V", []))
    assert not (set(d_ids) & v_ids), f"Corrupt splits in {table_key}"
    # Deterministic shuffle using SHA-256 derived seed
    rng = np.random.default_rng(derive_seed("d_subsplit", table_key, seed))
    perm = list(rng.permutation(len(d_ids)))
    shuffled = [d_ids[i] for i in perm]
    mid = len(shuffled) // 2
    return {
        "D-explore": shuffled[:mid],
        "D-confirm": shuffled[mid:],
        "D-all": d_ids,
    }


def _table_parquet(tbl: str) -> str:
    return "reviews_sf1000" if tbl in ("reviews_sf1000_cap2000", "reviews_sf1000_full") else tbl


def _split_table_key(tbl: str, use_full_reviews: bool = False) -> str:
    if tbl == "reviews_sf1000":
        return "reviews_sf1000_full" if use_full_reviews else "reviews_sf1000_cap2000"
    return tbl


def load_d_query_items(
    qid: str,
    subsplit: str = "D-explore",  # "D-explore" | "D-confirm" | "D-all"
    max_filter: int | None = None,
    max_left: int | None = None,
    max_right: int | None = None,
    use_full_reviews: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load strictly D-only query items with full structured metadata for B0 & operators."""
    assert subsplit in ("D-explore", "D-confirm", "D-all"), f"Invalid subsplit {subsplit}"
    assert_d_only(qid)
    qs = load_queries()
    q = qs[qid]
    is_join = (q.get("op") == "join") or (q.get("right_table") is not None)

    items: list[dict[str, Any]] = []
    if not is_join:
        ltbl = q["left_table"]
        sp_key = _split_table_key(ltbl, use_full_reviews=use_full_reviews)
        dids = get_d_subsplits(sp_key)[subsplit]
        if max_filter is not None:
            dids = dids[:max_filter]
        assert_d_only(qid, dids, sp_key)

        df = load_slice(_table_parquet(ltbl))
        df = df[df["doc_id"].isin(set(dids))].copy()
        row_map = {r["doc_id"]: r for _, r in df.iterrows()}
        lbl_df = get_query_filter_labels(qid, dids)
        lbl_map = dict(zip(lbl_df["doc_id"], lbl_df["label"].astype(int)))
        cols = extract_filter_columns(q)
        cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1).split('.')[-1]}]", q["filter"])

        for did in dids:
            if did not in row_map or did not in lbl_map:
                continue
            row = row_map[did]
            rec_txt = format_record_fields(cols, row)
            items.append({
                "item_id": did,
                "left_id": did,
                "right_id": None,
                "cluster": str(row.get("parent_asin") or did),
                "label": int(lbl_map[did]),
                "is_join": False,
                "cond": cond,
                "cols": cols,
                "rec_text": rec_txt,
                "char_len": len(rec_txt),
                "raw_row": {c: row[c] for c in cols},
            })
    else:
        ltbl, rtbl = q["left_table"], q["right_table"]
        lk = _split_table_key(ltbl, use_full_reviews=use_full_reviews)
        rk = _split_table_key(rtbl, use_full_reviews=use_full_reviews)
        l_dids = get_d_subsplits(lk)[subsplit]
        r_dids = get_d_subsplits(rk)[subsplit]
        if max_left is not None:
            l_dids = l_dids[:max_left]
        if max_right is not None:
            r_dids = r_dids[:max_right]
        assert_d_only(qid, l_dids, lk)
        assert_d_only(qid, r_dids, rk)

        ldf = load_slice(_table_parquet(ltbl))
        ldf = ldf[ldf["doc_id"].isin(set(l_dids))].copy()
        lmap = {r["doc_id"]: r for _, r in ldf.iterrows()}
        rdf = load_slice(_table_parquet(rtbl))
        rdf = rdf[rdf["doc_id"].isin(set(r_dids))].copy()
        rmap = {r["doc_id"]: r for _, r in rdf.iterrows()}
        lbl_df = get_query_join_labels(qid, l_dids, r_dids)
        lbl_map = {(r["left_doc_id"], r["right_doc_id"]): int(r["label"]) for _, r in lbl_df.iterrows()}
        l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
        cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])
        self_join = (ltbl == rtbl)

        for ld in l_dids:
            if ld not in lmap:
                continue
            lrow = lmap[ld]
            l_txt = format_record_fields(l_cols, lrow, prefix=f"{l_alias}.")
            for rd in r_dids:
                if self_join and ld == rd:
                    continue
                if rd not in rmap or (ld, rd) not in lbl_map:
                    continue
                rrow = rmap[rd]
                r_txt = format_record_fields(r_cols, rrow, prefix=f"{r_alias}.")
                pair_txt = f"[Left Record ({l_alias})]\n{l_txt}\n\n[Right Record ({r_alias})]\n{r_txt}"
                items.append({
                    "item_id": f"{ld}||{rd}",
                    "left_id": ld,
                    "right_id": rd,
                    "cluster": str(lrow.get("parent_asin") or ld),
                    "label": int(lbl_map[(ld, rd)]),
                    "is_join": True,
                    "cond": cond,
                    "l_alias": l_alias,
                    "l_cols": l_cols,
                    "r_alias": r_alias,
                    "r_cols": r_cols,
                    "l_text": l_txt,
                    "r_text": r_txt,
                    "rec_text": pair_txt,
                    "char_len": len(pair_txt),
                    "left_char_len": len(l_txt),
                    "right_char_len": len(r_txt),
                    "raw_left": {c: lrow[c] for c in l_cols},
                    "raw_right": {c: rrow[c] for c in r_cols},
                })
    return q, items


# ---------------------------------------------------------------------------
# Metrics, Calibration, Cluster Bootstrap
# ---------------------------------------------------------------------------

def optimal_tau(obj: dict[str, float]) -> float:
    r_tp = float(obj["R_TP"])
    l_fp = float(obj["L_FP"])
    l_fn = float(obj["L_FN"])
    return l_fp / (r_tp + l_fp + l_fn)


def per_item_utility(y_true: np.ndarray, y_pred: np.ndarray, obj: dict[str, float]) -> np.ndarray:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    u = np.zeros(len(y), dtype=float)
    u[(y == 1) & (p == 1)] = float(obj["R_TP"])
    u[(y == 0) & (p == 1)] = -float(obj["L_FP"])
    u[(y == 1) & (p == 0)] = -float(obj["L_FN"])
    return u


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
    obj: dict[str, float] | None = None,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-9, 1.0 - 1e-9)
    pred = (p >= threshold).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    brier = float(np.mean((p - y) ** 2))
    # 10-bin ECE
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < 9 else p <= bins[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(p[m].mean()) - float(y[m].mean()))
    res = {
        "n": int(len(y)),
        "pos": int(y.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": auc,
        "brier": brier,
        "ece": ece,
        "mean_p": float(p.mean()),
    }
    if obj is not None:
        tau = optimal_tau(obj)
        pred_tau = (p >= tau).astype(int)
        res["utility_at_tau"] = float(per_item_utility(y, pred_tau, obj).mean())
        res["utility_at_thr"] = float(per_item_utility(y, pred, obj).mean())
    return res


def cluster_bootstrap_ci(
    values_fn,
    clusters: list[str],
    n_boot: int = 1000,
    seed: int = CONFIG["seed"],
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Entity-clustered nonparametric bootstrap CI for any statistic fn(indices)."""
    cl_to_idx: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        cl_to_idx.setdefault(c, []).append(i)
    cl_keys = sorted(cl_to_idx.keys())
    cl_arrays = [np.asarray(cl_to_idx[k], dtype=int) for k in cl_keys]
    n_cl = len(cl_arrays)
    all_idx = np.arange(len(clusters), dtype=int)
    point = float(values_fn(all_idx))
    if n_cl <= 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_arrays[d] for d in draw])
        v = float(values_fn(idx))
        if not math.isnan(v):
            boots.append(v)
    if not boots:
        return point, float("nan"), float("nan")
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1.0 - alpha / 2))
    return point, lo, hi


def logit_arr(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def fit_platt(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Regularized 1D Platt scaling on logits (safe when y has 0 or 1 class)."""
    y_arr = np.asarray(y, dtype=int)
    if len(np.unique(y_arr)) < 2 or len(y_arr) < 4:
        pi = (float(y_arr.sum()) + 0.5) / (len(y_arr) + 1.0)
        return {"a": 1.0, "b": math.log(pi / (1.0 - pi)), "degenerate": 1.0}
    x = logit_arr(probs).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    lr.fit(x, y_arr)
    return {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0]), "degenerate": 0.0}


def apply_platt(probs: np.ndarray, cal: dict[str, float]) -> np.ndarray:
    z = cal["a"] * logit_arr(probs) + cal["b"]
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_isotonic(probs: np.ndarray, y: np.ndarray) -> IsotonicRegression | None:
    y_arr = np.asarray(y, dtype=float)
    if len(np.unique(y_arr)) < 2 or len(y_arr) < 6:
        return None
    ir = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
    ir.fit(np.asarray(probs, dtype=float), y_arr)
    return ir


def fit_empirical_tau(probs: np.ndarray, y: np.ndarray, obj: dict[str, float]) -> float:
    """Choose threshold directly maximizing empirical utility on calibration sample."""
    p = np.asarray(probs, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    cands = np.unique(np.concatenate([[0.0, 1.01], p]))
    best_t = optimal_tau(obj)
    best_u = -1e18
    for t in cands:
        u = float(per_item_utility(y_arr, (p >= t).astype(int), obj).mean())
        if u > best_u + 1e-12:
            best_u = u
            best_t = float(t)
    return best_t


# ---------------------------------------------------------------------------
# Cloud Budget Ledger & Clients
# ---------------------------------------------------------------------------

def load_cloud_ledger() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if CLOUD_LEDGER_PATH.exists():
        return json.loads(CLOUD_LEDGER_PATH.read_text(encoding="utf-8"))
    return {
        "model": CONFIG["cloud_budget"]["model"],
        "hard_cap_live_input_tokens": CONFIG["cloud_budget"]["hard_cap_live_input_tokens"],
        "soft_stop_live_input_tokens": CONFIG["cloud_budget"]["soft_stop_live_input_tokens"],
        "cumulative_live_calls": 0,
        "cumulative_cache_hits": 0,
        "cumulative_live_input_tokens": 0,
        "batches": [],
    }


def record_cloud_batch(
    tag: str,
    live_calls: int,
    cache_hits: int,
    live_input_tokens: int,
    wall_s: float,
) -> dict[str, Any]:
    ledger = load_cloud_ledger()
    ledger["cumulative_live_calls"] += int(live_calls)
    ledger["cumulative_cache_hits"] += int(cache_hits)
    ledger["cumulative_live_input_tokens"] += int(live_input_tokens)
    ledger["batches"].append({
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tag": tag,
        "live_calls": int(live_calls),
        "cache_hits": int(cache_hits),
        "live_input_tokens": int(live_input_tokens),
        "wall_s": round(float(wall_s), 2),
        "cum_live_input_tokens": ledger["cumulative_live_input_tokens"],
    })
    tmp = CLOUD_LEDGER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CLOUD_LEDGER_PATH)
    return ledger


class DurableGeminiDMClient:
    """Cloud DM client: checks archived 77k cache READ-ONLY first, then E10 durable cache,
    enforces 24M soft stop / 30M hard cap on cumulative live input tokens, logs every batch."""

    def __init__(self, concurrency: int = 10):
        self.sem = asyncio.Semaphore(concurrency)
        self.ro_cache_dir = ARCHIVE_SCRATCH / "op01_explore/results/gemini_dm/cache"
        self.rw_cache_dir = CACHE_ROOT / "gemini_dm"
        self.rw_cache_dir.mkdir(parents=True, exist_ok=True)
        self.hard_cap = int(CONFIG["cloud_budget"]["hard_cap_live_input_tokens"])
        self.soft_stop = int(CONFIG["cloud_budget"]["soft_stop_live_input_tokens"])

    def _key(self, payload: dict[str, Any]) -> str:
        return sha256_json({"endpoint": GEMINI_ENDPOINT, "payload": payload})

    def _lookup_cache(self, key: str) -> dict[str, Any] | None:
        for d in (self.rw_cache_dir, self.ro_cache_dir):
            p = d / f"{key}.json"
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
        return None

    def count_cached(self, payloads: list[dict[str, Any]]) -> tuple[int, int]:
        hits = sum(1 for p in payloads if self._lookup_cache(self._key(p)) is not None)
        return hits, len(payloads) - hits

    async def run_batch(
        self,
        payloads: list[dict[str, Any]],
        tag: str,
        allow_live: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        ledger = load_cloud_ledger()
        cum_toks = int(ledger["cumulative_live_input_tokens"])
        if allow_live and cum_toks >= self.soft_stop:
            raise RuntimeError(
                f"CLOUD BUDGET SOFT STOP ({self.soft_stop:,} tokens) REACHED: cum={cum_toks:,}. "
                "Stop adding new cloud experiments and continue local-only!"
            )

        t0 = time.perf_counter()
        results: list[dict[str, Any] | None] = [None] * len(payloads)
        missing_idx: list[int] = []
        cache_hits = 0
        for i, p in enumerate(payloads):
            cached = self._lookup_cache(self._key(p))
            if cached is not None:
                results[i] = cached
                cache_hits += 1
            else:
                missing_idx.append(i)

        live_calls = 0
        live_tokens = 0
        if missing_idx:
            if not allow_live:
                raise RuntimeError(f"Cache miss ({len(missing_idx)}) with allow_live=False for {tag}")
            if not GEMINI_API_KEY:
                raise RuntimeError("Missing GEMINI_API_KEY in environment / .env")

            lock = asyncio.Lock()

            async def call_one(client: httpx.AsyncClient, idx: int) -> None:
                nonlocal live_calls, live_tokens, cum_toks
                payload = payloads[idx]
                key = self._key(payload)
                # Double check cache
                cached = self._lookup_cache(key)
                if cached is not None:
                    results[idx] = cached
                    return
                async with self.sem:
                    async with lock:
                        if cum_toks + live_tokens >= self.hard_cap:
                            raise RuntimeError(
                                f"CLOUD BUDGET HARD CAP ({self.hard_cap:,}) REACHED!"
                            )
                    last_err: Exception | None = None
                    for attempt in range(5):
                        ts = time.perf_counter()
                        try:
                            r = await client.post(
                                GEMINI_ENDPOINT,
                                json=payload,
                                headers={
                                    "X-goog-api-key": GEMINI_API_KEY,
                                    "Content-Type": "application/json",
                                },
                            )
                            if r.status_code in (429, 500, 502, 503, 504):
                                await asyncio.sleep(1.5 * (attempt + 1))
                                continue
                            r.raise_for_status()
                            body = r.json()
                            rec = {"body": body, "latency_s": time.perf_counter() - ts}
                            cpath = self.rw_cache_dir / f"{key}.json"
                            tmp = cpath.with_suffix(".tmp")
                            tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                            tmp.replace(cpath)
                            usage = body.get("usage", {})
                            toks = int(
                                usage.get(
                                    "total_input_tokens",
                                    usage.get("totalInputTokens", usage.get("total_tokens", 0)),
                                )
                            )
                            async with lock:
                                live_calls += 1
                                live_tokens += toks
                            results[idx] = rec
                            return
                        except Exception as exc:
                            last_err = exc
                            await asyncio.sleep(1.5 * (attempt + 1))
                    raise RuntimeError(f"GeminiDM failed: {type(last_err).__name__}: {last_err}")

            async with httpx.AsyncClient(proxy=GEMINI_PROXY or None, timeout=60.0) as client:
                await asyncio.gather(*[call_one(client, i) for i in missing_idx])

        wall_s = time.perf_counter() - t0
        updated = record_cloud_batch(tag, live_calls, cache_hits, live_tokens, wall_s)
        stats = {
            "tag": tag,
            "n": len(payloads),
            "live_calls": live_calls,
            "cache_hits": cache_hits,
            "live_input_tokens": live_tokens,
            "cum_live_input_tokens": updated["cumulative_live_input_tokens"],
            "wall_s": wall_s,
        }
        return [r for r in results if r is not None], stats


def parse_dm_noul(rec: dict[str, Any], qname: str = "verdict") -> tuple[float, int]:
    body = rec["body"]
    ans = body["answers"][qname]
    nv = ans["noul"]
    p_true = float(nv["probability"] if isinstance(nv, dict) else nv)
    usage = body.get("usage", {})
    toks = int(
        usage.get("total_input_tokens", usage.get("totalInputTokens", usage.get("total_tokens", 0)))
    )
    return p_true, toks


def extract_label_probs(
    top_logprobs: dict[str, float], pos_labels: list[str], neg_labels: list[str]
) -> tuple[float, float]:
    """Compute normalized P(pos | pos or neg) and raw probability mass from top_logprobs."""
    pos_set = {x.upper() for x in pos_labels}
    neg_set = {x.upper() for x in neg_labels}
    p_pos = 0.0
    p_neg = 0.0
    for tok, lp in (top_logprobs or {}).items():
        clean = tok.strip().upper()
        if clean in pos_set:
            p_pos += math.exp(float(lp))
        elif clean in neg_set:
            p_neg += math.exp(float(lp))
    mass = p_pos + p_neg
    if mass > 0:
        return p_pos / mass, mass
    return 0.5, 0.0


class DurableSGLangClient:
    """Async local SGLang client (trust_env=False) checking archived cache read-only first."""

    def __init__(self, concurrency: int = 24, use_cache: bool = True):
        self.endpoint = CONFIG["local_models"]["qwen35_9b"]["endpoint"]
        self.model = CONFIG["local_models"]["qwen35_9b"]["served_model"]
        self.sem = asyncio.Semaphore(concurrency)
        self.use_cache = use_cache
        self.ro_cache_dir = ARCHIVE_SCRATCH / "zoo_common/cache/qwen35_9b"
        self.rw_cache_dir = CACHE_ROOT / "qwen35_9b"
        self.rw_cache_dir.mkdir(parents=True, exist_ok=True)
        self.live_calls = 0
        self.cache_hits = 0

    def _lookup(self, key: str) -> dict[str, Any] | None:
        if not self.use_cache:
            return None
        for d in (self.rw_cache_dir, self.ro_cache_dir):
            p = d / f"{key}.json"
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
        return None

    async def complete_one(
        self,
        client: httpx.AsyncClient,
        prompt: str,
        max_tokens: int = 1,
        logprobs: int = 20,
        temperature: float = 0.0,
        cache_tag: str = "",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "logprobs": logprobs,
        }
        key = sha256_json({"ep": self.endpoint, "tag": cache_tag, "payload": payload})
        cached = self._lookup(key)
        if cached is not None:
            self.cache_hits += 1
            return cached

        async with self.sem:
            cached = self._lookup(key)
            if cached is not None:
                self.cache_hits += 1
                return cached
            self.live_calls += 1
            t0 = time.perf_counter()
            r = await client.post(self.endpoint, json=payload)
            r.raise_for_status()
            body = r.json()
            dt = time.perf_counter() - t0
            ch = body["choices"][0]
            lp_list = (ch.get("logprobs") or {}).get("top_logprobs") or [{}]
            usage = body.get("usage", {})
            cached_toks = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
            rec = {
                "text": ch.get("text", ""),
                "top_logprobs": lp_list[0] if lp_list else {},
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "cached_tokens": int(cached_toks),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "latency_s": dt,
            }
            if self.use_cache:
                cpath = self.rw_cache_dir / f"{key}.json"
                tmp = cpath.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                tmp.replace(cpath)
            return rec

    async def run_batch(
        self,
        prompts: list[str],
        max_tokens: int = 1,
        logprobs: int = 20,
        cache_tag: str = "",
    ) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        async with httpx.AsyncClient(trust_env=False, timeout=120.0) as client:
            res = await asyncio.gather(
                *[
                    self.complete_one(
                        client, p, max_tokens=max_tokens, logprobs=logprobs, cache_tag=cache_tag
                    )
                    for p in prompts
                ]
            )
        return res, time.perf_counter() - t0


def embed_texts_durable(
    texts: list[str],
    batch_size: int = 32,
) -> tuple[np.ndarray, int, float]:
    """Fetch normalized embeddings from local vLLM Qwen3-Embedding-8B (trust_env=False)."""
    ep = CONFIG["local_models"]["qwen3_embed_8b"]["endpoint"]
    model = CONFIG["local_models"]["qwen3_embed_8b"]["served_model"]
    ro_dir = ARCHIVE_SCRATCH / "zoo_common/cache/qwen3_embed_8b"
    rw_dir = CACHE_ROOT / "qwen3_embed_8b"
    rw_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    vecs: list[list[float] | None] = [None] * len(texts)
    missing_idx: list[int] = []
    total_toks = 0

    for i, t in enumerate(texts):
        k = sha256_json({"model": model, "text": t})
        hit = None
        for d in (rw_dir, ro_dir):
            cp = d / f"{k}.json"
            if cp.exists():
                hit = json.loads(cp.read_text(encoding="utf-8"))
                break
        if hit is not None:
            vecs[i] = hit["embedding"]
            total_toks += int(hit.get("tokens", 0))
        else:
            missing_idx.append(i)

    if missing_idx:
        with httpx.Client(trust_env=False, timeout=120.0) as client:
            for start in range(0, len(missing_idx), batch_size):
                idxs = missing_idx[start : start + batch_size]
                batch_t = [texts[i] for i in idxs]
                r = client.post(ep, json={"model": model, "input": batch_t})
                r.raise_for_status()
                body = r.json()
                b_toks = int(body.get("usage", {}).get("prompt_tokens", 0))
                avg_tok = max(1, b_toks // max(1, len(idxs)))
                for item, orig_i in zip(body["data"], idxs):
                    emb = item["embedding"]
                    vecs[orig_i] = emb
                    total_toks += avg_tok
                    k = sha256_json({"model": model, "text": texts[orig_i]})
                    cp = rw_dir / f"{k}.json"
                    tmp = cp.with_suffix(".tmp")
                    tmp.write_text(json.dumps({"embedding": emb, "tokens": avg_tok}), encoding="utf-8")
                    tmp.replace(cp)

    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.clip(norms, 1e-12, None)
    return arr, total_toks, time.perf_counter() - t0
