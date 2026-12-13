"""Persistent Layer-1 partition specifications, zero-label candidate assignments,
fast exact E17 group assembly, and dual-GPU BGE-M3 verification/materialization.

Designed for Stage 1 (§2.1) of Main2 expansion without modifying or invoking `system/`.
All persisted online/acquisition files (`specs.json`, `assignments/*.parquet`,
`observable_signatures.parquet`) are strictly zero-label.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCHEMA_VERSION = "main2-partitions-v1"
FORBIDDEN_LABELS = {"label", "y", "verdict", "gold", "pos_rate", "v_share", "prob_true"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_1d_id(feature: str, variant: str, n_buckets: int) -> str:
    v_short = "zero_quantile" if variant == "zero_bucket_then_quantile" else variant
    return f"{feature}__{v_short}__b{n_buckets}"


def canonical_2d_id(feat1: str, feat2: str, b1: int, b2: int) -> str:
    return f"{feat1}_x_{feat2}__{b1}x{b2}"


# ---------------------------------------------------------------------------
# 1D & 2D Partition Spec Fitting and Application (strictly zero-label)
# ---------------------------------------------------------------------------

def _assign_1d_raw(vals: np.ndarray, edges: list[float], has_zero: bool) -> np.ndarray:
    out = np.full(len(vals), -1, dtype=np.int32)
    vm = np.isfinite(vals)
    if not vm.any():
        return out
    va = vals[vm]
    if has_zero and edges and edges[0] == 0.0:
        b = np.zeros(len(va), dtype=np.int32)
        pos = va > 0.0
        if pos.any():
            b[pos] = (np.searchsorted(edges[1:], va[pos], side="right") + 1).astype(np.int32) if len(edges) > 1 else 1
        out[vm] = b
    else:
        out[vm] = np.searchsorted(edges, va, side="right").astype(np.int32)
    return out


def fit_1d_spec(
    vals: np.ndarray,
    groups: np.ndarray | None,
    *,
    feature: str,
    n_buckets: int,
    variant: str,
    min_items: int = 1,
    min_groups: int = 1,
    zero_min_share: float = 0.05,
    fit_source: str = "cal_fitted",
) -> dict[str, Any]:
    """Fit a 1D cutpoint specification without reading any labels."""
    vals = np.asarray(vals, dtype=float)
    valid_mask = np.isfinite(vals)
    v_valid = vals[valid_mask]
    g_arr = np.asarray(groups, dtype=str) if groups is not None else np.arange(len(vals)).astype(str)

    base_meta = {
        "kind": "1d",
        "feature": feature,
        "variant": variant,
        "n_requested_buckets": int(n_buckets),
        "fit_source": fit_source,
        "min_items": int(min_items),
        "min_groups": int(min_groups),
        "zero_min_share": float(zero_min_share),
    }

    if len(v_valid) < max(2, min_items):
        return {**base_meta, "status": "degenerate", "degenerate_reason": "insufficient_valid_items", "n_actual_buckets": 0, "edges": [], "has_zero_bucket": False, "merges": 0}
    if float(np.std(v_valid)) < 1e-12:
        return {**base_meta, "status": "degenerate", "degenerate_reason": "constant_feature", "n_actual_buckets": 0, "edges": [], "has_zero_bucket": False, "merges": 0}

    zero_share = float((v_valid <= 0.0).mean())
    if variant == "zero_bucket_then_quantile":
        use_zero = (zero_share > 0.0) if zero_min_share <= 0.0 else (zero_share >= zero_min_share)
        if not use_zero and zero_min_share > 0.0 and zero_share == 0.0:
            # Record explicit degeneracy if caller requested distinct zero-bucket comparison on non-zero-inflated data
            return {**base_meta, "status": "degenerate", "degenerate_reason": "no_zero_values", "n_actual_buckets": 0, "edges": [], "has_zero_bucket": False, "merges": 0}
    else:
        use_zero = False

    if use_zero:
        nz = v_valid[v_valid > 0.0]
        if len(nz) == 0:
            return {**base_meta, "status": "degenerate", "degenerate_reason": "all_values_non_positive", "n_actual_buckets": 0, "edges": [], "has_zero_bucket": False, "merges": 0}
        if len(nz) < min_items or n_buckets <= 2:
            edges = [0.0]
        else:
            qs = np.linspace(0.0, 1.0, n_buckets)[1:-1]
            q_edges = sorted({float(np.quantile(nz, q)) for q in qs if float(np.quantile(nz, q)) > 0.0})
            edges = [0.0] + q_edges
    else:
        qs = np.linspace(0.0, 1.0, n_buckets + 1)[1:-1]
        edges = sorted({float(np.quantile(v_valid, q)) for q in qs})

    has_zero = bool(use_zero and edges and edges[0] == 0.0)
    merges = 0
    while len(edges) > 0:
        b_fit = _assign_1d_raw(vals, edges, has_zero)
        uniq_b = sorted(int(b) for b in np.unique(b_fit) if b >= 0)
        if len(uniq_b) < 2:
            return {
                **base_meta,
                "status": "degenerate",
                "degenerate_reason": "collapsed_to_single_bucket_ties",
                "n_actual_buckets": 0,
                "edges": [],
                "has_zero_bucket": False,
                "merges": merges,
            }
        bad = []
        for b in uniq_b:
            mask = b_fit == b
            cnt = int(mask.sum())
            gcnt = len(np.unique(g_arr[mask]))
            if cnt < min_items or gcnt < min_groups:
                bad.append(b)
        if not bad:
            break
        b0 = bad[0]
        drop_idx = min(b0, len(edges) - 1)
        edges.pop(drop_idx)
        merges += 1
        if drop_idx == 0 and has_zero:
            has_zero = False

    b_fit = _assign_1d_raw(vals, edges, has_zero)
    uniq_b = sorted(int(b) for b in np.unique(b_fit) if b >= 0)
    if len(uniq_b) < 2:
        return {
            **base_meta,
            "status": "degenerate",
            "degenerate_reason": f"collapsed_under_min_support(items>={min_items},groups>={min_groups})",
            "n_actual_buckets": 0,
            "edges": [],
            "has_zero_bucket": False,
            "merges": merges,
        }

    # Build contiguous remap if duplicate/empty internal slots occurred
    raw_slots = len(edges) + 1
    slot_counts = [int((b_fit == s).sum()) for s in range(raw_slots)]
    slot_map: list[int] = []
    cur = 0
    for idx_s, cnt in enumerate(slot_counts):
        if cnt > 0:
            slot_map.append(cur)
            cur += 1
        else:
            # Map empty internal slot to nearest active bucket
            slot_map.append(max(0, cur - 1))
    n_actual = cur
    if n_actual < 2:
        return {**base_meta, "status": "degenerate", "degenerate_reason": "fewer_than_2_nonempty_slots", "n_actual_buckets": 0, "edges": [], "has_zero_bucket": False, "merges": merges}

    return {
        **base_meta,
        "status": "ok",
        "degenerate_reason": None,
        "has_zero_bucket": has_zero,
        "edges": [float(e) for e in edges],
        "slot_map": slot_map,
        "n_actual_buckets": int(n_actual),
        "merges": int(merges),
    }


def wrap_e16_1d_spec(
    e16_spec: dict[str, Any],
    *,
    feature: str,
    variant: str,
    n_buckets: int,
) -> dict[str, Any]:
    edges = [float(e) for e in e16_spec["edges"]]
    n_actual = int(e16_spec["n_actual_buckets"])
    raw_slots = len(edges) + 1
    slot_map = list(range(raw_slots)) if raw_slots == n_actual else [min(i, n_actual - 1) for i in range(raw_slots)]
    return {
        "kind": "1d",
        "feature": feature,
        "variant": variant,
        "n_requested_buckets": int(n_buckets),
        "fit_source": "e16_frozen_cal",
        "status": "ok",
        "degenerate_reason": None,
        "has_zero_bucket": bool(e16_spec["has_zero_bucket"]),
        "edges": edges,
        "slot_map": slot_map,
        "n_actual_buckets": n_actual,
        "merges": max(0, int(n_buckets) - n_actual),
    }


def fit_2d_spec(
    df_fit: pd.DataFrame,
    spec1: dict[str, Any],
    spec2: dict[str, Any],
    *,
    grid_shape: tuple[int, int],
    cell_min_items: int = 20,
    fit_source: str = "cal_fitted",
) -> dict[str, Any]:
    """Combine two fitted 1D specs into a 2D Cartesian grid and merge undersized cells deterministically."""
    feat1, feat2 = spec1["feature"], spec2["feature"]
    b1_req, b2_req = int(grid_shape[0]), int(grid_shape[1])
    base_meta = {
        "kind": "2d",
        "feat1": feat1,
        "feat2": feat2,
        "grid_requested": [b1_req, b2_req],
        "n_requested_buckets": b1_req * b2_req,
        "fit_source": fit_source,
        "cell_min_items": int(cell_min_items),
    }
    if spec1.get("status") != "ok" or spec2.get("status") != "ok":
        return {
            **base_meta,
            "status": "degenerate",
            "degenerate_reason": f"marginal_degenerate({spec1.get('status')},{spec2.get('status')})",
            "n_actual_buckets": 0,
        }

    idx1 = apply_spec(df_fit, spec1)
    idx2 = apply_spec(df_fit, spec2)
    k1 = int(spec1["n_actual_buckets"])
    k2 = int(spec2["n_actual_buckets"])
    valid = (idx1 >= 0) & (idx2 >= 0)
    raw = np.where(valid, idx1 * k2 + idx2, -1)

    total_cells = k1 * k2
    counts = [int((raw == c).sum()) for c in range(total_cells)]

    # Deterministic cell merging: within each idx1 row, merge cells with < cell_min_items into adjacent idx2 neighbor;
    # if an entire idx1 row still has < cell_min_items, merge into adjacent idx1 row.
    parent = list(range(total_cells))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merges = 0
    # Pass 1: within-row merging along axis 2
    for r in range(k1):
        row_cells = [r * k2 + c for c in range(k2)]
        while True:
            groups_in_row: dict[int, int] = {}
            order_roots: list[int] = []
            for cell in row_cells:
                rt = find(cell)
                if rt not in groups_in_row:
                    order_roots.append(rt)
                    groups_in_row[rt] = 0
                groups_in_row[rt] += counts[cell]
            if len(order_roots) <= 1:
                break
            bad_pos = [i for i, rt in enumerate(order_roots) if groups_in_row[rt] < cell_min_items]
            if not bad_pos:
                break
            i0 = bad_pos[0]
            target_i = i0 + 1 if i0 == 0 else i0 - 1
            parent[order_roots[i0]] = order_roots[target_i]
            merges += 1

    # Pass 2: cross-row merging if an entire row root is still < cell_min_items
    while True:
        root_counts: dict[int, int] = {}
        order_roots = []
        for cell in range(total_cells):
            rt = find(cell)
            if rt not in root_counts:
                order_roots.append(rt)
                root_counts[rt] = 0
            root_counts[rt] += counts[cell]
        if len(order_roots) <= 1:
            break
        bad_pos = [i for i, rt in enumerate(order_roots) if root_counts[rt] < cell_min_items]
        if not bad_pos:
            break
        i0 = bad_pos[0]
        target_i = i0 + 1 if i0 == 0 else i0 - 1
        parent[order_roots[i0]] = order_roots[target_i]
        merges += 1

    final_roots: dict[int, int] = {}
    cell_map: list[int] = []
    for cell in range(total_cells):
        rt = find(cell)
        if rt not in final_roots:
            final_roots[rt] = len(final_roots)
        cell_map.append(final_roots[rt])

    n_actual = len(final_roots)
    if n_actual < 2:
        return {
            **base_meta,
            "status": "degenerate",
            "degenerate_reason": "collapsed_2d_cells_under_min_support",
            "n_actual_buckets": 0,
        }

    return {
        **base_meta,
        "status": "ok",
        "degenerate_reason": None,
        "spec1": spec1,
        "spec2": spec2,
        "k1": k1,
        "k2": k2,
        "cell_map": cell_map,
        "n_actual_buckets": n_actual,
        "merges": merges,
    }


def apply_spec(df_feat: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    """Apply a serialized single, 1D, or 2D spec to a feature DataFrame -> int16 bucket IDs (-1 for missing/degenerate)."""
    if spec.get("status") != "ok":
        return np.full(len(df_feat), -1, dtype=np.int16)
    kind = spec["kind"]
    if kind == "single":
        return np.zeros(len(df_feat), dtype=np.int16)
    if kind == "1d":
        vals = df_feat[spec["feature"]].to_numpy(dtype=float)
        raw = _assign_1d_raw(vals, spec["edges"], bool(spec["has_zero_bucket"]))
        slot_map = np.asarray(spec.get("slot_map") or list(range(len(spec["edges"]) + 1)), dtype=np.int16)
        out = np.full(len(df_feat), -1, dtype=np.int16)
        vm = raw >= 0
        out[vm] = slot_map[np.minimum(raw[vm], len(slot_map) - 1)]
        return out
    if kind == "2d":
        b1 = apply_spec(df_feat, spec["spec1"]).astype(np.int32)
        b2 = apply_spec(df_feat, spec["spec2"]).astype(np.int32)
        k2 = int(spec["k2"])
        cell_map = np.asarray(spec["cell_map"], dtype=np.int16)
        out = np.full(len(df_feat), -1, dtype=np.int16)
        vm = (b1 >= 0) & (b2 >= 0)
        raw_cell = b1[vm] * k2 + b2[vm]
        out[vm] = cell_map[raw_cell]
        return out
    raise ValueError(f"Unsupported spec kind: {kind!r}")


# ---------------------------------------------------------------------------
# Fast Exact E17 Group Assembly (4,000x faster than repeated JSON parsing)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PrecomputedSplitGrouping:
    """Pre-sorted split arrays so exact E17 group assembly runs in <1 ms per bucket scheme."""
    n_items: int
    order_indices: np.ndarray          # permutation from original split DataFrame -> canonical (shared_key, rank_key) order
    shared_entity_codes: np.ndarray    # int32 code per sorted item (all 0 for filter; distinct per (group_id, shared_hash) for join)
    shared_lens: np.ndarray            # int32 rendered shared-side char len per sorted item
    member_lens: np.ndarray            # int32 rendered member-side char len per sorted item
    labels_sorted: np.ndarray          # int8 (-1 = unknown, 0 = neg, 1 = pos) per sorted item
    char_budget: int
    short_member_side: bool

    @classmethod
    def build(
        cls,
        tmeta: dict[str, Any],
        df_split: pd.DataFrame,
        *,
        sides: dict[str, Any],
        seed: int,
        max_prefill_tokens: int,
    ) -> PrecomputedSplitGrouping:
        sl = import_module("experiments.e17-operator-structure.src.slices")
        st = import_module("experiments.e17-operator-structure.src.structures")

        shared_alias = sides["shared_alias"]
        member_alias = sides["member_alias"]
        char_budget = sl._prefill_char_budget(max_prefill_tokens)

        n = len(df_split)
        cids = df_split["candidate_id"].astype(str).tolist()
        gids = df_split["group_id"].astype(str).tolist()
        raws = df_split["inputs_json"].astype(str).tolist()
        lbl_series = df_split["label"]
        raw_labels = np.array([-1 if pd.isna(v) else int(v) for v in lbl_series], dtype=np.int8)

        sort_tuples: list[tuple[str, str, str, int]] = []
        s_lens = np.zeros(n, dtype=np.int32)
        m_lens = np.empty(n, dtype=np.int32)

        shared_len_cache: dict[str, int] = {}
        for i in range(n):
            inp = json.loads(raws[i])
            rk = sl.stable_rank(seed, cids[i])
            m_lens[i] = st.rendered_side_len(tmeta, member_alias, inp[member_alias])
            if shared_alias is None:
                sort_tuples.append(("", "", rk, i))
            else:
                sh_json = json.dumps(inp[shared_alias], sort_keys=True)
                sh_hash = sl.stable_hash(sh_json)
                if sh_hash not in shared_len_cache:
                    shared_len_cache[sh_hash] = st.rendered_side_len(tmeta, shared_alias, inp[shared_alias])
                s_lens[i] = shared_len_cache[sh_hash]
                sort_tuples.append((gids[i], sh_hash, rk, i))

        sort_tuples.sort(key=lambda x: (x[0], x[1], x[2]))
        order = np.array([x[3] for x in sort_tuples], dtype=np.int32)

        codes = np.zeros(n, dtype=np.int32)
        if shared_alias is not None and n > 0:
            cur_code = 0
            prev_pair = (sort_tuples[0][0], sort_tuples[0][1])
            for pos_i in range(1, n):
                pair = (sort_tuples[pos_i][0], sort_tuples[pos_i][1])
                if pair != prev_pair:
                    cur_code += 1
                    prev_pair = pair
                codes[pos_i] = cur_code

        return cls(
            n_items=n,
            order_indices=order,
            shared_entity_codes=codes,
            shared_lens=s_lens[order],
            member_lens=m_lens[order],
            labels_sorted=raw_labels[order],
            char_budget=char_budget,
            short_member_side=bool(sides["short_member_side"]),
        )

    def summarize_buckets(
        self,
        buckets_orig: np.ndarray,
        *,
        k: int,
        probe_min_groups: int = 8,
        fallback_min_groups: int = 4,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Exact E17 group assembly summary over all buckets for a given k."""
        b_sorted = buckets_orig[self.order_indices]
        uniq_buckets = sorted(int(b) for b in np.unique(b_sorted) if b >= 0)

        per_bucket: list[dict[str, Any]] = []
        tot_multi_groups = 0
        tot_tail = 0
        tot_degraded = 0
        tot_known_multi_groups = 0
        tot_unknown_multi_groups = 0
        tot_empty = 0
        tot_single_pos = 0
        tot_multi_pos = 0
        tot_skip_empty = 0
        tot_skip_single = 0
        tot_known_tail = 0
        tot_known_multi_items = 0
        tot_nonempty_known_items = 0
        tot_multipos_known_items = 0
        small_lt8 = 0
        small_lt8_items = 0
        unprobed_lt4 = 0

        budget = self.char_budget
        codes = self.shared_entity_codes
        slens = self.shared_lens
        mlens = self.member_lens
        lbls = self.labels_sorted

        for b_id in uniq_buckets:
            idxs = np.flatnonzero(b_sorted == b_id)
            n_b = len(idxs)
            b_codes = codes[idxs]
            b_slens = slens[idxs]
            b_mlens = mlens[idxs]
            b_lbls = lbls[idxs]

            b_known_mask = b_lbls >= 0
            n_b_labeled = int(b_known_mask.sum())
            n_b_pos = int((b_lbls == 1).sum())

            b_multi_groups = 0
            b_tail = 0
            b_degraded = 0
            b_known_multi = 0
            b_unk_multi = 0
            b_empty = 0
            b_single = 0
            b_multi = 0
            b_skip_empty = 0
            b_skip_single = 0
            b_known_tail = 0
            b_known_multi_items = 0
            b_nonempty_known_items = 0
            b_multipos_known_items = 0

            # Partition contiguous runs of identical shared_entity_code
            if n_b > 0:
                breaks = np.flatnonzero(b_codes[1:] != b_codes[:-1]) + 1
                starts = np.concatenate(([0], breaks))
                ends = np.concatenate((breaks, [n_b]))
            else:
                starts = ends = np.empty(0, dtype=np.int32)

            for s_pos, e_pos in zip(starts, ends):
                sh_len = int(b_slens[s_pos])
                p = int(s_pos)
                e_int = int(e_pos)
                while p < e_int:
                    c_len = min(k, e_int - p)
                    degraded = False
                    while c_len > 2:
                        if sh_len + int(b_mlens[p : p + c_len].sum()) <= budget:
                            break
                        degraded = True
                        c_len //= 2
                    if degraded:
                        b_degraded += 1
                    chunk_lbls = b_lbls[p : p + c_len]
                    has_unk = bool(np.any(chunk_lbls < 0))
                    if c_len == 1:
                        b_tail += 1
                        if not has_unk:
                            b_known_tail += 1
                    else:
                        b_multi_groups += 1
                        if has_unk:
                            b_unk_multi += 1
                        else:
                            b_known_multi += 1
                            b_known_multi_items += c_len
                            pos_c = int(chunk_lbls.sum())
                            if pos_c == 0:
                                b_empty += 1
                                b_skip_empty += c_len
                            elif pos_c == 1:
                                b_single += 1
                                b_skip_single += c_len - 1
                                b_nonempty_known_items += c_len
                            else:
                                b_multi += 1
                                b_nonempty_known_items += c_len
                                b_multipos_known_items += c_len
                    p += c_len

            is_lt8 = b_multi_groups < probe_min_groups
            is_lt4 = b_multi_groups < fallback_min_groups
            if is_lt8:
                small_lt8 += 1
                small_lt8_items += n_b
            if is_lt4:
                unprobed_lt4 += 1

            tot_multi_groups += b_multi_groups
            tot_tail += b_tail
            tot_degraded += b_degraded
            tot_known_multi_groups += b_known_multi
            tot_unknown_multi_groups += b_unk_multi
            tot_empty += b_empty
            tot_single_pos += b_single
            tot_multi_pos += b_multi
            tot_skip_empty += b_skip_empty
            tot_skip_single += b_skip_single
            tot_known_tail += b_known_tail
            tot_known_multi_items += b_known_multi_items
            tot_nonempty_known_items += b_nonempty_known_items
            tot_multipos_known_items += b_multipos_known_items

            denom_b = b_known_multi_items + b_known_tail
            per_bucket.append({
                "bucket_id": b_id,
                "k": k,
                "n_items": n_b,
                "n_labeled": n_b_labeled,
                "n_pos": n_b_pos,
                "pos_rate": (n_b_pos / n_b_labeled) if n_b_labeled > 0 else float("nan"),
                "groups_multi": b_multi_groups,
                "tail_singletons": b_tail,
                "degraded_groups": b_degraded,
                "known_groups_multi": b_known_multi,
                "unknown_groups_multi": b_unk_multi,
                "empty_groups": b_empty,
                "single_pos_groups": b_single,
                "multi_pos_groups": b_multi,
                "skip_empty_items": b_skip_empty,
                "skip_single_items": b_skip_single,
                "skip_empty_rate": (b_skip_empty / denom_b) if denom_b > 0 else float("nan"),
                "skip_single_rate": (b_skip_single / denom_b) if denom_b > 0 else float("nan"),
                "is_small_lt8": is_lt8,
                "is_unprobed_lt4": is_lt4,
            })

        denom_known_items = tot_known_multi_items + tot_known_tail
        # Ideal zero-error call ratios on fully-labeled groups + known singletons (relative to S0 = 1 call/item):
        # S1: 1 group call per multi-group + all members of non-empty groups + 1 call per tail singleton
        # S2: 1 group call per multi-group + 1 witness confirmation per single-pos group + all members of multi-pos groups + 1 call per tail singleton
        ideal_s1_calls = tot_known_multi_groups + tot_nonempty_known_items + tot_known_tail
        ideal_s2_calls = tot_known_multi_groups + tot_single_pos + tot_multipos_known_items + tot_known_tail

        agg = {
            "k": k,
            "groups_multi": tot_multi_groups,
            "tail_singletons": tot_tail,
            "tail_item_share": tot_tail / max(1, self.n_items),
            "degraded_groups": tot_degraded,
            "known_groups_multi": tot_known_multi_groups,
            "unknown_groups_multi": tot_unknown_multi_groups,
            "known_group_item_denom": denom_known_items,
            "empty_groups": tot_empty,
            "single_pos_groups": tot_single_pos,
            "multi_pos_groups": tot_multi_pos,
            "skip_empty_items": tot_skip_empty,
            "skip_single_items": tot_skip_single,
            "skip_empty_rate": (tot_skip_empty / denom_known_items) if denom_known_items > 0 else float("nan"),
            "skip_single_rate": (tot_skip_single / denom_known_items) if denom_known_items > 0 else float("nan"),
            "skip_combined_rate": ((tot_skip_empty + tot_skip_single) / denom_known_items) if denom_known_items > 0 else float("nan"),
            "ideal_s1_call_ratio": (ideal_s1_calls / denom_known_items) if denom_known_items > 0 else float("nan"),
            "ideal_s2_call_ratio": (ideal_s2_calls / denom_known_items) if denom_known_items > 0 else float("nan"),
            "small_buckets_lt8": small_lt8,
            "small_bucket_item_share": small_lt8_items / max(1, self.n_items),
            "unprobed_buckets_lt4": unprobed_lt4,
        }
        return agg, per_bucket


# ---------------------------------------------------------------------------
# Dual-GPU (GPU 0 & 1) Isolated Subprocess BGE-M3 Encoder / Verifier
# ---------------------------------------------------------------------------

_BGE_SUBPROCESS_CODE = r"""
import json, os, sys, time
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

cfg = json.loads(sys.argv[1])
with open(cfg["texts_path"], "r", encoding="utf-8") as f:
    texts = json.load(f)

t_load0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(cfg["model_dir"])
model = AutoModel.from_pretrained(cfg["model_dir"], dtype=torch.bfloat16).to("cuda:0").eval()
torch.cuda.synchronize()
load_sec = time.perf_counter() - t_load0

order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
sorted_texts = [texts[i] for i in order]
embs = np.empty((len(sorted_texts), model.config.hidden_size), dtype=np.float32)

torch.cuda.synchronize()
t_enc0 = time.perf_counter()
bs = int(cfg["batch_size"])
ml = int(cfg["max_length"])
with torch.inference_mode():
    for start in range(0, len(sorted_texts), bs):
        batch = sorted_texts[start : start + bs]
        enc = tok(batch, padding=True, truncation=True, max_length=ml, return_tensors="pt").to("cuda:0")
        out = model(**enc)
        cls = torch.nn.functional.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)
        embs[start : start + len(batch)] = cls.float().cpu().numpy()
torch.cuda.synchronize()
enc_sec = time.perf_counter() - t_enc0

inv = np.empty_like(embs)
for sorted_i, orig_i in enumerate(order):
    inv[orig_i] = embs[sorted_i]

np.save(cfg["out_npy"], inv)
with open(cfg["out_meta"], "w", encoding="utf-8") as f:
    json.dump({"gpu": cfg["gpu"], "load_sec": load_sec, "encode_sec": enc_sec, "n_texts": len(texts)}, f)
"""


def extract_pair_texts_for_bge(tmeta: dict[str, Any], df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Pure-Python replica of E16 `_extract_pair_texts` (without importing torch)."""
    pr = import_module("experiments.e16-bucket-criteria.src.prompts")
    tid = tmeta["id"]
    op = tmeta["op"]
    pred_clean = pr.PLACEHOLDER_RE.sub(" ", str(tmeta["predicate"]))
    q_lex: list[str] = []
    d_lex: list[str] = []
    for s in df["inputs_json"]:
        inp = json.loads(s)
        if tid == "movie_positive":
            q_str = "good great excellent entertaining wonderful brilliant positive best love enjoyable"
            d_str = str(inp["a"]["review_text"])
        elif tid == "movie_negative":
            q_str = "bad terrible awful boring worst dull disappointing negative poor weak"
            d_str = str(inp["a"]["review_text"])
        elif tid in ("fever_supports", "fever_refutes"):
            q_str, d_str = str(inp["a"]["claim_text"]), str(inp["a"]["evidence_text"])
        elif tid in ("enron_entity", "enron_pipeline"):
            q_str = "raptor ljm chewbacca jeri special purpose entity partnership fraudulent enron fastow"
            d_str = str(inp["a"]["email_text"])
        elif tid == "enron_nonnews":
            q_str = "reuters bloomberg wsj wall street journal associated press ny times article news wire copyright"
            d_str = str(inp["a"]["email_text"])
        elif tid == "rotowire_points20":
            q_str = str(inp["b"]["name"]) + " points scored"
            d_str = str(inp["a"]["report"])
        elif tid == "esci_exact":
            q = str(inp["a"]["query"])
            b_dict = inp["b"]
            b = "\n".join(
                str(b_dict[k])
                for k in ["product_title", "product_brand", "product_color", "product_bullet_point", "product_description"]
                if str(b_dict[k]) != "(empty)"
            )
            q_str, d_str = q, b
        elif tid == "biodex_reaction":
            q_str = str(inp["b"]["name"])
            d_str = str(inp["a"]["title"]) + "\n" + str(inp["a"]["fulltext_processed"])
        elif tid.startswith("semceb_"):
            if op == "filter":
                q_str = pred_clean
                d_str = "\n".join(pr.render_semceb_field_value(k, v) for k, v in inp["a"].items())
            else:
                la, ra = str(tmeta["left_alias"]), str(tmeta["right_alias"])
                q_str = "\n".join(pr.render_semceb_field_value(k, v) for k, v in inp[la].items())
                d_str = "\n".join(pr.render_semceb_field_value(k, v) for k, v in inp[ra].items())
        else:
            raise ValueError(f"Unsupported task: {tid}")
        q_lex.append(q_str)
        d_lex.append(d_str)
    return q_lex, d_lex


def encode_unique_bge_m3_multi_gpu(
    texts: list[str],
    *,
    model_dir: Path,
    gpus: list[int],
    python_bin: Path,
    max_length: int = 1024,
    batch_size: int = 64,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Encode deduplicated texts in isolated GPU subprocesses so GPU memory is 100% freed on exit."""
    uniq = list(dict.fromkeys(texts))
    if not uniq:
        return {}, {"n_unique": 0, "gpus": gpus, "wall_sec": 0.0, "total_encode_card_sec": 0.0}

    len_order = sorted(range(len(uniq)), key=lambda i: len(uniq[i]))
    n_gpus = max(1, len(gpus))
    shards_idx: list[list[int]] = [[] for _ in range(n_gpus)]
    for pos, idx in enumerate(len_order):
        shards_idx[pos % n_gpus].append(idx)

    emb_map: dict[str, np.ndarray] = {}
    per_gpu = []
    with tempfile.TemporaryDirectory(prefix="main2_bgem3_") as tmp:
        tmp_p = Path(tmp)
        procs = []
        worker_cfgs = []
        t_wall0 = time.perf_counter()
        for w_i, gpu_id in enumerate(gpus):
            shard_texts = [uniq[i] for i in shards_idx[w_i]]
            t_path = tmp_p / f"texts_{w_i}.json"
            npy_path = tmp_p / f"embs_{w_i}.npy"
            meta_path = tmp_p / f"meta_{w_i}.json"
            t_path.write_text(json.dumps(shard_texts, ensure_ascii=False), encoding="utf-8")
            w_cfg = {
                "gpu": int(gpu_id),
                "model_dir": str(model_dir),
                "texts_path": str(t_path),
                "out_npy": str(npy_path),
                "out_meta": str(meta_path),
                "max_length": int(max_length),
                "batch_size": int(batch_size),
            }
            worker_cfgs.append((w_i, w_cfg))
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env["TOKENIZERS_PARALLELISM"] = "false"
            p = subprocess.Popen(
                [str(python_bin), "-c", _BGE_SUBPROCESS_CODE, json.dumps(w_cfg)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            procs.append(p)

        for (_w_i, w_cfg), p in zip(worker_cfgs, procs):
            _out_s, err_s = p.communicate()
            if p.returncode != 0:
                raise RuntimeError(f"BGE-M3 worker GPU {w_cfg['gpu']} failed ({p.returncode}):\n{err_s}")
        wall_sec = time.perf_counter() - t_wall0

        for w_i, w_cfg in worker_cfgs:
            res = json.loads(Path(w_cfg["out_meta"]).read_text(encoding="utf-8"))
            embs = np.load(w_cfg["out_npy"])
            for local_i, uniq_idx in enumerate(shards_idx[w_i]):
                emb_map[uniq[uniq_idx]] = embs[local_i]
            per_gpu.append({
                "gpu": int(res["gpu"]),
                "n_texts": int(res["n_texts"]),
                "load_sec": round(float(res["load_sec"]), 3),
                "encode_sec": round(float(res["encode_sec"]), 3),
            })

    stats = {
        "n_unique": len(uniq),
        "gpus": [int(g) for g in gpus],
        "wall_sec": round(wall_sec, 3),
        "max_worker_encode_sec": round(max(r["encode_sec"] for r in per_gpu), 3),
        "total_encode_card_sec": round(sum(r["encode_sec"] for r in per_gpu), 3),
        "total_with_load_card_sec": round(sum(r["load_sec"] + r["encode_sec"] for r in per_gpu), 3),
        "per_gpu": per_gpu,
    }
    return emb_map, stats


# ---------------------------------------------------------------------------
# Persistent Store Reader & Integrity Verifier
# ---------------------------------------------------------------------------

class PartitionStore:
    """Zero-label persistent store for Stage 1 bucketing specs and candidate assignments."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Incompatible schema_version: {self.manifest.get('schema_version')!r}")
        self.specs: dict[str, dict[str, Any]] = json.loads((self.root / "specs.json").read_text(encoding="utf-8"))

    @classmethod
    def load(cls, root: Path | str) -> PartitionStore:
        store = cls(root)
        store.verify_integrity()
        return store

    def tasks(self) -> list[str]:
        return sorted(self.specs.keys())

    def schemes(self, task_id: str, *, split: str | None = None, only_valid: bool = True) -> list[str]:
        t_entry = self.specs[task_id]
        scope_key = self._resolve_scope_key(task_id, split)
        scope_specs = t_entry[scope_key]
        return sorted(k for k, v in scope_specs.items() if (not only_valid or v.get("status") == "ok"))

    def _resolve_scope_key(self, task_id: str, split: str | None) -> str:
        t_entry = self.specs[task_id]
        if "shared" in t_entry:
            return "shared"
        if split is not None and split in t_entry:
            return split
        return "test" if "test" in t_entry else next(iter(t_entry.keys()))

    def spec(self, task_id: str, scheme_id: str, *, split: str | None = None) -> dict[str, Any]:
        scope_key = self._resolve_scope_key(task_id, split)
        return self.specs[task_id][scope_key][scheme_id]

    def assignments(
        self,
        task_id: str,
        *,
        split: str | None = None,
        schemes: list[str] | None = None,
    ) -> pd.DataFrame:
        meta_cols = ["candidate_id", "source_candidate_key", "split", "group_id"]
        cols = None if schemes is None else meta_cols + list(schemes)
        df = pd.read_parquet(self.root / "assignments" / f"{task_id}.parquet", columns=cols)
        if split is not None:
            df = df[df["split"] == split].reset_index(drop=True)
        return df

    def apply(self, task_id: str, scheme_id: str, df_features: pd.DataFrame, *, split: str | None = None) -> np.ndarray:
        return apply_spec(df_features, self.spec(task_id, scheme_id, split=split))

    def verify_integrity(self) -> None:
        sums_path = self.root / "SHA256SUMS"
        if not sums_path.exists():
            raise ValueError(f"Missing SHA256SUMS in {self.root}")
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            digest, rel = line.split("  ", 1)
            actual = sha256_file(self.root / rel)
            if actual != digest:
                raise ValueError(f"Checksum mismatch for {rel}: expected {digest}, got {actual}")

        # Enforce zero-label invariant on specs.json and assignments/*.parquet
        def _check_dict_no_labels(obj: Any, trail: str = "") -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if str(k).lower() in FORBIDDEN_LABELS:
                        raise ValueError(f"Label leakage key {k!r} in specs.json at {trail}")
                    _check_dict_no_labels(v, f"{trail}.{k}")
            elif isinstance(obj, list):
                for idx, item in enumerate(obj):
                    _check_dict_no_labels(item, f"{trail}[{idx}]")

        _check_dict_no_labels(self.specs)
        for p in sorted((self.root / "assignments").glob("*.parquet")):
            cols = set(pd.read_parquet(p).columns)
            leaked = {c for c in cols if c.lower() in FORBIDDEN_LABELS}
            if leaked:
                raise ValueError(f"Label leakage columns {leaked} in {p.name}")
