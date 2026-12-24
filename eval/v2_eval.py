"""Independent post-freeze evaluation of System V2 results (offline only).

Reads the frozen returned set from a RunResult (or exported JSON) and compares it with
  * the unified reference protocol (9B pointwise decisions on the full domain, read offline
    from the snapshot after the run is frozen), and
  * human gold labels from the E16 manifest (only labeled candidates count).
Nothing here is visible to the controller; system/ never imports this module.
"""

from __future__ import annotations

from math import inf
from pathlib import Path

import pyarrow.parquet as pq

from system.layer2.acquisition.snapshot import Snapshot
from system.v2.data import guard_sealed
from system.v2.trace import settled_by_unit
from system.v2.utility import paired_difference

from .loaders import ROOT, manifest
from .workload import BundleCheck, action_inventory_hash, check_result_context_clean

SNAP = {"test": ROOT / "acquisition" / "external-natural-v1", "cal": ROOT / "acquisition" / "development-v1"}


def reference_labels(
    task: str,
    split: str = "test",
    tier: str = "tdec_9b",
    threshold: float = 0.5,
    snapshot=None,
    tie_rule: str = "ge",
) -> dict[str, int]:
    path = snapshot or SNAP[split]
    guard_sealed(path)
    snap = Snapshot(path)
    decide = (lambda p: int(p >= threshold)) if tie_rule == "ge" else (lambda p: int(p > threshold))
    out = {}
    for r in snap.rows(task, [tier]):
        if r.get("overflow") or r.get("invalid"):
            continue
        if r["structure"] == "S0" and r["split"] == split and r.get("prob_true") is not None:
            p = float(r["prob_true"])
            if 0 <= p <= 1:
                out.setdefault(r["candidate_id"], decide(p))
    return out


def _resolve_eval_labels_parquet(task: str, *, snapshot=None, labels_dir=None) -> Path | None:
    if labels_dir is not None:
        p = Path(labels_dir) / f"{task}.parquet"
        guard_sealed(p)
        if not p.exists():
            raise FileNotFoundError(f"missing external evaluation labels file: {p}")
        return p
    if snapshot is not None:
        sdir = Path(snapshot)
        for cand in (sdir / "eval_labels" / f"{task}.parquet", sdir.parent / "eval_labels" / f"{task}.parquet"):
            if cand.exists():
                guard_sealed(cand)
                return cand
    return None


def gold_labels(task: str, split: str = "test", *, snapshot=None, labels_dir=None) -> dict[str, int]:
    lpath = _resolve_eval_labels_parquet(task, snapshot=snapshot, labels_dir=labels_dir)
    if lpath is not None:
        rows = pq.read_table(
            lpath,
            columns=["candidate_id", "split", "label"],
            filters=[("split", "=", split)],
        ).to_pylist()
        return {str(r["candidate_id"]): int(r["label"]) for r in rows if r.get("label") in (0, 1)}
    e16 = ROOT / "e16-bucket-criteria/active_e02_semceb"
    e17 = ROOT / "e17-operator-structure"
    return {str(r["candidate_id"]): int(r["label"]) for r in manifest(e16, e17, task, split) if r.get("label") in (0, 1)}


def score(returned, labels: dict[str, int], K: float, r_tp: float, l_fp: float, l_fn: float, domain=None) -> dict:
    """U(R, Y; K) restricted to labeled candidates (domain = labeled ids)."""
    lab = labels if domain is None else {c: labels[c] for c in domain if c in labels}
    R = [c for c in returned if c in lab]
    tp = sum(lab[c] for c in R)
    fp = len(R) - tp
    m = sum(lab.values())
    cap = min(K, m)
    shortfall = cap - tp
    u = r_tp * tp - l_fp * fp - l_fn * shortfall
    u_star = r_tp * cap
    return {
        "utility": u,
        "oracle_utility": u_star,
        "u_norm": u / u_star if u_star > 0 else None,
        "tp": tp,
        "fp": fp,
        "fn_vs_cap": shortfall,
        "shortfall": shortfall,
        "M": m,
        "satisfiable_quota": cap,
        "n_returned": len(R),
        "precision": tp / len(R) if R else None,
        "recall": tp / m if m else None,
        "n_returned_labeled": len(R),
        "n_labeled": len(lab),
    }


def _reference_returned(ref_labels: dict[str, int], K: float, l_fp: float) -> list[str]:
    """Returned set of the full-domain binary reference protocol plan (§1.1, §1.3)."""
    if K <= 0:
        return []
    pos = [c for c in sorted(ref_labels) if ref_labels[c] == 1]
    if K == inf:
        return pos if l_fp > 0 else sorted(ref_labels)
    k_int = int(K)
    if len(pos) >= k_int or l_fp > 0:
        return pos[:k_int]
    neg = [c for c in sorted(ref_labels) if ref_labels[c] == 0]
    return pos + neg[: k_int - len(pos)]


class InventoryCheck:
    """Reuse the disk comparison only for the same immutable bundle and snapshot file."""

    def __init__(self):
        self._check = self._identity = None

    def verify(self, snapshot, task, split, bundle):
        path = snapshot.path / f"{task}.jsonl"
        if task not in snapshot.meta["files"] or Path(task).name != task:
            raise ValueError("task outside snapshot")
        st = path.stat()
        identity = (path.resolve(), snapshot.version, task, split, st.st_dev, st.st_ino,
                    st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if self._check is not None and self._check.bundle is bundle and self._identity == identity:
            return self._check
        frozen = snapshot.bundle(task, split)
        if action_inventory_hash(frozen.actions) != action_inventory_hash(bundle.actions):
            raise ValueError("formal clean-context workload inventory mismatch")
        if frozen.observations != bundle.observations:
            raise ValueError("formal clean-context workload observation mismatch")
        del frozen
        self._check, self._identity = BundleCheck(bundle), identity
        return self._check


def evaluate_result(
    result,
    task: str,
    split: str = "test",
    *,
    ref_labels=None,
    gold=None,
    bundle=None,
    require_clean_context: bool = False,
    inventory_check: InventoryCheck | None = None,
) -> dict:
    doc = result.to_json() if hasattr(result, "to_json") else result
    q = doc["config"]["contract"]
    K = inf if q["limit"] is None else q["limit"]
    ref_tier = q["reference"]["tier"]
    thr = q["reference"]["threshold"]
    tie_rule = q["reference"].get("tie_rule", "ge")
    if require_clean_context and bundle is None:
        raise ValueError("formal clean-context workload requires the original frozen bundle")
    check = None
    if require_clean_context:
        provenance = doc.get("provenance", {})
        path = provenance.get("snapshot_dir")
        if path:
            guard_sealed(path)
            snapshot = Snapshot(path)
            if provenance.get("snapshot") != snapshot.version:
                raise ValueError("formal clean-context workload snapshot mismatch")
            check = (inventory_check or InventoryCheck()).verify(snapshot, task, split, bundle)
        else:
            check = BundleCheck(bundle)
        frozen_labels = {
            c: int(p >= thr if tie_rule == "ge" else p > thr)
            for c, p in check.direct[ref_tier].items() if 0 <= p <= 1
        }
        if ref_labels is None:
            ref_labels = frozen_labels
        elif any(ref_labels.get(c) != frozen_labels.get(c) for c in doc["decisions"]):
            raise ValueError("formal clean-context workload requires matching frozen reference decisions")
    snap_dir_prov = doc.get("provenance", {}).get("snapshot_dir")
    if ref_labels is None:
        ref_labels = reference_labels(task, split, ref_tier, thr, snapshot=snap_dir_prov, tie_rule=tie_rule)
    gold = gold if gold is not None else gold_labels(task, split, snapshot=snap_dir_prov)
    domain = doc["decisions"]
    ref_labels = {c: ref_labels[c] for c in domain if ref_labels.get(c) in (0, 1)}
    gold = {c: gold[c] for c in domain if gold.get(c) in (0, 1)}
    complete = len(ref_labels) == len(domain)
    w = (q["r_tp"], q["l_fp"], q["l_fn"])
    returned = doc["returned"]
    costs = settled_by_unit(doc["ledger"], q["budgets"])
    ref_vs_gold = None
    ref_exh_vs_gold = None
    reference = score(returned, ref_labels, K, *w)
    paired = gap = None
    if complete:
        ref_ret = _reference_returned(ref_labels, K, q["l_fp"])
        paired = paired_difference(returned, ref_ret, ref_labels, w[0] + w[2], w[1])
        if q["utility_floor"] is not None:
            gap = q["utility_floor"] - reference["utility"]
        elif q["epsilon_ref"] is not None:
            gap = -q["epsilon_ref"] - paired
    if gold and complete:
        ref_vs_gold = score(ref_ret, gold, K, *w)
        ref_all = _reference_returned(ref_labels, inf, max(q["l_fp"], 1e-12))
        ref_exh_vs_gold = score(ref_all, gold, inf, *w)
    ctx_check = check_result_context_clean(doc, bundle=bundle, task=task, split=split, check=check)
    out = {
        "reference": reference,
        "reference_coverage": len(ref_labels) / len(domain) if domain else 1.0,
        "reference_missing": len(domain) - len(ref_labels),
        "context_overflow_clean": ctx_check["clean"],
        "context_overflow_detail": ctx_check,
        "predicted_floor_met": doc["predicted"].get("floor_met"),
        "predicted_floor_gap": doc["predicted"].get("floor_gap"),
        "realized_utility": reference["utility"] if complete else None,
        "realized_paired_vs_reference": paired,
        "realized_floor_gap": gap,
        "realized_floor_met": None if gap is None else gap <= 0,
        "gold": score(returned, gold, K, *w) if gold else None,
        "reference_vs_gold": ref_vs_gold,
        "reference_exhaustive_vs_gold": ref_exh_vs_gold,
        "n_returned": len(returned),
        "exec_cost": doc["ledger"]["exec"]["settled"],
        "cost_by_unit": costs,
        "total_cost": next(iter(costs.values())) if len(costs) == 1 else None,
        "stop_reason": doc["stop_reason"],
    }
    if require_clean_context and (not ctx_check["clean"] or out["reference_missing"] > 0):
        raise ValueError(
            f"formal clean-context workload requires 0 context overflows and 0 missing reference labels: "
            f"missing={out['reference_missing']}, context={ctx_check}"
        )
    return out


def load_result(path) -> dict:
    from system.v2.trace import load

    return load(Path(path))
