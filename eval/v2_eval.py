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

from system.layer2.acquisition.snapshot import Snapshot
from system.v2.trace import settled_by_unit

from .loaders import ROOT, manifest

SNAP = {"test": ROOT / "acquisition" / "external-natural-v1", "cal": ROOT / "acquisition" / "development-v1"}


def reference_labels(
    task: str,
    split: str = "test",
    tier: str = "tdec_9b",
    threshold: float = 0.5,
    snapshot=None,
    tie_rule: str = "ge",
) -> dict[str, int]:
    snap = Snapshot(snapshot or SNAP[split])
    decide = (lambda p: int(p >= threshold)) if tie_rule == "ge" else (lambda p: int(p > threshold))
    out = {}
    for r in snap.rows(task, [tier]):
        if r["structure"] == "S0" and r["split"] == split and r.get("prob_true") is not None:
            out[r["candidate_id"]] = decide(float(r["prob_true"]))
    return out


def gold_labels(task: str, split: str = "test") -> dict[str, int]:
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


def evaluate_result(result, task: str, split: str = "test", *, ref_labels=None, gold=None) -> dict:
    doc = result.to_json() if hasattr(result, "to_json") else result
    q = doc["config"]["contract"]
    K = inf if q["limit"] is None else q["limit"]
    ref_tier = q["reference"]["tier"]
    thr = q["reference"]["threshold"]
    tie_rule = q["reference"].get("tie_rule", "ge")
    ref_labels = ref_labels if ref_labels is not None else reference_labels(task, split, ref_tier, thr, tie_rule=tie_rule)
    gold = gold if gold is not None else gold_labels(task, split)
    w = (q["r_tp"], q["l_fp"], q["l_fn"])
    returned = doc["returned"]
    costs = settled_by_unit(doc["ledger"], q["budgets"])
    ref_vs_gold = None
    ref_exh_vs_gold = None
    if gold:
        ref_ret = _reference_returned(ref_labels, K, q["l_fp"])
        ref_vs_gold = score(ref_ret, gold, K, *w)
        ref_all = _reference_returned(ref_labels, inf, max(q["l_fp"], 1e-12))
        ref_exh_vs_gold = score(ref_all, gold, inf, *w)
    out = {
        "reference": score(returned, ref_labels, K, *w),
        "gold": score(returned, gold, K, *w) if gold else None,
        "reference_vs_gold": ref_vs_gold,
        "reference_exhaustive_vs_gold": ref_exh_vs_gold,
        "n_returned": len(returned),
        "exec_cost": doc["ledger"]["exec"]["settled"],
        "cost_by_unit": costs,
        "total_cost": next(iter(costs.values())) if len(costs) == 1 else None,
        "stop_reason": doc["stop_reason"],
    }
    return out


def load_result(path) -> dict:
    from system.v2.trace import load

    return load(Path(path))
