"""Offline Catalog maintenance between queries (§5.4).

After a query is frozen, provenance-tagged evidence may update the NEXT catalog version:
  * structure risk r ~ Beta(α, β) -> Beta(α + e, β + n - e) from fully verified closed groups
    (paired probes only; unverified closed groups give no miss counts);
  * cross-tier calibration: local Gaussian approximation m_next = θ̂_b, Σ_next = J_b^{-1}
    (only interior solutions with positive-definite Hessian), combined across buckets by
    precision weighting per tier;
  * cost-ratio prior from settled/predicted wave ratios.
Evidence is de-duplicated by source digest; the current trace stays bound to its own version.
Test labels and sealed confirmation material never enter maintenance.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from .catalog import Catalog


def maintain(catalog: Catalog, results, *, source_ids=None, apply_map: bool = True) -> Catalog:
    new = deepcopy(catalog)
    seen = set(new.notes.get("maintenance_sources", []))
    used = []
    ratios = []
    precisions: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for i, r in enumerate(results):
        sid = (source_ids[i] if source_ids else None) or r.digest()
        if sid in seen:
            continue
        used.append(sid)
        if r.provenance.get("catalog_version") != catalog.version:
            raise ValueError("maintenance must use runs bound to the parent catalog version")
        for key, s in r.stats.get("structs", {}).items():
            _b, kind, tier, k = key.split("|")
            st = new.structures.get((kind, tier, int(k)))
            if st is None or not s.get("paired_closed"):
                continue
            st.risk_alpha += s["paired_closed_pos"]
            st.risk_beta += s["paired_closed"] - s["paired_closed_pos"]
        for key, fit in r.stats.get("map_fits", {}).items():
            _b, tier = key.split("|")
            H = np.asarray(fit["hessian"], float)
            if not fit.get("interior") or np.any(np.linalg.eigvalsh(H) <= 0):
                continue
            precisions.setdefault(tier, []).append((np.asarray(fit["theta"], float), H))
        for w in r.waves:
            p, a = w.get("predicted_cost"), w.get("actual_cost")
            if p and a is not None and p > 1e-12:
                ratios.append(a / p)
    if apply_map:
        for tier, items in precisions.items():
            if tier not in new.map_prior:
                continue
            m0, cov0 = catalog.map_prior[tier]
            m0 = np.asarray(m0, float)
            P0 = np.linalg.inv(np.asarray(cov0, float))
            # Each J_b = H_{lik,b} + P_0 already contains P_0; combine likelihood increments once (§5.4).
            P = P0 + sum((H - P0) for _, H in items)
            info = P0 @ m0 + sum((H @ th - P0 @ m0) for th, H in items)
            if np.any(np.linalg.eigvalsh(P) <= 1e-12):
                continue
            m = np.linalg.solve(P, info)
            new.map_prior[tier] = (m, np.linalg.inv(P))
    if len(ratios) >= 2:
        new.cost_ratio_prior = (float(np.mean(ratios)), float(np.std(ratios, ddof=1)))
    new.parent = catalog.version
    new.notes = dict(new.notes)
    new.notes["maintenance_sources"] = sorted(seen | set(used))
    new.notes["maintained_from"] = catalog.version
    new.version = ""
    new.version = new.digest()
    return new
