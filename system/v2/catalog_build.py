"""Offline Catalog initialization against the unified reference protocol (系统描述 §2.1).

Reads ONLY model outputs of an allowed calibration split (default: ``development-v1`` cal) and
derives every statistic against the fixed-protocol reference judgment Y_i = 1[q_ref >= thr].
Human labels are never read. For leave-task-out catalogs pass several source tasks and
exclude the target task explicitly.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from math import isfinite

import numpy as np

from ..layer2.acquisition.snapshot import Snapshot
from .catalog import CLASSES, Catalog, StructureStats, TransitionTable
from .contract import ReferenceProtocol
from .data import guard_sealed
from .gates import existence, witness_gate
from .utility import XI

TIER_ORDER = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
TRANSITION_EDGES = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 1.0 + 1e-9)


def compress(values: Iterable[float], n: int = 400) -> np.ndarray:
    """Quantile-compress a sample to at most n points while preserving its distribution."""
    a = np.sort(np.asarray(list(values), dtype=float))
    if len(a) <= n:
        return a
    return np.quantile(a, (np.arange(n) + 0.5) / n)


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1e-3, iters: int = 50) -> tuple[float, float]:
    """Two-parameter logistic regression y ~ σ(a x + b) by Newton with a small ridge."""
    w = np.array([1.0, 0.0])
    X = np.stack([x, np.ones_like(x)], axis=1)
    for _ in range(iters):
        eta = X @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -500, 500)))
        grad = X.T @ (p - y) + ridge * w
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(2)
        step = np.linalg.solve(H, grad)
        w = w - step
        if np.max(np.abs(step)) < 1e-9:
            break
    return float(w[0]), float(w[1])


def _logit(q: np.ndarray) -> np.ndarray:
    q = np.clip(q, XI, 1 - XI)
    return np.log(q / (1 - q))


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def calibration_snapshot(snapshot_dir, split, reference):
    if split != "cal":
        raise ValueError("catalog requires the cal split")
    guard_sealed(snapshot_dir)
    snap = Snapshot(snapshot_dir)
    meta = getattr(snap, "meta", {})
    if meta and meta.get("protocol") != reference.protocol:
        raise ValueError("catalog source protocol mismatch")
    return snap


def build_catalog(
    snapshot_dir,
    tasks: Iterable[str],
    *,
    split: str = "cal",
    reference: ReferenceProtocol | None = None,
    tiers: Iterable[str] = TIER_ORDER,
    target_task: str | None = None,
    bucket_specs: Mapping[str, dict] | None = None,
    source_bucket_specs: Mapping[str, Mapping[str, dict]] | None = None,
    features: Mapping[str, Mapping[str, float]] | None = None,
    gates: Mapping[str, float] | None = None,
    risk_cap_n: float = 20.0,
    map_floor: float = 0.05,
    map_cap: float = 1.0,
) -> Catalog:
    """Build a frozen Catalog from projected snapshot rows of ``split``.

    ``target_task`` names the query task; if it is not among ``tasks`` the catalog is a
    transfer (leave-task-out) catalog and records that fact.
    """
    reference = reference or ReferenceProtocol()
    tiers = tuple(t for t in TIER_ORDER if t in set(tiers))
    tasks = tuple(tasks)
    if reference.tier not in tiers:
        raise ValueError("reference tier must be available in the catalog source")
    gates = dict({"theta_open": 0.5, "theta0": 0.9, "theta1": 0.95}, **(gates or {}))
    snap = calibration_snapshot(snapshot_dir, split, reference)
    if target_task and not target_task.startswith("semceb_") and any(t.startswith("semceb_") for t in tasks):
        raise ValueError("internal priors are excluded from external tasks")
    q: dict[str, dict[str, float]] = defaultdict(dict)  # tier -> uid -> raw q
    group_rows = []
    for task in tasks:
        for r in snap.rows(task, tiers):
            if r["split"] != split or r.get("invalid"):
                continue
            if r["structure"] == "S0":
                if r.get("prob_true") is None or not 0 <= float(r["prob_true"]) <= 1:
                    continue
                q[r["tier"]].setdefault(f"{task}::{r['candidate_id']}", float(r["prob_true"]))
            elif r["structure"] in ("S1", "S2"):
                group_rows.append((task, r))
    ref_q = q[reference.tier]
    if not ref_q:
        raise ValueError("no reference judgments in the catalog source")
    Y = {u: reference.decide(v) for u, v in ref_q.items()}

    platt: dict[str, tuple[float, float]] = {}
    cal_p: dict[str, dict[str, float]] = {}
    signal: dict[str, dict[int, np.ndarray]] = {}
    for t in tiers:
        uids = [u for u in q[t] if u in Y]
        if not uids:
            continue
        x = _logit(np.array([q[t][u] for u in uids]))
        y = np.array([Y[u] for u in uids], dtype=float)
        if 0 < y.sum() < len(y):
            a, b = fit_logistic(x, y)
        else:
            a, b = 1.0, 0.0
        platt[t] = (a, b)
        p = _sig(a * x + b)
        cal_p[t] = dict(zip(uids, p.tolist(), strict=True))
        signal[t] = {yy: compress(p[y == yy], 1000) for yy in (0, 1)}

    transitions: dict[tuple[str, str], TransitionTable] = {}
    for i, lo in enumerate(tiers):
        for hi in tiers[i + 1 :]:
            if hi == reference.tier or lo == reference.tier:
                continue
            common = [u for u in cal_p.get(lo, {}) if u in cal_p.get(hi, {}) and u in Y]
            if not common:
                continue
            bins: list[dict[int, list[float]]] = [defaultdict(list) for _ in range(len(TRANSITION_EDGES) - 1)]
            pooled: dict[int, list[float]] = defaultdict(list)
            for u in common:
                pl = cal_p[lo][u]
                j = int(min(len(bins) - 1, max(0, np.searchsorted(TRANSITION_EDGES, pl, side="right") - 1)))
                bins[j][Y[u]].append(cal_p[hi][u])
                pooled[Y[u]].append(cal_p[hi][u])
            transitions[lo, hi] = TransitionTable(
                TRANSITION_EDGES,
                [{yy: compress(b.get(yy, []), 300) for yy in (0, 1)} for b in bins],
                {yy: compress(pooled.get(yy, []), 600) for yy in (0, 1)},
            )

    # MAP prior: dispersion of per-stratum Platt offsets around the global map.
    map_prior: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    is_transfer = target_task is not None and target_task not in tasks
    eff_bucket_specs = None if is_transfer else bucket_specs
    strata = _strata(Y, features, eff_bucket_specs, source_bucket_specs=source_bucket_specs)
    for t, (a, b) in platt.items():
        deltas = []
        for members in strata.values():
            uids = [u for u in members if u in q[t]]
            yy = np.array([Y[u] for u in uids], dtype=float)
            if len(uids) < 40 or yy.sum() < 3 or yy.sum() > len(yy) - 3:
                continue
            z = a * _logit(np.array([q[t][u] for u in uids])) + b
            sa, sb = fit_logistic(z, yy, ridge=1e-2)
            deltas.append((sa - 1.0, sb))
        if len(deltas) >= 2:
            var = np.var(np.array(deltas), axis=0, ddof=1)
        else:
            var = np.array([0.25, 0.25])
        var = np.clip(var, map_floor, map_cap)
        map_prior[t] = (np.zeros(2), np.diag(var))

    # Same-tier skips and closed positives at the reference tier use the hard
    # protocol decision, including its threshold and tie rule (§1.1).
    structures = _structures(group_rows, q, {**cal_p, reference.tier: Y}, Y, gates, risk_cap_n)
    notes = {
        "split": split,
        "snapshot_version": snap.version,
        "models": getattr(snap, "meta", {}).get("models", {}),
        "n_reference": len(Y),
        "reference_positive_rate": float(np.mean(list(Y.values()))),
        "transfer": target_task is not None and target_task not in tasks,
        "target_task": target_task,
        "labels_used": "none (reference model judgments only)",
        "map_prior_strata": len(strata),
    }
    return Catalog(
        task=target_task or (tasks[0] if len(tasks) == 1 else "+".join(tasks)),
        reference={
            "tier": reference.tier,
            "threshold": reference.threshold,
            "protocol": reference.protocol,
            "tie_rule": reference.tie_rule,
        },
        tiers=tiers,
        platt=platt,
        signal=signal,
        transitions=transitions,
        selectivity_prior=float(np.mean(list(Y.values()))),
        selectivity_n=len(Y),
        map_prior=map_prior,
        structures=structures,
        gates=gates,
        bucket_specs=dict(eff_bucket_specs or {}),
        sources=tuple(f"{snap.version[:12]}:{t}:{split}" for t in tasks),
        notes=notes,
    )


def _first_lexical_spec(specs: Mapping[str, dict] | None) -> dict | None:
    for s in (specs or {}).values():
        if s.get("feature") in ("bm25", "keyword_overlap"):
            return s
    return None


def _strata(Y, features, bucket_specs, *, source_bucket_specs=None) -> dict[str, list[str]]:
    """Strata for the MAP dispersion prior: per-source lexical buckets if available, else folds."""
    out: dict[str, list[str]] = defaultdict(list)
    if features and source_bucket_specs:
        spec_by_task = {t: _first_lexical_spec(sp) for t, sp in source_bucket_specs.items()}
        for u in Y:
            t_u, cid = u.split("::", 1)
            spec = spec_by_task.get(t_u)
            if spec is None:
                continue
            fmap = features.get(u) if u in features else features.get(cid, {})
            x = fmap.get(spec["feature"])
            if x is None or not isfinite(x):
                continue
            idx = int(np.searchsorted(spec["edges"], x, side="right"))
            out[f"{t_u}::{spec['feature']}::{idx}"].append(u)
        if len(out) >= 2:
            return out
        out.clear()
    spec = _first_lexical_spec(bucket_specs)
    if features and spec:
        edges = spec["edges"]
        for u in Y:
            cid = u.split("::", 1)[1]
            fmap = features.get(u) if u in features else features.get(cid, {})
            x = fmap.get(spec["feature"])
            if x is None or not isfinite(x):
                continue
            out[str(int(np.searchsorted(edges, x, side="right")))].append(u)
        if len(out) >= 2:
            return out
        out.clear()
    for i, u in enumerate(sorted(Y)):
        out[f"fold{i % 8}"].append(u)
    return out


def _structures(group_rows, q, cal_p, Y, gates, risk_cap_n) -> dict:
    acc: dict = {}
    for task, r in group_rows:
        kind, tier = r["structure"], r["tier"]
        members = [f"{task}::{m}" for m in r["member_item_ids"]]
        if len(members) < 2 or any(m not in Y or m not in cal_p.get(tier, {}) for m in members):
            continue
        k = int(r.get("requested_k", len(members)))
        key = (kind, tier, k)
        d = acc.setdefault(
            key,
            {
                "ng": [0, 0, 0],
                "br": {c: defaultdict(int) for c in CLASSES},
                "nm": defaultdict(int),
                "sk": defaultdict(list),
                "closed": 0,
                "closed_pos": 0,
            },
        )
        ys = [Y[m] for m in members]
        c = min(2, sum(ys))
        fresh = tuple(range(len(members)))
        if kind == "S1":
            pg = r.get("p_group_positive")
            res = existence(None if pg is None else float(pg), fresh, gates["theta_open"])
            verify, branch = res.verify, res.branch
        else:
            probs = r.get("choice_probs")
            res = witness_gate(tuple(probs) if probs else None, fresh, gates["theta0"], gates["theta1"])
            verify, branch = res.verify, res.branch
        d["ng"][c] += 1
        d["br"][c][branch] += 1
        vs = set(verify)
        for j, m in enumerate(members):
            d["nm"][c, ys[j]] += 1
            if j not in vs:
                d["sk"][c, ys[j]].append(cal_p[tier][m])
        if not vs:
            d["closed"] += 1
            d["closed_pos"] += int(any(cal_p[tier][m] >= 0.5 for m in members))
    out = {}
    for (kind, tier, k), d in acc.items():
        branches = ("closed", "open") if kind == "S1" else ("close", "one", "expand")
        pooled = defaultdict(int)
        for c in CLASSES:
            for b in branches:
                pooled[b] += d["br"][c][b]
        ntot = sum(pooled.values())
        branch = {}
        for c in CLASSES:
            n_c = d["ng"][c]
            # Laplace smoothing toward the pooled branch mix (2 pseudo-groups).
            branch[c] = {
                b: (d["br"][c][b] + 2.0 * (pooled[b] + 1) / (ntot + len(branches))) / (n_c + 2.0)
                for b in branches
            }
        n_closed = d["closed"]
        s = min(1.0, risk_cap_n / n_closed) if n_closed else 0.0
        out[kind, tier, k] = StructureStats(
            kind,
            tier,
            k,
            tuple(d["ng"]),
            branch,
            dict(d["nm"]),
            {key: compress(v, 300) for key, v in d["sk"].items()},
            {key: len(v) for key, v in d["sk"].items()},
            risk_alpha=1.0 + s * d["closed_pos"],
            risk_beta=1.0 + s * (n_closed - d["closed_pos"]),
            source_groups=sum(d["ng"]),
        )
    return out
