"""Offline heads and the single-tier execution rule, without evaluation data."""

from __future__ import annotations

import numpy as np
from frames import check, id_hash, table
from scipy.optimize import minimize
from scipy.special import expit, logit

from experiments.v3_unified.data import catalog, ordered
from experiments.v3_unified.protocol import TIERS

LOCAL = ("08", "2", "4", "9")
SENSORS = (*LOCAL, "G1", "G2")
GROUPS = {
    "32": (0, 32),
    "64": (0, 64),
    "128": (0, 128),
    "256": (0, 256),
    "b2": (64, 128),
    "b3": (128, 192),
    "b4": (192, 256),
}
B64 = ("64", "b2", "b3", "b4")
NATIVE = "cat"


def clipped(raw):
    return logit(np.clip(raw, 1e-6, 1 - 1e-6))


def fit(x, y, monotone):
    x = np.asarray(x, dtype=float).reshape(len(y), -1)
    check(np.all(np.isfinite(x)) and np.all((y >= 0) & (y <= 1)) and len(y) > 0, "invalid fit")
    d = x.shape[1]
    check(not monotone or d == 1, "one deployed input")
    X = np.column_stack((x, np.ones(len(y))))
    penalty = np.array([1.0] * d + [0.1])
    prior = np.array([1.0 / d] * d + [0.0])

    def objective(w):
        z = X @ w
        residual = w - prior
        val = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * ((penalty * residual) @ residual)
        grad = X.T @ (expit(z) - y) + penalty * residual
        return float(val), grad

    bounds = [(0, None), (None, None)] if monotone else None
    res = minimize(
        objective,
        prior,
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options={"maxiter": 500, "gtol": 1e-9, "ftol": 1e-15, "maxls": 50},
    )
    w = res.x
    gradient = objective(w)[1]
    if monotone and w[0] == 0 and gradient[0] > 0:
        gradient[0] = 0
    err = float(np.max(np.abs(gradient))) / len(y)
    check(err < 1e-6 and np.all(np.isfinite(w)), "failed KKT", err, res.message)
    return w.tolist(), err


def raw_table(f):
    """Host-side array construction. Test data are visible only to the replay host."""
    result = []
    for tier in TIERS:
        row = table("s0", f.task, f.split, ["cid", "prob_true", "raw_ge_05"], tier=tier)
        check(len(row) == f.n, "incomplete local S0")
        row = ordered(row, "cid", f.cids)
        p = row["prob_true"].to_numpy().astype(float)
        check(
            np.array_equal(p >= 0.5, row["raw_ge_05"].to_numpy()) and np.all((p >= 0) & (p <= 1)),
            "invalid S0",
        )
        result.append(p)
    return np.asarray(result)


def fixed(task):
    coeff = [list(catalog(task).coefficients[i]) for i in range(3)]
    return {
        "cat": {"kind": "cat", "ab": coeff},
        "rank": {"kind": "rank", "ab": coeff},
        "raw": {"kind": "raw"},
    }


def map_one(head, tier, p):
    """Only paid scores for this tier. Rank on logits avoids spurious floating ties."""
    kind = head["kind"]
    if kind == "raw":
        return p, p
    if tier == 3 and kind in ("cat", "rank"):
        q = (p >= 0.5).astype(float)
        return q, p if kind == "rank" else q
    a, b = head["ab"][tier]
    eta = a * clipped(p) + b
    q = expit(eta)
    return q, eta if kind == "fit" else q


def admit(head, tier, paid, p, penalty, k):
    """No reference, gold, other tiers or undispatched probabilities in this function."""
    check(len(paid) == len(p), "paid local prefix")
    q, rank = map_one(head, tier, p)
    gain = 2 * q - penalty * (1 - q)
    keep = np.flatnonzero(gain >= 0)
    score = rank if head["kind"] in ("fit", "rank", "raw") else gain
    if head["kind"] == "rank" and tier != 3:
        score = gain
    keys = paid[keep]
    order = np.lexsort((keys, -score[keep]))
    return keys[order[:k]].astype(np.int32)


def decisions(f, raw, head):
    output = []
    for r in f.rows:
        tier = r["tier"]
        paid = f.paid(r)
        check(id_hash(paid) == r["paid"], "stale payment")
        output.append(admit(head, tier, paid, raw[tier, paid], r["fp"], r["k"]))
    return output


def learn(f, raw, cloud, idx):
    check(
        f.split == "cal" and cloud.shape == (2, 256) and len(set(idx)) == len(idx) == 256,
        "cal only",
    )
    X = clipped(raw.T)
    refs = {"9H.all": (raw[3] >= 0.5).astype(float), "9S.all": raw[3]}
    heads = fixed(f.task)
    models = {}

    def train(key, take, target, *, panel=True):
        ab = []
        errors = []
        for t in range(4):
            w, e = fit(X[take, t], target, True)
            ab.append(w)
            errors.append(e)
        heads[key] = {
            "kind": "fit",
            "ab": ab,
            "error": max(errors),
            "take": id_hash(take),
            "n": len(take),
        }
        if panel:
            w, e = fit(X[take], target, False)
            models[key] = {"w": w, "error": e}
            refs[key] = expit(X @ np.array(w[:-1]) + w[-1])
            # The direct sampler uses positions only. The offset is applied
            # on the same sampled subset, not to unobserved out-of-sample rows.
            refs["sample-" + key] = (take, target)

    for key in list(refs):
        train(key, np.arange(f.n), refs[key], panel=False)
    teachers = dict(zip(SENSORS, np.vstack((raw[:, idx], cloud)), strict=True))
    for group, (a, b) in GROUPS.items():
        for origin, y in teachers.items():
            if origin not in ("9", "G1", "G2") and group != "256":
                continue
            for kind in ("H", "S"):
                z = y[a:b] if kind == "S" else (y[a:b] >= 0.5).astype(float)
                train(f"{origin}{kind}.{group}", idx[a:b], z)
    return heads, models, refs
