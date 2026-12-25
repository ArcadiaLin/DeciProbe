"""Common posterior sensitivity. Same completion for all paid policies."""

from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

DEN = 10**9


def minimax(v, B):
    """Enclose min_{x in [0,1]^d} max_j (v_j+B_j x) by feasible primal and dual."""
    n, d = B.shape
    assert n and len(v) == n and B.dtype == v.dtype == np.int64
    # Arithmetic guard for all integer dot products below, including mixtures.
    assert max(abs(v) + np.abs(B).sum(1)) * (DEN + n) < 2**62
    price = B.min(0)
    mask = price < 0
    B = B[:, mask]
    d = B.shape[1]
    # If every slope on a coordinate is non-positive then x=1 is optimal.
    if d:
        always = B.max(0) <= 0
        v = v + B[:, always].sum(1)
        B = B[:, ~always]
        d = B.shape[1]
    lower = max((v + np.minimum(B, 0).sum(1)).tolist())
    upper = int(v.max())
    if lower == upper:
        return Fraction(lower), Fraction(upper)
    # A row giving the trivial lower bound may be tight by itself.
    row = int(np.argmax(v + np.minimum(B, 0).sum(1)))
    if int((v + B[:, B[row] < 0].sum(1)).max()) == lower:
        return Fraction(lower), Fraction(lower)
    fit = linprog(
        np.r_[np.zeros(d), 1],
        A_ub=np.column_stack((B, -np.ones(n))),
        b_ub=-v,
        bounds=[(0, 1)] * d + [(None, None)],
        method="highs",
    )
    if not fit.success:
        raise ArithmeticError(fit.message)
    x = np.rint(np.clip(fit.x[:-1], 0, 1) * DEN).astype(np.int64)
    weights = np.rint(np.clip(-fit.ineqlin.marginals, 0, 1) * DEN).astype(np.int64)
    total = int(weights.sum())
    assert 0 < total <= DEN + n
    # After rounding, both sides use only integers. Weak duality suffices.
    ub = Fraction(int((v * DEN + B @ x).max()), DEN)
    lb = Fraction(int(weights @ v + np.minimum(weights @ B, 0).sum()), total)
    lo = max(Fraction(lower), lb)
    hi = min(Fraction(upper), ub)
    assert lo <= hi and hi - lo < Fraction(1, 100)
    return lo, hi


def envelope(values, matrix, new, base):
    """Enclose min_x max(0, max_new V(x) - max_base V(x))."""
    if not len(new) or max(values[new]) <= max(values[base]):
        return Fraction(0), Fraction(0)
    bounds = []
    for j in sorted(base, key=lambda k: -int(values[k])):
        v = values[new] - values[j]
        g = matrix[new] - matrix[j]
        if bounds and max(v + np.minimum(g, 0).sum(1)) >= min(t[1] for t in bounds):
            continue
        bounds.append(minimax(v, g))
        if bounds[-1][1] <= 0:
            return Fraction(0), Fraction(0)
    return tuple(max(Fraction(0), min(b[i] for b in bounds)) for i in (0, 1))


def maximum(values, matrix, new, base):
    if not len(new):
        return Fraction(0), Fraction(0)
    bounds = []
    for j in new:
        lo, hi = minimax(values[base] - values[j], matrix[base] - matrix[j])
        bounds.append((-hi, -lo))
    return tuple(max(Fraction(0), max(b[i] for b in bounds)) for i in (0, 1))


def certificate(counts, observed, y, is_base, sel):
    # Collapse precisely identical coefficient columns. Constant offsets in the
    # utility common to all programs never affect a comparison, even at LIMIT.
    counts = np.asarray(counts, dtype=np.int64)
    values = counts @ (3 * y - 1)
    centered = counts - counts.min(0)
    unknown = (~observed) & (centered.max(0) > 0)
    raw = (3 * centered[:, unknown] * (1 - 2 * y[unknown])).T
    features, mult = np.unique(raw, axis=0, return_counts=True)
    matrix = features.T * mult
    base = np.flatnonzero(is_base)
    new = np.flatnonzero(~np.array(is_base))
    gain = int(values.max() - values[base].max())
    lo, hi = maximum(values, matrix, new, base)
    assert hi >= gain and lo >= 0
    result = {
        "known_union": int(observed.sum()),
        "unknown": int(unknown.sum()),
        "compressed": len(mult),
        "G": gain / 5,
        "max_lo": float(lo / 5),
        "max_hi": float(hi / 5),
        "zero_all": hi == 0,
    }
    # The center is the realized bit vector. 100% is the full ambiguity set.
    for pct in (1, 5, 10, 100):
        v, B = 100 * values, pct * matrix
        lower, upper = envelope(v, B, new, base)
        # Matrix of worst pairwise advantages, rows as alternatives, columns as incumbents.
        max_pair = np.stack(
            [v - v[j] + np.maximum(B - B[j], 0).sum(1) for j in range(len(v))], axis=1
        )
        regret = max_pair.max(0)
        fixed = max(0, int((-max_pair[base, :].max(0)).max()))
        selected = int((-max_pair[base, sel]).min())
        assert fixed <= upper <= 100 * gain and selected <= fixed and int(regret.min()) >= 0
        key = f"p{pct}_"
        result.update(
            {
                key + "min_lo": float(lower / 500),
                key + "min_hi": float(upper / 500),
                key + "positive_all": lower > 0,
                key + "zero_possible": upper == 0,
                key + "fixed": fixed / 500,
                key + "selected": selected / 500,
                key + "pure_regret": int(regret.min()) / 500,
                key + "selected_regret": int(regret[sel]) / 500,
            }
        )
    return result
