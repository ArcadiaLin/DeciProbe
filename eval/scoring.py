"""Score a frozen return set against one declared reference or external label domain."""

from collections.abc import Iterable, Mapping


def score(
    returned, labels: dict[str, int], K: float, r_tp: float, l_fp: float, l_fn: float, domain=None
) -> dict:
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


def g(p: float, A: float, F: float) -> float:
    """Single-item expected gain g(p) = A p - F (1 - p)."""
    return A * p - F * (1.0 - p)


def utility(
    returned: Iterable[str], labels: Mapping[str, int], K: float, r_tp, l_fp, l_fn
) -> float:
    """U(R, Y; K) = R_TP TP_R - L_FP FP_R - L_FN (min(K, M*) - TP_R)."""
    R = list(dict.fromkeys(returned))
    if len(R) > K:
        raise ValueError("|R| > K")
    tp = sum(int(labels[c]) for c in R)
    fp = len(R) - tp
    m_star = sum(int(v) for v in labels.values())
    return r_tp * tp - l_fp * fp - l_fn * (min(K, m_star) - tp)


def paired_difference(
    R_pi: Iterable[str], R_ref: Iterable[str], labels: Mapping[str, int], A, F
) -> float:
    """D(Y) = U(R_pi) - U(R_ref): only the symmetric difference contributes (§1.1)."""
    a, b = set(R_pi), set(R_ref)
    return sum(g(labels[i], A, F) for i in a - b) - sum(g(labels[i], A, F) for i in b - a)
