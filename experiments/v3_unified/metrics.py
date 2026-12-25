"""Offline scoring. No policy imports this module."""

from __future__ import annotations

from hashlib import sha256

import numpy as np


def score(q, indices, y):
    if y is None:
        return None
    if len(np.unique(indices)) != len(indices) or np.any(indices < 0) or np.any(indices >= len(y)):
        raise ValueError("invalid output identities")
    tp = int(y[indices].sum())
    fp = len(indices) - tp
    m = int(y.sum())
    available = m if q.limit is None else min(m, q.limit)
    if (q.limit is not None and len(indices) > q.limit) or tp > available or fp < 0:
        raise ValueError("invalid return")
    u = q.r_tp * tp - q.l_fp * fp - q.l_fn * (available - tp)
    loss = q.A * (available - tp) + q.F * fp
    if abs(u + loss - q.r_tp * available) > 1e-8:
        raise ValueError("inconsistent paired loss")
    return {
        "tp": tp,
        "fp": fp,
        "m": m,
        "slots": available,
        "u": u,
        "loss": loss,
        "norm": u / (q.r_tp * available) if available else None,
        "precision": tp / len(indices) if len(indices) else None,
        "recall": tp / m if m else None,
        "f1": 2 * tp / (m + len(indices)) if m + len(indices) else None,
    }


def returns(indices):
    return sha256(np.asarray(indices, dtype="<i4").tobytes()).hexdigest()
