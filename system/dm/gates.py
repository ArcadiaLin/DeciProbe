"""Layer-2 gate rules of the two group reductions (系统描述 §2.3).

Pure functions: they map one group observation and the set F_G of members that still need a
same-tier direct judgment to the verification set D_G. Group conclusions never overwrite an
existing pointwise judgment; members already judged are simply not in F_G.
"""

from __future__ import annotations

from math import isclose
from typing import NamedTuple

from system.dm.records import ActionSpec, Observation


class GateResult(NamedTuple):
    verify: tuple[int, ...]  # member positions in D_G
    branch: str  # S1: closed|open ; S2: close|one|expand
    witness: int | None = None  # S2 'one' branch: position of i_j


def existence_gate(q_group: float, fresh: tuple[int, ...], theta_open: float) -> tuple[int, ...]:
    """D_G = F_G if q_G >= θ_open else ∅."""
    return tuple(fresh) if q_group >= theta_open else ()


def existence(q_group: float | None, fresh: tuple[int, ...], theta_open: float) -> GateResult:
    if q_group is None:  # invalid readout -> pointwise fallback
        return GateResult(tuple(fresh), "open")
    v = existence_gate(q_group, fresh, theta_open)
    return GateResult(v, "open" if v or q_group >= theta_open else "closed")


def witness_gate(
    probs: tuple[float, ...] | None, fresh: tuple[int, ...], theta0: float, theta1: float
) -> GateResult:
    """Unique-witness gate on (s_0, s_1, ..., s_k, s_multi).

    j = argmax with ties broken by the listed order.
      j = 0 and s_0 > θ_0               -> ∅                 (close)
      1 <= j <= k and s_0 + s_j >= θ_1  -> {i_j} ∩ F_G       (one)
      otherwise                         -> F_G               (expand)
    Invalid readouts fall back to pointwise verification of F_G.
    """
    if not probs:
        return GateResult(tuple(fresh), "expand")
    k = len(probs) - 2
    j = max(range(len(probs)), key=lambda x: (probs[x], -x))
    s0 = probs[0]
    if j == 0 and s0 > theta0:
        return GateResult((), "close")
    if 1 <= j <= k and s0 + probs[j] >= theta1:
        w = j - 1
        return GateResult(tuple(x for x in (w,) if x in set(fresh)), "one", w)
    return GateResult(tuple(fresh), "expand")


def readout(a: ActionSpec, o: Observation) -> tuple[float, ...] | None:
    p = o.probabilities
    size = len(a.members) + 2 if a.kind == "S2" else 2
    if o.invalid or o.overflow or o.error or len(p) != size:
        return None
    if not all(0 <= x <= 1 for x in p) or not isclose(sum(p), 1, abs_tol=1e-8):
        return None
    return p


def group_gate(kind, probabilities, fresh, theta_open, theta0, theta1):
    """Use the same pure readout rules for finite settlement and calibration."""
    if kind == "S1":
        q = None if probabilities is None else probabilities[1]
        return existence(q, fresh, theta_open)
    if kind == "S2":
        return witness_gate(probabilities, fresh, theta0, theta1)
    raise ValueError("unsupported group")
