"""Layer 2: stateless judgment execution (§2.3).

The executor receives requests that bind an action (view, structure, tier, protocol), its
purpose/account and, for reductions, the member positions F_G that still need a same-tier
direct judgment. It returns native observations, the gate's verification set D_G, validity
and the measured charge. It keeps no cross-wave state besides the backend handle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..contracts import ActionSpec, Observation
from .gates import GateResult, existence, witness_gate


@dataclass(frozen=True)
class Request:
    action: ActionSpec
    purpose: str  # explore | scan | upgrade | verify | group | probe_group | probe_pair | anchor | audit
    account: str = "exec"
    predicted: float = 0.0
    fresh: tuple[int, ...] = ()  # F_G positions for reductions
    extra: bool = False  # probe-only charge (§5.1)
    gain: float = 0.0
    reason: str = ""
    commit_key: str = ""  # drawn commitment for verification
    probe_id: str = ""  # group key owning an extra probe bundle


@dataclass(frozen=True)
class Result:
    request: Request
    observation: Observation
    charge: float
    valid: bool
    q: float | None = None  # S0 prob_true or S1 group score
    probs: tuple[float, ...] | None = None
    gate: GateResult | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Executor:
    backend: object
    gates: dict

    def execute(self, requests: list[Request]) -> list[Result]:
        if not requests:
            return []
        actions = tuple(r.action for r in requests)
        obs = self.backend.execute(actions)
        out = []
        for r, o in zip(requests, obs, strict=True):
            if o.key != r.action.key:
                raise RuntimeError("backend returned observations out of order")
            charge = float(o.card_seconds) if o.card_seconds is not None else float(r.action.cost)
            valid = bool(o.probabilities) and not o.invalid
            a = r.action
            q = probs = gate = None
            if a.kind == "S0":
                q = float(o.probabilities[1]) if valid else None
            elif a.kind == "S1":
                q = float(o.probabilities[1]) if valid else None
                gate = existence(q, r.fresh, self.gates["theta_open"])
            elif a.kind == "S2":
                probs = tuple(o.probabilities) if valid else None
                gate = witness_gate(probs, r.fresh, self.gates["theta0"], self.gates["theta1"])
            elif a.kind == "S4":
                probs = tuple(o.probabilities) if valid else None
            out.append(Result(r, o, charge, valid, q, probs, gate))
        return out
