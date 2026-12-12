"""Compare paid alternatives at the same observable history (paper §5.5)."""

from dataclasses import dataclass

from system.contracts import Proposal, RunOutcome
from system.runner import audit_trace, run

from .metrics import paired_difference


@dataclass(frozen=True)
class Alternative:
    """A decision point can include a set of atoms sharing one frozen gate."""

    keys: tuple[str, ...]
    thresholds: tuple[float, ...] | None = None


class _Branch:
    def __init__(self, prefix, alternative):
        self.prefix = prefix
        self.alternative = alternative

    def propose_wave(self, state, catalog, contract):
        if state.wave < len(self.prefix):
            w = self.prefix[state.wave]
            state.memory["thresholds"] = w.thresholds
            return Proposal(tuple(catalog.actions[k] for k in w.proposed), w.reason, w.estimate)
        if state.wave == len(self.prefix) and self.alternative:
            state.memory["thresholds"] = self.alternative.thresholds
            return Proposal(
                tuple(catalog.actions[k] for k in self.alternative.keys), "counterfactual"
            )
        return Proposal(reason="frozen")


def compare_actions(
    history: RunOutcome,
    wave: int,
    alternatives: dict[str, Alternative],
    bundle,
    truth,
    **components,
):
    """Rebuild a prefix with the runner, charge the action and its induced S0s.

    The frozen prefix is never provided to a deployed controller. Restrict to
    decision boundaries in budget trials; never silently fork an automatic repair.
    """
    if history.contract.has_floor or not 0 <= wave <= len(history.traces):
        raise ValueError("expected a budget-only decision point")
    if (
        history.provenance != bundle.provenance
        or {d.candidate_id for d in history.decisions} != truth.labels.keys()
    ):
        raise ValueError("wrong replay domain")
    prefix = history.traces[:wave]
    if prefix and prefix[-1].pending:
        raise ValueError("finish outstanding verification before branching")

    def replay(alt):
        r = run(history.contract, _Branch(prefix, alt), bundle, **components)
        if len(r.traces) < wave:
            raise ValueError("prefix cannot be replayed")
        for before, after in zip(prefix, r.traces[:wave], strict=True):
            if any(
                getattr(before, k) != getattr(after, k)
                for k in (
                    "proposed",
                    "dispatched",
                    "observations",
                    "updates",
                    "returned",
                    "reserved",
                    "settled",
                    "pending",
                    "thresholds",
                )
            ):
                raise ValueError("observable history changed")
        audit_trace(r, bundle, curves=components.get("curves"))
        return r

    before = replay(None)
    if len(before.traces) != wave:
        raise ValueError("cannot branch during automatic work")
    records = {}
    for name, alt in alternatives.items():
        if (
            not alt.keys
            or len(set(alt.keys)) != len(alt.keys)
            or len(alt.keys) > history.contract.wave_size
        ):
            raise ValueError("invalid alternative")
        r = replay(alt)
        attempts = r.traces[wave:]
        executed = bool(attempts) and tuple(a.key for a in attempts[0].dispatched) == alt.keys
        entering = set(r.returned) - set(before.returned)
        leaving = set(before.returned) - set(r.returned)
        changed = {d.candidate_id for w in attempts for d in w.updates}
        delta = None
        if executed and all(truth.labels[i] is not None for i in entering | leaving):
            delta = paired_difference(
                r.returned, before.returned, truth.labels, history.contract.weights
            )
        records[name] = {
            "executed": executed,
            "delta": delta,
            "cost": r.cost - before.cost,
            "affected": sorted(changed),
            "entering": sorted(entering),
            "leaving": sorted(leaving),
            "calls": sum(len(w.dispatched) for w in attempts),
            "reason": r.stop_reason,
        }
    return records
