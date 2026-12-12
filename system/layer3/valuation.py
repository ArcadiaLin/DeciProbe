"""One-step values using only pre-dispatch information (paper §2.6, rule 2)."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import fsum


def _replacement_gain(cid, state, contract):
    """Gain of the K-th eligible alternative when cid is excluded.

    The default admission rule keeps state.returned sorted by descending gain.
    Only an incumbent at a full LIMIT requires finding a new runner-up.
    """
    chosen = state.returned
    if contract.limit is None or len(chosen) < contract.limit:
        return 0.0
    if cid not in chosen:
        return max(0.0, contract.gain(state.decisions[chosen[-1]].probability))
    incumbents = set(chosen)
    return max(
        (
            max(0.0, contract.gain(d.probability))
            for key, d in state.decisions.items()
            if key not in incumbents
            and d.eligible
            and d.probability is not None
            and (contract.allow_prior or d.source != "prior")
        ),
        default=0.0,
    )


@dataclass(frozen=True)
class PointwiseVOI:
    """Forecast an S0 readout as a binary signal, holding other posteriors fixed.

    Each tier needs a supplied (true positive rate, false positive rate) for the
    intended population. (1, 0) gives perfect information. The binary model is
    used only to rank actions. Actual admission uses the paid calibrated readout.
    """

    signal_rates: Mapping[str, tuple[float, float]]

    def __post_init__(self):
        for tpr, fpr in self.signal_rates.values():
            if not (0 <= tpr <= 1 and 0 <= fpr <= 1):
                raise ValueError("invalid conditional signal rates")

    def estimate_step(self, action, state, catalog, contract):
        if action.kind != "S0" or action.tier not in self.signal_rates:
            return None
        cid = action.members[0]
        d = state.decisions[cid]
        p = d.probability
        if p is None:
            return None
        cost = catalog.estimate(action)
        if contract.limit == 0:
            return 0.0, cost
        mu = _replacement_gain(cid, state, contract)
        eligible = d.eligible and (d.source != "prior" or contract.allow_prior)
        before = max(0.0, contract.gain(p) - mu) if eligible else 0.0
        tpr, fpr = self.signal_rates[action.tier]
        # Weight each branch by its probability before taking the positive part.
        # This also handles impossible signals without dividing by zero.
        r, f, n = contract.weights
        after = fsum(
            max(0.0, p * tp * (r + n - mu) - (1 - p) * fp * (f + mu))
            for tp, fp in ((tpr, fpr), (1 - tpr, 1 - fpr))
        )
        return max(0.0, after - before), cost
