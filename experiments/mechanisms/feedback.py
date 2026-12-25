"""Independent receipt checks under the original five-percent anchor comparison."""

from fractions import Fraction

import numpy as np

from system.dm.records import Observation
from system.statistics.fitting import map_fit

REF = "tdec_9b"

TUNE_SHARE = 0.05


def fit_paid_pairs(z, y):
    """Expose only the two fitted coefficients to the feedback program."""
    fit = map_fit(np.array(z), np.array(y), np.zeros(2), np.eye(2))
    a, b = fit.theta
    return (1 + float(a), float(b)) if fit.interior else None


def receipts(waves):
    """Blind verification releases one wave only after matching the outgoing order."""
    remaining = iter(waves)

    def read(batch):
        record = next(remaining, None)
        if not record or record["keys"] != [a.key for a in batch]:
            raise ValueError("changed dispatch before next receipt")
        return tuple(
            Observation(a.key, (1 - v, v)) for a, v in zip(batch, record["values"], strict=True)
        )

    return remaining, read


def audit(doc, menu, raw, prices, cap, name):
    actions = {a.key: a for row in menu.values() for a in (row.low, row.high)}
    used, paid, costs = set(), set(), dict.fromkeys(("exec", "tune"), Fraction())
    for w in doc["waves"]:
        width = len(w["keys"])
        if not 0 < width <= 64 or w["account"] != ("tune" if w["purpose"] == "anchors" else "exec"):
            raise ValueError("invalid wave or payer")
        charge = Fraction()
        for key, v in zip(w["keys"], w["values"], strict=True):
            a = actions[key]
            c = a.members[0]
            if (
                key in used
                or raw[key] != v
                or a.tier != w["tier"]
                or (a.tier == REF and c not in paid)
            ):
                raise ValueError("unpaid, duplicate, unpaired or altered receipt")
            used.add(key)
            paid.add(c)
            charge += Fraction(prices(a, width))
        costs[w["account"]] += charge
        if Fraction(w["charge"]) != charge or sum(costs.values()) > cap:
            raise ValueError("price or cap mismatch")
    tune = Fraction(cap * TUNE_SHARE) if name == "anchors" else Fraction()
    result = doc["returned"]
    if (
        doc["failed"]
        or len(set(result)) != len(result)
        or not set(result) <= paid
        or {a: str(v) for a, v in costs.items()} != doc["cost"]
        or costs["tune"] > tune
        or Fraction(doc["refund"]) != tune - costs["tune"]
    ):
        raise ValueError("terminal or account mismatch")
