"""Synthetic calibration law, empty public bundle and independently keyed receipts.

The generator uses one latent reference bit per candidate. Conditional on this bit,
the three lower-tier direct signals are independent. The group queries read the
true count class and (for S2) the position of a lone positive. These ideal gates
can disagree with noisy same-tier direct judgments. No real workload is opened.

The frozen prior is uniform across buckets. The optional drift test changes only
the backend prevalence, retaining the old calibration and tariff on the board.
"""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from math import comb, fsum, isclose, isfinite
from numbers import Real

import numpy as np

from system.contracts import ActionSpec, Candidate, Observation, ReplayBundle
from system.v2.catalog import Catalog, StructureStats, TransitionTable
from system.v2.contract import ReferenceProtocol
from system.v2.costs import CostModel
from system.v2.utility import platt

TIERS = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
# Positive-signal probabilities, in percent, indexed by Y = 0, 1.
_RATES = dict(zip(TIERS, ((19, 75), (12, 82), (8, 94), (0, 100)), strict=True))
_PRICE = dict(zip(TIERS, (1.0, 1.6, 2.8, 5.0), strict=True))
# Bayes at pi = 1/4. These are the raw negative and positive scores.
_SCORES = {
    t: ((100 - h) / (100 - h + 3 * (100 - f)), h / (h + 3 * f)) for t, (f, h) in _RATES.items()
}


class SyntheticSurface:
    version = "synthetic-token-batch-v1"

    @staticmethod
    def call_cost(tier, kind, tokens, wave_size=32):
        return _PRICE[tier] * (tokens / 100 + 0.6 / wave_size) * (1.12 if kind == "S2" else 1.0)


def _signal(tier):
    # Exact conditional histograms. The 300:100 synthetic counts encode pi=1/4.
    scores = _SCORES[tier]
    if tier != TIERS[-1]:
        scores = tuple(platt(q, 1.0, 0.0) for q in scores)
    return {
        y: np.repeat(scores, (100 - rate, rate)).repeat(1 if y else 3)
        for y, rate in enumerate(_RATES[tier])
    }


def _structure(kind, tier, signal):
    # Multinomial masses scaled by 4**4. Class 2 contains counts 2, 3 and 4.
    groups = [0, 0, 0]
    members = {(c, y): 0 for c in range(3) for y in (0, 1)}
    for n in range(5):
        weight = comb(4, n) * 3 ** (4 - n)
        c = min(2, n)
        groups[c] += weight
        members[c, 1] += n * weight
        members[c, 0] += (4 - n) * weight
    selected = ("closed", "open", "open") if kind == "S1" else ("close", "one", "expand")
    branches = {
        c: {name: float(name == choice) for name in dict.fromkeys(selected)}
        for c, choice in enumerate(selected)
    }
    # Only negatives can be skipped. The gate uses Y, never the noisy S0 score.
    skipped = {
        (c, y): size if not y and (c == 0 or (kind == "S2" and c == 1)) else 0
        for (c, y), size in members.items()
    }
    skip_scores = {key: signal[0].copy() for key, size in skipped.items() if size}
    # V2's closed-group Beta diagnostic counts noisy same-tier direct positives.
    # It is separate from the reference false-close rate, which is exactly zero.
    disagree = 1 - (1 - _RATES[tier][0] / 100) ** 4
    return StructureStats(
        kind,
        tier,
        4,
        tuple(groups),
        branches,
        members,
        skip_scores,
        skipped,
        risk_alpha=1 + 20 * disagree,
        risk_beta=1 + 20 * (1 - disagree),
        source_groups=sum(groups),
    )


def _catalog():
    signal = {t: _signal(t) for t in TIERS}
    # Both bins use the same high-tier conditional law given Y. Transitions to
    # the reference are exact protocol decisions, as in the native V2 Catalog.
    transitions = {
        (lo, hi): TransitionTable((0.0, 0.5, 1.0), [_signal(hi), _signal(hi)], _signal(hi))
        for i, lo in enumerate(TIERS[:-1])
        for hi in TIERS[i + 1 : -1]
    }
    structures = {
        (kind, tier, 4): _structure(kind, tier, signal[tier])
        for tier in TIERS
        for kind in ("S1", "S2")
    }
    return Catalog(
        task="synthetic",
        reference=asdict(ReferenceProtocol()),
        tiers=TIERS,
        platt=dict.fromkeys(TIERS, (1.0, 0.0)),
        signal=signal,
        transitions=transitions,
        selectivity_prior=0.25,
        selectivity_n=400,
        map_prior={t: (np.zeros(2), 0.25 * np.eye(2)) for t in TIERS},
        structures=structures,
        bucket_specs={
            "bm25__zero_bucket_then_quantile__k4": {
                "feature": "bm25",
                "variant": "zero_bucket_then_quantile",
                "zero": True,
                "edges": [1.5, 2.5],
            },
            "bge_m3_cos__quantile__k4": {
                "feature": "bge_m3_cos",
                "variant": "quantile",
                "zero": False,
                "edges": [-0.5, 0.0, 0.5],
            },
        },
        notes={"split": "cal", "synthetic": True, "independent_s0_given_y": True},
    )


def make_domain(n=16, *, groups=True, prices=None):
    """Return (public bundle, synthetic Catalog, V2 CostModel). No realized scores."""
    if type(n) is not int or n <= 0 or type(groups) is not bool:
        raise ValueError("positive domain size and Boolean group switch required")
    costs = CostModel(surface=SyntheticSurface() if prices is None else prices)
    cat = _catalog()
    items = tuple(Candidate(f"i{i:06d}", features=(("bm25", float(i % 4)),)) for i in range(n))
    kinds = ("S0", "S1", "S2") if groups else ("S0",)
    fees = {
        (tier, kind): costs.tokens_cost(tier, kind, 100 if kind == "S0" else 128)
        for tier in TIERS
        for kind in kinds
    }
    if any(not isfinite(v) or v <= 0 for v in fees.values()):
        raise ValueError("invalid nominal price")
    actions = [
        ActionSpec(f"{c.candidate_id}/{t}", "S0", t, (c.candidate_id,), 100, fees[t, "S0"])
        for c in items
        for t in TIERS
    ]
    if groups:
        for i in range(0, n - 3, 4):
            gid = f"g{i // 4:06d}"
            members = tuple(c.candidate_id for c in items[i : i + 4])
            for kind in ("S1", "S2"):
                for tier in TIERS:
                    actions.append(
                        ActionSpec(
                            f"{gid}/{kind}/{tier}",
                            kind,
                            tier,
                            members,
                            128,
                            fees[tier, kind],
                            gid,
                            4,
                            "synthetic::single::all",
                        )
                    )
    provenance = (
        ("task", "synthetic"),
        ("split", "synthetic"),
        ("protocol", cat.reference["protocol"]),
    )
    return ReplayBundle(items, tuple(actions), (), provenance=provenance), cat, costs


def _percentile(key: str) -> int:
    # The first byte below 200 gives two equally numerous outcomes per percentile.
    data = key.encode()
    while True:
        data = sha256(data).digest()
        for b in data:
            if b < 200:
                return b % 100


def response(seed, *, reverse=False, drift=False):
    """Return a private, request-order-independent answer function for Endpoint."""
    if type(seed) is not int or type(reverse) is not bool or type(drift) is not bool:
        raise ValueError("expected integer seed and Boolean switches")
    priors = (5, 15, 30, 50) if drift else (25,) * 4
    if reverse:
        priors = priors[::-1]

    def truth(cid):
        if not cid.startswith("i") or not cid[1:].isdecimal():
            raise ValueError("expected a synthetic candidate")
        return _percentile(f"{seed}/Y/{cid}") < priors[int(cid[1:]) % 4]

    def answer(a: ActionSpec):
        if a.tier not in TIERS or a.kind not in ("S0", "S1", "S2"):
            raise ValueError("unknown synthetic question")
        if a.kind == "S0":
            (cid,) = a.members
            hit = _percentile(f"{seed}/{a.tier}/{cid}") < _RATES[a.tier][truth(cid)]
            return _SCORES[a.tier][hit]
        labels = tuple(truth(cid) for cid in a.members)
        total = sum(labels)
        if a.kind == "S1":
            return float(total > 0)
        index = 0 if not total else (1 + labels.index(True) if total == 1 else len(labels) + 1)
        return tuple(float(i == index) for i in range(len(labels) + 2))

    return answer


def _read(a, raw, charge):
    if raw is None:
        return Observation(a.key, (), invalid=True, card_seconds=charge, error="PAID_EMPTY")
    if a.kind == "S2":
        valid = isinstance(raw, tuple) and len(raw) == len(a.members) + 2
        probs = raw if valid else ()
    else:
        probs = (1 - raw, raw) if isinstance(raw, Real) else ()
    if (
        not probs
        or not all(isinstance(x, Real) and 0 <= x <= 1 for x in probs)
        or not isclose(fsum(probs), 1.0, abs_tol=1e-6)
    ):
        return Observation(a.key, (), invalid=True, card_seconds=charge, error="INVALID_READOUT")
    return Observation(a.key, tuple(map(float, probs)), card_seconds=charge)


class Endpoint:
    """Single-use simulated DM. The host validates actions against the public menu."""

    budget_mode = "measured_predictive"

    def __init__(self, costs, answer, *, ratio=1.0):
        if type(ratio) not in (int, float) or not isfinite(ratio) or ratio <= 0:
            raise ValueError("invalid charge multiplier")
        if not callable(answer):
            raise TypeError("answer must be callable")
        self.costs = costs
        self.surface = costs.surface
        self._answer = answer
        self.ratio = float(ratio)
        self._claimed = False
        self._used = set()
        self.log = []
        self.spent = 0.0

    def claim(self):
        if self._claimed:
            raise PermissionError("endpoint already bound to a query")
        self._claimed = True

    @property
    def used(self):
        return frozenset(self._used)

    def provenance(self):
        return (
            ("backend", "SyntheticEndpoint"),
            ("surface_version", self.costs.version),
            ("charge_ratio", str(self.ratio)),
            ("clock", "same_tier_wave_width"),
        )

    def execute(self, actions):
        actions = tuple(actions)
        if not actions:
            return ()
        if any(a.kind not in ("S0", "S1", "S2") or not a.key for a in actions):
            raise ValueError("unsupported synthetic action")
        keys = tuple(a.key for a in actions)
        if len(set(keys)) != len(keys) or self._used.intersection(keys):
            raise PermissionError("repeated request")
        prices = self.costs.wave(actions)
        charges = tuple(self.ratio * prices[k] for k in keys)
        if any(not isfinite(c) or c <= 0 for c in charges):
            raise ValueError("invalid synthetic wave fee")
        self._claimed = True
        self._used.update(keys)
        self.log.append(keys)
        self.spent = fsum((self.spent, *charges))
        return tuple(_read(a, self._answer(a), c) for a, c in zip(actions, charges, strict=True))


class SyntheticView:
    """Private synthetic proxy with a full-domain prepaid price and no real embeddings."""

    identity = "synthetic-index-cos-v1"

    def __init__(self, seed, cost):
        if type(seed) is not int or cost <= 0 or not isfinite(cost):
            raise ValueError("need a private synthetic seed and a positive price")
        self._seed = seed
        self.cost = cost
        self.used = False

    def purchase(self, ids):
        if self.used:
            raise PermissionError("view already bound")
        self.used = True
        return tuple((i, (_percentile(f"{self._seed}/view/{i}") - 50) / 50) for i in ids)
