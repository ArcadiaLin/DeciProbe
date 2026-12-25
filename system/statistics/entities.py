"""Cal-only entity residual estimates and a replaceable, paid-history update.

The estimates propose orders. They are neither evidence for admission nor
bounds on a future label. No model handles or evaluation data enter this file.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from math import fsum, isfinite

from system.contract.compiler import Problem
from system.physical.quota import Trial


@dataclass(frozen=True, slots=True)
class Features:
    cid: str
    entities: tuple[str, ...]
    lexical: float

    def __post_init__(self):
        if (
            not self.cid
            or not self.entities
            or not all(self.entities)
            or len(set(self.entities)) != len(self.entities)
            or not isfinite(self.lexical)
        ):
            raise ValueError("invalid free features")


@dataclass(frozen=True, slots=True)
class Example:
    features: Features
    fold: int
    scores: dict[str, float]  # calibrated scores. The reference is binary.


@dataclass(frozen=True, slots=True)
class Response:
    # Probability of being admissible and unconditional positive gain,
    # each given Y=0 and Y=1. The latter includes the non-admissions.
    rate0: float
    rate1: float
    gain0: float
    gain1: float

    def trial(self, cid, prior, ceiling):
        if not 0 <= prior <= 1:
            raise ValueError("invalid reference chance")
        p = (1 - prior) * self.rate0 + prior * self.rate1
        mean = (1 - prior) * self.gain0 + prior * self.gain1
        return Trial(cid, min(1.0, p), min(ceiling, mean / p) if p else 0.0)


@dataclass(frozen=True, slots=True)
class Stratum:
    n: int
    prior: float
    center: dict[str, float]
    response: dict[str, Response]


@dataclass(frozen=True, slots=True)
class Noise:
    slope: float
    variance: float
    weight: float


@dataclass(frozen=True)
class Fit:
    cuts: tuple[float, ...]
    strata: dict[int, Stratum]
    root: Stratum
    noise: dict[str, Noise]
    covariance: float
    entity_variance: float
    residual_variance: float
    incident_pairs: int
    n_entities: int

    def lookup(self, row: Features):
        return self.strata.get(_bin(self.cuts, row.lexical), self.root)


def _bin(cuts, value):
    return 0 if value <= 0 else 1 + bisect_left(cuts, value)


def fit(
    problem: Problem,
    rows: list[Example],
    *,
    split: str,
    excluded: int | None,
    bins=16,
    mass=8.0,
):
    """Fit on whole training entities only. The caller also cross-fits the readout."""
    if split != "cal" or type(bins) is not int or bins <= 0 or not isfinite(mass) or mass < 0:
        raise ValueError("need calibration data and valid lexical pooling")
    ref = problem.query.reference.tier
    seen, units = set(), {}
    train = []
    for r in rows:
        f = r.features
        if f.cid in seen or any(units.setdefault(e, r.fold) != r.fold for e in f.entities):
            raise ValueError("repeated row or entity crossing folds")
        seen.add(f.cid)
        if excluded is None or r.fold != excluded:
            train.append(r)
    if not train:
        raise ValueError("empty training set")
    tiers = tuple(train[0].scores)
    if ref not in tiers or any(
        t.scores.keys() != train[0].scores.keys()
        or t.scores[ref] not in (0, 1)
        or not all(0 <= p <= 1 for p in t.scores.values())
        for t in train
    ):
        raise ValueError("incomplete paired training support")
    positive = sorted(t.features.lexical for t in train if t.features.lexical > 0)
    cuts = (
        tuple(sorted({positive[(len(positive) * j - 1) // bins] for j in range(1, bins)}))
        if positive
        else ()
    )
    grouped = defaultdict(list)
    for t in train:
        grouped[_bin(cuts, t.features.lexical)].append(t)

    def describe(group, parent=None):
        n = len(group)
        prior_n = mass if parent else 0.0
        center, responses = {}, {}
        for tier in tiers:
            mean = fsum(t.scores[tier] for t in group)
            center[tier] = (mean + (prior_n * parent.center[tier] if parent else 0)) / (n + prior_n)
            if tier == ref:
                responses[tier] = Response(0, 1, 0, problem.query.A)
                continue
            count, yes, gains = [0, 0], [0, 0], [0.0, 0.0]
            for t in group:
                y = int(t.scores[ref])
                p = t.scores[tier]
                count[y] += 1
                g = problem.gain(p)
                if problem.eligible(tier, p) and g >= 0:
                    yes[y] += 1
                    gains[y] += g
            # Missing class at the root uses the unconditional response
            # of this tier, not a synthetic zero-error observation.
            base = (
                parent.response[tier]
                if parent
                else Response(sum(yes) / n, sum(yes) / n, sum(gains) / n, sum(gains) / n)
            )

            def pool(a, i, average, count=count):
                denom = count[i] + prior_n
                return (a[i] + prior_n * average) / denom if denom else average

            responses[tier] = Response(
                pool(yes, 0, base.rate0),
                pool(yes, 1, base.rate1),
                pool(gains, 0, base.gain0),
                pool(gains, 1, base.gain1),
            )
        return Stratum(n, center[ref], center, responses)

    root = describe(train)
    strata = {b: describe(g, root) for b, g in grouped.items()}
    residuals = defaultdict(list)
    sq = dict.fromkeys(tiers, 0.0)
    cross = dict.fromkeys(tiers, 0.0)
    for row in train:
        s = strata[_bin(cuts, row.features.lexical)]
        e = row.scores[ref] - s.prior
        for unit in row.features.entities:
            residuals[unit].append(e)
        for tier, score in row.scores.items():
            z = score - s.center[tier]
            sq[tier] += z * z
            cross[tier] += z * e
    n = len(train)
    pairs = sum(len(v) * (len(v) - 1) for v in residuals.values())
    cov = (
        fsum(fsum(v) ** 2 - fsum(x * x for x in v) for v in residuals.values()) / pairs
        if pairs
        else 0
    )
    v = sq[ref] / n
    # Under additive exchangeable effects the sum of distinct endpoint
    # variances cannot exceed the response variance. Project into this range.
    tau2 = min(v / max(len(r.features.entities) for r in train), max(0.0, cov))
    noise = {}
    for tier in tiers:
        slope = cross[tier] / sq[ref] if sq[ref] else 0.0
        variance = sq[tier] / n
        weight = 0.0
        if tau2 > 0 and slope > 0:
            scaled = variance / (slope * slope)
            # The perfect within-entity agreement limit gets finite weight.
            weight = tau2 / max(tau2 / n, scaled - tau2)
        noise[tier] = Noise(slope, variance, weight)
    return Fit(cuts, strata, root, noise, cov, tau2, v, pairs, len(residuals))


@dataclass(frozen=True, slots=True)
class Target:
    public: Features
    cell: Stratum
    noise: dict[str, Noise]


def target(row: Features, estimate: Fit):
    return Target(row, estimate.lookup(row), estimate.noise)


class Feedback:
    """Only settled direct judgments enter. A review supersedes its low signal."""

    def __init__(self, targets: dict[str, Target], reference: str):
        self.targets, self.reference = targets, reference
        self.paid = {}
        self.effects = {}  # entity -> (weighted centered signal, weight)

    def observe(self, cid: str, tier: str, signal: float):
        old = self.paid.get(cid)
        if (
            not 0 <= signal <= 1
            or tier == self.reference
            and signal not in (0, 1)
            or old
            and (old[0] == self.reference or tier != self.reference)
        ):
            raise ValueError("invalid or repeated evidence")
        t = self.targets[cid]
        m = t.noise[tier]
        weight = m.weight
        z = weight * (signal - t.cell.center[tier]) / m.slope if weight else 0.0
        for e in t.public.entities:
            a, b = self.effects.get(e, (0.0, 0.0))
            if old:
                a -= old[1]
                b -= old[2]
            self.effects[e] = a + z, b + weight
        self.paid[cid] = (tier, z, weight)

    def prior(self, cid: str):
        """Leave the candidate's own receipt out, even for upgrade proposals."""
        item = self.targets[cid]
        p = item.cell.prior
        old = self.paid.get(cid)
        for e in item.public.entities:
            a, b = self.effects.get(e, (0.0, 0.0))
            if old:
                a -= old[1]
                b -= old[2]
            if b > 0:
                p += a / (1 + b)
        return min(1.0, max(0.0, p))
