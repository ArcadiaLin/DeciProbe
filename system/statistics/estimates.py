"""Cal-only expected admission gain and verification frequencies for fresh requests."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum, inf, isfinite, nextafter

from system.contract.compiler import Problem
from system.dm.gates import group_gate
from system.dm.records import ActionSpec
from system.physical.waves import Prices


@dataclass(frozen=True)
class Inputs:
    """Public inputs for one request. The group order is part of its identity."""

    action: ActionSpec
    lexical: float
    length: int
    direct: tuple[ActionSpec, ...] = ()

    @property
    def shape(self):
        return self.action.tier, self.action.kind, len(self.action.members)


@dataclass(frozen=True)
class Sample:
    inputs: Inputs
    gain: float
    verified: tuple[int, ...]  # one bit per group member, empty for S0
    fold: int
    loss: float | None = None


@dataclass(frozen=True)
class Bins:
    positive: tuple[float, ...]
    length: tuple[int, ...]

    @classmethod
    def fit(cls, points: Iterable[Inputs]) -> Bins:
        """Freeze bins using only the free single-item features on calibration."""
        rows = tuple(points)
        if not rows or any(p.action.kind != "S0" for p in rows):
            raise ValueError("need direct calibration features")

        def cuts(values, n):
            xs = sorted(values)
            if not xs:
                return ()
            return tuple(sorted({xs[(len(xs) * i - 1) // n] for i in range(1, n)}))

        return cls(
            cuts((p.lexical for p in rows if p.lexical > 0), 8),
            cuts((p.length for p in rows), 4),
        )

    def keys(self, request: Inputs):
        bucket = 0 if request.lexical <= 0 else 1 + bisect_left(self.positive, request.lexical)
        length = bisect_left(self.length, request.length)
        yield request.shape
        yield (*request.shape, bucket)
        yield (*request.shape, bucket, length)


class Estimates:
    """Nested empirical means with a declared shrinkage mass and shape-specific fallback."""

    def __init__(self, bins: Bins, samples: Iterable[Sample], mass: float = 8.0):
        if not isfinite(mass) or mass < 0:
            raise ValueError("invalid shrinkage mass")
        self.bins, self.mass = bins, mass
        counts = defaultdict(int)
        totals = {}
        self.paired = None
        for sample in samples:
            if self.paired is None:
                self.paired = sample.loss is not None
            if self.paired != (sample.loss is not None):
                raise ValueError("inconsistent paired supervision")
            if not isfinite(sample.gain) or not set(sample.verified) <= {0, 1}:
                raise ValueError("invalid training outcome")
            if len(sample.verified) != len(sample.inputs.direct):
                raise ValueError("incomplete verification outcomes")
            values = (sample.gain, *sample.verified)
            if self.paired:
                if not isfinite(sample.loss) or sample.loss < 0:
                    raise ValueError("invalid paired loss")
                values += (sample.loss,)
            for key in bins.keys(sample.inputs):
                if key not in totals:
                    totals[key] = [0.0] * len(values)
                counts[key] += 1
                for i, x in enumerate(values):
                    totals[key][i] += x
        self._values = {}
        for key in sorted(totals, key=len):
            parent = self._values.get(key[:-1])
            if parent is None:
                self._values[key] = tuple(x / counts[key] for x in totals[key])
            else:
                self._values[key] = tuple(
                    (x + mass * y) / (counts[key] + mass)
                    for x, y in zip(totals[key], parent, strict=True)
                )

    def predict(self, request: Inputs) -> tuple[float, ...] | None:
        result = None
        for key in self.bins.keys(request):
            if key not in self._values:
                break
            result = self._values[key]
        return result

    def offer(self, request: Inputs, prices: Prices, problem: Problem | None = None):
        if problem:
            problem.require_additive()
            a = request.action
            if not problem.can_finish_block(a.kind, a.tier):
                return None
            if (
                not problem.full
                and problem.contract.evidence == "reference_only"
                and a.tier != problem.query.reference.tier
            ):
                # These fresh, single-pass blocks cannot return any member.
                # A cascade can still use a non-reference tier for information.
                return None
        prediction = self.predict(request)
        if prediction is None:
            return None
        gain, *probabilities = prediction
        loss = probabilities.pop() if self.paired else None
        return prices.offer(
            request.action, gain, tuple(zip(request.direct, probabilities, strict=True)), loss=loss
        )


def paired_samples(problem: Problem, cal, rows: list[Inputs], folds, catalog, *, calibrate):
    """Rescore the *decisions* and the joint gate/verification branch on cal only."""
    problem.require_additive()
    if cal.split != "cal" or catalog.task != cal.task:
        raise ValueError("need matching calibration data")
    ref = problem.query.reference
    if vars(ref) != catalog.reference:
        raise ValueError("different calibration reference")
    raw = {o.key: o for o in cal.bundle.observations}

    def probs(a):
        o = raw[a.key]
        if o.invalid or o.overflow or o.error or not o.probabilities:
            raise ValueError("missing calibration readout")
        return o.probabilities

    truth = {
        r.action.members[0]: ref.decide(probs(r.action)[1])
        for r in rows
        if r.action.kind == "S0" and r.action.tier == ref.tier
    }
    gain = {}
    for r in rows:
        a = r.action
        if a.kind == "S0":
            y = truth[a.members[0]]
            p = y if a.tier == ref.tier else calibrate(probs(a)[1], *catalog.platt_ab(a.tier))
            take = problem.eligible(a.tier, p) and problem.gain(p) >= 0
            gain[a.key] = problem.gain(y) if take else 0.0

    samples = []
    gates = catalog.gates
    for r in rows:
        a = r.action
        units = {folds[c] for c in a.members}
        if len(units) != 1:
            raise ValueError("group crosses calibration folds")
        flags = ()
        if a.kind == "S0":
            value = gain[a.key]
        else:
            positions = tuple(range(len(a.members)))
            gate = group_gate(
                a.kind, probs(a), positions, gates["theta_open"], gates["theta0"], gates["theta1"]
            )
            flags = tuple(int(i in gate.verify) for i in positions)
            value = sum(gain[r.direct[i].key] for i in gate.verify)
        # A missed reference hit in a closed group still contributes to loss.
        loss = problem.query.A * sum(truth[c] for c in a.members) - value
        samples.append(Sample(r, value, flags, units.pop(), max(0.0, loss)))
    return samples, truth


def visible_inputs(task, candidates, actions, tiers, length_tier, *, k=8) -> list[Inputs]:
    """Preserve canonical single-partition blocks. Singleton tails need only S0."""
    bm = {c.candidate_id: dict(c.features)["bm25"] for c in candidates}
    points = [a for a in actions if a.kind == "S0"]
    direct = {(a.tier, a.members[0]): a for a in points}
    if (
        not bm
        or len(bm) != len(candidates)
        or any(not isfinite(x) for x in bm.values())
        or len(direct) != len(points)
        or set(direct) != {(t, c) for c in bm for t in tiers}
        or any(len(a.members) != 1 for a in points)
    ):
        raise ValueError("invalid or incomplete visible S0 menu")
    groups = [
        a
        for a in actions
        if a.kind in ("S1", "S2")
        and a.k == k
        and len(a.members) > 1
        and a.bucket == f"{task}::single::all"
    ]
    blocks = {a.members for a in groups}
    members = [c for ids in blocks for c in ids]
    if (
        len(members) != len(set(members))
        or not set(members) <= bm.keys()
        or len({(a.members, a.tier, a.kind) for a in groups}) != len(groups)
        or any(a.tier not in tiers or len(a.members) > k for a in groups)
    ):
        raise ValueError("overlapping, repeated or malformed group menu")
    rows = []
    for a in points + groups:
        if not a.fingerprint or not 0 < a.tokens < 32768:
            raise ValueError("unidentified or out-of-context request")
        checks = () if a.kind == "S0" else tuple(direct[a.tier, c] for c in a.members)
        rows.append(
            Inputs(
                a,
                max(bm[c] for c in a.members),
                max(direct[length_tier, c].tokens for c in a.members),
                checks,
            )
        )
    return rows


def fit_loss_band(problem: Problem, cal, catalog, tier: str, *, calibrate) -> tuple[float, float]:
    """Fit a fixed two-stage comparator on cal, freezing both endpoints.

    Widen around the contractual admission boundary until the empirical
    weighted loss outside the band fits. Charged upgrades are always reference
    S0. This is a training-set fit, with no out-of-sample guarantee.
    """
    problem.require_additive()
    ref = problem.query.reference
    if (
        not problem.minimize
        or cal.split != "cal"
        or catalog.task != cal.task
        or catalog.reference != vars(ref)
        or tier == ref.tier
    ):
        raise ValueError("need a full calibration split with matching reference")
    raw = {o.key: o for o in cal.bundle.observations}
    scores = {tier: {}, ref.tier: {}}
    for a in cal.bundle.actions:
        if a.kind == "S0" and a.tier in scores:
            o = raw[a.key]
            if o.invalid or o.overflow or o.error or not o.probabilities:
                raise ValueError("unresolved calibration decision")
            scores[a.tier][a.members[0]] = o.probabilities[1]
    domain = {c.candidate_id for c in cal.bundle.candidates}
    if any(x.keys() != domain for x in scores.values()):
        raise ValueError("incomplete calibration band")
    tau = problem.threshold
    errors = []
    for c, raw_p in scores[tier].items():
        p = calibrate(raw_p, *catalog.platt_ab(tier))
        y = ref.decide(scores[ref.tier][c])
        admit = problem.eligible(tier, p) and problem.gain(p) >= 0
        if admit != bool(y):
            errors.append((abs(p - tau), problem.query.A if y else problem.query.F))
    eps = problem.query.epsilon_ref
    if fsum(v for _, v in errors) <= eps:
        return tau, tau
    # Largest distances remain outside. Include all ties at the cut.
    residual = 0
    for distance, penalty in sorted(errors, reverse=True):
        residual += penalty
        if residual > eps:
            distance = nextafter(distance, inf)
            return max(0.0, nextafter(tau - distance, -inf)), nextafter(tau + distance, inf)
    return 0.0, nextafter(1.0, inf)
