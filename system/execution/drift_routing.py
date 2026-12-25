"""Source-only transfer, paid execution-pair reuse and optional reference anchors.

Inputs consist of a public direct menu, an optional *source* calibration, and
a paid wave interface. No target distribution, hidden response table or labels.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import zip_longest
from math import isfinite
from random import Random

from system.contract.compiler import UnsupportedContract
from system.dm.gates import readout
from system.dm.records import ActionSpec, Observation
from system.physical.batching import ordered_batches
from system.physical.tuning import LocalProblem, affordable, exact, nonnegative
from system.physical.waves import Prices
from system.statistics.calibration import logit, platt
from system.statistics.drift import AnytimeMean, Protection

PROGRAMS = ("random", "short", "frozen", "reuse", "anchors", "protected")
WaveReader = Callable[[tuple[ActionSpec, ...]], tuple[Observation, ...]]
LocalFit = Callable[[list[float], list[int]], tuple[float, float] | None]


def segment_of(z, center):
    return bisect_right((center - 1.2, center, center + 1.2), z)


@dataclass(frozen=True)
class Transfer:
    source: str
    tier: str
    reference: str
    weights: tuple[float, float]
    platt_ab: tuple[float, float]
    signal: tuple[float, float]
    gain: tuple[float, float]

    def __post_init__(self):
        if (
            not self.source
            or not self.tier
            or not self.reference
            or any(
                len(v) != 2 or not all(map(isfinite, v))
                for v in (self.weights, self.platt_ab, self.signal, self.gain)
            )
            or not all(0 <= v <= 1 for v in self.signal)
        ):
            raise ValueError("invalid source transfer")


@dataclass(frozen=True)
class DirectPair:
    low: ActionSpec
    high: ActionSpec
    lexical: float


@dataclass(frozen=True)
class Routing:
    production_share: Fraction = Fraction(1, 3)
    verification_share: Fraction = Fraction(2, 25)
    delta: Fraction = Fraction(1, 20)
    min_pairs: int = 4

    def __post_init__(self):
        if (
            not 0 < exact(self.delta) < 1
            or nonnegative(self.production_share) + nonnegative(self.verification_share) > 1
            or type(self.min_pairs) is not int
            or self.min_pairs < 2
        ):
            raise ValueError("invalid production shares, risk or sample threshold")


def strata(lexical: Mapping[str, float]) -> dict[str, int]:
    """Equal-count lexical halves with a public, response-independent tie break."""
    if len(lexical) < 2 or not all(map(isfinite, lexical.values())):
        raise ValueError("need two nonempty lexical strata")
    order = sorted(lexical, key=lambda c: (lexical[c], sha256(c.encode()).digest(), c))
    return {c: int(i >= len(order) // 2) for i, c in enumerate(order)}


def _round_robin(groups):
    return [c for row in zip_longest(*groups) for c in row if c is not None]


def _detail(channel: AnytimeMean, remaining=False):
    lo, hi = channel.interval(remaining=remaining)
    return {
        "count": channel.n,
        "positive": int(channel.total),
        "population": channel.population,
        "interval": (affordable(lo), -affordable(-hi)),
    }


class SignalGate:
    """Test a specified proxy rate, with no implied guarantee about reference utility."""

    def __init__(self, source, strata, delta):
        if not 0 < exact(delta) < 1 or set(strata.values()) != {0, 1}:
            raise ValueError("need a joint risk and two nonempty strata")
        self.source, self.strata = source, strata
        self.channels = [
            AnytimeMean(exact(delta) / 2, population=sum(x == i for x in strata.values()))
            for i in (0, 1)
        ]
        self.first = None
        self.invalid = False
        self.seen = set()

    def update(self, receipts, threshold, wave):
        if self.invalid:
            return
        for c, raw in receipts.items():
            if c not in self.strata or c in self.seen:
                raise ValueError("need a fresh item in the declared stratum")
            self.seen.add(c)
            if raw is None or not 0 <= raw <= 1:
                self.invalid = True
                return
            self.channels[self.strata[c]].bit(int(raw >= threshold), Fraction(1, 4))
        if not self.invalid and self.first is None:
            for channel, target in zip(self.channels, self.source.signal, strict=True):
                lo, hi = channel.interval()
                if not lo <= target <= hi:
                    self.first = wave
                    break

    def route(self):
        if self.invalid:
            return "unidentified", None
        if self.first is None:
            return "source", None
        x, y = self.channels
        if not min(x.n, y.n):
            return "fallback", None
        difference = y.total / y.n - x.total / x.n
        if abs(difference) < Fraction(1, 20):
            return "fallback", None
        # Even a separated proxy does not entail a signed utility difference.
        a, b = x.interval(), y.interval()
        separated = b[0] > a[1] if difference > 0 else a[0] > b[1]
        return ("separated_proxy" if separated else "estimated_proxy"), int(difference > 0)


def local_map(low, reference, threshold, base, min_pairs, fit_map: LocalFit | None = None):
    """Regularize against the active map. Require support on both sides."""
    ids = [c for c in reference if c in low]
    support = {segment_of(logit(platt(low[c], *base)), logit(threshold)) for c in ids}
    if len(ids) < min_pairs or not support & {0, 1} or not support & {2, 3}:
        return None, ()
    if fit_map is None:
        return None, ()
    z = [logit(platt(low[c], *base)) for c in ids]
    ab = fit_map(z, [reference[c] for c in ids])
    if not ab or len(ab) != 2 or not all(map(isfinite, ab)) or ab[0] <= 0:
        return None, ()
    return ab, tuple(sorted(support))


def guarded_segments(p, groups, reference, delta, allowance):
    """Only change whole remaining prefix bands against the same paid Frozen plan."""
    p.require_additive()
    if p.minimize or p.contract.evidence != "any_direct" or not 0 < p.threshold < 1:
        raise UnsupportedContract("whole-band protection needs additive direct admissions")
    if allowance is None or not 0 < exact(delta) < 1:
        raise ValueError("protected mode needs an explicit root allowance and joint risk")
    population = {c for group in groups for c in group}
    if (
        len(groups) != 4
        or len(population) != sum(map(len, groups))
        or not set(reference) <= population
    ):
        raise ValueError("require four disjoint bands and only their paid reference bits")
    span = max(exact(p.query.A), exact(p.query.F)) * sum(map(len, groups))
    certificate = Protection(allowance, delta, span)
    changed, bounds = {}, []
    for j, group in enumerate(groups):
        if not group:
            continue
        channel = AnytimeMean(exact(delta) / len(groups), population=len(group))
        # Verify exactly a prefix of this band's permutation, including at a cost stop.
        seen = [c for c in group if c in reference]
        if seen != list(group[: len(seen)]):
            raise ValueError("selected verification is not a random band prefix")
        for c in seen:
            channel.bit(reference[c])
        if channel.n == len(group):
            continue
        lo, hi = channel.interval(remaining=True)
        a, f = exact(p.query.A), exact(p.query.F)
        loss = ((a + f) * hi - f if j >= 2 else f - (a + f) * lo) * (len(group) - channel.n)
        bounds.append(dict(_detail(channel, True), band=j, loss_upper=str(loss)))
        if certificate.permits(loss):
            changed[j] = j < 2
    return changed, {
        "allowance": str(certificate.allowance),
        "delta_span": str(certificate.required),
        "bands": bounds,
        "changed": sorted(changed),
    }


class _Execution:
    """The only link to the replay backend. Emit a receipt for each paid request."""

    def __init__(self, compiled: LocalProblem, prices: Prices, read: WaveReader):
        self.book = compiled.accounts()
        self.prices, self.read = prices, read
        self.waves, self.seen, self.failures = [], set(), []

    def scan(self, queue, purpose, *, account="exec", limit=None, on_wave=None):
        cap = self.book.available(account)
        if limit is not None:
            cap = min(cap, nonnegative(limit))
        plan = ordered_batches(queue, self.prices, affordable(cap))
        pos, values = 0, {}
        for width in plan.widths:
            batch = tuple(queue[pos : pos + width])
            pos += width
            if any(a.key in self.seen for a in batch):
                raise ValueError("duplicate physical purchase")
            key = f"{purpose}/{len(self.waves)}"
            fee = sum(exact(self.prices(a, width)) for a in batch)
            self.book.reserve(key, account, fee)
            self.seen.update(a.key for a in batch)
            try:
                obs = tuple(self.read(batch))
            finally:
                # Replay tariff charges the dispatched shape even on failure.
                self.book.settle(key, fee)
            if len(obs) != width or any(
                a.key != o.key or o.card_seconds is not None
                for a, o in zip(batch, obs, strict=True)
            ):
                raise ValueError("unmatched or repriced replay wave")
            paid = {}
            for a, o in zip(batch, obs, strict=True):
                prob = readout(a, o)
                if prob is None:
                    self.failures.append(a.key)
                paid[a.members[0]] = None if prob is None else prob[1]
            self.waves.append(
                {
                    "purpose": purpose,
                    "account": account,
                    "charge": str(fee),
                    "tier": batch[0].tier,
                    "keys": [a.key for a in batch],
                    "values": list(paid.values()),
                }
            )
            if on_wave:
                on_wave(paid, len(self.waves))
            values.update(paid)
        return values


def _validate_menu(menu, ref):
    keys, fingerprints, tiers = set(), set(), set()
    for c, item in menu.items():
        if item.high.tier != ref.tier or item.low.tier == ref.tier or not c:
            raise ValueError("wrong tier or missing identity")
        tiers.add(item.low.tier)
        for a in (item.low, item.high):
            if (
                a.kind != "S0"
                or a.members != (c,)
                or a.bucket
                or not a.tier
                or not a.key
                or a.key in keys
                or not a.fingerprint
                or a.fingerprint in fingerprints
                or not 0 < a.tokens < 32768
            ):
                raise ValueError("require unique in-context direct requests")
            keys.add(a.key)
            fingerprints.add(a.fingerprint)
    if len(tiers) != 1:
        raise ValueError("single low tier required")
    return tiers.pop()


def route(
    compiled: LocalProblem,
    menu: Mapping[str, DirectPair],
    prices: Prices,
    read: WaveReader,
    *,
    program: str,
    seed: int,
    source: Transfer | None = None,
    config: Routing = Routing(),
    fit_map: LocalFit | None = None,
    allowance=None,
):
    """One complete, feasible program. All comparisons share the same public price oracle."""
    p = compiled.terminal
    p.require_additive()
    if (
        p.minimize
        or p.contract.evidence != "any_direct"
        or not 0 < p.threshold < 1
        or p.query.F <= 0
    ):
        raise UnsupportedContract("need partial any-direct utility with an interior threshold")
    if program not in PROGRAMS or (p.contract.risk == "protected") != (program == "protected"):
        raise UnsupportedContract("program and risk contract disagree")
    ref = p.query.reference
    tier = _validate_menu(menu, ref)
    no_prior = program in ("random", "short")
    if no_prior:
        if source is not None:
            raise ValueError("cold start takes no source")
    elif (
        source is None
        or source.tier != tier
        or source.reference != ref.key
        or source.weights != (p.query.A, p.query.F)
    ):
        raise ValueError("missing or incompatible transfer")
    if program == "protected":
        if allowance is None:
            raise ValueError("explicit protected loss allowance required")
        allowance = nonnegative(allowance)
    runtime = _Execution(compiled, prices, read)
    book = runtime.book
    lexical = strata({c: row.lexical for c, row in menu.items()})
    bins = [sorted(c for c in menu if lexical[c] == i) for i in (0, 1)]
    for j, group in enumerate(bins):
        Random(f"{seed}/lex/{j}").shuffle(group)
    interleaved = _round_robin(bins)
    stats = {}
    reference, evidence, group_admissions = {}, {}, []
    if no_prior:
        order = interleaved
        if program == "short":
            order = sorted(order, key=lambda c: menu[c].low.tokens)
        book.close_tuning()
        low = runtime.scan([menu[c].low for c in order], program)
        evidence = {c: (tier, v) for c, v in low.items() if v is not None}
    else:
        total = book.caps["exec"]
        if book.original.release_unused_tune:
            total = min(
                [
                    exact(pool.cap)
                    for pool in book.original.pools
                    if {"exec", "tune"} <= set(pool.accounts) and isfinite(pool.cap)
                ]
            )
        update = program in ("reuse", "anchors")
        gate = SignalGate(source, lexical, config.delta) if update else None
        prefix = runtime.scan(
            [menu[c].low for c in interleaved],
            "production",
            limit=total * config.production_share,
            on_wave=(lambda paid, wave: gate.update(paid, p.threshold, wave)) if gate else None,
        )
        low = {c: raw for c, raw in prefix.items() if raw is not None}
        bands = {}
        groups = [[] for _ in range(4)]
        for c, raw in low.items():
            x = platt(raw, *source.platt_ab)
            b = segment_of(logit(x), logit(p.threshold))
            # Edge cases at binary64 ties must agree with terminal admission.
            bands[c] = max(2, b) if p.gain(x) >= 0 else min(1, b)
            groups[bands[c]].append(c)
        for j, group in enumerate(groups):
            Random(f"{seed}/verification/{j}").shuffle(group)
        repairs = _round_robin(groups[1:3])
        high = runtime.scan(
            [menu[c].high for c in repairs],
            "verification",
            limit=total * config.verification_share,
        )
        stats.update(prefix=len(prefix), verification=len(high))
        if program == "anchors":
            offers = _round_robin([[c for c in groups[j] if c not in high] for j in (0, 3, 1, 2)])
            high.update(runtime.scan([menu[c].high for c in offers], "anchors", account="tune"))
        stats["anchors"] = len(high) - stats["verification"]
        book.close_tuning()
        reference = {c: ref.decide(v) for c, v in high.items() if v is not None}
        stats["pairs"] = len(reference)
        preferred = (
            int(source.gain[1] > source.gain[0]) if source.gain[1] != source.gain[0] else None
        )
        status, base, fit, support, changes = "source", source.platt_ab, None, (), {}
        if gate:
            status, choice = gate.route()
            if status != "source":
                preferred, base = choice, (1.0, 0.0)
            stats.update(first_alarm=gate.first, channels=[_detail(ch) for ch in gate.channels])
            if not runtime.failures:
                fit, support = local_map(
                    low, reference, p.threshold, base, config.min_pairs, fit_map
                )
            else:
                status, preferred, base = "unidentified", None, (1.0, 0.0)
        elif program == "protected":
            if not runtime.failures:
                changes, stats["protection"] = guarded_segments(
                    p, groups, reference, config.delta, allowance
                )
            else:
                stats["protection"] = {"failed_sample": True, "changed": []}
        stats.update(status=status, preferred=preferred, fit=fit, support=support)
        order = interleaved if preferred is None else bins[preferred] + bins[1 - preferred]
        tail = runtime.scan([menu[c].low for c in order if c not in prefix], "tail")
        low.update({c: v for c, v in tail.items() if v is not None})
        for c, v in low.items():
            if c in reference:
                evidence[c] = ref.tier, reference[c]
                continue
            x = platt(v, *base)
            if fit is not None:
                j = segment_of(logit(x), logit(p.threshold))
                if j in support:
                    x = platt(x, *fit)
            if bands.get(c) in changes:
                # A simultaneous signed group decision. Do not pretend each
                # unknown member acquired a binary reference observation.
                if changes[bands[c]] and p.eligible(tier, x):
                    group_admissions.append(c)
                continue
            evidence[c] = tier, x
    if book.holds or book.overrun:
        raise RuntimeError("cannot freeze with open charges")
    return {
        "waves": runtime.waves,
        "failed": runtime.failures,
        "stats": stats,
        "returned": p.admit(evidence) + tuple(sorted(group_admissions)),
        "cost": {a: str(v) for a, v in book.settled.items()},
        "refund": str(book.refund),
        "stop": "menu_exhausted"
        if len(runtime.seen) == len(menu) + stats.get("verification", 0) + stats.get("anchors", 0)
        else "prefix_limit",
    }
