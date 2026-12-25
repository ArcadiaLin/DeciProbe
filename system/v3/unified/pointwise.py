"""Main4 pointwise queues on the unified integer tariff.

Only successful, direct, frozen-mapping sessions are supported here. The
selection host owns prior authorization, quality screening and final scoring.
See also system/v2/policies.py and the original AdaptivePointwise supplement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import inf, isfinite

import numpy as np

from system.v2.batching import BatchParams, beta_H, choose_wave_size
from system.v2.catalog import Catalog
from system.v2.controller import bucket_uncertainty
from system.v2.layer1 import Bucket
from system.v2.policies import fit_band

from ..contract import Problem, UnsupportedContract
from ..quota import Slots
from .domain import Menu
from .queues import Lane

_BATCH = BatchParams()
_MAX = max(_BATCH.sizes)
_LOW, _MID, _REF = "tdec_0p8b", "tdec_2b", "tdec_9b"


@dataclass(frozen=True)
class Settings:
    """Frozen selectivity and calibrated [lo, hi) intervals keyed by low tier.

    Settings() enables deterministic single-tier B64 and DP without a prior.
    The mapping from raw receipts to probabilities belongs to the session.
    """

    prior: float | None = None
    bands: dict[int, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self):
        if self.prior is not None and not 0 <= self.prior <= 1:
            raise ValueError("invalid selectivity")
        if any(not (0 <= lo <= hi and isfinite(hi)) for lo, hi in self.bands.values()):
            raise ValueError("invalid confidence band")


@dataclass(frozen=True)
class Pointwise:
    name: str
    tiers: tuple[int, ...]
    family: str
    order: str
    interleave: bool = False
    stop_at_fill: bool = True

    @property
    def adaptive(self):
        return self.family in ("B", "FillB")

    @property
    def cascade(self):
        return len(self.tiers) == 2


def specs(problem: Problem, menu: Menu) -> tuple[Pointwise, ...]:
    """Return structurally compatible queues in deterministic tie order.

    Full coverage also requires a seed-specific reserve before dispatch.
    The original five cascades keep working after first fill. FillB and
    FillB64 explicitly change that rule. DP cuts require a revealed stage.
    """
    q = problem.query
    if problem.full and q.limit is not None:
        raise UnsupportedContract("pointwise full scans require unbounded cardinality")
    reference_full = problem.contract.coverage == "reference_full"
    only_ref = problem.contract.evidence == "reference_only"
    allowed = {menu.tier_names[t]: t for t in menu.tiers}
    entries = []
    for family in ("B", "B64", "B_opt_batch", "FillB", "FillB64"):
        fill = family.startswith("Fill")
        if fill and q.limit is None:
            continue
        if not fill:
            for order, label in (("random", "fixed"), ("lexical", "lexical")):
                for tier, t in allowed.items():
                    if tier != q.reference.tier and (
                        reference_full or (only_ref and not problem.full)
                    ):
                        continue
                    name = f"{family}/{label}_{tier.removeprefix('tdec_')}"
                    entries.append(Pointwise(name, (t,), family, order))
        if reference_full or _REF not in allowed or q.reference.tier != _REF:
            continue
        for interleave, low, order in (
            (False, _LOW, "random"),
            (False, _LOW, "lexical"),
            (False, _MID, "lexical"),
            (True, _LOW, "random"),
            (True, _LOW, "lexical"),
        ):
            if (
                low not in allowed
                or allowed[low] >= allowed[_REF]
                or (interleave and family == "B_opt_batch")
            ):
                continue
            kind = "interleaved" if interleave else "band_cascade"
            lex = "_lex" if order == "lexical" else ""
            name = f"{family}/{kind}_{low.removeprefix('tdec_')}_9b{lex}_t95"
            entries.append(
                Pointwise(
                    name,
                    (allowed[low], allowed[_REF]),
                    family,
                    order,
                    interleave,
                    fill or family == "B_opt_batch",
                )
            )
    return tuple(entries)


def settings_from_catalog(problem: Problem, menu: Menu, catalog: Catalog) -> Settings:
    """Fit the V2 t95 bands once per payoff and authorized calibration source."""
    catalog.validate_sources(require_sources=True)
    q = problem.query
    if catalog.notes.get("cold_start") or catalog.reference != vars(q.reference):
        raise ValueError("need a compatible calibration catalog")
    lows = sorted({s.tiers[0] for s in specs(problem, menu) if s.cascade})
    bands = {}
    for t in lows:
        tier = menu.tier_names[t]
        if not catalog.signal.get(tier):
            raise ValueError("missing calibration signal for the authorized band")
        bands[t] = fit_band(catalog, tier, target=0.95, A=q.A, F=q.F)
    return Settings(catalog.selectivity_prior, bands)


def _bill(menu, tier, ids):
    # Python integers also handle a large provisional bill later trimmed to fit.
    return sum(map(int, menu.costs[tier][ids, len(ids) - 1])) if len(ids) else 0


def _width(menu, spec, high, low, uncertain, *, k=inf, count=0, pi=0, boundary=False):
    """Reproduce the native lead-call and first-two priority estimates."""
    first = (spec.tiers[-1], high[0]) if len(high) else (spec.tiers[0], low[0])
    n = len(high) + len(low)
    close = False
    if spec.cascade and n >= 2:
        # Band requests have gain 1, scans gain 0.5, predicted at W=32.
        ratios = [1 / (int(menu.costs[spec.tiers[-1]][i, 31]) / 1e9) for i in high[:2]]
        ratios.extend(
            0.5 / (int(menu.costs[spec.tiers[0]][i, 31]) / 1e9) for i in low[: 2 - len(ratios)]
        )
        close = abs(ratios[0] - ratios[1]) / max(ratios) < _BATCH.close_ratio
    lead = menu.costs[first[0]][first[1]]
    w, _ = choose_wave_size(
        _BATCH,
        lambda width: int(lead[width - 1]) / 1e9,
        k,
        count,
        pi,
        beta_H(_BATCH, uncertain, close, boundary),
        n,
    )
    return w


def reserve_pointwise(menu: Menu, seed: int, spec: Pointwise) -> int:
    """Sufficient completion reserve in ns for an unbounded-cardinality scan.

    A two-stage band may spend the remaining balance on optional reviews.
    Interleaving can preempt low scans, so cover both tiers at all widths.
    For adaptive initial scans the only unknown width input is the uncertainty
    flag. Maximize the bill over its two values at each reachable position.
    """
    if not set(spec.tiers) <= menu.costs.keys():
        raise ValueError("unavailable pointwise tier")
    if spec.interleave:
        return sum(sum(map(int, menu.costs[t].max(axis=1))) for t in spec.tiers)
    tier = spec.tiers[0]
    order = menu.order(seed, spec.order)
    if spec.family == "B_opt_batch":
        return int(Lane.build(menu, tier, order).table.costs[-1])
    if not spec.adaptive:
        return sum(_bill(menu, tier, order[i : i + _MAX]) for i in range(0, menu.n, _MAX))
    worst = {0: 0}
    for i in range(menu.n):
        if i not in worst:
            continue
        low = order[i : i + _MAX]
        for w in {_width(menu, spec, (), low, flag) for flag in (False, True)}:
            cost = worst[i] + _bill(menu, tier, low[:w])
            worst[i + w] = max(worst.get(i + w, 0), cost)
    return worst[menu.n]


def _in_band(session, ids, band):
    lo, hi = band
    tau = session.problem.threshold
    for i in ids:
        p = float(session.scores[i])
        if lo <= p < hi:
            yield abs(p - tau), session.menu.keys[i], i


def _dp(session, spec, settings, order):
    k = session.problem.query.limit
    eligible = set()
    for stage, tier in enumerate(spec.tiers):
        if stage:
            paid = _in_band(session, order, settings.bands[spec.tiers[0]])
            order = np.fromiter((i for _, _, i in sorted(paid)), dtype=np.int64)
        plan = Lane.build(session.menu, tier, order).fit(session.available)
        if not stage and session.problem.full and len(plan.ids) < len(order):
            return "insufficient_full_reserve"
        for ids in plan.batches():
            session.dispatch(tier, ids, purpose="upgrade" if stage else "scan")
            if k is not None:
                # This stage can retract earlier low admissions. Only the
                # number of qualified gains is needed to stop at first fill.
                for i in ids:
                    p = float(session.scores[i])
                    if (
                        session.problem.eligible(session.menu.tier_names[tier], p)
                        and session.problem.gain(p) >= 0
                    ):
                        eligible.add(i)
                    else:
                        eligible.discard(i)
                if len(eligible) >= k:
                    return "quota_filled"
        if len(plan.ids) < len(order):
            return "prefix_cap"
    return "domain_exhausted"


def _trim(menu, spec, high, low, room):
    """Cut from the tail, repricing each tier at its own actual width."""
    fixed = _bill(menu, spec.tiers[-1], high)
    while len(low) and fixed + _bill(menu, spec.tiers[0], low) > room:
        low = low[:-1]
    while len(high) and fixed > room:
        high = high[:-1]
        fixed = _bill(menu, spec.tiers[-1], high)
    return high, low


def _legacy(session, spec, settings, order):
    menu, problem = session.menu, session.problem
    q = problem.query
    track_quota = q.limit is not None and (spec.adaptive or spec.stop_at_fill)
    slots = Slots(problem) if track_quota else None
    last_mu, last_n = 0.0, 0
    bucket = Bucket("all", menu.keys)
    reviews = []
    offset = 0
    while True:
        if slots and slots.full and spec.stop_at_fill:
            return "quota_filled"
        if offset == menu.n and not reviews:
            return "domain_exhausted"
        # Read the highest priority upgrades before proposing any fresh scans.
        h = min(len(reviews), _MAX) if spec.interleave or offset == menu.n else 0
        ready = [heappop(reviews) for _ in range(h)]
        high = np.fromiter((x[2] for x in ready), dtype=np.int64)
        low = order[offset : offset + _MAX - h]
        if spec.adaptive:
            # V2 direction is off even for the lexical policy. The single bucket
            # treats ordinary scans as samples and corrects their sum on upgrade.
            bucket.n_sample = offset
            bucket.n_rem = menu.n - offset
            mean = bucket.sample_sum / offset if offset else settings.prior
            # Replacing many identical low scores by 1 can yield 1 + a few
            # ulps and make the V2 uncertainty square root undefined.
            value = (8.0 * mean + bucket.sample_sum) / (8.0 + offset)
            bucket.pi_rand = min(1.0, max(0.0, value))
            uncertain = bool(
                bucket.n_rem and bucket_uncertainty(bucket, 8) > _BATCH.uncertain_rel_sd
            )
            count = min(slots.eligible, q.limit) if slots else 0
            mu = slots.mu if slots and spec.cascade else 0.0
            boundary = abs(mu - last_mu) > 1e-12 or last_n < q.K <= count
            w = _width(
                menu,
                spec,
                high,
                low,
                uncertain,
                k=q.K,
                count=count,
                pi=bucket.local_pi(16),
                boundary=boundary,
            )
            last_n, last_mu = count, mu
            high, low = high[:w], low[: max(0, w - h)]
        high, low = _trim(menu, spec, high, low, session.available)
        if not len(high) and not len(low):
            return "no_affordable_action"
        for entry in ready[len(high) :]:
            heappush(reviews, entry)
        # The mixed proposal has been locked and funded in its entirety.
        # Do not replan or stop between the two same-tier sub-batches.
        for tier, ids, purpose in ((spec.tiers[-1], high, "upgrade"), (spec.tiers[0], low, "scan")):
            if not len(ids):
                continue
            before = session.scores[ids] if len(high) and purpose == "upgrade" else None
            session.dispatch(tier, ids, purpose=purpose)
            if spec.adaptive:
                for delta in (
                    session.scores[ids] - before if before is not None else session.scores[ids]
                ):
                    bucket.sample_sum += float(delta)
            # Once K reference positives are permanent, the two scheduler
            # inputs (count, mu) are fixed at (K, A). The session continues
            # updating the actual tie order and final result on every call.
            if slots and slots.confirmed < q.limit:
                for i in ids:
                    slots.record(menu.keys[i], menu.tier_names[tier], float(session.scores[i]))
        if spec.cascade:
            for entry in _in_band(session, low, settings.bands[spec.tiers[0]]):
                heappush(reviews, entry)
        offset += len(low)


def run_pointwise(session, spec: Pointwise, settings: Settings) -> str:
    """Execute one complete strategy on a fresh, unshared session."""
    menu, problem = session.menu, session.problem
    if spec not in specs(problem, menu) or np.any(session.tiers >= 0):
        raise ValueError("need an authorized pointwise program and a fresh session")
    if problem.query.limit == 0:
        return "limit_zero"
    if spec.adaptive and settings.prior is None:
        raise ValueError("adaptive batching needs a prior")
    if spec.cascade and spec.tiers[0] not in settings.bands:
        raise ValueError("cascade needs a frozen band")
    order = menu.order(session.seed, spec.order)
    if spec.family == "B_opt_batch":
        return _dp(session, spec, settings, order)
    if problem.full and reserve_pointwise(menu, session.seed, spec) > session.available:
        return "insufficient_full_reserve"
    return _legacy(session, spec, settings, order)
