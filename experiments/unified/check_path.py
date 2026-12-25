"""Independent, post-freeze checks for the unified S0/S1/S2 executor.

Only settled requests index the host's raw receipt tables. The host separately
binds actual reads to waves and validates selection, forecast provenance and
the fitted coefficients. A calibration trace may lack a quality forecast.
No policy, execution helper, gate, mapping or ranking method is called here.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import pairwise
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import expit, logit

if TYPE_CHECKING:
    from system.contract.compiler import Problem
    from system.execution.session import Frozen
    from system.physical.menu import Mapping, Menu

    from .data import Receipts


def _check(condition, why):
    if not condition:
        raise ValueError(why)


def _cap(seconds):
    _check(isfinite(seconds) and seconds >= 0, "invalid account")
    f = Fraction(str(seconds))
    return f.numerator * 1_000_000_000 // f.denominator


def _ids(ids, n):
    _check(
        isinstance(ids, tuple)
        and 1 <= len(ids) <= 64
        and all(type(i) is int and 0 <= i < n for i in ids)
        and len(set(ids)) == len(ids),
        "invalid or duplicate request index",
    )
    return np.asarray(ids, dtype=np.intp)


def _escrow(prices, members):
    # Column w-1 pays the w most expensive members at width w. Take
    # the largest column sum, including all non-knot widths and subsets.
    n = len(members)
    ordered = np.sort(prices[members, :n], axis=0)[::-1]
    dtype = object if int(ordered.max()) * n > np.iinfo(np.int64).max else np.int64
    return int(np.triu(ordered).sum(axis=0, dtype=dtype).max())


def _checks(kind, members, receipt):
    if receipt is None:
        return members
    if kind == "S1":
        _check(0 <= receipt <= 1, "invalid existence receipt")
        return members if receipt >= 0.5 else ()
    _check(
        len(receipt) == len(members) + 2 and all(0 <= x <= 1 for x in receipt),
        "invalid choice layout or probability",
    )
    # max() keeps the first maximizer, including the leading 'none' option.
    winner = max(range(len(receipt)), key=receipt.__getitem__)
    if winner == 0 and receipt[0] > 0.90:
        return ()
    if 1 <= winner <= len(members) and receipt[0] + receipt[winner] >= 0.95:
        return (members[winner - 1],)
    return members


def _events(frozen, menu, mapping):
    waves = frozen.waves
    ref = mapping.ref
    needed = set(menu.tiers) - {ref}
    coef = mapping.coefficients
    _check(needed <= coef.keys(), "incomplete initial mapping")
    for pair in coef.values():
        _check(len(pair) == 2 and np.isfinite(pair).all(), "bad initial coefficients")
    previous = 0
    primary = None
    for event in frozen.events:
        kind, after = event["kind"], event["after"]
        _check(
            isinstance(kind, str)
            and type(after) is int
            and previous <= after <= len(waves)
            and (after == len(waves) or waves[after].purpose != "verify"),
            "event outside a settlement or out of order",
        )
        previous = after
        if kind == "mapping":
            fields = event["coefficients"]
            _check(
                {str(t) for t in needed} <= fields.keys() <= {str(t) for t in menu.tiers},
                "mapping uses missing or disabled tier",
            )
            coef = {}
            for t, pair in fields.items():
                _check(len(pair) == 2 and np.isfinite(pair).all(), "bad updated coefficients")
                coef[int(t)] = pair
        elif kind == "primary":
            _check(primary is None, "duplicate primary schedule")
            primary = event
        elif kind == "decision":
            _check(after < len(waves), "missing decision payment")
            w = waves[after]
            _check(
                (event["source"], event["tier"], event["reserve"])
                == (w.purpose, w.tier, w.fee + w.hold),
                "decision differs from funded wave",
            )
        elif kind == "information" and event.get("anchor") is not None:
            _check(
                after < len(waves)
                and waves[after].purpose == "anchor"
                and waves[after].ids == (event["anchor"],),
                "missing anchor payment",
            )
    return coef, primary


def _settle(problem, menu, backend, frozen, ref, primary):
    q = problem.query
    b = q.budgets
    cap = _cap(min(problem.cap, b.exec, *(p.cap for p in b.pools if "exec" in p.accounts)))
    tune_cap = _cap(b.tune)
    # -1 unused, -2 closed, nonnegative latest direct tier.
    state = np.full(menu.n, -1, dtype=np.int32)
    paid = {t: [] for t in menu.tiers}
    spent = tune = 0
    pending = None
    pending_fee = 0
    counts = Counter()
    suffix = primary["hold"] if primary and problem.full else 0
    for j, wave in enumerate(frozen.waves):
        kind, t, purpose, ids, fee, hold = wave
        _check(type(t) is int and t in menu.costs, "disabled tier")
        _check(
            type(fee) is int and type(hold) is int and fee > 0 and hold >= 0,
            "invalid fee or hold",
        )
        _check(spent + fee + hold <= cap, "shared cap exceeded")
        spent += fee
        scheduled = primary is not None and j < primary["after"]
        if pending is not None:
            _check(
                (kind, t, purpose, ids, hold) == pending and fee <= pending_fee,
                "missing or wrong same-tier verification",
            )
            pending = None
        else:
            _check(purpose != "verify", "unrequested verification")
        if kind == "S0":
            index = _ids(ids, menu.n)
            prices = menu.costs[t]
            _check(
                problem.contract.coverage != "reference_full" or t == ref,
                "reference coverage tier required",
            )
            old = state[index]
            if purpose in ("upgrade", "anchor"):
                _check(((old >= 0) & (old < t) & (old != ref)).all(), "invalid upgrade")
                if purpose == "anchor":
                    tune += fee
                    _check(t == ref and tune <= tune_cap, "invalid anchor or tune cap")
            else:
                _check(
                    purpose in ("scan", "probe", "verify") and (old == -1).all(),
                    "duplicate, closed or invalid direct read",
                )
            state[index] = t
            paid[t].append(index)
            escrow = 0
        else:
            groups = menu.groups
            _check(
                kind in ("S1", "S2")
                and purpose == "reduce"
                and groups is not None
                and (t, kind) in groups.costs
                and problem.contract.coverage in ("logical_full", "best_effort"),
                "unavailable reduction",
            )
            index = _ids(ids, len(groups.members))
            prices = groups.costs[t, kind]
            members = tuple(i for g in ids for i in groups.members[g])
            rows = _ids(members, menu.n)
            _check((state[rows] == -1).all(), "overlapping or stale reduction")
            escrow = _escrow(menu.costs[t], rows)
            _check(hold >= escrow, "insufficient fallback reserve")
            state[rows] = -2
            table = backend.groups[t, kind]
            checks = tuple(i for g in ids for i in _checks(kind, groups.members[g], table[g]))
            if checks:
                state[list(checks)] = -1
                pending = ("S0", t, "verify", checks, hold - escrow)
                pending_fee = escrow
        # Python integers avoid wraparound even on an adversarial tariff.
        _check(sum(map(int, prices[index, len(ids) - 1])) == fee, "incorrect wave bill")
        if scheduled and purpose != "verify":
            _check(purpose in ("scan", "reduce"), "invalid primary action")
            counts[f"{kind}/{t}"] += len(ids)
            if problem.full:
                suffix -= fee + escrow
            _check(hold == suffix + escrow, "wrong primary suffix reserve")
    _check(pending is None, "unsettled verification")
    if primary:
        _check(not suffix and dict(counts) == primary["counts"], "inconsistent primary schedule")
    _check(
        all(type(x) is int for x in (frozen.spent, frozen.tune, frozen.judged, frozen.closed))
        and (spent, tune, np.count_nonzero(state >= 0), np.count_nonzero(state == -2))
        == (frozen.spent, frozen.tune, frozen.judged, frozen.closed),
        "inconsistent execution totals",
    )
    _check(not problem.full or not (state == -1).any(), "incomplete coverage")
    return state, paid


def _rank(problem, menu, backend, frozen, state, paid, coef, ref):
    q = problem.query
    p = np.zeros(menu.n)
    # Forward-only upgrades let us replay paid receipts in ascending tier
    # order. The last mapping applies retroactively to every retained low.
    for t in sorted(paid):
        if not paid[t]:
            continue
        ids = np.concatenate(paid[t])
        raw = np.asarray(backend.s0[t][ids], dtype=float)
        _check(raw.shape == ids.shape and ((raw >= 0) & (raw <= 1)).all(), "bad direct receipt")
        if t == ref:
            r = q.reference
            p[ids] = raw >= r.threshold if r.tie_rule == "ge" else raw > r.threshold
        else:
            a, b = coef[t]
            p[ids] = expit(logit(np.clip(raw, 1e-6, 1 - 1e-6)) * a + b)

    gain = (q.r_tp + q.l_fn) * p - q.l_fp * (1.0 - p)
    eligible = (state >= 0) & (gain >= 0)
    confirmed = (state == ref) & (p == 1)
    if problem.contract.evidence == "reference_only":
        eligible &= confirmed
    ids = np.flatnonzero(eligible)
    ties = ids if all(a < b for a, b in pairwise(menu.keys)) else [menu.keys[i] for i in ids]
    order = np.lexsort((ties, -gain[ids]))[: q.limit]
    _check(
        type(frozen.result) is tuple
        and all(type(i) is int for i in frozen.result)
        and tuple(ids[order].tolist()) == frozen.result,
        "incorrect frozen result, order or quota",
    )
    if frozen.stop == "reference_saturated":
        _check(q.limit is not None and confirmed.sum() >= q.limit, "false reference saturation")
    if frozen.stop == "quota_filled":
        _check(len(order) == q.limit, "false quota fill")
    if frozen.stop == "limit_zero":
        _check(q.limit == 0 and not frozen.waves, "false zero limit")


def verify(
    problem: Problem, menu: Menu, mapping: Mapping, backend: Receipts, frozen: Frozen
) -> None:
    """Check one frozen path against its initial mapping and trusted public inputs."""
    try:
        r = problem.query.reference
        _check(
            0 <= mapping.ref < len(menu.tier_names)
            and (menu.tier_names[mapping.ref], mapping.threshold, mapping.ge)
            == (r.tier, r.threshold, r.tie_rule == "ge"),
            "reference mismatch",
        )
        if frozen.forecast is not None:
            eps = problem.query.epsilon_ref
            _check(
                isfinite(frozen.forecast)
                and frozen.forecast >= 0
                and (eps is None or frozen.forecast <= eps),
                "unqualified forecast",
            )
        coef, primary = _events(frozen, menu, mapping)
        state, paid = _settle(problem, menu, backend, frozen, mapping.ref, primary)
        _rank(problem, menu, backend, frozen, state, paid, coef, mapping.ref)
    except (TypeError, AttributeError, IndexError, KeyError, OverflowError) as exc:
        raise ValueError("malformed trajectory or missing receipt") from exc
