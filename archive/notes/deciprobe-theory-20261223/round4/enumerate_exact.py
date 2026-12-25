"""Tiny exhaustive oracle independent of the generator, transitions and valuation.

Only the public data formats and the declared hardware price/shape functions are shared.
No domination cut, optimistic bound or Markov compression is used.
"""

from fractions import Fraction as F
from itertools import combinations, product

from physical import Bill, Feedback, Wave
from search import Point, Policy


def _expand(r, raw, g):
    if not raw:
        return r.ids
    if r.kind == "S1":
        return () if raw[0] < g.cut else r.ids
    best = max(range(len(raw)), key=raw.__getitem__)
    if best == 0 and g.cut < raw[0]:
        return ()
    if best not in (0, len(raw) - 1) and g.witness <= raw[best] + raw[0]:
        return (r.ids[best - 1],)
    return r.ids


def _actions(p, paid, owed):
    dev = p.device
    candidates = []
    for a in p.spec.values():
        if a.key in paid:
            continue
        if any(k not in paid or not paid[k] for k in a.needs):
            continue
        if a.anchor_for is not None and (not paid.get(a.anchor_for) or (a.tier, a.ids[0]) in owed):
            continue
        if any(k not in paid or paid[k] != raw for k, raw in a.when):
            continue
        if set(a.exclude) & paid.keys():
            continue
        candidates.append(a)
    candidates.sort(key=lambda a: a.key)
    for n in range(1, min(dev.width, len(candidates)) + 1):
        for batch in combinations(candidates, n):
            if len({a.account for a in batch}) != 1 or not dev.shape(batch):
                continue
            if any(
                x.key in y.exclude
                or y.key in x.exclude
                or (x.kind in ("S1", "S2") or y.kind in ("S1", "S2"))
                and set(x.ids) & set(y.ids)
                for x, y in combinations(batch, 2)
            ):
                continue
            for gates in product(*(r.gates for r in batch if r.kind in ("S1", "S2"))):
                yield Wave(tuple(r.key for r in batch), gates), batch


def _facts(p, trace):
    paid = {}
    seen = set()
    pending = set()
    direct = {}
    for a, z in trace:
        gates = iter(a.gates)
        for k, raw in zip(a.keys, z.reads, strict=True):
            r = p.spec[k]
            paid[k] = raw
            if r.kind in ("S1", "S2"):
                open_ids = _expand(r, raw, next(gates))
                for i in r.ids:
                    if i in open_ids:
                        pending.add((r.tier, i))
                    else:
                        seen.add(i)
            if r.kind == "S0" and raw:
                direct[r.tier, r.ids[0]] = raw[0]
                seen.add(r.ids[0])
    top = {}
    for (tier, i), score in sorted(direct.items()):
        top[i] = (tier, score)
    done = {
        "logical": seen,
        "direct": set(top),
        "reference": {i for i, (t, _) in top.items() if t == p.device.ref},
    }
    legal = not pending.difference(direct)
    for clause in p.q.coverage:
        scope = range(p.n) if clause.scope is None else clause.scope
        legal &= sum(i in done[clause.kind] for i in scope) >= clause.need
    eligible = sorted(
        i for i, (t, score) in top.items() if t >= p.q.min_tier and score >= p.q.min_score
    )
    return paid, legal, eligible, len(seen), pending.difference(direct)


def _within(p, spent):
    b = p.q.budget
    amounts = dict(zip(Bill._fields, spent, strict=True))
    amounts["audit"] += b.hold
    if b.earmark is not None:
        total, reserve = b.earmark
        if amounts["exec"] + amounts["tune"] > total or amounts["tune"] > reserve:
            return False
    return all(amounts[k] <= getattr(b.caps, k) for k in amounts) and all(
        sum(amounts[k] for k in names) <= cap for names, cap in b.pools
    )


def _leaf(p, ids, spent, covered, ans, trace):
    q = p.q
    c = sum(spent[Bill._fields.index(k)] for k in q.budget.minimize)
    vector = [F(0)] * (5 * p.h)
    when = next(
        (k for k, (a, _) in enumerate(trace) if any(key in q.monitor for key in a.keys)), None
    )
    for j in ids:
        w = p.worlds[j]
        good = {i for i, y in enumerate(w.truth) if y}
        tp = len(good.intersection(ans))
        quota = len(good) if q.k is None else min(q.k, len(good))
        u = q.tp * tp - q.fp * len(set(ans) - good) - q.fn * (quota - tp)
        for h, m in enumerate(w.mass):
            vector[h] += m * u
            vector[p.h + h] += m * c
            vector[2 * p.h + h] += m * covered
            if when is not None:
                vector[(3 if when == 0 else 4) * p.h + h] += m
    return tuple(vector)


def all_points(p, first=None):
    def walk(trace, ids, spent, released=False):
        paid, stop, eligible, n, owed = _facts(p, trace)
        forced = first if not trace else None
        result = {}
        if stop and not isinstance(forced, Wave):
            for size in range(min(len(eligible), p.k) + 1):
                for ans in combinations(eligible, size):
                    if forced is None or forced == ans:
                        result[_leaf(p, ids, spent, n, ans, trace)] = Policy(ans, {})
        for a, batch in _actions(p, paid, owed):
            if forced is not None and a != forced:
                continue
            if released and batch[0].account == "tune":
                continue
            cells = {}
            for j in ids:
                world = p.worlds[j]
                reads = tuple(world.reads[k] for k in a.keys)
                bill = p.device.price(batch, reads, world.mode)
                cells.setdefault(Feedback(reads, bill), []).append(j)
            give_back = released
            if p.q.budget.earmark is not None:
                cap, protected = p.q.budget.earmark
                give_back |= spent[1] + max(z.bill[1] for z in cells) > cap - protected
            pieces = []
            for z, sub in cells.items():
                total = tuple(spent[i] + z.bill[i] for i in range(4))
                if not _within(p, total):
                    break
                tails = walk((*trace, (a, z)), sub, total, give_back)
                if not tails:
                    break
                pieces.append(tuple(tails.items()))
            else:
                for choice in product(*pieces):
                    gains, policies = zip(*choice, strict=True)
                    total = tuple(map(sum, zip(*gains, strict=True)))
                    if total not in result:
                        result[total] = Policy(a, dict(zip(cells, policies, strict=True)))
        return result

    return tuple(
        Point(row[: p.h], row[p.h : 2 * p.h], row[2 * p.h : 3 * p.h], plan, row[3 * p.h :])
        for row, plan in walk((), range(len(p.worlds)), (0,) * 4).items()
    )
