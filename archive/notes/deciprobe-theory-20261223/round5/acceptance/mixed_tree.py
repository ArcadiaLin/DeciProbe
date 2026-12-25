"""Tiny independent binary feedback game for T123, no price-class aggregation.

One bit per S0 identity. The S4 keys have no informational or terminal value.
Every key can occur once in a batch at its exact per-width charge. No obligations.
"""

from fractions import Fraction as F
from functools import cache
from itertools import product
from random import Random

import engine  # noqa: F401  # expose the standalone round-four simplex
from robust import _master

from .menu_oracle import pure, single, windows


def _maximal(profiles):
    # A profile is a bit set containing (layout, j) iff this policy gets >= j hits.
    # Inclusion therefore implies weak dominance on every adversarial layout.
    kept = []
    for x in sorted(profiles, key=int.bit_count, reverse=True):
        if not any(x & y == x for y in kept):
            kept.append(x)
    return tuple(kept)


def _trees(direct, extra, cash, k, *, require_all_extra=False):
    """Enumerate pure policy payoff profiles by attaching arbitrary subtrees.

    For the auxiliary commitment diagnostic only, forbid stopping until every
    auxiliary has been spent. Else a purely auxiliary wave cannot help: it
    gives no information, costs weakly more and removes future options.
    """
    n = len(direct)
    rows = direct + extra
    refs = (1 << n) - 1
    aux = ((1 << len(rows)) - 1) ^ refs
    batches = []
    for batch in range(1, 1 << len(rows)):
        w = batch.bit_count()
        if w <= len(rows[0]) and (require_all_extra or batch & refs):
            price = sum(row[w - 1] for i, row in enumerate(rows) if batch >> i & 1)
            batches.append((batch, price))

    @cache
    def visit(used, balance, worlds):
        # Worlds are partitioned only by outcomes already observed, never
        # by the identity of a hidden positive. Paid keys can include S4.
        hits = min(k, (worlds[0] & used).bit_count())
        stopping = not require_all_extra or used & aux == aux
        profiles = set()
        if stopping:
            profiles.add(sum(((1 << hits) - 1) << (y * k) for y in worlds))
            if hits == k:
                return tuple(profiles)
        for batch, price in batches:
            if batch & used or price > balance:
                continue
            branches = {}
            for y in worlds:
                branches.setdefault(y & batch, []).append(y)
            children = [
                visit(used | batch, balance - price, tuple(block)) for block in branches.values()
            ]
            # Child layout sets are disjoint, so addition is bitwise union.
            profiles.update(map(sum, product(*children)))
        return _maximal(profiles)

    root = visit(0, cash, tuple(range(1 << n)))
    return {tuple((x >> (k * y) & ((1 << k) - 1)).bit_count() for y in range(1 << n)) for x in root}


def _static(masks, n, k):
    # A prechosen schedule may stop once full without changing any hit count.
    return {tuple(min(k, (m & y).bit_count()) for y in range(1 << n)) for m in masks}


def _game(static, profiles):
    # The informed comparator may select a different affordable window at
    # each layout. Its full menu is retained even in a restricted-policy test.
    target = tuple(map(max, zip(*static, strict=True)))
    assert all(all(x <= y for x, y in zip(p, target, strict=True)) for p in profiles)
    paid, _, _ = _master(target, dict.fromkeys(sorted(profiles)))
    return max(v - p for v, p in zip(target, paid, strict=True))


def value(
    direct: tuple[tuple[int, ...], ...],
    extra: tuple[tuple[int, ...], ...],
    cash: int,
    k: int | None,
    *,
    feedback: bool,
) -> F:
    """Exact private minimax TP regret. Bits are fixed before the private draw."""
    if type(feedback) is not bool or k is not None and (type(k) is not int or k < 0):
        raise ValueError("explicit feedback permission and nonnegative quota required")
    if len(extra) > 2 or direct and len(direct[0]) > 3:
        raise ValueError("at most two auxiliaries and width three in this oracle")
    masks = windows(direct, extra, cash)
    n = len(direct)
    k = n if k is None else min(n, k)
    static = _static(masks, n, k)
    choices = _trees(direct, extra, cash, k) if feedback else static
    return _game(static, choices)


def _example():
    # Paying for the S4 alongside the expensive reference cuts its cost
    # from three to two. Combining it with a cheap key is unaffordable.
    direct = ((1, 4),) * 3 + ((3, 1),)
    extra = ((1, 1),)
    cash, k = 3, 2
    without = tuple(value(direct, (), cash, k, feedback=f) for f in (False, True))
    with_pad = tuple(value(direct, extra, cash, k, feedback=f) for f in (False, True))
    full = _static(windows(direct, extra, cash), 4, k)
    never = _trees(direct, (), cash, k)
    always = _trees(direct, extra, cash, k, require_all_extra=True)
    committed = _game(full, never | always)
    assert without == (F(2, 3),) * 2
    assert with_pad == (F(4, 5), F(3, 4)) and committed == F(4, 5)
    assert _game(full, never) == 1
    print("no S4", *without, "with S4", *with_pad, "precommit", committed)

    # Independent saddle witnesses. Number the cheap keys 0..2 and the
    # expensive one 3. A takes all cheap, B picks a uniform cheap key and
    # the padded expensive one, C buys the same first cheap but branches to
    # the padded expensive key on a hit, else the two remaining cheap keys.
    fixed, live = [], []
    for y in range(16):
        optimum = max(col[y] for col in full)
        a = min(2, (y & 7).bit_count())
        b = F(sum((y & (8 | bit)).bit_count() for bit in (1, 2, 4)), 3)
        c = F(sum(1 + (y >> 3) if y & bit else a for bit in (1, 2, 4)), 3)
        fixed.append(optimum - (2 * a + 3 * b) / 5)
        live.append(optimum - (a + b + 2 * c) / 4)
    assert (max(fixed), max(live)) == with_pad

    # Nature: all three cheap (mask 7) or one cheap plus the expensive key.
    # For precommitment use weights 1:4 on each cheap pair vs each mixed pair.
    mixed = (9, 10, 12)
    profiles = _trees(direct, extra, cash, k)
    assert max(sum(p[i] for i in (7, *mixed)) for p in profiles) == 5
    assert (
        max(sum(p[i] for i in (3, 5, 6)) + 4 * sum(p[i] for i in mixed) for p in never | always)
        == 18
    )
    assert 2 - F(5, 4) == with_pad[1] and 2 - F(18, 15) == committed
    print("full comparator, S4 forbidden 1, precommitted 4/5, conditional 3/4")


def _cases():
    rng = Random(123)
    count = strict = 0
    for n in range(1, 5):
        for extras, w in product((1, 2), (1, 2, 3)):
            rows = tuple(tuple(rng.randrange(5) for _ in range(w)) for _ in range(n + extras))
            cash = rng.randrange(1, 7)
            args = rows[:n], rows[n:], cash
            masks = windows(*args)
            for k in (0, 1, 2, None):
                fixed = value(*args, k, feedback=False)
                live = value(*args, k, feedback=True)
                assert type(live) is type(fixed) is F
                assert 0 <= live <= fixed <= pure(masks, k)
                if k == 1:
                    assert live == fixed == single(masks)
                count += 1
                strict += live < fixed
    # Preserve the example's affordable windows under heterogeneous split
    # charges and shuffled identities, with an occasional second auxiliary.
    for _ in range(12):
        unit = rng.randrange(2, 10)
        cash = 3 * unit
        rows = [(unit, cash + rng.randrange(1, 10)) for _ in range(3)]
        share = rng.randrange(2 * unit + 1)
        rows.append((cash, share))
        rng.shuffle(rows)
        pads = ((1, 2 * unit - share),) * rng.randrange(1, 3)
        args = tuple(rows), pads, cash, 2
        fixed = value(*args, feedback=False)
        live = value(*args, feedback=True)
        assert (fixed, live) == (F(4, 5), F(3, 4))
        count += 1
        strict += live < fixed
    print("seed 123, static and feedback pairs", count, "strict", strict)


if __name__ == "__main__":
    _example()
    _cases()
