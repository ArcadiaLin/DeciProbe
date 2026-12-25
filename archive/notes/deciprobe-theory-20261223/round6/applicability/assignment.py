"""T137. Two kinds of protected direct evidence with a shared coverage requirement."""

from heapq import heappop, heappush
from math import inf


def _prefix(keys, costs, k):
    """Minimum sum of k distinct finite fees on every prefix."""
    choices = []
    total = 0
    values = [0 if k == 0 else inf]
    for i in keys:
        if i in costs:
            fee = costs[i]
            heappush(choices, -fee)
            total += fee
            if len(choices) > k:
                total += heappop(choices)
        values.append(total if len(choices) == k else inf)
    return values


def assign(plain, ref, total, strict):
    """Select total distinct ids, strict of which require a reference S0.

    plain[i] is the cheapest eligible direct evidence, including a reference
    call when that is cheapest. ref is its subset of direct reference options.
    Fees are integer ticks. Return the assignment or None when unsupported.
    """
    if any(type(k) is not int or k < 0 for k in (total, strict)) or strict > total:
        raise ValueError("incompatible direct counts")
    if any(i not in plain or plain[i] > x for i, x in ref.items()) or any(
        type(x) is not int or x < 0 for costs in (plain, ref) for x in costs.values()
    ):
        raise ValueError("expected nonnegative inclusive direct quotes")
    n = len(plain)
    if total > n or strict > len(ref):
        return None
    keys = sorted(plain, key=lambda i: (ref.get(i, inf) - plain[i], i))
    lo = _prefix(keys, ref, strict)
    hi = _prefix(reversed(keys), plain, total - strict)
    price, j = min((a + hi[n - p], p) for p, a in enumerate(lo))
    special = sorted((i for i in keys[:j] if i in ref), key=lambda i: (ref[i], i))
    ordinary = sorted(keys[j:], key=lambda i: (plain[i], i))
    return price, tuple(special[:strict]), tuple(ordinary[: total - strict])


def mixed_waves(board, book, plain, total, strict):
    """Optimize separable assignments, then price actual same-tier batches.
    No independence of true wave prices is required for the final witness.
    """
    from ..operators.verify import optimal_cuts

    reference = {i: board.point[board.ref, i] for i in plain if (board.ref, i) in board.point}

    def fees(actions):
        return {i: book.reserve((board.quote(a, 1),)) for i, a in actions.items()}

    solution = assign(fees(plain), fees(reference), total, strict)
    if solution is None:
        return None
    _, required, optional = solution
    by_tier = {}
    for ids, actions in ((required, reference), (optional, plain)):
        for i in ids:
            a = actions[i]
            by_tier.setdefault(a.tier, []).append(a)
    waves = []
    total_fee = 0
    for row in by_tier.values():
        fee, chunks = optimal_cuts(board, book, tuple(row), allow_tail=True)
        total_fee += fee
        waves.extend(chunks)
    return total_fee, tuple(waves)
