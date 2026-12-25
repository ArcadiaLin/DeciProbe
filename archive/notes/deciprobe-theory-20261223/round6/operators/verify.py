"""T130. Reserve separable complete recourse, then co-batch if no more expensive."""

from dataclasses import dataclass
from math import fsum

from ..statistics.behavior import MissingEvidence


@dataclass(frozen=True)
class Recourse:
    direct: tuple
    reserve: int
    full_cost: float
    single_min: float
    single_max: float


def followup(board, book, a):
    direct = board.fallback(a)
    if not direct:
        raise MissingEvidence("missing same-tier confirmation")
    full = [board.prices(p.actions) for p in board.packets(direct, "verify")]
    single = [board.quote(x, 1) for x in direct] if a.kind == "S2" else [0.0]
    reserve = max(sum(book.reserve(row) for row in full), book.reserve([max(single)]))
    return Recourse(direct, reserve, fsum(map(fsum, full)), min(single), max(single))


def coalesce(board, book, obligations):
    """Exact shortest path through all contiguous partitions on the width menu
    plus the original cuts. A conservative fallback is feasible by construction.
    """
    original = [p for row in obligations for p in board.packets(row, "verify")]
    calls = tuple(a for p in original for a in p.actions)
    if not calls:
        return ()
    orig = {}
    end = 0
    for p in original:
        end += len(p.actions)
        orig[end] = len(p.actions)
    price, result = optimal_cuts(board, book, calls, original=orig)
    if price > book.hold:
        raise ValueError("verification not funded")
    return result


def optimal_cuts(board, book, calls, *, original=None, allow_tail=False):
    """Cheapest ordered single-tier segmentation. Include a short final
    packet only on paths that allow it, and keep designated original edges.
    """
    if not calls:
        return 0, ()
    if any(a.tier != calls[0].tier for a in calls):
        raise ValueError("ordered cut pricing requires one tier")
    orig = original or {}
    dp = [(0, 0, 0)]
    widths = board.job.controls.widths
    # All receipts are for the same tier. Prefix sums at each permitted
    # actual width keep the shortest-path work linear for fixed menu size.
    sums = {}
    for w in sorted(set(widths) | set(orig.values())):
        if w <= len(calls):
            prefix = [0]
            for a in calls:
                prefix.append(prefix[-1] + book.reserve((board.quote(a, w),)))
            sums[w] = prefix
    for j in range(1, len(calls) + 1):
        choices = []
        for w, acc in sums.items():
            if w <= j and (w in widths or orig.get(j) == w):
                fee, waves, _ = dp[j - w]
                choices.append((fee + acc[j] - acc[j - w], waves + 1, -w))
        if allow_tail and j == len(calls):
            for w in range(1, min(j, widths[-1]) + 1):
                if w not in widths:
                    previous, waves, _ = dp[j - w]
                    price = book.reserve(board.prices(calls[j - w : j]))
                    choices.append((previous + price, waves + 1, -w))
        dp.append(min(choices))
    j = len(calls)
    chunks = []
    while j:
        start = j + dp[j][2]
        chunks.append(calls[start:j])
        j = start
    return dp[-1][0], tuple(reversed(chunks))
