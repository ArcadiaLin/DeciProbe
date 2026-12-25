"""T123. Count the nonqualifying single-use keys as physical resources.

Only an already-screened T121 board is admitted. Reference rows may change
with width, but never with outcomes. Other requests must either be harmless
to mix, or unable to influence a reference batch's price.
"""

from physical import count

from . import count_game, padding


def eligible(aux):
    return all(padding.neutral(r) for r in aux)


def _row(price, req, width):
    return tuple(
        None if (x := price.rate(req, w)) is None else count(x) for w in range(1, width + 1)
    )


class _Table(count_game._Table):
    def __init__(self, board, singles, extra, cash, meter):
        primary, filler = {}, {}
        width = min(board.width, len(singles) + len(extra))
        for i, r in enumerate(singles):
            primary.setdefault(_row(board.price, r, width), []).append(i)
        for r in extra:
            row = _row(board.price, r, width)
            if any(x is not None and x <= cash for x in row[1:]):
                filler.setdefault(row, []).append(r.key)
        # Do not merge auxiliary and reference classes even when their prices agree.
        columns = (*primary.items(), *filler.items())
        self._fill(columns, len(primary), cash, board.contract.k, meter)


def refine(board, singles, extra, cash, target, work):
    if not eligible(extra):
        raise ValueError("a conditional, qualifying or grouped action cannot be neutral")
    if work.states == 0 or work.offers == 0:
        return
    meter = count_game._Work(work.states, work.offers, work.profiles)
    try:
        game = _Table(board, singles, extra, cash, meter)
        # With K=1 the path of all misses already encodes an optimal lottery.
        feedback = target.feedback and board.contract.k > 1
        yield from count_game._search(game, target.randomize, feedback, work.calls)
    except count_game._Limit:
        return
