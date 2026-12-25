"""T105. LIMIT 1 regret against an informed feasible direct policy.

Use solve(board, randomize=..., certified=True) for tiny arbitrary ordered prices.
Add tariff=reference.prices(board, certified=True), checks=... for the bounded
width-only path. Both dispatch through T95. No validity probabilities are used.
"""

from bisect import bisect_right
from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import combinations, permutations
from math import lcm

from physical import Bill, Missing, Wave, count
from robust import _master

from . import reference
from .contract import Denied
from .guards import Board
from .plans import WindowProgram
from .running import Send, Stop, run


@dataclass(frozen=True)
class Batch:
    ids: tuple[int, ...]
    fee: int
    extra: tuple[str, ...] = ()  # T123 uses explicitly priced, nonqualifying requests.


@dataclass(frozen=True)
class Window:
    batches: tuple[Batch, ...]

    @property
    def ids(self):
        return frozenset(i for b in self.batches for i in b.ids)

    @property
    def fee(self):
        return sum(b.fee for b in self.batches)


@dataclass(frozen=True)
class Decision:
    board: Board
    status: str
    mode: str
    reachable: tuple[int, ...]
    lower: F  # lower <= optimal worst TP regret <= upper
    upper: F  # worst regret attained by parts
    parts: tuple[tuple[F, Window], ...]
    dual: tuple[tuple[int, F], ...]  # identity weights, empty for pure/empty
    candidates: int

    def draw(self, randbelow=None):
        """Draw one immutable T95 program at the start of the query."""
        den = lcm(*(p.denominator for p, _ in self.parts))
        if den > 1 and not callable(randbelow):
            raise Missing("need independent uniform integer draw")
        x = randbelow(den) if den > 1 else 0
        if type(x) is not int or not 0 <= x < den:
            raise ValueError("bad lottery draw")
        for p, window in self.parts:
            x -= int(p * den)
            if x < 0:
                return _program(self.board, window)
        raise ValueError("bad probability sum")

    def execute(self, observe, *, randbelow=None):
        result = run(self.board, self.draw(randbelow), observe)
        if result.status == "REFUSED" and result.reason == "T105_SETTLEMENT":
            return replace(result, status="SUPPORT_FAILURE")
        return result


def _wave(f, batch):
    return Wave(tuple(f.singles[f.contract.ref, i] for i in batch.ids) + batch.extra)


def _program(board, window, *, family="T105"):
    root = board.frame()
    reserved = window.fee
    route = tuple((_wave(root, b), Bill(exec=b.fee)) for b in window.batches)
    labels = tuple(f"{family}_MIXED" if b.extra else f"{family}_DIRECT" for b in window.batches)

    def step(f):
        history = f.state.history
        j = len(history)
        if (f.contract, f.spec) != (root.contract, root.spec) or j > len(route):
            raise Denied(f"{family}_SCOPE")
        for i, (wave, z) in enumerate(history):
            if wave != route[i][0]:
                raise Denied(f"{family}_FOREIGN_PREFIX")
            if z.bill != route[i][1]:
                raise Denied(f"{family}_SETTLEMENT")
        hits = [i for i in f.eligible if f.top[i] == (f.contract.ref, 1)]
        if len(hits) >= f.contract.k or j == len(route):
            keep = sorted(hits, key=f.contract.tie_ids.__getitem__)[: f.contract.k]
            return Stop(tuple(keep), "CONFIRMED" if len(keep) == f.contract.k else "END")
        wave, bill = route[j]
        if board.quote(f, wave) != bill:
            raise Denied(f"{family}_TARIFF_CHANGED")
        return Send(wave, labels[j], retain=Bill(exec=reserved - f.log.spent.exec), at_quote=True)

    return WindowProgram(
        {"T105": "coverage_game", "T123": "T123/fixed"}.get(family, "wide_quota"),
        step,
        tuple((wave, bill, tag) for (wave, bill), tag in zip(route, labels, strict=True)),
        "CONFIRMED",
        "END",
    )


def _contract(board, certified, *, multi=False):
    if (
        type(board) is not Board
        or not board.closed_menu
        or board.hard is not True
        or certified is not True
    ):
        raise Missing("T105 needs static direct-only support, fixed outcomes and exact wave fees")
    f = board.frame()
    c = f.contract
    q = c.query
    if (
        (not multi and q.k != 1)
        or c.needs
        or board.probes
        or q.min_tier > c.ref
        or not 0 < c.threshold < 1
        or q.min_score > c.threshold
        or len(f.spec) != c.n
        or set(f.singles) != {(c.ref, i) for i in range(c.n)}
        or any(
            r.account != "exec" or r.needs or r.when or r.exclude or r.anchor_for is not None
            for r in f.spec.values()
        )
    ):
        raise Missing(
            "need freely available reference-only S0 without coverage in this quota class"
        )
    b = q.budget
    cash = min(cap - b.charge(Bill(audit=b.hold), axes) for axes, cap in b.rows() if "exec" in axes)
    return f, cash


def _all(board, root, cash, tariff):
    """Keep one cheapest ordered wave per set and one cheapest packing per union."""
    n = root.contract.n
    one = {}
    for width in range(1, min(n, root.width) + 1):
        make = permutations if tariff is None else combinations
        for ids in make(range(n), width):
            if tariff is None:
                try:
                    fee = board.quote(root, _wave(root, Batch(ids, 0))).exec
                except Denied as e:
                    if e.code in ("UNSUPPORTED_SHAPE", "WAVE_CAP"):
                        continue
                    raise Missing("incomplete ordered wave tariff") from e
            else:
                fee = sum(tariff.prices[i][width - 1] for i in ids)
            key = frozenset(ids)
            if fee <= cash and (key not in one or fee < one[key].fee):
                one[key] = Batch(ids, fee)
    best = {frozenset(): Window(())}
    for size in range(n):
        for ids, window in tuple(best.items()):
            if len(ids) != size:
                continue
            for batch_ids, batch in one.items():
                if ids.isdisjoint(batch_ids) and window.fee + batch.fee <= cash:
                    joined = ids | batch_ids
                    if joined not in best or window.fee + batch.fee < best[joined].fee:
                        best[joined] = Window((*window.batches, batch))
    reach = tuple(sorted(set().union(*one)))
    return reach, tuple(best.values())


def _witnesses(tariff, cash):
    """One cheapest legal wave through each reachable position."""
    p = tariff.prices
    n, width = len(p), len(p[0])
    through, blocks = {}, {}
    for k in range(width):
        top = sorted(range(n), key=lambda i: p[i][k])[: k + 1]
        price = sum(p[i][k] for i in top)
        if price > cash:
            continue
        blocks[k] = tuple(top)
        prefix = set(top[:-1])
        for i in range(n):
            fee = price if i in prefix else price - p[top[-1]][k] + p[i][k]
            if fee <= cash and (i not in through or fee < through[i][0]):
                through[i] = fee, k
    return {
        i: Batch(blocks[k] if i in blocks[k] else (*blocks[k][:-1], i), fee)
        for i, (fee, k) in through.items()
    }


def _cover(through, order, cash):
    """A sparse cover, possibly with overlap from necessary padding."""
    done, used, blocks, spent = set(), set(), [], 0
    for i in order:
        if i in done:
            continue
        b = through[i]
        if spent + b.fee > cash or not used.isdisjoint(b.ids):
            yield Window(tuple(blocks))
            used, blocks, spent = set(), [], 0
        blocks.append(b)
        spent += b.fee
        used.update(b.ids)
        done.update(b.ids)
    if blocks:
        yield Window(tuple(blocks))


def _initial(tariff, through, order, cash):
    """Try dense, disjoint constant-width packings to avoid reusing the same padding."""
    best = list(_cover(through, reversed(order), cash))
    p = tariff.prices
    for k in range(len(p[0])):
        if len(best) <= 1 or len(order) % (k + 1):
            continue
        ids = sorted(order, key=lambda i, k=k: p[i][k])
        blocks = []
        while ids:
            group = tuple(ids[-k - 1 :])
            del ids[-k - 1 :]
            fee = sum(p[i][k] for i in group)
            if fee > cash:
                break
            blocks.append(Batch(group, fee))
        else:
            # Largest-first, fill the remaining balance from the cheap end.
            trial, current, used, j = [], [], 0, 0
            while j < len(blocks):
                if used + blocks[j].fee <= cash:
                    b = blocks[j]
                    j += 1
                elif used + blocks[-1].fee <= cash:
                    b = blocks.pop()
                else:
                    trial.append(Window(tuple(current)))
                    current, used = [], 0
                    continue
                current.append(b)
                used += b.fee
            trial.append(Window(tuple(current)))
            if len(trial) < len(best):
                best = trial
    return best


def _suffix_bound(base, order, cash):
    """Uniform price on a suffix of identities sorted by increasing minimum fee."""
    prefix = [0]
    for i in order:
        prefix.append(prefix[-1] + base[i])
    cap, start = min(
        (F(bisect_right(prefix, prefix[j] + cash) - 1 - j, len(order) - j), j)
        for j in range(len(order))
    )
    if cash < cap * prefix[-1]:
        return F(cash, prefix[-1]), tuple((i, F(base[i], prefix[-1])) for i in order)
    return cap, tuple((i, F(1, len(order) - start)) for i in order[start:])


def _fractional(base, dual, cash):
    """Fractional knapsack upper bound on the maximum dual mass of any window."""
    total = F(0)
    for i, weight in sorted(dual, key=lambda x: x[1] / base[x[0]], reverse=True):
        if cash < base[i]:
            return total + weight * F(cash, base[i])
        total += weight
        cash -= base[i]
    return total


def _enrich(tariff, through, dual, cash):
    """Try witness packings and one density order per width. No labels or feedback."""
    weight = dict(dual)
    p = tariff.prices

    def density(i):
        return weight.get(i, 0) / F(through[i].fee)

    order = sorted(through, key=density, reverse=True)
    yield from _cover(through, order, cash)
    for k in range(len(p[0])):
        order = sorted(through, key=lambda i, k=k: weight.get(i, 0) / F(p[i][k]), reverse=True)
        spent, blocks = 0, []
        for i in range(0, len(order) - k, k + 1):
            ids = tuple(order[i : i + k + 1])
            fee = sum(p[a][k] for a in ids)
            if spent + fee <= cash:
                blocks.append(Batch(ids, fee))
                spent += fee
        if blocks:
            yield Window(tuple(blocks))


def _master_game(reach, windows):
    sets = [w.ids for w in windows]
    if len(windows) <= len(reach):
        # Transpose the restricted game to keep only one simplex row per window.
        columns = {tuple(int(i not in ids) for ids in sets): i for i in reach}
        _, shadow, x = _master((F(1),) * len(windows), columns)
        parts = tuple((p, w) for p, w in zip(x, windows, strict=True) if p)
        dual = tuple((i, p) for p, i in shadow)
    else:
        columns = {
            tuple(int(i in ids) for i in reach): w for ids, w in zip(sets, windows, strict=True)
        }
        _, parts, y = _master((F(1),) * len(reach), columns)
        dual = tuple((i, p) for i, p in zip(reach, y, strict=True) if p)
    alpha = _minimum(reach, parts)
    weight = dict(dual)
    assert alpha == max(sum(weight.get(i, 0) for i in ids) for ids in sets)
    return alpha, parts, dual


def _minimum(reach, parts):
    seen = dict.fromkeys(reach, F(0))
    for p, w in parts:
        for i in w.ids:
            seen[i] += p
    return min(seen.values())


def solve(board, *, randomize, certified=False, tariff=None, checks=None):
    """Optimize worst TP regret for reference-only T95 with no success guarantee.

    checks=None enumerates exact windows. For a certified T99.2 width tariff an
    integer checks caps the number of windows entering the restricted LP. Zero
    still issues a sparse lottery and a proof valid outside its support.
    """
    if type(randomize) is not bool:
        raise TypeError("specify whether private randomization is permitted")
    root, cash = _contract(board, certified)
    if tariff is not None and (
        type(tariff) is not reference.Tariff
        or tariff != reference.prices(board, certified=tariff.uniform)
    ):
        raise Missing("inconsistent T99.2 width tariff")
    if checks is not None:
        count(checks)
        if tariff is None:
            raise Missing("bounded search requires a T99.2 uniform width tariff")
        through = _witnesses(tariff, cash)
        reach = tuple(sorted(through))
        base = {i: min(tariff.prices[i]) for i in reach}
        order = sorted(reach, key=base.get)
        windows = _initial(tariff, through, order, cash)
        mode = "WIDTH"
    else:
        reach, windows = _all(board, root, cash, tariff)
        mode = "EXACT"

    def result(parts, floor, ceiling, dual=()):
        for _, w in parts:
            if w.fee > cash or len(w.ids) != sum(len(batch.ids) for batch in w.batches):
                raise ValueError("over-budget or repeated identity in candidate window")
            for batch in w.batches:
                try:
                    quote = board.quote(root, _wave(root, batch))
                except Denied as error:
                    raise Missing("T105 proposed tariff not executable") from error
                if quote != Bill(exec=batch.fee):
                    raise Missing("T105 tariff contradiction")
        assert 0 <= floor <= ceiling <= 1
        return Decision(
            board,
            "OPTIMAL" if floor == ceiling else "FEASIBLE",
            mode,
            reach,
            F(floor),
            F(ceiling),
            parts,
            dual,
            len(windows),
        )

    none = ((F(1), Window(())),)
    if not reach:
        return result(none, 0, 0)
    largest = max(windows, key=lambda w: len(w.ids))
    if len(largest.ids) == len(reach):
        return result(((F(1), largest),), 0, 0)
    if checks is None:
        if not randomize:
            return result(((F(1), largest),), 1, 1)
        alpha, parts, dual = _master_game(reach, windows)
        return result(parts, 1 - alpha, 1 - alpha, dual)

    cap, witness = _suffix_bound(base, order, cash)
    if not randomize:
        return result(((F(1), largest),), int(cap < 1), 1)
    parts = tuple((F(1, len(windows)), w) for w in windows)
    alpha = _minimum(reach, parts)
    while alpha < cap and len(windows) <= checks:
        alpha, parts, dual = _master_game(reach, windows)
        bound = _fractional(base, dual, cash)
        if bound < cap:
            cap, witness = bound, dual
        if alpha >= cap or len(windows) == checks:
            break
        weights = dict(dual)

        def mass(w, weights=weights):
            return sum(weights.get(i, 0) for i in w.ids)

        new = max(_enrich(tariff, through, dual, cash), key=mass)
        if mass(new) <= alpha:
            break
        windows.append(new)
    return result(parts, 1 - cap, 1 - alpha, witness)
