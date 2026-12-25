"""02/04. Public request capabilities and a sufficient hard completion certificate."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from generate import Registry
from physical import Bill, Gate, Wave, count, ordered

from .contract import Contract, Denied, Frame, State, deficits, describe, levels


@dataclass(frozen=True)
class Stock:
    registry: Registry
    guaranteed: frozenset[str] = frozenset()
    missing_kinds: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class WidthFees:
    """Exact stationary per-key fee at the actual whole-wave or tier width.

    The provider warrants a fixed row for each public key. None excludes
    the quoted width. Keys, support and admissible shapes remain Board facts.
    """

    rate: Callable
    by_tier: bool = False

    def __post_init__(self):
        if type(self.by_tier) is not bool or not callable(self.rate):
            raise ValueError("supply per-request width fees and the billing unit")

    def __call__(self, state, batch):
        if not self.by_tier:
            return tuple(self.rate(r, len(batch)) for r in batch)
        sizes = Counter(r.tier for r in batch)
        return tuple(self.rate(r, sizes[r.tier]) for r in batch)


def regular(batch):
    return True


def same_tier(batch):
    return len({r.tier for r in batch}) == 1


def isolated_views(batch):
    return len(batch) == 1 or all(r.kind != "view" for r in batch)


@dataclass(frozen=True)
class Board:
    """Public facts. A provider must extend its registry monotonically after paid views.

    price(state,batch) gives per-request hard ceilings in the initiating
    accounts. Direct completion waves require prices invariant to future reads.
    """

    contract: Contract
    version: str
    width: int
    offers: Callable
    price: Callable
    hard: bool = False
    shape: Callable = regular
    probes: frozenset[str] = frozenset()
    probe_cap: int | None = None
    choice_error: object = 0
    # True only if the initial specifications exhaust all future public requests.
    closed_menu: bool = False

    def __post_init__(self):
        from physical import exact

        if type(self.closed_menu) is not bool:
            raise ValueError("declare a closed or potentially expanding request menu")
        if not count(self.width) or type(self.version) is not str or not self.version.strip():
            raise ValueError("name the serving profile and width")
        if self.probe_cap is not None:
            count(self.probe_cap)
        if not 0 <= exact(self.choice_error) < 1:
            raise ValueError("invalid choice summation error")
        if type(self.probes) not in (tuple, list, set, frozenset) or any(
            type(k) is not str or not k.strip() for k in self.probes
        ):
            raise ValueError("expected explicit probe keys")
        object.__setattr__(self, "probes", frozenset(self.probes))

    def frame(self, state=None):
        if state is None:
            state = State()
        stock = self.offers(state)
        reg = stock.registry
        if reg.domain != self.contract.domain:
            raise Denied("WRONG_SCOPE")
        # Paid group identities stay hidden until their prerequisites are met.
        # Rejection metadata from the adapter must already be public.
        paid = state.paid
        for r in reg.requests:
            for k, raw in r.when:
                if (
                    type(k) is not str
                    or not k
                    or type(raw) is not tuple
                    or any(type(x) not in (int, Fraction) for x in raw)
                ):
                    raise Denied("BAD_CONDITION")
        public = tuple(
            r
            for r in reg.requests
            if all(paid.get(k) for k in r.needs)
            and all(k in paid and paid[k] == raw for k, raw in r.when)
        )
        return describe(
            self.contract,
            state,
            self.width,
            public,
            reg.excluded,
            stock.guaranteed,
            stock.missing_kinds,
        )

    def quote(self, frame, wave):
        if frame.contract != self.contract:
            raise Denied("WRONG_SCOPE")
        if self.hard is not True:
            raise Denied("NO_COST_GUARANTEE")
        batch = validate(frame, wave, self.shape)
        fees = self.price(frame.state, batch)
        if fees is None:
            raise Denied("NO_COST_GUARANTEE")
        fees = ordered(fees)
        if len(fees) != len(batch) or any(v is None for v in fees):
            raise Denied("INCOMPLETE_QUOTE")
        amounts = dict.fromkeys(Bill._fields, 0)
        for req, fee in zip(batch, fees, strict=True):
            amounts[req.account] += count(fee)
        probe = bool(self.probes.intersection(wave.keys))
        if probe and (
            not self.probes.issuperset(wave.keys) or any(r.account != "exec" for r in batch)
        ):
            raise Denied("SEPARATE_PROBE_WAVE")
        bill = Bill(**amounts)
        if release_for(frame, bill) and any(r.account == "tune" for r in batch):
            raise Denied("TUNING_NOT_AVAILABLE")
        if (
            probe
            and self.probe_cap is not None
            and frame.state.probe_spent + bill.exec > self.probe_cap
        ):
            raise Denied("PROBE_CAP")
        if not self.contract.query.budget.fits(frame.log.spent.add(bill)):
            raise Denied("WAVE_CAP")
        return bill


def validate(f, wave, shape):
    if (
        type(wave) is not Wave
        or not wave.keys
        or len(wave.keys) > f.width
        or any(type(k) is not str or not k for k in wave.keys)
    ):
        raise Denied("BAD_WAVE")
    selected = set(wave.keys)
    if len(selected) != len(wave.keys):
        raise Denied("BAD_WAVE")
    paid = f.state.paid
    for k in wave.keys:
        if k not in f.spec:
            raise Denied(dict(f.declined).get(k, "NOT_EXPOSED"), k)
        if k in paid:
            raise Denied("ALREADY_ATTEMPTED", k)
        r = f.spec[k]
        if not r.ready(paid) or any(x != k and x in selected for x in r.exclude):
            raise Denied("DEPENDENCY", k)
        if r.anchor_for is not None and (f.log.released or (r.tier, r.ids[0]) in f.log.owed):
            raise Denied("TUNING_NOT_AVAILABLE", k)
    batch = tuple(f.spec[k] for k in wave.keys)
    if not shape(batch):
        raise Denied("UNSUPPORTED_SHAPE")
    groups = tuple(r for r in batch if r.grouped)
    if len(groups) != len(wave.gates) or any(
        type(g) is not Gate or g not in r.gates for r, g in zip(groups, wave.gates)
    ):
        raise Denied("BAD_GATE")
    if groups and any(
        (a.grouped or b.grouped) and set(a.ids).intersection(b.ids)
        for a, b in combinations(batch, 2)
    ):
        raise Denied("BATCH_CONFLICT")
    return batch


def release_for(f, bill):
    mark = f.contract.query.budget.earmark
    return f.log.released or (mark is not None and f.log.spent.exec + bill.exec > mark[0] - mark[1])


@dataclass(frozen=True)
class Cover:
    first: Bill
    rest: tuple[tuple[Wave, Bill], ...]
    total: Bill
    released: bool

    def rows(self, budget):
        return tuple(budget.charge(self.total, names) for names, _ in budget.rows())


def required(f, head):
    valid = set(f.valid)
    owed = set(f.log.owed)
    if head is not None:
        for key in head.keys:
            r = f.spec[key]
            if r.grouped:
                owed.update((r.tier, i) for i in r.ids)
            elif r.kind == "S0" and key in f.good:
                valid.add((r.tier, r.ids[0]))
    return valid, owed - valid


def _select(f, head, board):
    """A constructive sufficient witness. Avoid solving a set cover to certify safety."""
    c = f.contract
    valid, debt = required(f, head)
    if not debt and not deficits(c, levels(valid, f.log.closed, c.ref)):
        return ()
    prefix = frozenset(head.keys if head is not None else ())
    ready = set(f.ready) - prefix
    singles = {
        slot: k
        for slot, k in f.singles.items()
        if k in ready
        and k in f.good
        and not f.spec[k].anchor_for
        and not prefix.intersection(f.spec[k].exclude)
        and k not in board.probes
    }
    if not debt <= singles.keys():
        raise Denied("UNPROVEN_VERIFICATION", tuple(sorted(debt - singles.keys())))
    selected = [singles[slot] for slot in sorted(debt)]
    valid.update(debt)
    # Nested coverage levels. Recompute after filling each possibly overlapping clause.
    for kind, pos in (("reference", 2), ("direct", 1), ("logical", 0)):
        for clause in c.needs:
            if clause.kind != kind:
                continue
            covered = levels(valid, f.log.closed, c.ref)[pos]
            need = clause.need - len(covered.intersection(clause.scope))
            if need <= 0:
                continue
            pool = set(clause.scope) - covered
            # Preference for the lowest eligible tier is only a witness heuristic.
            for slot in sorted(singles):
                t, i = slot
                if i in pool and (kind != "reference" or t == c.ref):
                    selected.append(singles[slot])
                    pool.remove(i)
                    valid.add(slot)
                    need -= 1
                    if not need:
                        break
            if need:
                raise Denied("UNPROVEN_COVERAGE", clause)
    return tuple(selected)


def _pack(f, board, keys):
    """Try to pack in order. Each tail is repriced at its actual width."""
    start = 0
    while start < len(keys):
        for n in range(min(f.width, len(keys) - start), 0, -1):
            w = Wave(keys[start : start + n])
            try:
                board.quote(f, w)
            except Denied:
                if n == 1:
                    raise
            else:
                yield w
                start += n
                break


def protect(board: Board, f: Frame, head=None, *, witness=None) -> Cover:
    """Verify an unconditional, guaranteed S0 suffix after ANY receipt of head.

    If no witness is supplied, attempt to construct one. Refusals never
    establish global infeasibility. A head of None asks for a fallback now.
    """
    first = Bill() if head is None else board.quote(f, head)
    budget = f.contract.query.budget
    valid, owed = required(f, head)
    attempts = set() if head is None else set(head.keys)
    total, suffix = first, []
    if witness is None:
        witness = _pack(f, board, _select(f, head, board))
    for w in witness:
        bill = board.quote(f, w)
        for k in w.keys:
            r = f.spec[k]
            if (
                r.kind != "S0"
                or k not in f.good
                or r.account != "exec"
                or k in board.probes
                or k in attempts
                or attempts.intersection(r.exclude)
            ):
                raise Denied("BAD_SUFFIX", k)
            valid.add((r.tier, r.ids[0]))
        attempts.update(w.keys)
        suffix.append((w, bill))
        total = total.add(bill)
    if owed - valid or deficits(f.contract, levels(valid, f.log.closed, f.contract.ref)):
        raise Denied("INCOMPLETE_SUFFIX")
    if not budget.fits(f.log.spent.add(total)):
        raise Denied("COMPLETION_CAP", total)
    return Cover(first, tuple(suffix), total, release_for(f, first))
