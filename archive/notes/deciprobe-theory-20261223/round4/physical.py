"""T65-66. An exact finite language of requests, gates, feedback and obligations.

World tables are alternative *hypotheses* supplied before execution. No execution
callback has access to a realized world index. No dependencies outside stdlib.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction as F
from itertools import combinations, product
from types import MappingProxyType
from typing import NamedTuple


class Missing(Exception):
    """A promised physical guarantee or input is absent."""


def exact(x):
    if type(x) not in (int, F):
        raise TypeError("integer or Fraction required")
    return F(x)


def count(x):
    if type(x) is not int or x < 0:
        raise ValueError("nonnegative integer required")
    return x


def ordered(values):
    """Snapshot iterable fields once. A string is never a list of request keys."""
    if isinstance(values, (str, bytes, Mapping, set, frozenset)):
        raise TypeError("expected an ordered collection")
    return tuple(values)


def conditions(pairs):
    return tuple((key, raw) for key, raw in ordered(pairs))


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), F(0))


def dist(weights, n):
    w = tuple(map(exact, weights))
    if not w or len(w) != n or min(w) < 0 or sum(w) != 1:
        raise ValueError("a distribution on the declared models is required")
    return w


class Bill(NamedTuple):
    part: int = 0
    exec: int = 0
    tune: int = 0
    audit: int = 0

    def add(self, other):
        return Bill(*(x + y for x, y in zip(self, other, strict=True)))


@dataclass(frozen=True)
class Budget:
    caps: Bill
    pools: tuple[tuple[tuple[str, ...], int], ...] = ()
    # Explicit declaration, not a learned exchange rate.
    units: tuple[str, ...] = ("gpu", "gpu", "gpu", "gpu")
    minimize: tuple[str, ...] = ("exec",)
    # Headroom withheld through freeze. No audit-to-execution feedback.
    hold: int = 0
    earmark: tuple[int, int] | None = None  # (local total, tunable reserve)

    def __post_init__(self):
        pools = tuple((ordered(names), cap) for names, cap in ordered(self.pools))
        object.__setattr__(self, "pools", pools)
        object.__setattr__(self, "units", ordered(self.units))
        object.__setattr__(self, "minimize", ordered(self.minimize))
        if type(self.caps) is not Bill or len(self.units) != 4 or not all(self.units):
            raise ValueError("supply four accounts with units")
        if any(type(u) is not str for u in self.units):
            raise TypeError("expected unit names")
        for x in self.caps:
            count(x)
        count(self.hold)
        if self.earmark is not None:
            object.__setattr__(self, "earmark", ordered(self.earmark))
            total, reserve = self.earmark
            if count(total) < count(reserve) or self.units[1] != self.units[2]:
                raise ValueError("invalid shared execution/tuning reservation")
        for names, cap in self.pools + ((self.minimize, 0),):
            count(cap)
            if not names or len(set(names)) != len(names) or not set(names) <= set(Bill._fields):
                raise ValueError("bad list of accounts")
            if len({self.units[Bill._fields.index(k)] for k in names}) != 1:
                raise ValueError("incommensurate accounts")
        if not self.fits(Bill()):
            raise ValueError("audit reservation exceeds a hard cap")

    def rows(self):
        limits = tuple(((k,), c) for k, c in zip(Bill._fields, self.caps)) + self.pools
        if self.earmark is not None:
            total, reserve = self.earmark
            limits += ((("exec", "tune"), total), (("tune",), reserve))
        return limits

    @staticmethod
    def charge(bill, axes):
        return sum(getattr(bill, k) for k in axes)

    def cost(self, bill):
        return self.charge(bill, self.minimize)

    def fits(self, spent):
        committed = spent.add(Bill(audit=self.hold))
        return all(self.charge(committed, names) <= cap for names, cap in self.rows())


LEVELS = ("logical", "direct", "reference")


@dataclass(frozen=True, order=True)
class Count:
    kind: str
    need: int
    scope: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.scope is not None:
            object.__setattr__(self, "scope", ordered(self.scope))

    def normalize(self, n):
        ids = tuple(range(n)) if self.scope is None else tuple(sorted(self.scope))
        if (
            self.kind not in LEVELS
            or count(self.need) > len(ids)
            or len(set(ids)) != len(ids)
            or any(count(i) >= n for i in ids)
        ):
            raise ValueError("invalid coverage clause")
        return Count(self.kind, self.need, ids)

    def implies(self, other):
        # Applies after normalization.
        return other.need == 0 or (
            LEVELS.index(self.kind) >= LEVELS.index(other.kind)
            and self.need - len(set(self.scope) - set(other.scope)) >= other.need
        )


def simplify(clauses, n):
    cs = sorted(c for c in {c.normalize(n) for c in clauses} if c.need)
    return tuple(c for c in cs if not any(d != c and d.implies(c) for d in cs))


@dataclass(frozen=True)
class Query:
    budget: Budget
    k: int | None = None
    coverage: tuple[Count, ...] = ()
    min_tier: int = 0
    min_score: F = F(0)
    tp: F = F(1)
    fp: F = F(1)
    fn: F = F(1)
    monitor: tuple[str, ...] = ()  # keys whose first use is tracked

    def __post_init__(self):
        object.__setattr__(self, "monitor", ordered(self.monitor))
        object.__setattr__(self, "coverage", ordered(self.coverage))
        if any(type(key) is not str or not key for key in self.monitor):
            raise ValueError("expected monitored request keys")
        if self.k is not None:
            count(self.k)
        count(self.min_tier)
        if not 0 <= exact(self.min_score) <= 1:
            raise ValueError("score floor must be in [0,1]")
        if exact(self.tp) <= 0 or min(exact(self.fp), exact(self.fn)) < 0:
            raise ValueError("invalid utility weights")

    def utility(self, truth, returned):
        hits = sum(truth[i] for i in returned)
        possible = sum(truth) if self.k is None else min(self.k, sum(truth))
        return self.tp * hits - self.fp * (len(returned) - hits) - self.fn * (possible - hits)


# A valid observation is a nonempty exact vector. Empty means paid failure.
Raw = tuple[F, ...]
FAIL = ()


@dataclass(frozen=True, order=True)
class Gate:
    cut: F = F(1, 2)
    witness: F = F(1, 2)

    def __post_init__(self):
        if any(not 0 <= exact(x) <= 1 for x in (self.cut, self.witness)):
            raise ValueError("gate thresholds outside [0,1]")

    def expand(self, kind, ids, raw):
        if not raw:
            return ids
        if kind == "S1":
            return ids if raw[0] >= self.cut else ()
        if kind != "S2":
            raise ValueError("not a gate")
        j = raw.index(max(raw))
        if j == 0 and raw[0] > self.cut:
            return ()
        if 1 <= j <= len(ids) and raw[0] + raw[j] >= self.witness:
            return (ids[j - 1],)
        return ids


@dataclass(frozen=True)
class Request:
    key: str
    kind: str
    ids: tuple[int, ...]
    tier: int = 0
    # A request can depend on successful materialization, or specific paid readings.
    needs: tuple[str, ...] = ()
    when: tuple[tuple[str, Raw], ...] = ()
    # Tune-only anchors must name a prior, same-item, lower-tier S0.
    anchor_for: str | None = None
    gates: tuple[Gate, ...] = (Gate(),)
    # Optional incompatibilities with previous attempts, including failed attempts.
    exclude: tuple[str, ...] = ()

    def __post_init__(self):
        for key in ("ids", "needs", "gates", "exclude"):
            object.__setattr__(self, key, ordered(getattr(self, key)))
        object.__setattr__(self, "when", conditions(self.when))

    @property
    def account(self):
        return "part" if self.kind == "view" else "tune" if self.anchor_for else "exec"

    @property
    def grouped(self):
        return self.kind in ("S1", "S2")

    def ready(self, paid):
        return (
            all(paid.get(k) for k in self.needs)
            and (self.anchor_for is None or bool(paid.get(self.anchor_for)))
            and all(k in paid and paid[k] == v for k, v in self.when)
            and not any(k in paid for k in self.exclude)
        )


@dataclass(frozen=True)
class World:
    mass: tuple[F, ...]  # One column per model. Zero rows remain hard constraints.
    truth: tuple[int, ...]
    reads: Mapping[str, Raw]
    mode: str = ""  # Optional *hypothetical* billing mode. Never in Feedback.

    def __post_init__(self):
        object.__setattr__(self, "mass", ordered(self.mass))
        object.__setattr__(self, "truth", ordered(self.truth))
        if not isinstance(self.reads, Mapping) or type(self.mode) is not str:
            raise TypeError("expected a readout mapping and a billing mode name")
        object.__setattr__(self, "reads", MappingProxyType(dict(self.reads)))


@dataclass(frozen=True, order=True)
class Wave:
    keys: tuple[str, ...]
    gates: tuple[Gate, ...] = ()  # Only grouped requests, in wave order.

    def __post_init__(self):
        object.__setattr__(self, "keys", ordered(self.keys))
        object.__setattr__(self, "gates", ordered(self.gates))


class Feedback(NamedTuple):
    reads: tuple[Raw, ...]
    bill: Bill


@dataclass(frozen=True)
class Evidence:
    paid: tuple[tuple[str, Raw], ...] = ()
    spent: Bill = field(default_factory=Bill)
    closed: frozenset[int] = frozenset()
    owed: frozenset[tuple[int, int]] = frozenset()
    activation: int = 0  # 0 unused, 1 first wave, 2 first used after wave one
    released: bool = False


class State(NamedTuple):
    possible: tuple[int, ...]
    log: Evidence


def per_request(batch, reads, mode):
    return Bill(**{batch[0].account: len(batch)})


@dataclass(frozen=True)
class Device:
    ref: int
    width: int = 1
    price: Callable = per_request  # (ordered requests, raws, mode) -> Bill
    shape: Callable = lambda batch: True  # certified set of executable batches
    threshold: F = F(1, 2)  # reference readout protocol
    complete: bool = False  # must be warranted by adapter


class Space:
    """Compile public requests. Access to a hypothesis is confined to planning."""

    def __init__(self, q, device, requests, worlds):
        self.q, self.device = q, device
        specs = tuple(requests)
        self.spec = MappingProxyType({a.key: a for a in specs})
        self.worlds = tuple(worlds)
        if device.complete is not True or not self.worlds:
            raise Missing("need a hard support guarantee for this sublanguage")
        if len(self.spec) != len(specs):
            raise ValueError("duplicate request identity")
        if not 0 <= exact(device.threshold) <= 1 or count(device.width) == 0:
            raise ValueError("bad device settings")
        count(device.ref)
        self.n = len(self.worlds[0].truth)
        self.k = self.n if q.k is None else min(q.k, self.n)
        self.h = len(self.worlds[0].mass)
        self.needs = simplify(q.coverage, self.n)
        if not set(q.monitor) <= self.spec.keys():
            raise ValueError("unregistered monitored key")
        self.singles = {}
        for a in specs:
            if type(a.key) is not str or not a.key or not a.ids or len(set(a.ids)) != len(a.ids):
                raise ValueError("empty or repeated key/member")
            if any(count(i) >= self.n for i in a.ids) or count(a.tier) > device.ref:
                raise ValueError("unknown member or tier")
            if a.kind not in ("S0", "S1", "S2", "view", "S4"):
                raise ValueError("unknown primitive")
            if a.kind == "S0":
                slot = (a.tier, a.ids[0])
                if len(a.ids) != 1 or slot in self.singles:
                    raise ValueError("one S0 per tier and candidate under a fixed protocol")
                self.singles[slot] = a.key
            if a.grouped and (
                len(a.ids) < 2 or not a.gates or not all(isinstance(g, Gate) for g in a.gates)
            ):
                raise ValueError("group needs members and gate choices")
            if not set(a.needs + a.exclude + tuple(k for k, _ in a.when)) <= self.spec.keys():
                raise ValueError("unregistered prerequisite")
            for key, raw in a.when:
                self._validate(self.spec[key], raw, None)
            if a.anchor_for is not None:
                p = self.spec.get(a.anchor_for)
                if (
                    a.kind != "S0"
                    or a.tier != device.ref
                    or p is None
                    or p.kind != "S0"
                    or p.ids != a.ids
                    or p.tier >= a.tier
                ):
                    raise ValueError("tuning requires a named low-tier pair")
        for w in self.worlds:
            if (
                len(w.truth) != self.n
                or any(type(y) is not int or y not in (0, 1) for y in w.truth)
                or len(w.mass) != self.h
                or any(exact(x) < 0 for x in w.mass)
                or w.reads.keys() != self.spec.keys()
            ):
                raise ValueError("incomplete or inconsistent hypothesis")
            for k, v in w.reads.items():
                self._validate(self.spec[k], v, w.truth)
        if not self.h or any(sum(w.mass[j] for w in self.worlds) != 1 for j in range(self.h)):
            raise ValueError("hypotheses must sum to one per model")
        self.singles = MappingProxyType(self.singles)
        self.start = State(tuple(range(len(self.worlds))), Evidence())
        self.batches = tuple(self._batches())
        self._batches_set = frozenset(self.batches)

    def _validate(self, a, v, truth):
        if type(v) is not tuple:
            raise TypeError("an observation must be a tuple")
        if not v:
            return
        for x in v:
            exact(x)
        if a.kind in ("S0", "S1", "S2") and (min(v) < 0 or max(v) > 1):
            raise ValueError("bad score range")
        if a.kind in ("S0", "S1") and len(v) != 1:
            raise ValueError("noul uses the positive score")
        if a.kind == "S2" and (len(v) != len(a.ids) + 2 or sum(v) != 1):
            raise ValueError("choice needs none, each member, multiple")
        if (
            truth is not None
            and a.kind == "S0"
            and a.tier == self.device.ref
            and (v[0] >= self.device.threshold) != truth[a.ids[0]]
        ):
            raise ValueError("valid reference and latent reference disagree")

    def _batches(self):
        for width in range(1, min(self.device.width, len(self.spec)) + 1):
            for keys in combinations(sorted(self.spec), width):
                batch = tuple(self.spec[k] for k in keys)
                if len({a.account for a in batch}) != 1 or not self.device.shape(batch):
                    continue
                if any(set(a.exclude).intersection(keys) - {a.key} for a in batch):
                    continue
                # No simultaneous overlapping group/direct wave in this implementation.
                if any(
                    (a.grouped or b.grouped) and set(a.ids).intersection(b.ids)
                    for a, b in combinations(batch, 2)
                ):
                    continue
                yield keys

    def _gates(self, s, a):
        # A smaller forced verification set can always emulate a larger one:
        # voluntary same-tier rechecking is allowed in this language.
        signatures = {}
        signals = {self.worlds[j].reads[a.key] for j in s.possible}
        for g in a.gates:
            mask = frozenset((raw, i) for raw in signals for i in g.expand(a.kind, a.ids, raw))
            signatures.setdefault(mask, g)
        return tuple(g for x, g in signatures.items() if not any(y < x for y in signatures))

    def _ready(self, log, paid, keys):
        if log.released and self.spec[keys[0]].account == "tune":
            return False
        for k in keys:
            a = self.spec[k]
            if k in paid or not a.ready(paid):
                return False
            if a.anchor_for and (a.tier, a.ids[0]) in log.owed:
                return False
        return True

    def waves(self, s, *, reduce_gates=False):
        paid = dict(s.log.paid)
        for keys in self.batches:
            if not self._ready(s.log, paid, keys):
                continue
            choices = [
                self._gates(s, self.spec[k]) if reduce_gates else self.spec[k].gates
                for k in keys
                if self.spec[k].grouped
            ]
            for gates in product(*choices):
                yield Wave(keys, gates)

    def predict(self, keys, j):
        w = self.worlds[j]
        batch = tuple(self.spec[k] for k in keys)
        raw = tuple(w.reads[k] for k in keys)
        b = self.device.price(batch, raw, w.mode)
        if type(b) is not Bill:
            raise TypeError("untyped price")
        for name, v in b._asdict().items():
            if count(v) and name != batch[0].account:
                raise ValueError("incorrect or double billing")
        return Feedback(raw, b)

    def valid(self, paid):
        return {(t, i) for (t, i), k in self.singles.items() if paid.get(k)}

    def evidence(self, log):
        paid = dict(log.paid)
        top = {}
        for t, i in self.valid(paid):
            top[i] = max(top.get(i, -1), t)
        ref = {i for i, t in top.items() if t == self.device.ref}
        allowed = {
            i
            for i, t in top.items()
            if t >= self.q.min_tier and paid[self.singles[t, i]][0] >= self.q.min_score
        }
        return (log.closed | top.keys(), set(top), ref), allowed

    def stop(self, s):
        if s.log.owed:
            return False
        levels, _ = self.evidence(s.log)
        return all(
            len(levels[LEVELS.index(c.kind)].intersection(c.scope)) >= c.need for c in self.needs
        )

    def reference_utility(self):
        """Ideal reference values by law, with the same shared K as the candidate."""
        return tuple(
            sum(w.mass[j] * self.q.tp * min(self.k, sum(w.truth)) for w in self.worlds)
            for j in range(self.h)
        )

    def extra_logical(self, request, raw):
        # Extension point for coverage-only relaxations. No DM credit by default.
        return ()

    def update(self, log, a, z, *, released):
        paid = dict(log.paid)
        paid.update(zip(a.keys, z.reads, strict=True))
        valid = self.valid(paid)
        closed, owed = set(log.closed), set(log.owed)
        gates = iter(a.gates)
        for k, raw in zip(a.keys, z.reads, strict=True):
            req = self.spec[k]
            closed.update(self.extra_logical(req, raw))
            if req.grouped:
                expand = next(gates).expand(req.kind, req.ids, raw)
                closed.update(set(req.ids) - set(expand))
                owed.update((req.tier, i) for i in expand)
        activation = log.activation
        if not activation and set(self.q.monitor).intersection(a.keys):
            activation = 2 if log.paid else 1
        return Evidence(
            tuple(sorted(paid.items())),
            log.spent.add(z.bill),
            frozenset(closed),
            frozenset(owed - valid),
            activation,
            released,
        )

    def children(self, s, a):
        # Direct callers receive the same admission checks as the wave generator.
        if a.keys not in self._batches_set or not self._ready(s.log, dict(s.log.paid), a.keys):
            return {}
        groups = [self.spec[k] for k in a.keys if self.spec[k].grouped]
        if len(groups) != len(a.gates) or any(
            g not in r.gates for r, g in zip(groups, a.gates, strict=True)
        ):
            return {}
        cells = {}
        for j in s.possible:
            z = self.predict(a.keys, j)
            if not self.q.budget.fits(s.log.spent.add(z.bill)):
                return {}
            cells.setdefault(z, []).append(j)
        released = s.log.released
        if self.q.budget.earmark is not None:
            total, reserve = self.q.budget.earmark
            released |= any(s.log.spent.exec + z.bill.exec > total - reserve for z in cells)
        return {
            z: State(tuple(ids), self.update(s.log, a, z, released=released))
            for z, ids in cells.items()
        }
