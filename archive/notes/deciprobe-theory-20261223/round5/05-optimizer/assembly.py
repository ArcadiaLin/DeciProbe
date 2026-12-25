"""T109. Turn disjoint local T97 graphs into one T107 query with a single allowance."""

from bisect import bisect_left
from dataclasses import dataclass, field, replace
from fractions import Fraction as F
from itertools import islice
from types import MappingProxyType
from typing import TYPE_CHECKING

from generate import Domain
from physical import Count, Missing, count, exact, ordered

from . import local_frontier as local
from . import stages
from .compile_query import Capabilities, Hypotheses
from .contract import Contract
from .graph import Graph, Language

if TYPE_CHECKING:
    from .workflow import Library


@dataclass(frozen=True)
class Section:
    """Consecutive original identities [previous_end, end), local indices starting at 0."""

    end: int
    identity: str
    device: Capabilities
    model: Hypotheses
    library: "Library"
    language: Language = field(default_factory=Language)


@dataclass(frozen=True)
class Serial:
    contract: Contract
    sections: tuple[Section, ...]
    independence: str
    epsilon: F
    randomize: bool

    def __post_init__(self):
        parts = ordered(self.sections)
        if (
            type(self.contract) is not Contract
            or type(self.randomize) is not bool
            or exact(self.epsilon) < 0
        ):
            raise ValueError("declare the contract, lottery permission and loss tolerance")
        if not parts or any(type(p) is not Section for p in parts):
            raise ValueError("nonempty physical stages required")
        start = 0
        for p in parts:
            if count(p.end) <= start:
                raise ValueError("overlapping or empty stages")
            start = p.end
        if start != self.contract.n or len({p.identity for p in parts}) != len(parts):
            raise ValueError("cover the domain exactly with distinct local scopes")
        object.__setattr__(self, "sections", parts)

    @property
    def scope(self):
        return self.contract.domain.identity

    @property
    def protocol(self):
        return self.contract.protocol

    @property
    def capacity(self):
        return min(v for axes, v in self.contract.query.budget.rows() if "exec" in axes)

    def graphs(self, work):
        return self._graphs(work, linked=False)

    def _graphs(self, work, *, linked):
        from .workflow import Library

        c = self.contract
        q, b = c.query, c.query.budget
        if type(self.independence) is not str or not self.independence.strip():
            raise Missing("B2 supply the basis for independent laws and composable hard supports")
        if (
            (not linked and q.k is not None)
            or q.monitor
            or b.minimize != ("exec",)
            or b.earmark is not None
            or b.hold
        ):
            raise Missing("B2 check shared quota support, monitoring and execution-only charges")
        covered = set()
        for k in c.needs:
            if not linked and k.need != len(k.scope):
                raise Missing("B2 partial coverage couples the stages")
            covered.update(k.scope)
        if not linked and len(covered) != c.n:
            raise Missing("B2 all identities need a full coverage requirement")
        start = 0
        for part in self.sections:
            device = part.device
            if (
                type(device) is not Capabilities
                or type(part.model) is not Hypotheses
                or type(part.library) is not Library
                or type(part.language) is not Language
            ):
                raise ValueError("declare capabilities, static hypotheses, library and language")
            if device.anchors or device.probes or any(r.account != "exec" for r in device.extra):
                raise Missing("B2 only unrestricted execution charges in each stage")
            coverage = []
            for k in c.needs:
                if linked and k.need != len(k.scope):
                    continue
                lo, hi = bisect_left(k.scope, start), bisect_left(k.scope, part.end)
                ids = tuple(i - start for i in k.scope[lo:hi])
                if ids:
                    coverage.append(Count(k.kind, len(ids), ids))
            domain = Domain(part.identity, c.domain.op, c.domain.items[start : part.end])
            contract = replace(
                c,
                domain=domain,
                query=replace(q, coverage=coverage),
                tie_ids=c.tie_ids[start : part.end],
                calibrate=lambda tier, i, raw, base=start: c.calibrate(tier, base + i, raw),
            )
            board = device.bind(contract)
            model = part.model.bind(board)
            g = Graph(board, model, part.language)
            if (
                (not linked and g.h != 1)
                or model.catalog.source.kind != "declared"
                or not model.at_quote
            ):
                raise Missing("B2 stages need aligned declared local laws and exact wave prices")
            entries = part.library.entries(board)
            if work.templates is not None:
                entries = islice(entries, work.templates)
            yield g.seed(entries)
            start = part.end


@dataclass(frozen=True)
class Answer:
    task: Serial
    tables: tuple
    choice: stages.Decision
    named: stages.Decision
    lower: F | None
    status: str
    note: str
    calls: int

    @property
    def scope(self):
        return (
            self.task.scope,
            "fixed stage order",
            tuple(
                (p.identity, t.graph.scope, t.complete)
                for p, t in zip(self.task.sections, self.tables, strict=True)
            ),
        )

    def execute(self, observe, *, randbelow=None):
        from .stage_run import execute

        return execute(self, observe, randbelow=randbelow)


def _opt(task, menus, limit, *, relax=False):
    return stages.solve(
        menus, task.capacity, task.epsilon, randomize=task.randomize or relax, limit=limit
    )


def _answer(task, tables, d, named, named_tables, work, calls):
    complete = all(t.complete and not t.graph.missing for t in tables)
    if complete:
        lower = d.lower
    else:
        free = (stages.Option("free completion", (stages.Event(0, F(1), F()),)),)
        optimistic = _opt(
            task,
            tuple(t.menu if t.complete and not t.graph.missing else free for t in tables),
            work.calls,
            relax=True,
        )
        calls += optimistic.calls
        if not optimistic.parts:
            # A conflict persists with every incomplete stage replaced by perfect free results.
            if d.parts or named.parts:
                raise AssertionError("optimistic relaxation contradicted a feasible witness")
            return Answer(
                task,
                tables,
                d,
                named,
                None,
                optimistic.status,
                "even with free incomplete stages",
                calls,
            )
        lower = optimistic.lower
    note = "all registered stages" if complete else "partial menus, relaxed incomplete stages"
    if named.parts and (not d.parts or named.upper <= d.upper):
        # Preserve a deployable named comparator even if its fee dispersion makes
        # a different deterministic choice attainable under an expected constraint.
        tables = tuple(
            replace(t, choices=MappingProxyType({**t.choices, **u.choices}))
            for t, u in zip(tables, named_tables, strict=True)
        )
        d = named
        note += ", named policy retained"
    if d.parts:
        if lower is None or lower > d.upper:
            raise AssertionError("inconsistent lower bound for serial strategy")
        status = "OPTIMAL" if lower == d.upper else "FEASIBLE"
    elif complete:
        status = d.status
    else:
        status = "MISSING" if any(t.graph.missing for t in tables) else "UNRESOLVED"
    return Answer(task, tables, d, named, lower, status, note, calls)


def solve(task, work, save):
    graphs = tuple(task.graphs(work))
    initial = tuple(local.named(g) for g in graphs)
    named = _opt(task, tuple(t.menu for t in initial), work.calls)
    if work.cpu_ms is not None and named.parts:
        saved = tuple(replace(t, graph=t.graph.checkpoint()) for t in initial)
        save(
            Answer(
                task,
                saved,
                named,
                named,
                F(0),
                "FEASIBLE",
                "verified named serial fallback",
                named.calls,
            )
        )
    if work.profiles == 0 or work.states == 0:
        return _answer(task, initial, named, named, initial, work, named.calls)
    for g in graphs:
        g.grow(states=work.states, offers=work.offers)
    tables = tuple(local.combine(t, work.profiles) for t in initial)
    combined = _opt(task, tuple(t.menu for t in tables), work.calls)
    return _answer(task, tables, combined, named, initial, work, named.calls + combined.calls)
